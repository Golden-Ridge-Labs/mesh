#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass offline MoE activation salience (imatrix) collector for DeepSeek-V4.1-Flash-1214.

Streams each of the 40 backbone layers off SSD exactly once using DeepSeek's unmodified
``inference/{model.py,kernel.py,engram.py}`` (~9 GiB peak VRAM on 1 RTX 5090), applies the exact
``RAD_FWHT64_BASIS`` orthogonal 64-block Hadamard transform (when ``--fwht64`` is enabled), and
records post-transform RMS activation magnitudes:
  - ``w13_d``: ``[40, 5120] float32`` — FFN input RMS for ``w1`` (gate) & ``w3`` (up).
  - ``w2_d``: ``[40, 384, 2304] float16`` — Bayesian-shrunk per-expert post-SwiGLU RMS for ``w2`` (down).
  - ``w2_count``: ``[40, 384] int64`` — observed token routing count per ``(layer, expert)``.
  - ``w2_layer_mean_d``: ``[40, 2304] float32`` — pooled per-layer prior RMS across all experts.

Strictly refuses ``test`` / evaluation splits to guarantee zero calibration leakage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))

import torch

from mesh_compiler.basis_gauge_types import BENT_FWHT64_BASIS, RAD_FWHT64_BASIS
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.sm120_moe_offload import (
    _MASK64,
    _VALID_FWHT64_BASES,
    _get_fwht64_matrix,
    fwht64_rademacher_gpu,
    load_moe_salience_table,
    normalize_fwht64_basis,
    resolve_fwht64_basis,
)

DEFAULT_CHECKPOINT_DIR = Path("/mnt/data/DeepSeek-V4.1-Flash-1214")
DEFAULT_OUTPUT_PATH = Path("/mnt/data/baselines/eval/salience_train_16k_fwht64.safetensors")
DEFAULT_HF_CACHE_DIR = Path("/mnt/data/baselines/cache/hf")
DEFAULT_UV_CACHE_DIR = Path("/mnt/data/baselines/cache/uv")

_EXTRACT_PARQUET_PY = (
    "import pyarrow.parquet as pq, sys; "
    "rows = pq.read_table(sys.argv[1])['text'].to_pylist(); "
    "text = ''.join(r if r else '\\n' for r in rows); "
    "open(sys.argv[2], 'w', encoding='utf-8').write(text)"
)


def _validate_non_test_split(split: str, parquet_path: Path | None) -> str:
    sp = str(split).strip().lower()
    if not sp:
        raise ValueError("--split must be non-empty (default: 'train')")
    if "test" in sp or sp in ("eval", "evaluation"):
        raise ValueError(
            f"Refusing --split={split!r} for offline salience calibration: "
            "test/eval splits are strictly forbidden to prevent evaluation leakage. Use --split train."
        )
    if parquet_path is not None:
        name_low = parquet_path.name.lower()
        if name_low.startswith("test") or "/test-" in str(parquet_path).lower():
            raise ValueError(
                f"Refusing test parquet file {parquet_path} for offline salience calibration."
            )
    return sp


def _parse_safetensors_header(path: str) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return 8 + header_len, header


def _pread_tensor_raw(fd: int, data_base: int, entry: dict[str, Any]) -> torch.Tensor:
    start, end = entry["data_offsets"]
    nbytes = end - start
    buf = os.pread(fd, nbytes, data_base + start)
    if len(buf) != nbytes:
        raise OSError(f"Short pread: {len(buf)} != {nbytes}")
    dt = entry["dtype"]
    shape = entry["shape"]
    raw = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
    if dt == "BF16":
        return raw.view(torch.bfloat16).reshape(shape)
    if dt == "F32":
        return raw.view(torch.float32).reshape(shape)
    if dt == "F8_E4M3":
        return raw.view(torch.float8_e4m3fn).reshape(shape)
    if dt == "F8_E8M0":
        return raw.view(torch.float8_e8m0fnu).reshape(shape)
    if dt == "I8":
        return raw.view(torch.int8).reshape(shape)
    raise ValueError(f"Unsupported dtype in safetensors header: {dt!r}")


def _pread_engram_rows(
    shard_path: str,
    layer_id: int,
    unique_ids: torch.Tensor,
    num_threads: int = 16,
) -> dict[str, torch.Tensor]:
    data_base, header = _parse_safetensors_header(shard_path)
    prefix = f"layers.{layer_id}.engram."
    w_entry = header[prefix + "embed.weight"]
    s_entry = header[prefix + "embed.scale"]

    if w_entry["dtype"] != "F8_E4M3" or s_entry["dtype"] != "F8_E8M0":
        raise ValueError(
            f"Unexpected engram embed dtypes at layer {layer_id}: {w_entry['dtype']}, {s_entry['dtype']}"
        )
    n_rows_total, w_dim = w_entry["shape"]
    s_rows_total, s_dim = s_entry["shape"]
    if n_rows_total != s_rows_total:
        raise ValueError(f"Engram row mismatch: weight={n_rows_total}, scale={s_rows_total}")

    ids_list = unique_ids.tolist()
    n_unique = len(ids_list)
    if n_unique > 0 and not (0 <= ids_list[0] and ids_list[-1] < n_rows_total):
        raise ValueError(
            f"Engram hash id out of range: [{ids_list[0]}, {ids_list[-1]}] vs {n_rows_total}"
        )

    w_base = data_base + w_entry["data_offsets"][0]
    s_base = data_base + s_entry["data_offsets"][0]
    w_buf = bytearray(n_unique * w_dim)
    s_buf = bytearray(n_unique * s_dim)

    fd = os.open(shard_path, os.O_RDONLY)
    try:
        out: dict[str, torch.Tensor] = {
            "q_weight": _pread_tensor_raw(fd, data_base, header[prefix + "q_weight"]),
            "k_weight": _pread_tensor_raw(fd, data_base, header[prefix + "k_weight"]),
            "wkv.weight": _pread_tensor_raw(fd, data_base, header[prefix + "wkv.weight"]),
            "wkv.scale": _pread_tensor_raw(fd, data_base, header[prefix + "wkv.scale"]),
        }
        w_mv = memoryview(w_buf)
        s_mv = memoryview(s_buf)

        def _read_chunk(chunk_range: tuple[int, int]) -> None:
            c_start, c_end = chunk_range
            for pos in range(c_start, c_end):
                row_idx = ids_list[pos]
                w_mv[pos * w_dim : (pos + 1) * w_dim] = os.pread(fd, w_dim, w_base + row_idx * w_dim)
                s_mv[pos * s_dim : (pos + 1) * s_dim] = os.pread(fd, s_dim, s_base + row_idx * s_dim)

        chunk_size = max(1, (n_unique + num_threads * 4 - 1) // (num_threads * 4))
        ranges = [(i, min(i + chunk_size, n_unique)) for i in range(0, n_unique, chunk_size)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
            list(ex.map(_read_chunk, ranges))
    finally:
        os.close(fd)

    out["embed.weight"] = torch.frombuffer(w_buf, dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(n_unique, w_dim)
    out["embed.scale"] = torch.frombuffer(s_buf, dtype=torch.uint8).view(torch.float8_e8m0fnu).reshape(n_unique, s_dim)
    return out


def _dequantize_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_block_size = weight.size(0) // scale.size(0)
    in_block_size = weight.size(1) // scale.size(1)
    if (out_block_size, in_block_size) not in ((32, 32), (128, 128)):
        raise ValueError(f"Unexpected wo_a block size: weight={tuple(weight.shape)}, scale={tuple(scale.shape)}")
    w = (
        weight.unflatten(0, (-1, out_block_size)).unflatten(-1, (-1, in_block_size)).float()
        * scale[:, None, :, None].float()
    )
    return w.flatten(2, 3).flatten(0, 1).bfloat16()


def _load_block_weights(
    block: torch.nn.Module,
    layer_id: int,
    ckpt_dir: Path,
    weight_map: dict[str, str],
    official_model: Any,
    device: torch.device,
) -> None:
    from safetensors import safe_open

    prefix = f"layers.{layer_id}."
    layer_keys = [
        k for k in weight_map
        if k.startswith(prefix) and not k.startswith(f"{prefix}engram.")
    ]
    shards = sorted({weight_map[k] for k in layer_keys})
    if len(shards) != 1:
        raise ValueError(f"Expected 1 shard for layer {layer_id}, got {shards}")
    shard_path = ckpt_dir / shards[0]

    state_dict = block.state_dict()
    expected_keys = set(state_dict.keys())
    loaded_keys: set[str] = set()
    consumed_ckpt_keys: set[str] = set()

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        wo_a_w_key = f"{prefix}attn.wo_a.weight"
        wo_a_s_key = f"{prefix}attn.wo_a.scale"
        if wo_a_w_key in layer_keys:
            w_gpu = f.get_tensor(wo_a_w_key).to(device=device, non_blocking=True)
            s_gpu = f.get_tensor(wo_a_s_key).to(device=device, non_blocking=True)
            state_dict["attn.wo_a.weight"].copy_(_dequantize_wo_a(w_gpu, s_gpu))
            del w_gpu, s_gpu
            loaded_keys.add("attn.wo_a.weight")
            consumed_ckpt_keys.add(wo_a_w_key)
            consumed_ckpt_keys.add(wo_a_s_key)

        for full_key in layer_keys:
            if full_key in consumed_ckpt_keys:
                continue
            local_key = full_key[len(prefix):]
            if local_key not in expected_keys:
                raise KeyError(f"Unexpected checkpoint key {full_key} for layer {layer_id}")
            tensor = f.get_tensor(full_key)
            if "experts." in local_key and "shared_experts" not in local_key and tensor.dtype == torch.int8:
                tensor = tensor.view(torch.float4_e2m1fn_x2)
            dst = state_dict[local_key]
            if dst.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {full_key}: {tuple(dst.shape)} vs {tuple(tensor.shape)}")
            dst.copy_(tensor, non_blocking=True)
            loaded_keys.add(local_key)
            consumed_ckpt_keys.add(full_key)

    missing = expected_keys - loaded_keys
    if missing:
        raise KeyError(f"Layer {layer_id} missing keys: {sorted(missing)[:10]}")
    leftover = set(layer_keys) - consumed_ckpt_keys
    if leftover:
        raise KeyError(f"Layer {layer_id} unconsumed checkpoint keys: {sorted(leftover)[:10]}")

    for mod_name, mod in block.named_modules():
        if isinstance(mod, official_model.Linear) and mod.scale is not None:
            if getattr(mod.weight, "scale", None) is not mod.scale:
                raise RuntimeError(f"Broken Linear.weight.scale alias on {mod_name}")


def _verify_key_coverage_cpu(ckpt_dir: Path, model_args: Any, official_model: Any) -> None:
    wm = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    for req in ("embed.weight", "norm.weight", "head.weight"):
        if req not in wm:
            raise KeyError(f"Missing required key {req!r} in model.safetensors.index.json")
    for layer_id in range(model_args.n_layers):
        with torch.device("meta"):
            blk = official_model.Block(layer_id, model_args, engram_layout=None)
        prefix = f"layers.{layer_id}."
        expected = set(blk.state_dict().keys())
        ckpt_keys = {
            k[len(prefix):] for k in wm
            if k.startswith(prefix) and not k.startswith(f"{prefix}engram.")
        }
        if "attn.wo_a.scale" not in ckpt_keys:
            raise KeyError(f"Layer {layer_id} missing attn.wo_a.scale")
        ckpt_keys.remove("attn.wo_a.scale")
        if expected != ckpt_keys:
            raise KeyError(
                f"Layer {layer_id} mismatch: missing={sorted(expected - ckpt_keys)[:8]}, "
                f"extra={sorted(ckpt_keys - expected)[:8]}"
            )
    for el in model_args.engram_layer_ids:
        for suffix in ("embed.weight", "embed.scale", "q_weight", "k_weight", "wkv.weight", "wkv.scale"):
            k = f"layers.{el}.engram.{suffix}"
            if k not in wm:
                raise KeyError(f"Missing engram key {k!r}")


def _resolve_train_parquet(
    *,
    dataset: str,
    dataset_config: str,
    split: str,
    parquet_path: Path | None,
    hf_cache_dir: Path,
) -> Path:
    if parquet_path is not None:
        p = parquet_path.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--parquet-path not found: {p}")
        return p

    hub_dir = hf_cache_dir / "hub"
    repo_slug = f"datasets--{dataset.replace('/', '--')}"
    snap_root = hub_dir / repo_slug / "snapshots"
    target_rel = f"{dataset_config}/{split}-00000-of-00001.parquet"
    if snap_root.is_dir():
        for snap in sorted(snap_root.iterdir(), reverse=True):
            cand = snap / target_rel
            if cand.is_file():
                return cand

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=dataset,
        repo_type="dataset",
        filename=target_rel,
        cache_dir=str(hub_dir),
    )
    return Path(downloaded).resolve()


def _extract_parquet_text(parquet_path: Path, uv_cache_dir: Path) -> str:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        rows = pq.read_table(str(parquet_path))["text"].to_pylist()
        return "".join(r if r else "\n" for r in rows)
    except ModuleNotFoundError:
        pass

    with tempfile.NamedTemporaryFile(prefix="wikitext_train_", suffix=".txt", delete=False) as tf:
        tmp_txt = Path(tf.name)
    try:
        env = os.environ.copy()
        env["UV_CACHE_DIR"] = str(uv_cache_dir)
        subprocess.run(
            [
                "uv",
                "run",
                "--with",
                "pyarrow",
                "python3",
                "-c",
                _EXTRACT_PARQUET_PY,
                str(parquet_path),
                str(tmp_txt),
            ],
            check=True,
            env=env,
        )
        return tmp_txt.read_text(encoding="utf-8")
    finally:
        tmp_txt.unlink(missing_ok=True)


def _load_calibration_windows(
    *,
    ckpt_dir: Path,
    dataset: str,
    dataset_config: str,
    split: str,
    parquet_path: Path | None,
    text_file: Path | None,
    hf_cache_dir: Path,
    uv_cache_dir: Path,
    num_windows: int,
    window_len: int,
) -> tuple[list[list[int]], str, str]:
    from tokenizers import Tokenizer

    if num_windows < 1 or window_len < 2:
        raise ValueError(f"Expected num_windows >= 1 and window_len >= 2, got ({num_windows}, {window_len})")

    if text_file is not None:
        tf = text_file.expanduser().resolve()
        if not tf.is_file():
            raise FileNotFoundError(f"--text-file not found: {tf}")
        raw_text = tf.read_text(encoding="utf-8")
        source_desc = str(tf)
    else:
        pq_path = _resolve_train_parquet(
            dataset=dataset,
            dataset_config=dataset_config,
            split=split,
            parquet_path=parquet_path,
            hf_cache_dir=hf_cache_dir,
        )
        raw_text = _extract_parquet_text(pq_path, uv_cache_dir)
        source_desc = str(pq_path)

    text_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    bos_id = int(cfg["bos_token_id"])
    all_ids = tok.encode(raw_text, add_special_tokens=False).ids

    payload = window_len - 1
    needed = num_windows * payload
    if len(all_ids) < needed:
        raise ValueError(
            f"Calibration text ({source_desc}) produced only {len(all_ids)} tokens; "
            f"need >= {needed} for {num_windows}x{window_len}."
        )
    windows = [
        [bos_id] + all_ids[w * payload : (w + 1) * payload]
        for w in range(num_windows)
    ]
    return windows, source_desc, text_sha256


def _move_shared_state(st: Any, device: torch.device | str) -> None:
    for attr in ("compress_kv", "index_k", "topk_idxs", "candidates"):
        val = getattr(st, attr, None)
        if isinstance(val, torch.Tensor):
            setattr(st, attr, val.to(device=device, non_blocking=False))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Single-pass offline MoE activation salience (imatrix) collector for "
            "DeepSeek-V4.1-Flash-1214 using unmodified official inference modules."
        )
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help=f"Path to DeepSeek-V4.1-Flash-1214 checkpoint (default: {DEFAULT_CHECKPOINT_DIR}).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output safetensors path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="Salesforce/wikitext",
        help="HuggingFace dataset repo for calibration text (default: Salesforce/wikitext).",
    )
    p.add_argument(
        "--dataset-config",
        type=str,
        default="wikitext-2-raw-v1",
        help="HuggingFace dataset config (default: wikitext-2-raw-v1).",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        help="Calibration split (default: train; test/eval splits are strictly rejected!).",
    )
    p.add_argument(
        "--parquet-path",
        type=Path,
        default=None,
        help="Optional explicit local parquet file (must NOT be a test split).",
    )
    p.add_argument(
        "--text-file",
        type=Path,
        default=None,
        help="Optional pre-extracted plain-text calibration corpus.",
    )
    p.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=DEFAULT_HF_CACHE_DIR,
        help=f"HuggingFace cache root (default: {DEFAULT_HF_CACHE_DIR}).",
    )
    p.add_argument(
        "--uv-cache-dir",
        type=Path,
        default=DEFAULT_UV_CACHE_DIR,
        help=f"uv cache root when invoking pyarrow helper (default: {DEFAULT_UV_CACHE_DIR}).",
    )
    p.add_argument(
        "--num-windows",
        type=int,
        default=16,
        help="Number of contiguous non-overlapping calibration windows (default: 16).",
    )
    p.add_argument(
        "--window-len",
        type=int,
        default=1024,
        help="Tokens per window including leading BOS (default: 1024; 16x1024 = 16,384 tokens).",
    )
    p.add_argument(
        "--prior-tokens",
        type=float,
        default=32.0,
        help="Bayesian shrinkage prior pseudo-count toward layer-wide mean for w2_d (default: 32.0).",
    )
    p.add_argument(
        "--fwht64",
        dest="fwht64",
        action="store_true",
        default=True,
        help="Collect salience in the post-RAD_FWHT64 orthogonal basis (default: enabled).",
    )
    p.add_argument(
        "--no-fwht64",
        dest="fwht64",
        action="store_false",
        help="Collect salience in the raw (unrotated) activation basis.",
    )
    p.add_argument(
        "--fwht64-basis",
        type=str,
        choices=list(_VALID_FWHT64_BASES),
        default="rad",
        help="FWHT64 sign mask basis when --fwht64 is enabled: 'rad' (legacy) or 'bent' (flat Walsh spectrum) (default: rad).",
    )
    p.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA GPU index for single-layer streaming (default: 0).",
    )
    p.add_argument(
        "--smoke-layers",
        type=int,
        default=0,
        help="Optional smoke mode running only the first N layers (default: 0 = all 40 layers).",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Run CPU-only checkpoint key coverage audit and exit without touching GPUs.",
    )
    return p


@torch.inference_mode()
def main(argv: Sequence[str] | None = None) -> int:
    with allow_compiler_frontend("deepseek_v41_collect_salience"):
        return _main_impl(argv)


def _main_impl(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    split = _validate_non_test_split(args.split, args.parquet_path)
    prior_tokens = float(args.prior_tokens)
    if prior_tokens < 0.0:
        raise ValueError(f"--prior-tokens must be >= 0, got {prior_tokens}")
    use_fwht64 = bool(args.fwht64)
    fwht64_basis = normalize_fwht64_basis(args.fwht64_basis)
    rad_mask = (int(resolve_fwht64_basis(fwht64_basis).rad_sign_mask) & _MASK64) if use_fwht64 else 0

    ckpt_dir = args.checkpoint_dir.expanduser().resolve()
    inf_dir = ckpt_dir / "inference"
    if not inf_dir.is_dir():
        raise FileNotFoundError(f"Missing official inference directory: {inf_dir}")
    if str(inf_dir) not in sys.path:
        sys.path.insert(0, str(inf_dir))

    import engram as official_engram
    import kernel as official_kernel
    import model as official_model

    _orig_sparse_attn = official_kernel.sparse_attn

    def _chunked_sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float) -> torch.Tensor:
        h = q.size(2)
        if h <= 16:
            return _orig_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
        outs = [
            _orig_sparse_attn(
                q[:, :, i : i + 16].contiguous(),
                kv,
                attn_sink[i : i + 16].contiguous(),
                topk_idxs,
                softmax_scale,
            )
            for i in range(0, h, 16)
        ]
        return torch.cat(outs, dim=2)

    official_model.sparse_attn = _chunked_sparse_attn

    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    official_model.world_size = 1
    official_model.rank = 0
    official_model.default_dtype = torch.float8_e4m3fn

    model_args = official_model.ModelArgs(**json.loads((inf_dir / "config.json").read_text(encoding="utf-8")))
    model_args.max_batch_size = 1
    model_args.max_seq_len = int(args.window_len)
    model_args.temperature = 0.0

    _verify_key_coverage_cpu(ckpt_dir, model_args, official_model)
    official_model.precompute_freqs_cis.cache_clear()
    official_model.get_window_topk_idxs.cache_clear()
    print(f"[verify] Checkpoint key coverage OK for all {model_args.n_layers} layers.", flush=True)
    if args.verify_only:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for salience collection.")
    dev_idx = int(args.device)
    torch.cuda.set_device(dev_idx)
    cuda_dev = torch.device("cuda", dev_idx)
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    dev_name = torch.cuda.get_device_name(dev_idx)

    t_start = time.time()
    windows, source_desc, text_sha256 = _load_calibration_windows(
        ckpt_dir=ckpt_dir,
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        split=split,
        parquet_path=args.parquet_path,
        text_file=args.text_file,
        hf_cache_dir=args.hf_cache_dir.expanduser().resolve(),
        uv_cache_dir=args.uv_cache_dir.expanduser().resolve(),
        num_windows=int(args.num_windows),
        window_len=int(args.window_len),
    )
    total_tokens = sum(len(w) for w in windows)
    print(
        f"[init] GPU cuda:{dev_idx} ({dev_name}) | split={split!r} | "
        f"{len(windows)}x{args.window_len} = {total_tokens:,} tokens | "
        f"fwht64={use_fwht64} rad_mask=0x{rad_mask:016x} prior={prior_tokens:g} | src={source_desc}",
        flush=True,
    )

    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    weight_map: dict[str, str] = json.loads(
        (ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))

    seqs = [torch.tensor([w], dtype=torch.long) for w in windows]
    full_engram_layout = official_engram.EngramLayout.from_args(model_args)
    if full_engram_layout is None:
        raise RuntimeError("Failed to build official EngramLayout")
    engram_hash_state = official_engram.NgramHashState(model_args, full_engram_layout, tokenizer)
    seq_engram_hashes: list[torch.Tensor] = []
    for s_ids in seqs:
        engram_hash_state.cache.zero_()
        seq_engram_hashes.append(engram_hash_state(s_ids, start_pos=0, token_mask=None))
    del engram_hash_state
    print(f"[engram] Precomputed official n-gram hashes for {len(seqs)} windows.", flush=True)

    torch.set_default_device(cuda_dev)
    with torch.device(cuda_dev):
        embed = official_model.ParallelEmbedding(model_args.vocab_size, model_args.dim)
    embed_shard = ckpt_dir / weight_map["embed.weight"]
    with safe_open(str(embed_shard), framework="pt", device="cpu") as f:
        embed.weight.data.copy_(f.get_tensor("embed.weight"))

    # Keep per-window residual streams on CPU between layers so VRAM stays ~9 GiB for any window count.
    h_list_cpu: list[torch.Tensor] = []
    pre_mix_list_cpu: list[torch.Tensor] = []
    shared_states: list[Any] = []
    for s_ids in seqs:
        s_gpu = s_ids.to(device=cuda_dev)
        h = embed(s_gpu).unsqueeze(2).repeat(1, 1, model_args.hc_mult, 1)
        pre_mix = official_model.make_identity_pre_mix(h, model_args.hc_mult)
        h_list_cpu.append(h.cpu())
        pre_mix_list_cpu.append(pre_mix.cpu())
        shared_states.append(official_model.SharedAttentionRuntime())
        del s_gpu, h, pre_mix
    del embed
    torch.cuda.empty_cache()

    n_layers_total = int(model_args.n_layers)
    n_layers_to_run = int(args.smoke_layers) if int(args.smoke_layers) > 0 else n_layers_total
    hidden_dim = int(model_args.dim)
    inter_dim = int(model_args.moe_inter_dim)
    n_experts = int(model_args.n_routed_experts)
    engram_layer_ids = tuple(model_args.engram_layer_ids)

    fwht_mat_gpu = _get_fwht64_matrix(cuda_dev, rad_mask, inverse=False) if use_fwht64 else None

    w13_d_all = torch.zeros((n_layers_to_run, hidden_dim), dtype=torch.float32, device="cpu")
    w2_d_all = torch.zeros((n_layers_to_run, n_experts, inter_dim), dtype=torch.float16, device="cpu")
    w2_count_all = torch.zeros((n_layers_to_run, n_experts), dtype=torch.int64, device="cpu")
    w2_layer_mean_d_all = torch.zeros((n_layers_to_run, inter_dim), dtype=torch.float32, device="cpu")

    peak_vram_gb = 0.0

    for layer_id in range(n_layers_to_run):
        t_layer = time.time()

        if layer_id in engram_layer_ids:
            t_eng = time.time()
            engram_idx = engram_layer_ids.index(layer_id)
            layer_hashes = [sh[:, :, engram_idx, :] for sh in seq_engram_hashes]
            flat_all = torch.cat([lh.reshape(-1) for lh in layer_hashes], dim=0)
            unique_ids, inv_all = torch.unique(flat_all, sorted=True, return_inverse=True)

            engram_shard = ckpt_dir / weight_map[f"layers.{layer_id}.engram.embed.weight"]
            gathered = _pread_engram_rows(str(engram_shard), layer_id, unique_ids)

            compact_num_emb = list(full_engram_layout.num_embeddings)
            compact_num_emb[engram_idx] = int(unique_ids.numel())
            compact_layout = replace(full_engram_layout, num_embeddings=tuple(compact_num_emb))

            with torch.device(cuda_dev):
                engram_mod = official_model.Engram(model_args, layer_id, compact_layout)
            eng_sd = engram_mod.state_dict()
            for k, v in gathered.items():
                eng_sd[k].copy_(v, non_blocking=True)
            del gathered

            offset = 0
            for s_idx, lh in enumerate(layer_hashes):
                n_el = int(lh.numel())
                remapped = inv_all[offset : offset + n_el].reshape(lh.shape).to(device=cuda_dev)
                offset += n_el
                h_gpu = h_list_cpu[s_idx].to(device=cuda_dev)
                h_gpu = engram_mod(h_gpu, remapped, None)
                h_list_cpu[s_idx] = h_gpu.cpu()
                del remapped, h_gpu

            del engram_mod
            torch.cuda.synchronize(cuda_dev)
            torch.cuda.empty_cache()
            print(
                f"[layer {layer_id:02d}] Engram applied ({unique_ids.numel():,} unique rows in {time.time() - t_eng:.2f}s)",
                flush=True,
            )

        t_load = time.time()
        with torch.device(cuda_dev):
            block = official_model.Block(layer_id, model_args, engram_layout=None)
        _load_block_weights(block, layer_id, ckpt_dir, weight_map, official_model, cuda_dev)
        torch.cuda.synchronize(cuda_dev)
        load_sec = time.time() - t_load

        # Per-layer FP64 sum-of-squares accumulators on GPU.
        layer_w13_sum_sq = torch.zeros((hidden_dim,), dtype=torch.float64, device=cuda_dev)
        layer_w13_count = [0]
        layer_w2_sum_sq = torch.zeros((n_experts, inter_dim), dtype=torch.float64, device=cuda_dev)
        layer_w2_count = torch.zeros((n_experts,), dtype=torch.int64, device="cpu")

        hook_handles: list[Any] = []

        def _ffn_pre_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x_flat = inputs[0].detach().reshape(-1, hidden_dim).to(torch.float32)
            if use_fwht64:
                x_rot = fwht64_rademacher_gpu(x_flat, rad_sign_mask=rad_mask, inverse=False, mat=fwht_mat_gpu)
            else:
                x_rot = x_flat
            layer_w13_sum_sq.add_(x_rot.pow(2).sum(dim=0, dtype=torch.float64))
            layer_w13_count[0] += int(x_rot.shape[0])

        hook_handles.append(block.ffn.register_forward_pre_hook(_ffn_pre_hook))

        def _make_w2_hook(exp_idx: int) -> Any:
            def _w2_pre_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                m_in = inputs[0].detach().reshape(-1, inter_dim).to(torch.float32)
                n_tok = int(m_in.shape[0])
                if n_tok <= 0:
                    return
                if use_fwht64:
                    m_rot = fwht64_rademacher_gpu(m_in, rad_sign_mask=rad_mask, inverse=False, mat=fwht_mat_gpu)
                else:
                    m_rot = m_in
                layer_w2_sum_sq[exp_idx].add_(m_rot.pow(2).sum(dim=0, dtype=torch.float64))
                layer_w2_count[exp_idx] += n_tok
            return _w2_pre_hook

        for e_idx in range(n_experts):
            exp_mod = block.ffn.experts[e_idx]
            if exp_mod is not None:
                hook_handles.append(exp_mod.w2.register_forward_pre_hook(_make_w2_hook(e_idx)))

        t_fwd = time.time()
        ratio = block.attn.compress_ratio
        try:
            for s_idx in range(len(seqs)):
                block.attn.window_kv_cache.zero_()
                if block.attn.is_kv_source:
                    block.attn.compress_kv_cache.zero_()
                    if block.attn.compressor.compress_ratio > 1:
                        block.attn.compressor.kv_state.zero_()
                        block.attn.compressor.score_state.fill_(-torch.inf)
                    if block.attn.indexer is not None and block.attn.indexer.owns_k:
                        block.attn.indexer.k_cache.zero_()

                st = shared_states[s_idx]
                _move_shared_state(st, cuda_dev)
                official_model.shared_attn = st
                h_in = h_list_cpu[s_idx].to(device=cuda_dev)
                pm_in = pre_mix_list_cpu[s_idx].to(device=cuda_dev)

                h_out, pm_out = block(h_in, 0, pm_in, None)
                seq_len = int(h_out.size(1))
                h_list_cpu[s_idx] = h_out.cpu()
                pre_mix_list_cpu[s_idx] = pm_out.cpu()
                del h_in, pm_in, h_out, pm_out

                if block.attn.is_kv_source:
                    st.compress_kv = st.compress_kv[:, : seq_len // ratio].detach().cpu().clone()
                    if block.attn.indexer is not None and block.attn.indexer.owns_k:
                        st.index_k = st.index_k[:, : seq_len // ratio].detach().cpu().clone()
                if block.attn.is_index_source:
                    st.topk_idxs = st.topk_idxs.detach().cpu().clone()
                    if block.attn.indexer is not None and block.attn.indexer.is_candidate_source:
                        st.candidates = st.candidates.detach().cpu().clone()
                _move_shared_state(st, "cpu")
        finally:
            for hh in hook_handles:
                hh.remove()
            hook_handles.clear()

        torch.cuda.synchronize(cuda_dev)
        fwd_sec = time.time() - t_fwd
        cur_peak = torch.cuda.max_memory_allocated(cuda_dev) / (1024**3)
        peak_vram_gb = max(peak_vram_gb, cur_peak)

        # Finalize exact post-transform RMS + Bayesian-shrunk per-expert w2_d on CPU in FP64.
        w13_sq_cpu = layer_w13_sum_sq.cpu()
        w2_sq_cpu = layer_w2_sum_sq.cpu()
        del layer_w13_sum_sq, layer_w2_sum_sq, block
        gc.collect()
        torch.cuda.empty_cache()

        cnt_w13 = max(1, int(layer_w13_count[0]))
        w13_rms = torch.sqrt((w13_sq_cpu / float(cnt_w13)).clamp_min(1e-12)).to(torch.float32)
        w13_d_all[layer_id].copy_(w13_rms)

        tot_w2_toks = int(layer_w2_count.sum().item())
        if tot_w2_toks <= 0:
            raise RuntimeError(f"Layer {layer_id} observed 0 routed expert tokens!")
        layer_mean_sq = w2_sq_cpu.sum(dim=0) / float(tot_w2_toks)
        w2_layer_mean_d_all[layer_id].copy_(torch.sqrt(layer_mean_sq.clamp_min(1e-12)).to(torch.float32))

        counts_f64 = layer_w2_count.to(torch.float64).unsqueeze(1)
        shrunk_sq = (w2_sq_cpu + prior_tokens * layer_mean_sq.unsqueeze(0)) / (counts_f64 + prior_tokens).clamp_min(1.0)
        w2_rms = torch.sqrt(shrunk_sq.clamp_min(1e-12)).clamp(1e-6, 65504.0).to(torch.float16)
        w2_d_all[layer_id].copy_(w2_rms)
        w2_count_all[layer_id].copy_(layer_w2_count)

        c_min = int(layer_w2_count.min().item())
        c_med = int(layer_w2_count.median().item())
        c_max = int(layer_w2_count.max().item())
        n_zero = int((layer_w2_count == 0).sum().item())
        print(
            f"[layer {layer_id:02d}/{n_layers_to_run - 1:02d}] "
            f"load={load_sec:.2f}s fwd={fwd_sec:.2f}s tot={time.time() - t_layer:.2f}s "
            f"peak={cur_peak:.2f}GiB | "
            f"w13_d=[{float(w13_rms.min()):.4g},{float(w13_rms.max()):.4g}] "
            f"w2_d=[{float(w2_rms.min()):.4g},{float(w2_rms.max()):.4g}] "
            f"exp_cnt=(min={c_min},med={c_med},max={c_max},zero={n_zero})",
            flush=True,
        )

    for st in shared_states:
        st.compress_kv = None
        st.index_k = None
        st.topk_idxs = None
        st.candidates = None
    official_model.shared_attn = official_model.SharedAttentionRuntime()
    del h_list_cpu, pre_mix_list_cpu, shared_states, fwht_mat_gpu
    torch.cuda.synchronize(cuda_dev)
    torch.cuda.empty_cache()
    torch.set_default_device("cpu")

    if int(args.smoke_layers) > 0:
        print(
            f"[smoke] Completed {n_layers_to_run} layers cleanly in {time.time() - t_start:.1f}s "
            f"(peak={peak_vram_gb:.2f} GiB); skipping final full-model save.",
            flush=True,
        )
        return 0

    out_path = args.output.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "sm120_moe_salience_v1",
        "fwht64": "true" if use_fwht64 else "false",
        "fwht64_basis": fwht64_basis if use_fwht64 else "none",
        "rad_mask": f"0x{rad_mask:016x}",
        "split": split,
        "dataset": str(args.dataset),
        "dataset_config": str(args.dataset_config),
        "source_text_sha256": text_sha256,
        "num_tokens": str(total_tokens),
        "num_windows": str(len(windows)),
        "window_len": str(int(args.window_len)),
        "prior_tokens": f"{prior_tokens:g}",
        "n_layers": str(n_layers_total),
        "n_experts": str(n_experts),
        "hidden_dim": str(hidden_dim),
        "inter_dim": str(inter_dim),
        "checkpoint_dir": str(ckpt_dir),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tensors = {
        "w13_d": w13_d_all.contiguous(),
        "w2_d": w2_d_all.contiguous(),
        "w2_count": w2_count_all.contiguous(),
        "w2_layer_mean_d": w2_layer_mean_d_all.contiguous(),
    }
    tmp_out = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        save_file(tensors, str(tmp_out), metadata=metadata)
        os.replace(tmp_out, out_path)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise

    # Round-trip validation through compiler loader to guarantee zero drift.
    loaded = load_moe_salience_table(
        out_path,
        expected_fwht64=use_fwht64,
        expected_rad_mask=rad_mask,
        expected_hidden_dim=hidden_dim,
        expected_inter_dim=inter_dim,
        expected_num_experts=n_experts,
        expected_layers=range(n_layers_total),
    )
    fsize_mb = out_path.stat().st_size / (1024**2)
    wall_s = time.time() - t_start
    print(
        f"[done] Saved validated salience table {out_path} "
        f"({fsize_mb:.2f} MiB, sha256={loaded.sha256[:16]}..., "
        f"fwht64={loaded.fwht64}, rad_mask=0x{loaded.rad_mask:016x}) "
        f"in wall={wall_s:.1f}s, peak_vram={peak_vram_gb:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
