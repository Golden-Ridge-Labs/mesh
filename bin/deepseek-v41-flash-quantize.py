#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline <4-bit AOT checkpoint quantizer & SM 120 compiler CLI for DeepSeek-V4.1-Flash-1214.

Runs FWHT64 + DiagFold + LDLQ + codec_optimizer.py DP bit allocation across all 40 all-MoE layers,
enforcing 8-16 bit sensitivity floors on MoE routers, mHC mixing weights, Engram gates, Layer 0
attention/shared weights, and head.weight while compressing routed MoE experts to ~1.6-2.25 bpw.

Real checkpoint shard loading is strict (raises FileNotFoundError/KeyError when shards or paired
MXFP4/MXFP8 .scale companion tensors are absent; zero silent fallbacks). Synthetic 40-layer data
generation must be requested explicitly via --synthetic. Targets CUDA SM 120 exclusively.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
_BIN_DIR = _REPO_ROOT / "bin"
for _p in (str(_COMPILER_DIR), str(_BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from deepseek_v41_flash_spec import (
    DeepSeekV41FlashConfig,
    DeepSeekV41FlashGraphSpec,
    build_deepseek_layer_codec_specs,
    build_deepseek_v41_flash_fx_graph,
    compile_deepseek_v41_flash_to_solved_graph,
    require_sm120_node,
)
from mesh_compiler.codec_algebra import (
    ATOM_FP8_E4M3,
    ATOM_WIRE_BF16,
    CodecExpr,
    DiagonalGauge,
    OrthoWrap,
    RAD_FWHT64_BASIS,
    TensorMoments,
)
from mesh_compiler.codec_optimizer import (
    DEFAULT_SENSITIVITY_FLOOR_ROLES,
    NetworkCodecPlan,
    PackedWeightBundle,
    QuantizedWeightArtifact,
    measure_2d_operand_moments,
    optimize_network_codecs,
    pack_weights_for_solved_graph,
    quantize_nvfp4_2d,
    quantize_weight_fwht_diag_ldlq,
)
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.hardware_model import NodeArch, RTX_5090_NODE
from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
from mesh_compiler.sm120_moe_offload import HostPinnedExpertStore, SM120MoEOffloader

DEFAULT_CHECKPOINT_DIR = Path("/mnt/data/DeepSeek-V4.1-Flash-1214")

_E8M0_DTYPE: torch.dtype | None = getattr(torch, "float8_e8m0fnu", None)
_FP4_X2_DTYPE: torch.dtype | None = getattr(torch, "float4_e2m1fn_x2", None)

_FP4_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_SAFETENSORS_DTYPE_SPECS: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "F8_E8M0": (_E8M0_DTYPE if _E8M0_DTYPE is not None else torch.uint8, 1),
}

_RE_EXPLICIT_1214 = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
_RE_GROUPED_1214 = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(gate_up|down)\.weight$")
_W_TO_EXPLICIT_PROJ: dict[str, str] = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}


def require_live_sm120_cuda(device_index: int = 0) -> torch.device:
    """Strictly require live CUDA SM 120 silicon; never silently fall back to CPU or other GPUs."""
    if not torch.cuda.is_available():
        raise NotImplementedError(
            "TODO: DeepSeek-V4.1-Flash-1214 live execution targets CUDA SM 120 only; CUDA is unavailable on this host."
        )
    major, minor = torch.cuda.get_device_capability(device_index)
    if major < 12:
        raise NotImplementedError(
            f"TODO: DeepSeek-V4.1-Flash-1214 live execution targets CUDA SM 120 (cc >= 12.0); "
            f"found compute capability {major}.{minor}."
        )
    return torch.device("cuda", device_index)


def _e8m0_scale_to_float32(scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Convert UE8M0 (``float8_e8m0fnu`` or raw ``uint8``) power-of-2 block scales to float32."""
    if _E8M0_DTYPE is not None and scale_e8m0.dtype == _E8M0_DTYPE:
        return scale_e8m0.to(torch.float32)
    if scale_e8m0.dtype in (torch.uint8, torch.int8):
        u8 = scale_e8m0.view(torch.uint8)
        if _E8M0_DTYPE is not None:
            return u8.view(_E8M0_DTYPE).to(torch.float32)
        exp = u8.to(torch.int32)
        f32 = (exp << 23).view(torch.float32)
        f32 = torch.where(exp == 0, torch.full_like(f32, float(2.0**-127)), f32)
        f32 = torch.where(exp == 255, torch.full_like(f32, float("nan")), f32)
        return f32
    if scale_e8m0.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return scale_e8m0.to(torch.float32)
    raise TypeError(f"Unsupported E8M0 scale dtype: {scale_e8m0.dtype}")


def decode_mxfp4_weight(
    weight_i8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact MXFP4 weight decoder matching DeepSeek-V4.1-Flash-1214 ``inference/kernel.py`` & ``convert.py``.

    Unpacks FP4 E2M1 two-nibbles-per-byte along K (low nibble = even K, high nibble = odd K) and
    multiplies each block of ``block_size`` (32) K elements by its UE8M0 power-of-2 scale.
    """
    if weight_i8.ndim != 2:
        raise ValueError(f"decode_mxfp4_weight expects 2D packed weight [out, in//2], got {tuple(weight_i8.shape)}")
    valid_dtypes: tuple[torch.dtype, ...] = (torch.int8, torch.uint8) + ((_FP4_X2_DTYPE,) if _FP4_X2_DTYPE is not None else ())
    if weight_i8.dtype not in valid_dtypes:
        raise TypeError(f"decode_mxfp4_weight expects int8/uint8/float4_e2m1fn_x2 weight, got {weight_i8.dtype}")
    if block_size <= 0 or (block_size % 2) != 0:
        raise ValueError(f"block_size must be a positive even integer, got {block_size}")
    out_dim, packed_in = int(weight_i8.shape[0]), int(weight_i8.shape[1])
    in_dim = packed_in * 2
    if (in_dim % block_size) != 0:
        raise ValueError(f"Unpacked in_dim={in_dim} must be divisible by block_size={block_size}")
    expected_scale_shape = (out_dim, in_dim // block_size)
    if tuple(int(d) for d in scale_e8m0.shape) != expected_scale_shape:
        raise ValueError(
            f"MXFP4 scale shape mismatch: expected {expected_scale_shape} for weight {tuple(weight_i8.shape)}, "
            f"got {tuple(scale_e8m0.shape)}"
        )

    with allow_compiler_frontend("deepseek_v41_flash.decode_mxfp4"):
        u8 = weight_i8.contiguous().view(torch.uint8)
        low = (u8 & 0x0F).to(torch.long)
        high = ((u8 >> 4) & 0x0F).to(torch.long)
        lut = _FP4_E2M1_TABLE.to(device=u8.device)
        unpacked = torch.stack((lut[low], lut[high]), dim=-1).reshape(out_dim, in_dim // block_size, block_size)
        scale_f32 = _e8m0_scale_to_float32(scale_e8m0).to(device=u8.device).unsqueeze(-1)
        decoded = (unpacked * scale_f32).reshape(out_dim, in_dim)
        return decoded.to(dtype=out_dtype).contiguous()


def decode_mxfp8_weight(
    weight_f8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact MXFP8 2D-block weight decoder matching DeepSeek-V4.1-Flash-1214 ``inference/kernel.py`` & ``convert.py``.

    Multiplies ``weight_f8`` (FP8 E4M3FN) by ``scale_e8m0`` (UE8M0) across ``[block_size, block_size]``
    2D tiles (``block_size=32`` in 1214).
    """
    if weight_f8.ndim != 2:
        raise ValueError(f"decode_mxfp8_weight expects 2D FP8 weight [out, in], got {tuple(weight_f8.shape)}")
    if weight_f8.dtype != torch.float8_e4m3fn:
        raise TypeError(f"decode_mxfp8_weight expects torch.float8_e4m3fn weight, got {weight_f8.dtype}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    out_dim, in_dim = int(weight_f8.shape[0]), int(weight_f8.shape[1])
    exp_s0 = (out_dim + block_size - 1) // block_size
    exp_s1 = (in_dim + block_size - 1) // block_size
    if tuple(int(d) for d in scale_e8m0.shape) != (exp_s0, exp_s1):
        raise ValueError(
            f"MXFP8 scale shape mismatch: expected {(exp_s0, exp_s1)} for weight {tuple(weight_f8.shape)} "
            f"(block_size={block_size}), got {tuple(scale_e8m0.shape)}"
        )

    with allow_compiler_frontend("deepseek_v41_flash.decode_mxfp8"):
        s_f32 = _e8m0_scale_to_float32(scale_e8m0).to(device=weight_f8.device)
        wf = weight_f8.to(torch.float32)
        if (out_dim % block_size) == 0 and (in_dim % block_size) == 0:
            decoded = (
                wf.reshape(exp_s0, block_size, exp_s1, block_size) * s_f32[:, None, :, None]
            ).reshape(out_dim, in_dim)
        else:
            s_exp = s_f32.repeat_interleave(block_size, dim=0)[:out_dim, :].repeat_interleave(block_size, dim=1)[:, :in_dim]
            decoded = wf * s_exp
        return decoded.to(dtype=out_dtype).contiguous()


def _scale_key_for_weight(weight_key: str) -> str:
    if weight_key.endswith(".weight"):
        return weight_key[: -len(".weight")] + ".scale"
    return f"{weight_key}.scale"


def _read_safetensors_file(shard_path: Path, keys: set[str] | None = None) -> dict[str, tuple[str, torch.Tensor]]:
    """Read raw tensors from a single safetensors shard, returning ``{name: (dtype_tag, tensor)}``."""
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 safetensors shard: {shard_path}")
    out: dict[str, tuple[str, torch.Tensor]] = {}
    with shard_path.open("rb") as fh:
        hdr_len_raw = fh.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if keys is not None and name not in keys:
                continue
            dt_tag = str(meta["dtype"])
            if dt_tag not in _SAFETENSORS_DTYPE_SPECS:
                raise NotImplementedError(f"TODO: Unsupported safetensors dtype {dt_tag!r} for tensor {name!r}")
            dt, elem_bytes = _SAFETENSORS_DTYPE_SPECS[dt_tag]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            expected_bytes = math.prod(shape) * elem_bytes if shape else elem_bytes
            if (end - start) != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for {name!r} in {shard_path}: header span={end - start}, expected={expected_bytes}"
                )
            fh.seek(data_base + start)
            buf = bytearray(fh.read(end - start))
            if len(buf) != (end - start):
                raise ValueError(f"Truncated tensor payload for {name!r} in {shard_path}")
            with allow_compiler_frontend("deepseek_v41_flash.read_safetensors"):
                if dt_tag in ("F8_E4M3", "F8_E8M0"):
                    t = torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()
                else:
                    t = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
            out[name] = (dt_tag, t)
    return out


def load_real_deepseek_checkpoint_strict(
    checkpoint_dir: str | Path,
    required_keys: Sequence[str] | None = None,
    *,
    device: str | torch.device = "cpu",
    decode_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Strictly stream and decode required tensors (+ paired MXFP4/MXFP8 ``.scale``) from 1214 shards.

    Opens ONLY the safetensors shards required for ``required_keys``. Fails closed with
    ``FileNotFoundError``/``KeyError`` if any required tensor or companion ``.scale`` is absent.
    """
    ckpt_path = Path(checkpoint_dir).expanduser()
    if not ckpt_path.is_dir():
        raise FileNotFoundError(
            f"Real DeepSeek-V4.1-Flash-1214 checkpoint directory not found: {ckpt_path}. "
            "Pass --synthetic (or call generate_synthetic_deepseek_data explicitly) for synthetic verification; "
            "missing shards never silently fall back."
        )
    index_path = ckpt_path / "model.safetensors.index.json"
    shard_files = sorted(ckpt_path.glob("*.safetensors"))
    if not index_path.is_file() and not shard_files:
        raise FileNotFoundError(
            f"No safetensors shards or model.safetensors.index.json found in {ckpt_path}. "
            "Real checkpoint storage is missing; pass --synthetic explicitly to run synthetic verification."
        )

    target_dev = torch.device(device)
    wanted = list(dict.fromkeys(required_keys)) if required_keys is not None else None
    raw_loaded: dict[str, tuple[str, torch.Tensor]] = {}

    if index_path.is_file():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        wmap: Mapping[str, str] = idx_data.get("weight_map", {})
        if not wmap:
            raise ValueError(f"Empty weight_map in {index_path}")
        if wanted is None:
            wanted = sorted(k for k in wmap.keys() if not k.endswith(".scale"))
        missing_in_index = sorted(k for k in wanted if k not in wmap)
        if missing_in_index:
            raise KeyError(
                f"Checkpoint index {index_path} is missing {len(missing_in_index)} required keys "
                f"(first 5: {missing_in_index[:5]})"
            )
        by_shard: dict[str, set[str]] = {}
        for k in wanted:
            by_shard.setdefault(str(wmap[k]), set()).add(k)
            sk = _scale_key_for_weight(k)
            if sk in wmap:
                by_shard.setdefault(str(wmap[sk]), set()).add(sk)
        for shard_name, shard_keys in sorted(by_shard.items()):
            raw_loaded.update(_read_safetensors_file(ckpt_path / shard_name, keys=shard_keys))
    else:
        wanted_with_scales: set[str] | None = None
        if wanted is not None:
            wanted_with_scales = set(wanted)
            for k in wanted:
                wanted_with_scales.add(_scale_key_for_weight(k))
        for sf in shard_files:
            raw_loaded.update(_read_safetensors_file(sf, keys=wanted_with_scales))
        if wanted is None:
            wanted = sorted(k for k in raw_loaded.keys() if not k.endswith(".scale"))

    missing_loaded = sorted(k for k in wanted if k not in raw_loaded)
    if missing_loaded:
        raise FileNotFoundError(
            f"Real checkpoint {ckpt_path} is missing {len(missing_loaded)} required tensors "
            f"(first 5: {missing_loaded[:5]})"
        )

    decoded: dict[str, torch.Tensor] = {}
    with allow_compiler_frontend("deepseek_v41_flash.load_checkpoint"):
        for k in wanted:
            dt_tag, tensor = raw_loaded[k]
            sk = _scale_key_for_weight(k)
            if dt_tag == "I8":
                if sk not in raw_loaded:
                    raise KeyError(
                        f"Quantized MXFP4 weight {k!r} (dtype=I8) is missing required companion scale tensor {sk!r}"
                    )
                _, scale_t = raw_loaded[sk]
                t_out = decode_mxfp4_weight(tensor, scale_t, block_size=block_size, out_dtype=decode_dtype)
            elif dt_tag == "F8_E4M3":
                if sk not in raw_loaded:
                    raise KeyError(
                        f"Quantized MXFP8 weight {k!r} (dtype=F8_E4M3) is missing required companion scale tensor {sk!r}"
                    )
                _, scale_t = raw_loaded[sk]
                t_out = decode_mxfp8_weight(tensor, scale_t, block_size=block_size, out_dtype=decode_dtype)
            else:
                t_out = tensor.to(dtype=decode_dtype).contiguous() if tensor.is_floating_point() else tensor.contiguous()
            decoded[k] = t_out.to(device=target_dev, non_blocking=False)
    return decoded


def load_real_embed_rows_strict(
    checkpoint_dir: str | Path,
    token_ids: Sequence[int],
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Directly seek-read only the requested token rows of ``embed.weight`` from the real 1214 shard."""
    ckpt_path = Path(checkpoint_dir).expanduser()
    index_path = ckpt_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {ckpt_path}")
    wmap: Mapping[str, str] = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    if "embed.weight" not in wmap:
        raise KeyError(f"Missing 'embed.weight' in {index_path}")
    shard_path = ckpt_path / str(wmap["embed.weight"])
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing embedding shard {shard_path}")

    with shard_path.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        meta = header.get("embed.weight")
        if meta is None:
            raise KeyError(f"'embed.weight' missing from shard header {shard_path}")
        dt_tag = str(meta["dtype"])
        if dt_tag not in _SAFETENSORS_DTYPE_SPECS:
            raise NotImplementedError(f"TODO: Unsupported embed.weight dtype {dt_tag!r}")
        dt, elem_bytes = _SAFETENSORS_DTYPE_SPECS[dt_tag]
        vocab_size, hidden_size = int(meta["shape"][0]), int(meta["shape"][1])
        data_base = 8 + hdr_len + int(meta["data_offsets"][0])
        row_bytes = hidden_size * elem_bytes
        rows: list[torch.Tensor] = []
        with allow_compiler_frontend("deepseek_v41_flash.embed_seek"):
            for tid in token_ids:
                ti = int(tid)
                if not (0 <= ti < vocab_size):
                    raise ValueError(f"Token id {ti} out of bounds for vocab_size={vocab_size}")
                fh.seek(data_base + ti * row_bytes)
                buf = bytearray(fh.read(row_bytes))
                if len(buf) != row_bytes:
                    raise ValueError(f"Truncated embed.weight row {ti} in {shard_path}")
                row = torch.frombuffer(buf, dtype=dt).clone().to(dtype=out_dtype)
                rows.append(row)
            return torch.stack(rows, dim=0).contiguous()


@dataclass(frozen=True)
class SyntheticDeepSeekDataset:
    """Explicitly-generated 40-layer synthetic weights, calibration stats, and paged NVFP4 KV pools."""

    state_dict: dict[str, torch.Tensor]
    act_rms_by_key: dict[str, torch.Tensor]
    hessian_64_by_key: dict[str, torch.Tensor]
    inputs: dict[str, torch.Tensor]


def _make_heavy_tailed_weight(
    shape: tuple[int, ...],
    *,
    gen: torch.Generator,
    dtype: torch.dtype,
    salient_frac: float = 0.03,
    outlier_frac: float = 0.005,
) -> torch.Tensor:
    if len(shape) == 1:
        return (1.0 + 0.05 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(dtype).contiguous()
    n, k = int(shape[0]), int(shape[1])
    w = torch.randn((n, k), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(float(max(1, k))))
    n_sal = max(1, int(round(k * salient_frac)))
    sal_idx = torch.randperm(k, generator=gen)[:n_sal]
    w[:, sal_idx] *= 3.5
    n_out = max(1, int(round(n * k * outlier_frac)))
    flat = w.reshape(-1)
    out_idx = torch.randint(0, n * k, (n_out,), generator=gen)
    flat[out_idx] *= 6.0
    return w.to(dtype).contiguous()


def _build_runtime_kv_and_aux_inputs(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    gen: torch.Generator,
    h_in: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    engram_override: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    cfg = spec.config
    m_tok = spec.batch * spec.q_len
    max_pages = (spec.max_seq_len + cfg.page_size - 1) // cfg.page_size
    num_pages = max(1, spec.batch * max_pages)
    eff_topk = min(spec.max_seq_len, cfg.index_topk)
    inputs: dict[str, torch.Tensor] = {
        "h_in": h_in.to(dtype=dtype).contiguous(),
        "block_tables": torch.arange(num_pages, dtype=torch.int32).reshape(spec.batch, max_pages).contiguous(),
        "kv_seq_lens": torch.full((spec.batch,), spec.max_seq_len, dtype=torch.int32),
        "ctx_idx": torch.arange(eff_topk, dtype=torch.int32).unsqueeze(0).expand(spec.batch, eff_topk).contiguous(),
        "ctx_valid": torch.ones((spec.batch, eff_topk), dtype=torch.uint8),
    }
    used_pools = sorted(set(spec.kv_pool_map.values()))
    rows_per_pool = num_pages * cfg.num_key_value_heads * cfg.page_size
    for p in used_pools:
        k_raw = torch.randn((rows_per_pool, cfg.head_dim), generator=gen, dtype=torch.float32) * 0.25
        v_raw = torch.randn((rows_per_pool, cfg.head_dim), generator=gen, dtype=torch.float32) * 0.25
        k_u8, k_sc, k_g = quantize_nvfp4_2d(k_raw)
        v_u8, v_sc, v_g = quantize_nvfp4_2d(v_raw)
        inputs[f"kv_pool_{p}_k"] = k_u8.reshape(num_pages, cfg.num_key_value_heads, cfg.page_size, cfg.head_dim // 2).contiguous()
        inputs[f"kv_pool_{p}_v"] = v_u8.reshape(num_pages, cfg.num_key_value_heads, cfg.page_size, cfg.head_dim // 2).contiguous()
        inputs[f"kv_pool_{p}_k_scale"] = k_sc.reshape(num_pages, cfg.num_key_value_heads, cfg.page_size, cfg.head_dim // 16).contiguous()
        inputs[f"kv_pool_{p}_v_scale"] = v_sc.reshape(num_pages, cfg.num_key_value_heads, cfg.page_size, cfg.head_dim // 16).contiguous()
        inputs[f"kv_pool_{p}_k_gscale"] = k_g.contiguous()
        inputs[f"kv_pool_{p}_v_gscale"] = v_g.contiguous()

    for l in cfg.engram_layer_ids:
        ename = f"engram_l{l}_lookup"
        if ename in spec.input_names:
            if engram_override is not None and ename in engram_override:
                inputs[ename] = engram_override[ename]
            else:
                inputs[ename] = (torch.randn((m_tok, cfg.engram_dim), generator=gen, dtype=torch.float32) * 0.25).to(dtype).contiguous()

    if spec.moe_mode == "grouped_indirect":
        l_start, l_end = spec.layer_range
        for l in range(l_start, l_end):
            tn = f"moe_l{l}_tile_tasks"
            if tn in spec.input_names:
                tasks = torch.zeros((cfg.n_routed_experts * 4,), dtype=torch.int32)
                for e in range(min(cfg.num_experts_per_tok, cfg.n_routed_experts)):
                    tasks[e * 4 + 0] = e
                    tasks[e * 4 + 1] = 0
                    tasks[e * 4 + 2] = min(4, m_tok)
                    tasks[e * 4 + 3] = 0
                inputs[tn] = tasks
                inputs[f"moe_l{l}_token_indices"] = torch.arange(m_tok * cfg.num_experts_per_tok, dtype=torch.int32) % max(1, m_tok)
    return inputs


def generate_synthetic_deepseek_data(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    seed: int = 1214,
    dtype: torch.dtype = torch.bfloat16,
    calib_samples: int = 64,
) -> SyntheticDeepSeekDataset:
    """Explicitly generate synthetic 40-layer DeepSeek-V4.1-Flash-1214 weights, Hessians, and NVFP4 KV pools."""
    with allow_compiler_frontend("deepseek_v41_flash.generate_synthetic_data"):
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        cfg = spec.config
        sd: dict[str, torch.Tensor] = {}
        act_rms_map: dict[str, torch.Tensor] = {}
        hess_map: dict[str, torch.Tensor] = {}

        act_rms_cache: dict[int, torch.Tensor] = {}
        hess_cache: dict[int, torch.Tensor] = {}

        def _calib_for_k(k_dim: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            if k_dim not in act_rms_cache:
                x_cal = torch.randn((calib_samples, k_dim), generator=gen, dtype=torch.float32)
                sal = torch.randperm(k_dim, generator=gen)[: max(1, k_dim // 32)]
                x_cal[:, sal] *= 3.0
                act_rms_cache[k_dim] = x_cal.pow(2).mean(dim=0).sqrt().clamp_min(1e-4).contiguous()
                if (k_dim % 64) == 0:
                    xb = x_cal.reshape(calib_samples, k_dim // 64, 64)
                    h64 = torch.einsum("sbi,sbj->bij", xb, xb) / float(calib_samples)
                    h64 = h64 + 1e-3 * torch.eye(64, dtype=torch.float32).unsqueeze(0)
                    hess_cache[k_dim] = h64.contiguous()
                else:
                    hess_cache[k_dim] = None
            return act_rms_cache[k_dim], hess_cache[k_dim]

        for edge_nm, ckpt_key in spec.weight_key_map.items():
            shape = spec.weight_shapes[edge_nm]
            w = _make_heavy_tailed_weight(shape, gen=gen, dtype=dtype)
            sd[ckpt_key] = w
            if len(shape) == 2:
                arms, h64 = _calib_for_k(int(shape[1]))
                act_rms_map[ckpt_key] = arms
                if h64 is not None:
                    hess_map[ckpt_key] = h64

        m_tok = spec.batch * spec.q_len
        h_in = (torch.randn((m_tok, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.25).to(dtype).contiguous()
        inputs = _build_runtime_kv_and_aux_inputs(spec, gen=gen, h_in=h_in, dtype=dtype)
        return SyntheticDeepSeekDataset(
            state_dict=sd,
            act_rms_by_key=act_rms_map,
            hessian_64_by_key=hess_map,
            inputs=inputs,
        )


def plan_deepseek_v41_flash_codecs(
    config: DeepSeekV41FlashConfig,
    *,
    node: str | NodeArch | None = None,
    max_avg_bpe: float | None = None,
    temperature: float = 0.7,
    weight_moments: Mapping[str, TensorMoments] | None = None,
    include_all_routed_experts_per_layer: bool = False,
) -> NetworkCodecPlan:
    """Run 40-layer DP bit allocation via ``codec_optimizer.py`` with strict sensitivity floors."""
    arch = require_sm120_node(node)
    eff_max_avg = float(max_avg_bpe) if max_avg_bpe is not None else (6.0 if config.is_synthetic_profile else 2.25)
    layer_specs = build_deepseek_layer_codec_specs(
        config,
        m=1,
        seq_len=4096,
        weight_moments=weight_moments,
        include_all_routed_experts_per_layer=include_all_routed_experts_per_layer,
    )
    role_by_name = {s.name: s.role for s in layer_specs}
    floor_by_name = {s.name: s.min_bpe for s in layer_specs}
    plan = optimize_network_codecs(
        layer_specs,
        arch,
        max_avg_bpe=eff_max_avg,
        max_total_bytes=float("inf"),
        temperature=temperature,
        cost_objective="weighted_kl",
    )
    for a in plan.assignments:
        req_floor = floor_by_name.get(a.name, 0.0)
        role = role_by_name.get(a.name, "")
        if req_floor > 0.0 and a.bpe < req_floor - 1e-6:
            raise AssertionError(
                f"Sensitivity floor violated on {a.name!r} (role={role!r}): assigned {a.bpe:.3f} < {req_floor:.3f} bpe"
            )
        if role == "moe_expert" and not (1.6 - 1e-6 <= a.bpe <= 2.25 + 1e-6):
            raise AssertionError(
                f"Routed MoE expert {a.name!r} outside [1.6, 2.25] bpw target: got {a.bpe:.3f} bpw"
            )
    return plan


@dataclass(frozen=True)
class DeepSeekAOTQuantResult:
    """Full 40-layer offline AOT quantization summary & packed weight artifacts."""

    node_sku: str
    dp_plan: NetworkCodecPlan
    artifacts: dict[str, QuantizedWeightArtifact]
    weight_codecs: dict[str, CodecExpr]
    role_summary: dict[str, dict[str, float | int]]
    total_raw_bytes: int
    total_packed_bytes: int
    avg_realized_bpe: float
    min_snr_db: float
    mean_snr_db: float


def quantize_deepseek_v41_flash_aot(
    spec: DeepSeekV41FlashGraphSpec,
    state_dict: Mapping[str, torch.Tensor],
    *,
    node: str | NodeArch | None = None,
    act_rms_by_key: Mapping[str, torch.Tensor] | None = None,
    hessian_64_by_key: Mapping[str, torch.Tensor] | None = None,
    max_avg_bpe: float | None = None,
    measure_moments: bool = False,
) -> DeepSeekAOTQuantResult:
    """Execute offline FWHT64 + DiagFold + LDLQ + DP bit allocation AOT quantizer."""
    arch = require_sm120_node(node)
    moments_map: dict[str, TensorMoments] | None = None
    if measure_moments:
        with allow_compiler_frontend("deepseek_v41_flash.measure_moments"):
            moments_map = {}
            for edge_nm, ckpt_key in spec.weight_key_map.items():
                w = state_dict[ckpt_key]
                if w.ndim == 2 and (w.shape[1] % 64) == 0:
                    tm, _ = measure_2d_operand_moments(
                        w,
                        act_rms=(act_rms_by_key.get(ckpt_key) if act_rms_by_key else None),
                        sample_rows=min(256, int(w.shape[0])),
                    )
                    moments_map[ckpt_key] = tm

    dp_plan = plan_deepseek_v41_flash_codecs(
        spec.config,
        node=arch,
        max_avg_bpe=max_avg_bpe,
        weight_moments=moments_map,
        include_all_routed_experts_per_layer=False,
    )
    assign_by_name = {a.name: a.expr for a in dp_plan.assignments}

    def _codec_for_key(ckpt_key: str, role: str, layer_idx: int) -> CodecExpr:
        if ckpt_key in assign_by_name:
            return assign_by_name[ckpt_key]
        if role == "moe_expert":
            for suffix in ("w1.weight", "w2.weight", "w3.weight"):
                if ckpt_key.endswith(suffix):
                    agg = f"layers.{layer_idx}.ffn.experts.{suffix}"
                    if agg in assign_by_name:
                        return assign_by_name[agg]
            if ckpt_key.endswith("down.weight"):
                agg_d = f"layers.{layer_idx}.ffn.experts.w2.weight"
                if agg_d in assign_by_name:
                    return assign_by_name[agg_d]
            agg_g = f"layers.{layer_idx}.ffn.experts.w1.weight"
            if agg_g in assign_by_name:
                return assign_by_name[agg_g]
            raise KeyError(f"Missing DP codec assignment for routed MoE expert {ckpt_key!r}")
        if role in DEFAULT_SENSITIVITY_FLOOR_ROLES:
            fl = DEFAULT_SENSITIVITY_FLOOR_ROLES[role]
            return ATOM_WIRE_BF16 if fl >= 16.0 else OrthoWrap(RAD_FWHT64_BASIS, DiagonalGauge(ATOM_FP8_E4M3, alpha=0.5, folded_into_norm=True))
        raise KeyError(f"Missing DP codec assignment for weight {ckpt_key!r} (role={role!r})")

    artifacts: dict[str, QuantizedWeightArtifact] = {}
    weight_codecs: dict[str, CodecExpr] = {}
    role_stats: dict[str, dict[str, float | int]] = {}
    tot_raw = tot_packed = tot_elems = 0
    snrs: list[float] = []

    for edge_nm, ckpt_key in spec.weight_key_map.items():
        if ckpt_key not in state_dict:
            raise FileNotFoundError(f"Missing weight tensor {ckpt_key!r} in provided state_dict")
        w = state_dict[ckpt_key]
        role = spec.weight_roles[edge_nm]
        layer_idx = spec.weight_layers[edge_nm]
        if w.ndim != 2:
            continue
        cexpr = _codec_for_key(ckpt_key, role, layer_idx)
        weight_codecs[ckpt_key] = cexpr
        arms = act_rms_by_key.get(ckpt_key) if act_rms_by_key else None
        h64 = hessian_64_by_key.get(ckpt_key) if hessian_64_by_key else None
        art = quantize_weight_fwht_diag_ldlq(w, cexpr, act_rms=arms, hessian_64=h64)
        artifacts[ckpt_key] = art
        tot_raw += art.raw_bytes
        tot_packed += art.packed_bytes
        tot_elems += int(w.numel())
        snrs.append(art.snr_db)

        rs = role_stats.setdefault(
            role,
            {"count": 0, "elems": 0, "raw_bytes": 0, "packed_bytes": 0, "min_snr_db": math.inf, "snr_sum": 0.0},
        )
        rs["count"] = int(rs["count"]) + 1
        rs["elems"] = int(rs["elems"]) + int(w.numel())
        rs["raw_bytes"] = int(rs["raw_bytes"]) + art.raw_bytes
        rs["packed_bytes"] = int(rs["packed_bytes"]) + art.packed_bytes
        rs["min_snr_db"] = min(float(rs["min_snr_db"]), art.snr_db)
        rs["snr_sum"] = float(rs["snr_sum"]) + art.snr_db

    summary_out: dict[str, dict[str, float | int]] = {}
    for role, rs in sorted(role_stats.items()):
        cnt = max(1, int(rs["count"]))
        elems = max(1, int(rs["elems"]))
        summary_out[role] = {
            "count": int(rs["count"]),
            "raw_bytes": int(rs["raw_bytes"]),
            "packed_bytes": int(rs["packed_bytes"]),
            "avg_realized_bpe": round(8.0 * float(rs["packed_bytes"]) / float(elems), 4),
            "min_snr_db": round(float(rs["min_snr_db"]), 3),
            "mean_snr_db": round(float(rs["snr_sum"]) / float(cnt), 3),
        }

    return DeepSeekAOTQuantResult(
        node_sku=arch.sku_id,
        dp_plan=dp_plan,
        artifacts=artifacts,
        weight_codecs=weight_codecs,
        role_summary=summary_out,
        total_raw_bytes=tot_raw,
        total_packed_bytes=tot_packed,
        avg_realized_bpe=(8.0 * float(tot_packed) / float(max(1, tot_elems))),
        min_snr_db=min(snrs) if snrs else 0.0,
        mean_snr_db=(sum(snrs) / float(len(snrs))) if snrs else 0.0,
    )


def save_aot_archive(result: DeepSeekAOTQuantResult, config: DeepSeekV41FlashConfig, output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": config.model_name,
        "node_sku": result.node_sku,
        "is_synthetic_profile": config.is_synthetic_profile,
        "parameter_summary": config.parameter_summary(),
        "dp_avg_bpe": round(result.dp_plan.avg_bpe, 4),
        "avg_realized_bpe": round(result.avg_realized_bpe, 4),
        "total_raw_bytes": result.total_raw_bytes,
        "total_packed_bytes": result.total_packed_bytes,
        "min_snr_db": round(result.min_snr_db, 3),
        "mean_snr_db": round(result.mean_snr_db, 3),
        "role_summary": result.role_summary,
        "tensors": {
            k: {
                "codec": a.codec_expr.label(),
                "raw_bytes": a.raw_bytes,
                "packed_bytes": a.packed_bytes,
                "realized_bpe": round(a.realized_bpe, 4),
                "snr_db": round(a.snr_db, 3),
                "rel_rmse": round(a.rel_rmse, 6),
                "stream_offsets": [list(x) for x in a.stream_offsets],
            }
            for k, a in result.artifacts.items()
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    torch.save(
        {
            "packed": {k: a.packed_u8.cpu() for k, a in result.artifacts.items()},
            "diag_gauge": {k: a.diag_gauge.cpu() for k, a in result.artifacts.items()},
        },
        out_dir / "packed_weights.pt",
    )
    return manifest_path


def _parse_layer_range(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = raw.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"--layer-range must have format START:END (e.g. '0:2'), got {raw!r}")
    start, end = int(parts[0]), int(parts[1])
    if start < 0 or end <= start:
        raise ValueError(f"Invalid --layer-range {raw!r}: require 0 <= START < END")
    return (start, end)


def _build_moe_offloader_for_bundle(
    spec: DeepSeekV41FlashGraphSpec,
    bundle: PackedWeightBundle,
    *,
    vram_budget_mb: int | None,
    device: torch.device,
) -> tuple[HostPinnedExpertStore, SM120MoEOffloader, dict[int, tuple[int, ...]]]:
    """Construct ``HostPinnedExpertStore`` + ``SM120MoEOffloader`` directly from packed MoE blobs."""
    mode = spec.moe_mode
    store = HostPinnedExpertStore(mode=mode, device=device)
    param_name_map: dict[str, tuple[int, int, str]] = {}
    active_by_layer: dict[int, tuple[int, ...]] = {}

    if mode == "explicit_active":
        grouped: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        so_by_layer: dict[int, dict[str, tuple[tuple[str, int, int], ...]]] = {}
        for ename, ckpt_key in spec.weight_key_map.items():
            m = _RE_EXPLICIT_1214.match(ckpt_key)
            if m is None:
                continue
            li, ei, w_tag = int(m.group(1)), int(m.group(2)), m.group(3)
            proj = _W_TO_EXPLICIT_PROJ[w_tag]
            param_name_map[ename] = (li, ei, proj)
            grouped.setdefault((li, ei), {})[proj] = bundle.packed_tensors[ename]
            ent = bundle.entries.get(ename)
            if ent is not None and ent.stream_offsets:
                so_by_layer.setdefault(li, {})[proj] = tuple((str(n), int(o), int(s)) for n, o, s in ent.stream_offsets)

        for (li, ei), projs in sorted(grouped.items()):
            store.register_explicit_expert(
                li,
                ei,
                gate_proj=projs["gate_proj"],
                up_proj=projs["up_proj"],
                down_proj=projs["down_proj"],
                stream_offsets=so_by_layer.get(li),
            )
        for li in store.layers:
            active_by_layer[li] = store.expert_ids(li)
        min_req_bytes = sum(len(eids) * store.expert_slab_bytes(li) for li, eids in active_by_layer.items())
        budget_bytes = (
            int(vram_budget_mb) * 1024 * 1024
            if vram_budget_mb is not None
            else max(min_req_bytes, int(math.ceil(min_req_bytes * 1.25)))
        )
        top_k_arg: int | dict[int, int] = {li: len(eids) for li, eids in active_by_layer.items()}
    else:
        by_layer: dict[int, dict[str, tuple[torch.Tensor, tuple[tuple[str, int, int], ...], Any]]] = {}
        for ename, ckpt_key in spec.weight_key_map.items():
            m = _RE_GROUPED_1214.match(ckpt_key)
            if m is None:
                continue
            li, proj = int(m.group(1)), m.group(2)
            param_name_map[ename] = (li, -1, proj)
            ent = bundle.entries.get(ename)
            so = tuple((str(n), int(o), int(s)) for n, o, s in (ent.stream_offsets if ent is not None else ()))
            cexpr = ent.codec_expr if ent is not None else None
            by_layer.setdefault(li, {})[proj] = (bundle.packed_tensors[ename], so, cexpr)
        for li, projs in sorted(by_layer.items()):
            gu_t, gu_so, gu_ce = projs["gate_up"]
            dn_t, dn_so, dn_ce = projs["down"]
            store.register_grouped_layer(
                li,
                num_experts=spec.config.n_routed_experts,
                gate_up=gu_t,
                down=dn_t,
                gate_up_stream_offsets=gu_so,
                down_stream_offsets=dn_so,
                gate_up_codec=gu_ce,
                down_codec=dn_ce,
            )
            active_by_layer[li] = tuple(range(min(spec.config.num_experts_per_tok, spec.config.n_routed_experts)))
        min_req_bytes = sum(
            max(1, len(eids)) * store.expert_payload_bytes(li) + 65_536
            for li, eids in active_by_layer.items()
        )
        budget_bytes = (
            int(vram_budget_mb) * 1024 * 1024
            if vram_budget_mb is not None
            else max(min_req_bytes * 2, 16 * 1024 * 1024)
        )
        top_k_arg = {li: len(eids) for li, eids in active_by_layer.items()}

    offloader = SM120MoEOffloader(
        store,
        vram_budget_bytes=budget_bytes,
        top_k=top_k_arg,
        device=device,
        param_name_map=param_name_map,
    )
    return store, offloader, active_by_layer


def _prefetch_real_engram_inputs(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    engram_ssd_dir: Path,
    io_backend: str,
    dram_cache_mb: int,
    token_ids_2d: torch.Tensor,
    device: torch.device,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Strictly open real 1214 Engram SSD shards 47-48 and async-prefetch BF16 lookup tensors."""
    active_engram_layers = tuple(
        l for l in spec.config.engram_layer_ids if f"engram_l{l}_lookup" in spec.input_names
    )
    if not active_engram_layers:
        return None, {}
    try:
        from mesh_compiler.engram_ssd_offload import (
            EngramSafetensors1214Prefetcher,
            EngramSafetensors1214Store,
        )
    except ImportError as exc:
        raise ImportError(
            "EngramSafetensors1214Store / EngramSafetensors1214Prefetcher are not yet exported by "
            "mesh_compiler.engram_ssd_offload; integrate engram-1214 before passing --engram-ssd-dir."
        ) from exc

    store = EngramSafetensors1214Store.open(engram_ssd_dir, layers=active_engram_layers)
    try:
        prefetcher = EngramSafetensors1214Prefetcher(
            store,
            io_backend=io_backend,
            output_mode="bf16",
            dram_cache_bytes=max(0, int(dram_cache_mb)) * 1024 * 1024,
            max_tokens=max(64, int(token_ids_2d.numel())),
            max_batch_size=max(1, int(token_ids_2d.shape[0])),
            max_seq_len=max(8192, int(token_ids_2d.shape[1])),
            device=device,
            owns_store=True,
        )
    except Exception:
        store.close()
        raise
    handle = prefetcher.prefetch_step(token_ids_2d, start_pos=0)
    gpu_lookups = handle.materialize_inputs()
    return prefetcher, gpu_lookups


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 offline <4-bit AOT quantizer & SM 120 compiler")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR, help="Path to real DeepSeek-V4.1-Flash-1214 safetensors shards")
    p.add_argument("--synthetic", action="store_true", help="Explicitly generate 40-layer synthetic data matching 1214 topology (never a silent fallback)")
    p.add_argument("--plan-only-1214", action="store_true", help="Run full 1214 40-layer DP bit allocation plan without loading shards")
    p.add_argument("--plan-only-748b", action="store_true", help="Alias for --plan-only-1214")
    p.add_argument("--layer-range", type=str, default=None, help="Optional half-open layer slice START:END (e.g. 0:2) for streaming real-weight quantization/execution")
    p.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    p.add_argument("--moe-mode", choices=("explicit_active", "grouped_indirect"), default="explicit_active")
    p.add_argument("--dspark-topology", choices=("parallel", "causal", "block_recurrent"), default="block_recurrent")
    p.add_argument("--max-avg-bpe", type=float, default=None)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--q-len", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--compile-sm120", action="store_true", help="Compile declarative graph through fx_lower -> SolvedTileGraph")
    p.add_argument("--run-sm120", action="store_true", help="Compile and execute live on SM 120 CUDA silicon via CompiledSM120MeshGraph")
    p.add_argument("--engram-ssd-dir", type=Path, default=None, help="Optional real 1214 checkpoint dir for in-place SSD Engram lookup prefetching")
    p.add_argument("--engram-io-backend", choices=("io_uring", "pread", "mmap"), default="io_uring")
    p.add_argument("--engram-dram-cache-mb", type=int, default=256)
    p.add_argument("--moe-ram-offload", action="store_true", help="Enable pinned-DDR5 MoE expert offloading via SM120MoEOffloader")
    p.add_argument("--moe-vram-budget-mb", type=int, default=None, help="Optional strict VRAM expert cache budget in MiB for --moe-ram-offload")
    p.add_argument("--output-dir", type=Path, default=None, help="Optional directory to write AOT manifest & packed weights")
    p.add_argument("--seed", type=int, default=1214)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    node = require_sm120_node(RTX_5090_NODE)
    layer_range = _parse_layer_range(args.layer_range)

    if args.plan_only_1214 or args.plan_only_748b:
        cfg_file = args.checkpoint_dir.expanduser() / "config.json"
        if cfg_file.is_file():
            cfg = DeepSeekV41FlashConfig.from_checkpoint_config(cfg_file)
            cfg_source = str(cfg_file)
        elif args.checkpoint_dir != DEFAULT_CHECKPOINT_DIR:
            raise FileNotFoundError(f"Requested --checkpoint-dir config.json not found: {cfg_file}")
        else:
            cfg = DeepSeekV41FlashConfig.full_1214()
            cfg_source = "canonical_1214_defaults"
        plan = plan_deepseek_v41_flash_codecs(cfg, node=node, max_avg_bpe=args.max_avg_bpe)
        print(json.dumps({
            "mode": "plan_only_1214",
            "config_source": cfg_source,
            "node_sku": plan.node_sku,
            "parameter_summary": cfg.parameter_summary(),
            "num_dp_tensors": len(plan.assignments),
            "dp_avg_bpe": round(plan.avg_bpe, 4),
            "dp_total_weight_gb": round(plan.total_weight_bytes / 1e9, 3),
            "all_lyapunov_stable": plan.all_lyapunov_stable,
        }, indent=2))
        return 0

    if args.synthetic:
        cfg = DeepSeekV41FlashConfig.synthetic_40l()
        spec = build_deepseek_v41_flash_fx_graph(
            cfg,
            batch=args.batch,
            q_len=args.q_len,
            max_seq_len=args.max_seq_len,
            phase=args.phase,
            moe_mode=args.moe_mode,
            dspark_topology=args.dspark_topology,
            layer_range=layer_range,
        )
        syn = generate_synthetic_deepseek_data(spec, seed=args.seed)
        state_dict = syn.state_dict
        act_rms_map = syn.act_rms_by_key
        hess_map = syn.hessian_64_by_key
        live_inputs: dict[str, torch.Tensor] | None = syn.inputs
        token_ids_2d: torch.Tensor | None = None
    else:
        cfg = DeepSeekV41FlashConfig.from_checkpoint_config(args.checkpoint_dir)
        spec = build_deepseek_v41_flash_fx_graph(
            cfg,
            batch=args.batch,
            q_len=args.q_len,
            max_seq_len=args.max_seq_len,
            phase=args.phase,
            moe_mode=args.moe_mode,
            dspark_topology=args.dspark_topology,
            layer_range=layer_range,
        )
        # Strict streaming shard load + paired-scale MXFP4/MXFP8 decode; fails loudly if missing
        state_dict = load_real_deepseek_checkpoint_strict(
            args.checkpoint_dir,
            required_keys=list(spec.weight_key_map.values()),
            device="cpu",
            decode_dtype=torch.bfloat16,
        )
        act_rms_map = None
        hess_map = None
        live_inputs = None
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        m_tok = spec.batch * spec.q_len
        tids = [cfg.bos_token_id] + [int(v) for v in torch.randint(3, cfg.vocab_size, (max(0, m_tok - 1),), generator=gen).tolist()]
        token_ids_2d = torch.tensor(tids[:m_tok], dtype=torch.int64).reshape(spec.batch, spec.q_len)

    aot = quantize_deepseek_v41_flash_aot(
        spec,
        state_dict,
        node=node,
        act_rms_by_key=act_rms_map,
        hessian_64_by_key=hess_map,
        max_avg_bpe=args.max_avg_bpe,
    )
    report: dict[str, Any] = {
        "mode": "synthetic_40l" if args.synthetic else "real_checkpoint_1214",
        "layer_range": list(spec.layer_range),
        "node_sku": aot.node_sku,
        "parameter_summary": cfg.parameter_summary(),
        "dp_avg_bpe": round(aot.dp_plan.avg_bpe, 4),
        "avg_realized_bpe": round(aot.avg_realized_bpe, 4),
        "total_raw_bytes": aot.total_raw_bytes,
        "total_packed_bytes": aot.total_packed_bytes,
        "min_snr_db": round(aot.min_snr_db, 3),
        "mean_snr_db": round(aot.mean_snr_db, 3),
        "role_summary": aot.role_summary,
    }
    if args.output_dir is not None:
        report["manifest_path"] = str(save_aot_archive(aot, cfg, args.output_dir))

    if args.compile_sm120 or args.run_sm120:
        solved = compile_deepseek_v41_flash_to_solved_graph(spec, node=node, weight_codecs=aot.weight_codecs)
        bundle = pack_weights_for_solved_graph(solved, state_dict, weight_key_map=spec.weight_key_map, codec_exprs=aot.weight_codecs)
        report["solved_ops"] = len(solved.ops)
        report["solved_edges"] = len(solved.edges)
        report["packed_bundle_bytes"] = bundle.packed_bytes
        report["packed_bundle_ratio"] = round(bundle.compression_ratio, 4)
        if args.run_sm120:
            dev = require_live_sm120_cuda(0)
            engram_prefetcher: Any = None
            moe_store: HostPinnedExpertStore | None = None
            moe_offloader: SM120MoEOffloader | None = None
            compiled: CompiledSM120MeshGraph | None = None
            try:
                engram_gpu_overrides: dict[str, torch.Tensor] = {}
                if args.engram_ssd_dir is not None:
                    eff_tids = token_ids_2d if token_ids_2d is not None else torch.full(
                        (spec.batch, spec.q_len), cfg.bos_token_id, dtype=torch.int64
                    )
                    engram_prefetcher, engram_gpu_overrides = _prefetch_real_engram_inputs(
                        spec,
                        engram_ssd_dir=args.engram_ssd_dir,
                        io_backend=args.engram_io_backend,
                        dram_cache_mb=args.engram_dram_cache_mb,
                        token_ids_2d=eff_tids,
                        device=dev,
                    )

                if live_inputs is None:
                    assert token_ids_2d is not None
                    gen_run = torch.Generator(device="cpu").manual_seed(int(args.seed) + 1)
                    h_in_real = load_real_embed_rows_strict(args.checkpoint_dir, token_ids_2d.reshape(-1).tolist(), out_dtype=torch.bfloat16)
                    with allow_compiler_frontend("deepseek_v41_flash.real_runtime_inputs"):
                        live_inputs = _build_runtime_kv_and_aux_inputs(
                            spec,
                            gen=gen_run,
                            h_in=h_in_real,
                            dtype=torch.bfloat16,
                            engram_override=engram_gpu_overrides or None,
                        )
                elif engram_gpu_overrides:
                    live_inputs = {**live_inputs, **engram_gpu_overrides}

                if args.moe_ram_offload:
                    moe_store, moe_offloader, active_by_layer = _build_moe_offloader_for_bundle(
                        spec,
                        bundle,
                        vram_budget_mb=args.moe_vram_budget_mb,
                        device=dev,
                    )
                    moe_offloader.stage_step(active_by_layer)
                    if spec.moe_mode == "grouped_indirect":
                        for li, eids in active_by_layer.items():
                            tn = f"moe_l{li}_tile_tasks"
                            if tn in live_inputs:
                                live_inputs[tn] = moe_offloader.remap_tile_tasks(live_inputs[tn], li, eids)

                with allow_compiler_frontend("deepseek_v41_flash.sm120_inputs"):
                    gpu_inputs = {
                        k: (v if v.device == dev else v.to(device=dev)).contiguous()
                        for k, v in live_inputs.items()
                    }
                    gpu_params = {
                        k: v.to(device=dev).contiguous()
                        for k, v in bundle.packed_tensors.items()
                        if not (moe_offloader is not None and moe_offloader.owns_param(k))
                    }
                gpu_bundle = replace(bundle, packed_tensors=gpu_params)
                compiled = CompiledSM120MeshGraph(solved, node=node, packed_weights=gpu_bundle, moe_offloader=moe_offloader)
                with allow_compiler_frontend("deepseek_v41_flash.sm120_inputs"):
                    for port in spec.persistent_ports:
                        if port.in_edge in gpu_inputs:
                            src_t = gpu_inputs[port.in_edge]
                            dst_v = compiled.persistent_state_view(port.port_id, shape=src_t.shape, dtype=src_t.dtype)
                            dst_v.copy_(src_t)
                out = compiled(*[gpu_inputs[nm] for nm in compiled.user_ph_names])
                logits = out[0] if isinstance(out, (tuple, list)) else out
                torch.cuda.synchronize(dev)
                with allow_compiler_frontend("deepseek_v41_flash.sm120_verify"):
                    logits_finite = bool(torch.isfinite(logits).all().item())
                report["sm120_live_executed"] = True
                report["logits_shape"] = list(logits.shape)
                report["logits_finite"] = logits_finite
                if moe_offloader is not None:
                    ms = moe_offloader.stats()
                    report["moe_offload_stats"] = {
                        "vram_budget_bytes": ms.vram_budget_bytes,
                        "vram_arena_bytes": ms.vram_arena_bytes,
                        "host_pinned_bytes": ms.host_pinned_bytes,
                        "pcie_h2d_bytes": ms.pcie_h2d_bytes,
                        "cache_hits": ms.cache_hits,
                        "cache_misses": ms.cache_misses,
                        "num_vram_slots": ms.num_vram_slots,
                    }
                if engram_prefetcher is not None:
                    es = engram_prefetcher.stats(sync_h2d=True)
                    report["engram_offload_stats"] = {
                        "active_layers": list(engram_prefetcher.store.active_layers),
                        "io_backend": es.io_backend,
                        "ssd_bytes": es.ssd_bytes,
                        "ssd_read_bytes": es.ssd_read_bytes,
                        "pcie_h2d_bytes": es.pcie_h2d_bytes,
                        "vram_bytes": es.vram_bytes,
                        "dram_hits": es.dram_hits,
                        "dram_misses": es.dram_misses,
                        "dram_hit_rate": round(es.dram_hit_rate, 4),
                        "ssd_read_ms": round(es.ssd_read_ms, 3),
                        "h2d_ms": round(es.h2d_ms, 3),
                    }
            finally:
                if compiled is not None:
                    compiled.close()
                if moe_offloader is not None:
                    moe_offloader.close()
                if moe_store is not None:
                    moe_store.close()
                if engram_prefetcher is not None:
                    engram_prefetcher.close()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
