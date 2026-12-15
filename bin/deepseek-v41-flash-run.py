#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end 40-layer DeepSeek-V4.1-Flash-1214 text generation runner for CUDA SM 120.

Executes the full 40-layer DeepSeek-V4.1-Flash-1214 checkpoint directly from
``/mnt/data/DeepSeek-V4.1-Flash-1214`` across 1 or 2 RTX 5090 (SM 120) GPUs with:
- Pipeline-parallel non-expert weight residency (~9.85 GB total across all 40 layers).
- Exact 1214 mathematics matching ``inference/model.py`` layer-by-layer:
  - 4-stream mHC (20-iter Sinkhorn ``hc_split_sinkhorn``, ``hc_pre``, ``hc_post``)
  - Direct in-place NVMe SSD Engram tables (layers 1 & 14, shards 47-48) via
    ``EngramSafetensors1214Prefetcher`` (``io_uring``/``pread``/``mmap``)
  - Low-rank YaRN RoPE attention (sliding window 128 + ``Compressor`` + ``Indexer`` +
    ``select_candidate_blocks`` + ``attn_sink`` + inverse RoPE + 8-group ``wo_a`` -> ``wo_b``)
  - All-40-layer MoE (384 routed experts + 1 shared expert, ``sqrtsoftplus`` gate,
    ``route_scale=1.5``, ``swiglu_limit=10.0``) backed by 3-tier VRAM -> Pinned DDR5 -> SSD
    ``Safetensors1214MoECache``.
- Two explicit SM 120 weight execution modes:
  - ``--weight-mode mxfp4_native``: native SM 120 MXFP4 routed experts + MXFP8 dense/attn/shared.
  - ``--weight-mode sm120_sub4``: Pareto-solved SM 120 zero-``I2F``/``F2I`` ``StreamLutCode``
    (2-bit or 3-bit, ``BLK64_FP16``) Tensor-Core GEMM kernels (``mma_nvfp4_e2m1_m16n8k64`` +
    ``codec_int_to_nvfp4_prmt``).

This CLI lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any, Iterator, Literal, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from mesh_compiler.codec_algebra import ScaleFmt, StreamLutCode
from mesh_compiler.codec_types import ExecCodomain
from mesh_compiler.contract_ir import MixedTensorDomain, TensorAtom, TensorContract
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.engram_ssd_offload import (
    EngramIoBackendKind,
    EngramOffloadStats,
    EngramSafetensors1214PrefetchHandle,
    EngramSafetensors1214Prefetcher,
    EngramSafetensors1214Store,
)
from mesh_compiler.hardware_model import RTX_5090_NODE
from mesh_compiler.sm120_jit_codegen import Sm120CompiledKernel, get_default_sm120_jit_cache
from mesh_compiler.sm120_moe_offload import (
    ExpertMxfp4Views,
    ExpertSub4Views,
    Safetensors1214MoECache,
    Safetensors1214MoECacheStats,
    require_sm120_cuda,
)
from mesh_compiler.sm120_tc_jit import lower_tc_gemm_to_sm120_cuda
from mesh_compiler.tile_monoid_ir import compile_tile_monoid_program, lift_contract_to_tile_ir

WeightMode = Literal["mxfp4_native", "sm120_sub4"]
MoEIoBackend = Literal["io_uring", "pread"]

FP8_BLOCK_SIZE = 32
FP4_BLOCK_SIZE = 32
SCALE_FMT = "ue8m0"
SCALE_DTYPE = torch.float8_e8m0fnu
SPARSE_ATTN_HEAD_CHUNK = 16
HEAD_LOGITS_VOCAB_CHUNK = 16384


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


@dataclass(frozen=True)
class DeepSeekV41Flash1214Config:
    """Exact backbone configuration parsed from ``config.json``."""

    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    norm_eps: float
    swiglu_limit: float
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    norm_topk_prob: bool
    route_scale: float
    window_size: int
    compress_ratios: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    compress_rope_theta: float
    original_seq_len: int
    rope_theta: float
    rope_factor: float
    beta_fast: float
    beta_slow: float
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_id: int
    engram_compressed_vocab_size: int
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path) -> DeepSeekV41Flash1214Config:
        cfg_path = checkpoint_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 config.json at {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw["text_config"] if "text_config" in raw else raw
        rope_scaling = tc.get("rope_scaling") or {}
        return cls(
            vocab_size=int(tc["vocab_size"]),
            dim=int(tc["hidden_size"]),
            moe_inter_dim=int(tc["moe_intermediate_size"]),
            n_layers=int(tc["num_hidden_layers"]),
            n_heads=int(tc["num_attention_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_head_dim=int(tc["qk_rope_head_dim"]),
            q_lora_rank=int(tc["q_lora_rank"]),
            o_lora_rank=int(tc["o_lora_rank"]),
            o_groups=int(tc["o_groups"]),
            norm_eps=float(tc["rms_norm_eps"]),
            swiglu_limit=float(tc["swiglu_limit"]),
            n_routed_experts=int(tc["n_routed_experts"]),
            n_shared_experts=int(tc["n_shared_experts"]),
            n_activated_experts=int(tc["num_experts_per_tok"]),
            score_func=str(tc["scoring_func"]),
            norm_topk_prob=bool(tc["norm_topk_prob"]),
            route_scale=float(tc["routed_scaling_factor"]),
            window_size=int(tc["sliding_window"]),
            compress_ratios=tuple(int(v) for v in tc["compress_ratios"]),
            kv_source_layers=tuple(int(v) for v in tc["kv_source_layer_ids"]),
            index_source_layers=tuple(int(v) for v in tc["index_source_layer_ids"]),
            compress_rope_theta=float(tc["compress_rope_theta"]),
            original_seq_len=int(rope_scaling.get("original_max_position_embeddings", 0)),
            rope_theta=float(tc["rope_theta"]),
            rope_factor=float(rope_scaling.get("factor", 1.0)),
            beta_fast=float(rope_scaling.get("beta_fast", 32.0)),
            beta_slow=float(rope_scaling.get("beta_slow", 1.0)),
            index_n_heads=int(tc["index_n_heads"]),
            index_head_dim=int(tc["index_head_dim"]),
            index_topk=int(tc["index_topk"]),
            candidate_source_layer=int(tc["candidate_source_layer_id"]),
            candidate_topk_blocks=int(tc["candidate_topk_blocks"]),
            candidate_block_size=int(tc["candidate_block_size"]),
            hc_mult=int(tc["hc_mult"]),
            hc_sinkhorn_iters=int(tc["hc_sinkhorn_iters"]),
            hc_eps=float(tc["hc_eps"]),
            engram_layer_ids=tuple(int(v) for v in tc["engram_layer_ids"]),
            engram_num_embeddings=tuple(int(v) for v in tc["engram_num_embeddings"]),
            engram_max_ngram_size=int(tc["engram_max_ngram_size"]),
            engram_vocab_size=int(tc["engram_vocab_size"]),
            engram_n_heads=int(tc["engram_n_heads"]),
            engram_head_dim=int(tc["engram_head_dim"]),
            engram_pad_id=int(tc["engram_pad_token_id"]),
            engram_compressed_vocab_size=int(tc["engram_compressed_vocab_size"]),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 2)),
        )


def _load_checkpoint_kernel_module(checkpoint_dir: Path) -> Any:
    kernel_path = checkpoint_dir / "inference" / "kernel.py"
    if not kernel_path.is_file():
        raise FileNotFoundError(
            f"Missing SM 120 TileLang kernel module at {kernel_path}; "
            f"cannot run exact MXFP8/MXFP4/Sinkhorn kernels without silent fallback."
        )
    spec = importlib.util.spec_from_file_location("deepseek_v41_1214_kernel", str(kernel_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to construct module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    tl = getattr(mod, "tilelang", None)
    if tl is not None and hasattr(tl, "set_log_level"):
        tl.set_log_level("ERROR")
    return mod


def _precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> torch.Tensor:
    """Exact YaRN / standard RoPE complex exponentials matching ``inference/model.py``."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original_seq_len > 0:
        def _corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(_corrected_dim(beta_fast)), 0)
        high = min(math.ceil(_corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Exact in-place rotary embedding matching ``inference/model.py``."""
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(out)
    return y


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight * xf).to(dtype)


def _get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact sliding-window KV ring indices matching ``inference/model.py``."""
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        if seqlen != 1:
            raise ValueError(f"Incremental decode expects seqlen=1 when start_pos={start_pos} > 0, got seqlen={seqlen}")
        oldest = start_pos % window_size + 1
        idxs = torch.cat(
            [
                torch.arange(oldest, window_size, device=device),
                torch.arange(oldest, device=device),
            ]
        )
        idxs = torch.where(idxs > start_pos, -1, idxs).unsqueeze(0)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Exact level-1 candidate block filter matching ``inference/model.py``."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "F8_E8M0": (torch.float8_e8m0fnu, 1),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


def _read_safetensors_subset_seek(shard_path: Path, keys: Sequence[str]) -> tuple[dict[str, torch.Tensor], int]:
    """Read selected tensors via direct seek/read (zero mmap — handles 101 GB Engram shards cleanly)."""
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing safetensors shard {shard_path}")
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated safetensors shard {shard_path} (size={file_size})")
    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    with shard_path.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
        data_start = 8 + hdr_len
        if data_start > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {shard_path} (size={file_size})")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        # Read in ascending file-offset order for sequential NVMe throughput.
        ordered: list[tuple[int, int, str, str, list[int]]] = []
        for k in keys:
            if k not in header:
                raise KeyError(f"Tensor {k!r} missing from safetensors header of {shard_path}")
            meta = header[k]
            s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if s_off < 0 or e_off < s_off or data_start + e_off > file_size:
                raise ValueError(f"Corrupt data_offsets {(s_off, e_off)} for {k!r} in {shard_path}")
            ordered.append((s_off, e_off, k, str(meta["dtype"]), list(meta["shape"])))
        ordered.sort(key=lambda item: item[0])
        for s_off, e_off, k, st_dtype, shape in ordered:
            if st_dtype not in _SAFETENSORS_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for tensor {k!r} in {shard_path}")
            torch_dtype, elem_bytes = _SAFETENSORS_DTYPE_MAP[st_dtype]
            nbytes = e_off - s_off
            expected_nbytes = math.prod(shape) * elem_bytes if shape else elem_bytes
            if nbytes != expected_nbytes:
                raise ValueError(
                    f"Byte size mismatch for {k!r} in {shard_path}: got {nbytes}, expected {expected_nbytes} "
                    f"for shape={shape} dtype={st_dtype}"
                )
            fh.seek(data_start + s_off)
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            read_so_far = 0
            while read_so_far < nbytes:
                n = fh.readinto(mv[read_so_far:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading {k!r} from {shard_path}")
                read_so_far += n
            t = torch.frombuffer(buf, dtype=torch.uint8).view(torch_dtype).reshape(shape)
            out[k] = t
            total_bytes += nbytes
    return out, total_bytes


def _dequantize_mxfp8_block_to_bf16(weight_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Exact 32x32 block MXFP8 -> BF16 conversion matching ``inference/convert.py`` for ``wo_a``."""
    if weight_fp8.ndim != 2 or scale_e8m0.ndim != 2:
        raise ValueError(f"Expected 2D weight & scale, got {tuple(weight_fp8.shape)} and {tuple(scale_e8m0.shape)}")
    out_dim, in_dim = int(weight_fp8.size(0)), int(weight_fp8.size(1))
    s0, s1 = int(scale_e8m0.size(0)), int(scale_e8m0.size(1))
    if out_dim % s0 != 0 or in_dim % s1 != 0:
        raise ValueError(f"Incompatible MXFP8 weight/scale shapes {tuple(weight_fp8.shape)} vs {tuple(scale_e8m0.shape)}")
    ob, ib = out_dim // s0, in_dim // s1
    if (ob, ib) not in ((32, 32), (128, 128)):
        raise ValueError(f"Unsupported MXFP8 block size {(ob, ib)}")
    w = (
        weight_fp8.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float()
        * scale_e8m0[:, None, :, None].float()
    )
    return w.flatten(2, 3).flatten(0, 1).to(torch.bfloat16).contiguous()


def _sample_next_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Exact greedy / Gumbel-max sampling matching ``inference/model.py:sample``."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    scaled = logits / max(temperature, 1e-5)
    probs = torch.softmax(scaled, dim=-1, dtype=torch.float32)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@dataclass
class _Sub4GemmKernelBundle:
    """Compiled SM 120 zero-I2F sub-4-bit TC GEMM kernel + launch metadata for one ``(device, N, K)``."""

    device: torch.device
    compiled: Sm120CompiledKernel
    bm: int
    bn: int
    n_dim: int
    k_dim: int
    param_names: tuple[str, ...]
    features: tuple[str, ...]

    def run(self, x_bf16: torch.Tensor, streams: dict[str, torch.Tensor]) -> torch.Tensor:
        if x_bf16.dtype != torch.bfloat16:
            x_bf16 = x_bf16.to(torch.bfloat16)
        x_2d = x_bf16.contiguous().view(-1, self.k_dim)
        m = int(x_2d.size(0))
        out = torch.empty((m, self.n_dim), device=self.device, dtype=torch.float32)
        args: list[Any] = []
        for pn in self.param_names:
            if pn == "A":
                args.append(x_2d.data_ptr())
            elif pn == "O":
                args.append(out.data_ptr())
            elif pn == "B":
                args.append(1)
            elif pn == "M":
                args.append(m)
            elif pn == "N":
                args.append(self.n_dim)
            elif pn == "K":
                args.append(self.k_dim)
            elif pn.startswith("w_"):
                stream_key = pn[2:]
                if stream_key not in streams:
                    raise KeyError(
                        f"Missing packed sub4 stream {stream_key!r} required by SM 120 kernel "
                        f"{self.compiled.source.kernel_name!r} (available={sorted(streams)})"
                    )
                args.append(streams[stream_key].data_ptr())
            else:
                raise RuntimeError(f"Unsupported SM 120 sub4 GEMM kernel parameter {pn!r}")
        grid = ((self.n_dim + self.bn - 1) // self.bn, (m + self.bm - 1) // self.bm, 1)
        with torch.cuda.device(self.device):
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            self.compiled.launch(grid, args, stream=stream_ptr)
        return out


def _compile_sm120_sub4_gemm(
    device: torch.device,
    codec_expr: Any,
    *,
    n_dim: int,
    k_dim: int,
    name_tag: str,
) -> _Sub4GemmKernelBundle:
    """Compile a zero-I2F SM 120 TC GEMM kernel via Pareto tile solver + ``lower_tc_gemm_to_sm120_cuda``."""
    m_plan = 16
    ec = TensorContract(
        a_shape=(1, m_plan, k_dim),
        b_shape=(1, n_dim, k_dim),
        out_shape=(1, m_plan, n_dim),
        batch_dims=(1,),
        batch_strides_a=(m_plan * k_dim,),
        batch_strides_b=(n_dim * k_dim,),
        batch_strides_o=(m_plan * n_dim,),
        M=m_plan,
        N=n_dim,
        K=k_dim,
        stride_a_m=k_dim,
        stride_a_k=1,
        stride_b_k=1,
        stride_b_n=k_dim,
        stride_o_m=n_dim,
        stride_o_n=1,
        trans_a=False,
        trans_b=True,
        a_domain=MixedTensorDomain.uniform(k_dim, TensorAtom.BF16),
        b_domain=MixedTensorDomain.uniform(k_dim, TensorAtom.BF16),
    )
    prog = replace(
        lift_contract_to_tile_ir(ec, out_domain=MixedTensorDomain.uniform(n_dim, TensorAtom.FP32)),
        name=name_tag,
        weight_codec=codec_expr,
    )
    cprog = compile_tile_monoid_program(prog, RTX_5090_NODE, exec_codomain=ExecCodomain.I8)
    plan = cprog.selected_plan
    if plan is None:
        raise RuntimeError(f"compile_tile_monoid_program failed to select a ParetoTilePlan for {name_tag}")
    src = lower_tc_gemm_to_sm120_cuda(
        cprog,
        weight_codec=codec_expr,
        act_codomain=ExecCodomain.BF16,
        out_codomain=ExecCodomain.F32,
    )
    jit_cache = get_default_sm120_jit_cache()
    with torch.cuda.device(device):
        compiled = jit_cache.get_or_compile(src, device=int(device.index))
    ptx_bytes = compiled.ptx
    if b"cvt.rn.f32.s" in ptx_bytes or b"cvt.rn.f32.u" in ptx_bytes:
        raise RuntimeError(
            f"SM 120 sub4 kernel {src.kernel_name!r} emitted prohibited integer->float conversion "
            f"(cvt.rn.f32.s/u) in PTX; refusing silent fallback."
        )
    return _Sub4GemmKernelBundle(
        device=device,
        compiled=compiled,
        bm=int(plan.bm),
        bn=int(plan.bn),
        n_dim=n_dim,
        k_dim=k_dim,
        param_names=tuple(src.param_names),
        features=tuple(src.features),
    )


@dataclass
class _SharedAttentionState:
    compress_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates: torch.Tensor | None = None

    def reset(self) -> None:
        self.compress_kv = None
        self.index_k = None
        self.topk_idxs = None
        self.candidates = None


@dataclass
class _EngramLayerWeights:
    layer_id: int
    wkv_w: torch.Tensor  # [25600, 6144] float8_e4m3fn
    wkv_s: torch.Tensor  # [800, 192] float8_e8m0fnu
    qk_weight_f32: torch.Tensor  # [4, 5120] float32


@dataclass
class _CompressorState:
    compress_ratio: int
    norm_w: torch.Tensor  # [512] bf16
    wkv_w: torch.Tensor  # [512, 5120] f32 if ratio>1 else bf16
    wgate_w: torch.Tensor | None  # [512, 5120] f32 if ratio>1 else None
    kv_state: torch.Tensor | None  # [B, ratio, 512] f32
    score_state: torch.Tensor | None  # [B, ratio, 512] f32

    def reset_cache(self) -> None:
        if self.kv_state is not None:
            self.kv_state.zero_()
        if self.score_state is not None:
            self.score_state.fill_(-torch.inf)


@dataclass
class _IndexerState:
    owns_k: bool
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    candidate_topk_blocks: int
    candidate_block_size: int
    n_heads: int
    index_head_dim: int
    rope_head_dim: int
    index_topk: int
    softmax_scale: float
    wq_b_w: torch.Tensor  # [4096, 1280] float8_e4m3fn
    wq_b_s: torch.Tensor  # [128, 40] float8_e8m0fnu
    weights_proj_w: torch.Tensor  # [32, 5120] bf16
    wk_w: torch.Tensor | None  # [128, 512] bf16
    k_norm_w: torch.Tensor | None  # [128] bf16
    k_cache: torch.Tensor | None  # [B, max_seq_len // ratio, 128] bf16

    def reset_cache(self) -> None:
        if self.k_cache is not None:
            self.k_cache.zero_()


@dataclass
class _LayerWeightsAndCache:
    layer_id: int
    device: torch.device
    compress_ratio: int
    is_kv_source: bool
    is_index_source: bool
    # Norms
    attn_norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    kv_norm_w: torch.Tensor
    # mHC (F32)
    hc_attn_fn: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn: torch.Tensor
    hc_ffn_base: torch.Tensor
    hc_ffn_scale: torch.Tensor
    # Attention
    attn_sink: torch.Tensor  # [64] f32
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    wo_a_bf16: torch.Tensor  # [8, 1024, 4096] bf16
    wo_b_w: torch.Tensor
    wo_b_s: torch.Tensor
    # MoE gate & shared expert
    gate_w_f32: torch.Tensor  # [384, 5120] f32
    gate_bias_f32: torch.Tensor  # [384] f32
    shared_w1_w: torch.Tensor
    shared_w1_s: torch.Tensor
    shared_w2_w: torch.Tensor
    shared_w2_s: torch.Tensor
    shared_w3_w: torch.Tensor
    shared_w3_s: torch.Tensor
    # Optional sub-modules
    engram: _EngramLayerWeights | None
    compressor: _CompressorState | None
    indexer: _IndexerState | None
    # KV caches
    window_kv_cache: torch.Tensor  # [B, window_size, 512] bf16
    compress_kv_cache: torch.Tensor | None  # [B, max_seq_len // ratio, 512] bf16
    freqs_cis: torch.Tensor  # [max_seq_len, 32] complex64

    def reset_cache(self) -> None:
        self.window_kv_cache.zero_()
        if self.compress_kv_cache is not None:
            self.compress_kv_cache.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.indexer is not None:
            self.indexer.reset_cache()


def _parse_devices_arg(devices_str: str) -> tuple[torch.device, ...]:
    parts = [p.strip() for p in devices_str.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--devices must specify at least one CUDA device index, got {devices_str!r}")
    devs: list[torch.device] = []
    seen: set[int] = set()
    for part in parts:
        idx = int(part)
        if idx in seen:
            raise ValueError(f"Duplicate device index {idx} in --devices={devices_str!r}")
        seen.add(idx)
        devs.append(require_sm120_cuda(idx))
    return tuple(devs)


def _partition_layers(n_layers: int, devices: tuple[torch.device, ...], layer_range: tuple[int, int] | None = None) -> tuple[dict[int, torch.device], dict[torch.device, tuple[int, ...]]]:
    if layer_range is not None:
        lo, hi = int(layer_range[0]), int(layer_range[1])
        if not (0 <= lo < hi <= n_layers):
            raise ValueError(f"Invalid layer_range=({lo}, {hi}) for n_layers={n_layers}")
        active_layers = list(range(lo, hi))
    else:
        active_layers = list(range(n_layers))

    n_devs = len(devices)
    per_dev: dict[torch.device, list[int]] = {d: [] for d in devices}
    layer_to_dev: dict[int, torch.device] = {}
    if n_devs == 2 and layer_range is None and n_layers == 40:
        # Exact pipeline split at layer 20 (matches kv_source/index_source/candidate_source boundary).
        split_at = 20
        for l in active_layers:
            d = devices[0] if l < split_at else devices[1]
            layer_to_dev[l] = d
            per_dev[d].append(l)
    else:
        total = len(active_layers)
        for pos, l in enumerate(active_layers):
            d_idx = min(n_devs - 1, (pos * n_devs) // total)
            d = devices[d_idx]
            layer_to_dev[l] = d
            per_dev[d].append(l)
    return layer_to_dev, {d: tuple(ls) for d, ls in per_dev.items()}


def format_chat_prompt(prompt: str, *, thinking_mode: Literal["chat", "thinking"] = "chat") -> str:
    """Format a single user turn using the exact ``chat_template.jinja`` / ``encoding.py`` strings."""
    if thinking_mode == "chat":
        return f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"
    if thinking_mode == "thinking":
        return (
            "<｜begin▁of▁sentence｜><｜System｜>"
            "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            f"<｜User｜>{prompt}<｜Assistant｜><think>"
        )
    raise ValueError(f"Unsupported thinking_mode={thinking_mode!r}; expected 'chat' or 'thinking'")


class DeepSeekV41Flash1214Runner:
    """Full 40-layer DeepSeek-V4.1-Flash-1214 SM 120 inference engine."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        devices: Sequence[int | str | torch.device] = (0, 1),
        weight_mode: WeightMode = "mxfp4_native",
        sub4_bits: int = 2,
        vram_expert_gb: float = 18.0,
        ram_expert_gb: float = 16.0,
        engram_io_backend: EngramIoBackendKind = "io_uring",
        moe_io_backend: MoEIoBackend = "io_uring",
        engram_dram_cache_mb: int = 256,
        aot_cache_dir: str | Path | None = None,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        layer_range: tuple[int, int] | None = None,
        load_embed_head: bool = True,
    ) -> None:
        if weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'mxfp4_native' or 'sm120_sub4'")
        if sub4_bits not in (2, 3):
            raise ValueError(f"Unsupported sub4_bits={sub4_bits}; expected 2 or 3")
        if engram_io_backend not in ("io_uring", "pread", "mmap"):
            raise ValueError(f"Unsupported engram_io_backend={engram_io_backend!r}")
        if moe_io_backend not in ("io_uring", "pread"):
            raise ValueError(f"Unsupported moe_io_backend={moe_io_backend!r}")
        if max_seq_len < 16 or max_batch_size < 1:
            raise ValueError(f"Invalid max_seq_len={max_seq_len} / max_batch_size={max_batch_size}")

        # Strict SM 120 CUDA validation on every requested device (fail closed on non-SM120/CPU).
        if not devices:
            raise ValueError("devices must be non-empty")
        validated_devs: list[torch.device] = []
        for d in devices:
            validated_devs.append(require_sm120_cuda(d))
        self.devices: tuple[torch.device, ...] = tuple(validated_devs)

        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")
        self.cfg = DeepSeekV41Flash1214Config.from_checkpoint(self.checkpoint_dir)
        self.weight_mode: WeightMode = weight_mode
        self.sub4_bits = int(sub4_bits)
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = int(max_batch_size)
        self.load_embed_head = bool(load_embed_head)
        self._closed = False

        # Load tokenizer (Rust tokenizers — zero numpy).
        tok_path = self.checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json at {tok_path}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        # Load official SM 120 TileLang kernels for MXFP8/MXFP4/Sinkhorn/SparseAttn.
        self._k = _load_checkpoint_kernel_module(self.checkpoint_dir)

        # Partition layers across requested SM 120 GPUs.
        self.layer_to_device, self.device_to_layers = _partition_layers(
            self.cfg.n_layers, self.devices, layer_range=layer_range
        )
        self.active_layers: tuple[int, ...] = tuple(sorted(self.layer_to_device.keys()))
        self._active_engram_layers: tuple[int, ...] = tuple(
            l for l in self.cfg.engram_layer_ids if l in self.layer_to_device
        )

        # Open resources safely so partial-init failures always close handles.
        self.engram_store: EngramSafetensors1214Store | None = None
        self.engram_prefetcher: EngramSafetensors1214Prefetcher | None = None
        self.moe_caches: dict[torch.device, Safetensors1214MoECache] = {}
        self._sub4_kernels: dict[tuple[torch.device, str], _Sub4GemmKernelBundle] = {}
        self.layers: dict[int, _LayerWeightsAndCache] = {}
        self.embed_weight: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.head_weight_bf16: torch.Tensor | None = None
        self._shared_attn = _SharedAttentionState()
        self.non_expert_bytes_loaded: int = 0
        self.load_seconds: float = 0.0

        t_start = time.perf_counter()
        try:
            with allow_compiler_frontend("deepseek_v41_flash_run_init"), _default_dtype(torch.bfloat16):
                # 1. Non-expert GPU weights (~9.85 GB total across all 40 layers).
                self._load_non_expert_weights()

                # 2. Direct in-place NVMe SSD Engram prefetcher (shards 47-48, zero copy).
                if self._active_engram_layers:
                    engram_dev = self.layer_to_device[self._active_engram_layers[0]]
                    self.engram_store = EngramSafetensors1214Store.open(
                        self.checkpoint_dir,
                        layers=self._active_engram_layers,
                    )
                    self.engram_prefetcher = EngramSafetensors1214Prefetcher(
                        self.engram_store,
                        io_backend=engram_io_backend,
                        output_mode="bf16",
                        dram_cache_bytes=int(engram_dram_cache_mb) * 1024 * 1024,
                        max_tokens=max(256, self.max_seq_len * self.max_batch_size),
                        max_batch_size=self.max_batch_size,
                        max_seq_len=self.max_seq_len,
                        device=engram_dev,
                        owns_store=False,
                    )

                # 3. 3-tier VRAM -> Pinned DDR5 -> SSD MoE Expert Cache per active GPU.
                vram_bytes = int(round(float(vram_expert_gb) * (1024 ** 3)))
                ram_bytes = int(round(float(ram_expert_gb) * (1024 ** 3)))
                for dev, dev_layers in self.device_to_layers.items():
                    if not dev_layers:
                        continue
                    cache = Safetensors1214MoECache.open(
                        self.checkpoint_dir,
                        layers=dev_layers,
                        device=dev,
                        vram_budget_bytes=vram_bytes,
                        ram_budget_bytes=ram_bytes,
                        weight_mode=self.weight_mode,
                        sub4_bits=self.sub4_bits,
                        io_backend=moe_io_backend,
                        aot_cache_dir=aot_cache_dir,
                        min_vram_slots=self.cfg.n_activated_experts,
                        mxfp4_weight_dtype="float4_e2m1fn_x2",
                    )
                    self.moe_caches[dev] = cache

                # 4. In sm120_sub4 mode, JIT-compile zero-I2F SM 120 TC GEMM kernels once per GPU.
                if self.weight_mode == "sm120_sub4":
                    for dev, cache in self.moe_caches.items():
                        codec_expr = cache.sub4_codec_expr
                        if codec_expr is None:
                            codec_expr = StreamLutCode(
                                bits_per_index=self.sub4_bits,
                                codebook_codomain=ExecCodomain.I8,
                                scale_fmt=ScaleFmt.BLK64_FP16,
                            )
                        self._sub4_kernels[(dev, "w13")] = _compile_sm120_sub4_gemm(
                            dev,
                            codec_expr,
                            n_dim=self.cfg.moe_inter_dim,
                            k_dim=self.cfg.dim,
                            name_tag=f"ds1214_sub4_{self.sub4_bits}b_w13_d{dev.index}",
                        )
                        self._sub4_kernels[(dev, "w2")] = _compile_sm120_sub4_gemm(
                            dev,
                            codec_expr,
                            n_dim=self.cfg.dim,
                            k_dim=self.cfg.moe_inter_dim,
                            name_tag=f"ds1214_sub4_{self.sub4_bits}b_w2_d{dev.index}",
                        )
        except Exception:
            self.close()
            raise

        self.load_seconds = time.perf_counter() - t_start

    def _required_non_expert_keys(self) -> list[str]:
        keys: list[str] = []
        if self.load_embed_head:
            keys.extend(["embed.weight", "norm.weight", "head.weight"])
        cfg = self.cfg
        for l in self.active_layers:
            p = f"layers.{l}"
            keys.extend(
                [
                    f"{p}.attn_norm.weight",
                    f"{p}.ffn_norm.weight",
                    f"{p}.attn.q_norm.weight",
                    f"{p}.attn.kv_norm.weight",
                    f"{p}.attn.attn_sink",
                    f"{p}.attn.wq_a.weight",
                    f"{p}.attn.wq_a.scale",
                    f"{p}.attn.wq_b.weight",
                    f"{p}.attn.wq_b.scale",
                    f"{p}.attn.wkv.weight",
                    f"{p}.attn.wkv.scale",
                    f"{p}.attn.wo_a.weight",
                    f"{p}.attn.wo_a.scale",
                    f"{p}.attn.wo_b.weight",
                    f"{p}.attn.wo_b.scale",
                    f"{p}.hc_attn_fn",
                    f"{p}.hc_attn_base",
                    f"{p}.hc_attn_scale",
                    f"{p}.hc_ffn_fn",
                    f"{p}.hc_ffn_base",
                    f"{p}.hc_ffn_scale",
                    f"{p}.ffn.gate.weight",
                    f"{p}.ffn.gate.bias",
                    f"{p}.ffn.shared_experts.w1.weight",
                    f"{p}.ffn.shared_experts.w1.scale",
                    f"{p}.ffn.shared_experts.w2.weight",
                    f"{p}.ffn.shared_experts.w2.scale",
                    f"{p}.ffn.shared_experts.w3.weight",
                    f"{p}.ffn.shared_experts.w3.scale",
                ]
            )
            if l in cfg.kv_source_layers:
                keys.extend(
                    [
                        f"{p}.attn.compressor.norm.weight",
                        f"{p}.attn.compressor.wkv.weight",
                    ]
                )
                if cfg.compress_ratios[l] > 1:
                    keys.append(f"{p}.attn.compressor.wgate.weight")
            if l in cfg.index_source_layers:
                keys.extend(
                    [
                        f"{p}.attn.indexer.wq_b.weight",
                        f"{p}.attn.indexer.wq_b.scale",
                        f"{p}.attn.indexer.weights_proj.weight",
                    ]
                )
                if l in cfg.kv_source_layers:
                    keys.extend(
                        [
                            f"{p}.attn.indexer.wk.weight",
                            f"{p}.attn.indexer.k_norm.weight",
                        ]
                    )
            if l in cfg.engram_layer_ids:
                keys.extend(
                    [
                        f"{p}.engram.wkv.weight",
                        f"{p}.engram.wkv.scale",
                        f"{p}.engram.q_weight",
                        f"{p}.engram.k_weight",
                    ]
                )
        return keys

    def _load_non_expert_weights(self) -> None:
        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index at {index_path}")
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

        req_keys = self._required_non_expert_keys()
        missing = [k for k in req_keys if k not in weight_map]
        if missing:
            raise KeyError(f"Missing {len(missing)} required non-expert keys in {index_path}: {missing[:8]}")

        by_shard: dict[str, list[str]] = {}
        for k in req_keys:
            by_shard.setdefault(weight_map[k], []).append(k)

        first_dev = self.devices[0]
        last_dev = self.devices[-1]

        def _target_device_for_key(key: str) -> torch.device:
            if key == "embed.weight":
                return first_dev
            if key in ("norm.weight", "head.weight"):
                return last_dev
            if key.startswith("layers."):
                lid = int(key.split(".", 2)[1])
                return self.layer_to_device[lid]
            raise KeyError(f"Unexpected non-expert key {key!r}")

        gpu_tensors: dict[str, torch.Tensor] = {}
        total_bytes = 0
        for shard_name in sorted(by_shard):
            shard_path = self.checkpoint_dir / shard_name
            shard_cpu, shard_bytes = _read_safetensors_subset_seek(shard_path, by_shard[shard_name])
            total_bytes += shard_bytes
            for k, t_cpu in shard_cpu.items():
                dev = _target_device_for_key(k)
                gpu_tensors[k] = t_cpu.to(device=dev).contiguous()
            del shard_cpu
        self.non_expert_bytes_loaded = total_bytes

        if self.load_embed_head:
            self.embed_weight = gpu_tensors.pop("embed.weight").to(dtype=torch.bfloat16).contiguous()
            self.final_norm_weight = gpu_tensors.pop("norm.weight").to(dtype=torch.bfloat16).contiguous()
            self.head_weight_bf16 = gpu_tensors.pop("head.weight").to(dtype=torch.bfloat16).contiguous()

        cfg = self.cfg
        # Cache RoPE tables per (device, compress_ratio != 0) to avoid duplicate allocations.
        rope_cache: dict[tuple[torch.device, bool], torch.Tensor] = {}

        def _get_rope(dev: torch.device, is_compressed: bool) -> torch.Tensor:
            key = (dev, is_compressed)
            if key not in rope_cache:
                orig_len, theta = (
                    (cfg.original_seq_len, cfg.compress_rope_theta)
                    if is_compressed
                    else (0, cfg.rope_theta)
                )
                rope_cache[key] = _precompute_freqs_cis(
                    cfg.rope_head_dim,
                    self.max_seq_len,
                    orig_len,
                    theta,
                    cfg.rope_factor,
                    cfg.beta_fast,
                    cfg.beta_slow,
                    dev,
                )
            return rope_cache[key]

        def _pop_gpu(key: str, dev: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = gpu_tensors.pop(key)
            if t.device != dev:
                t = t.to(device=dev)
            if dtype is not None and t.dtype != dtype:
                return t.to(dtype=dtype).contiguous()
            return t.contiguous()

        for l in self.active_layers:
            dev = self.layer_to_device[l]
            p = f"layers.{l}"
            ratio = cfg.compress_ratios[l]
            is_kv_src = l in cfg.kv_source_layers
            is_idx_src = l in cfg.index_source_layers

            # Dequantize wo_a MXFP8 -> BF16 [o_groups, o_lora_rank, group_in] on GPU matching convert.py.
            wo_a_w_fp8 = _pop_gpu(f"{p}.attn.wo_a.weight", dev)
            wo_a_s_e8m0 = _pop_gpu(f"{p}.attn.wo_a.scale", dev)
            wo_a_bf16 = _dequantize_mxfp8_block_to_bf16(wo_a_w_fp8, wo_a_s_e8m0).view(
                cfg.o_groups, cfg.o_lora_rank, -1
            ).contiguous()
            del wo_a_w_fp8, wo_a_s_e8m0

            engram_mod: _EngramLayerWeights | None = None
            if l in cfg.engram_layer_ids:
                qw = _pop_gpu(f"{p}.engram.q_weight", dev, torch.float32)
                kw = _pop_gpu(f"{p}.engram.k_weight", dev, torch.float32)
                engram_mod = _EngramLayerWeights(
                    layer_id=l,
                    wkv_w=_pop_gpu(f"{p}.engram.wkv.weight", dev),
                    wkv_s=_pop_gpu(f"{p}.engram.wkv.scale", dev),
                    qk_weight_f32=(qw * kw).contiguous(),
                )

            comp_mod: _CompressorState | None = None
            if is_kv_src:
                comp_dtype = torch.float32 if ratio > 1 else torch.bfloat16
                wgate_w = _pop_gpu(f"{p}.attn.compressor.wgate.weight", dev, torch.float32) if ratio > 1 else None
                kv_st = (
                    torch.zeros((self.max_batch_size, ratio, cfg.head_dim), dtype=torch.float32, device=dev)
                    if ratio > 1
                    else None
                )
                sc_st = (
                    torch.full((self.max_batch_size, ratio, cfg.head_dim), -torch.inf, dtype=torch.float32, device=dev)
                    if ratio > 1
                    else None
                )
                comp_mod = _CompressorState(
                    compress_ratio=ratio,
                    norm_w=_pop_gpu(f"{p}.attn.compressor.norm.weight", dev, torch.bfloat16),
                    wkv_w=_pop_gpu(f"{p}.attn.compressor.wkv.weight", dev, comp_dtype),
                    wgate_w=wgate_w,
                    kv_state=kv_st,
                    score_state=sc_st,
                )

            idx_mod: _IndexerState | None = None
            if is_idx_src:
                owns_k = is_kv_src
                wk_w = _pop_gpu(f"{p}.attn.indexer.wk.weight", dev, torch.bfloat16) if owns_k else None
                kn_w = _pop_gpu(f"{p}.attn.indexer.k_norm.weight", dev, torch.bfloat16) if owns_k else None
                k_cache = (
                    torch.zeros(
                        (self.max_batch_size, self.max_seq_len // ratio, cfg.index_head_dim),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    if owns_k
                    else None
                )
                idx_mod = _IndexerState(
                    owns_k=owns_k,
                    compress_ratio=ratio,
                    is_candidate_source=(l == cfg.candidate_source_layer),
                    uses_candidates=(0 <= cfg.candidate_source_layer < l),
                    candidate_topk_blocks=cfg.candidate_topk_blocks,
                    candidate_block_size=cfg.candidate_block_size,
                    n_heads=cfg.index_n_heads,
                    index_head_dim=cfg.index_head_dim,
                    rope_head_dim=cfg.rope_head_dim,
                    index_topk=cfg.index_topk,
                    softmax_scale=cfg.index_head_dim ** -0.5,
                    wq_b_w=_pop_gpu(f"{p}.attn.indexer.wq_b.weight", dev),
                    wq_b_s=_pop_gpu(f"{p}.attn.indexer.wq_b.scale", dev),
                    weights_proj_w=_pop_gpu(f"{p}.attn.indexer.weights_proj.weight", dev, torch.bfloat16),
                    wk_w=wk_w,
                    k_norm_w=kn_w,
                    k_cache=k_cache,
                )

            window_kv_cache = torch.zeros(
                (self.max_batch_size, cfg.window_size, cfg.head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            compress_kv_cache = (
                torch.zeros(
                    (self.max_batch_size, self.max_seq_len // ratio, cfg.head_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                if is_kv_src
                else None
            )

            self.layers[l] = _LayerWeightsAndCache(
                layer_id=l,
                device=dev,
                compress_ratio=ratio,
                is_kv_source=is_kv_src,
                is_index_source=is_idx_src,
                attn_norm_w=_pop_gpu(f"{p}.attn_norm.weight", dev, torch.bfloat16),
                ffn_norm_w=_pop_gpu(f"{p}.ffn_norm.weight", dev, torch.bfloat16),
                q_norm_w=_pop_gpu(f"{p}.attn.q_norm.weight", dev, torch.bfloat16),
                kv_norm_w=_pop_gpu(f"{p}.attn.kv_norm.weight", dev, torch.bfloat16),
                hc_attn_fn=_pop_gpu(f"{p}.hc_attn_fn", dev, torch.float32),
                hc_attn_base=_pop_gpu(f"{p}.hc_attn_base", dev, torch.float32),
                hc_attn_scale=_pop_gpu(f"{p}.hc_attn_scale", dev, torch.float32),
                hc_ffn_fn=_pop_gpu(f"{p}.hc_ffn_fn", dev, torch.float32),
                hc_ffn_base=_pop_gpu(f"{p}.hc_ffn_base", dev, torch.float32),
                hc_ffn_scale=_pop_gpu(f"{p}.hc_ffn_scale", dev, torch.float32),
                attn_sink=_pop_gpu(f"{p}.attn.attn_sink", dev, torch.float32),
                wq_a_w=_pop_gpu(f"{p}.attn.wq_a.weight", dev),
                wq_a_s=_pop_gpu(f"{p}.attn.wq_a.scale", dev),
                wq_b_w=_pop_gpu(f"{p}.attn.wq_b.weight", dev),
                wq_b_s=_pop_gpu(f"{p}.attn.wq_b.scale", dev),
                wkv_w=_pop_gpu(f"{p}.attn.wkv.weight", dev),
                wkv_s=_pop_gpu(f"{p}.attn.wkv.scale", dev),
                wo_a_bf16=wo_a_bf16,
                wo_b_w=_pop_gpu(f"{p}.attn.wo_b.weight", dev),
                wo_b_s=_pop_gpu(f"{p}.attn.wo_b.scale", dev),
                gate_w_f32=_pop_gpu(f"{p}.ffn.gate.weight", dev, torch.float32),
                gate_bias_f32=_pop_gpu(f"{p}.ffn.gate.bias", dev, torch.float32),
                shared_w1_w=_pop_gpu(f"{p}.ffn.shared_experts.w1.weight", dev),
                shared_w1_s=_pop_gpu(f"{p}.ffn.shared_experts.w1.scale", dev),
                shared_w2_w=_pop_gpu(f"{p}.ffn.shared_experts.w2.weight", dev),
                shared_w2_s=_pop_gpu(f"{p}.ffn.shared_experts.w2.scale", dev),
                shared_w3_w=_pop_gpu(f"{p}.ffn.shared_experts.w3.weight", dev),
                shared_w3_s=_pop_gpu(f"{p}.ffn.shared_experts.w3.scale", dev),
                engram=engram_mod,
                compressor=comp_mod,
                indexer=idx_mod,
                window_kv_cache=window_kv_cache,
                compress_kv_cache=compress_kv_cache,
                freqs_cis=_get_rope(dev, ratio > 0),
            )

        if gpu_tensors:
            raise RuntimeError(f"Unconsumed checkpoint tensors after loading: {sorted(gpu_tensors)[:8]}")

    def reset_caches(self) -> None:
        with allow_compiler_frontend("deepseek_v41_flash_run_reset"):
            self._shared_attn.reset()
            for lw in self.layers.values():
                lw.reset_cache()
            if self.engram_prefetcher is not None:
                self.engram_prefetcher.reset_hash_cache()

    def _fp8_linear(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(x.device):
            qx, sx = self._k.act_quant(x, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE)
            return self._k.fp8_gemm(qx, sx, weight, scale, SCALE_DTYPE, block_size=FP8_BLOCK_SIZE)

    def _sparse_attn_sm120(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Chunk 64 heads into 16-head SM 120 TileLang ``sparse_attn`` tiles (fits RTX 5090 99 KiB SMEM)."""
        if topk_idxs.size(-1) == 0:
            return torch.zeros_like(q)
        n_heads = int(q.size(2))
        with torch.cuda.device(q.device):
            if n_heads <= SPARSE_ATTN_HEAD_CHUNK:
                return self._k.sparse_attn(q.contiguous(), kv.contiguous(), attn_sink, topk_idxs, softmax_scale)
            chunks = [
                self._k.sparse_attn(
                    q[:, :, h0 : h0 + SPARSE_ATTN_HEAD_CHUNK, :].contiguous(),
                    kv.contiguous(),
                    attn_sink[h0 : h0 + SPARSE_ATTN_HEAD_CHUNK].contiguous(),
                    topk_idxs,
                    softmax_scale,
                )
                for h0 in range(0, n_heads, SPARSE_ATTN_HEAD_CHUNK)
            ]
            return torch.cat(chunks, dim=2)

    def _hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        mixes = F.linear(xf, hc_fn) * rsqrt
        with torch.cuda.device(x.device):
            return self._k.hc_split_sinkhorn(
                mixes,
                hc_scale,
                hc_base,
                self.cfg.hc_mult,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            )

    @staticmethod
    def _hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
        return y.to(x.dtype)

    @staticmethod
    def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def _run_engram(
        self,
        lw: _LayerWeightsAndCache,
        h: torch.Tensor,
        engram_lookup_2d: torch.Tensor,
    ) -> torch.Tensor:
        assert lw.engram is not None
        bsz, seqlen = int(h.size(0)), int(h.size(1))
        lookup = engram_lookup_2d.view(bsz, seqlen, -1)
        if lookup.device != lw.device:
            lookup = lookup.to(device=lw.device, non_blocking=True)
        kv = self._fp8_linear(lookup, lw.engram.wkv_w, lw.engram.wkv_s)
        dim = self.cfg.dim
        hc_mult = self.cfg.hc_mult
        key, value = kv.split([hc_mult * dim, dim], dim=-1)
        key = key.float().unflatten(-1, (hc_mult, dim))
        hf = h.float()
        eps = self.cfg.norm_eps
        rstd = torch.rsqrt(hf.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (hf * lw.engram.qk_weight_f32 * key).sum(-1) * rstd * (dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)

    def _run_compressor(self, comp: _CompressorState, x: torch.Tensor, start_pos: int) -> torch.Tensor | None:
        bsz, seqlen, _ = x.size()
        ratio = comp.compress_ratio
        dtype = x.dtype
        if ratio == 1:
            return _rms_norm(F.linear(x, comp.wkv_w), comp.norm_w, self.cfg.norm_eps)
        assert comp.wgate_w is not None and comp.kv_state is not None and comp.score_state is not None
        xf = x.float()
        kv = F.linear(xf, comp.wkv_w)
        score = F.linear(xf, comp.wgate_w)
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, comp.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, comp.score_state[:bsz, :remainder] = score.split([cutoff, remainder], dim=1)
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            comp.kv_state[:bsz, slot] = kv.squeeze(1)
            comp.score_state[:bsz, slot] = score.squeeze(1)
            if should_compress:
                kv = (comp.kv_state[:bsz] * comp.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        return _rms_norm(kv.to(dtype), comp.norm_w, self.cfg.norm_eps)

    def _run_indexer(
        self,
        idx_mod: _IndexerState,
        freqs_cis: torch.Tensor,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        start_pos: int,
        offset: int,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.size()
        ratio = idx_mod.compress_ratio
        rd = idx_mod.rope_head_dim
        end_pos = start_pos + seqlen
        with torch.cuda.device(x.device):
            if idx_mod.owns_k and latent is not None:
                assert idx_mod.wk_w is not None and idx_mod.k_norm_w is not None and idx_mod.k_cache is not None
                freqs = (
                    freqs_cis[: seqlen - seqlen % ratio : ratio]
                    if start_pos == 0
                    else freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
                )
                k = _rms_norm(F.linear(latent, idx_mod.wk_w), idx_mod.k_norm_w, self.cfg.norm_eps)
                _apply_rotary_emb(k[..., -rd:], freqs)
                self._k.fp4_act_quant(k, FP4_BLOCK_SIZE, True)
                idx_mod.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
            if idx_mod.owns_k:
                self._shared_attn.index_k = idx_mod.k_cache

            q = self._fp8_linear(qr, idx_mod.wq_b_w, idx_mod.wq_b_s).unflatten(
                -1, (idx_mod.n_heads, idx_mod.index_head_dim)
            )
            _apply_rotary_emb(q[..., -rd:], freqs_cis[start_pos:end_pos])
            self._k.fp4_act_quant(q, FP4_BLOCK_SIZE, True)

            assert self._shared_attn.index_k is not None
            index_k_full = self._shared_attn.index_k
            if index_k_full.device != x.device:
                index_k_full = index_k_full.to(device=x.device, non_blocking=True)
                self._shared_attn.index_k = index_k_full
            index_k = index_k_full[:bsz, : end_pos // ratio]
            weights = F.linear(x, idx_mod.weights_proj_w) * (idx_mod.softmax_scale * (idx_mod.n_heads ** -0.5))
            index_score = torch.einsum("bshd,btd->bsht", q, index_k)
            index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)

            if start_pos == 0:
                compress_lens: torch.Tensor | int = (
                    torch.arange(1, seqlen + 1, device=x.device) // ratio
                ).unsqueeze(-1)
                index_score.masked_fill_(
                    torch.arange(seqlen // ratio, device=x.device) >= compress_lens, -torch.inf
                )
            else:
                compress_lens = end_pos // ratio

            if idx_mod.is_candidate_source:
                self._shared_attn.candidates = _select_candidate_blocks(
                    index_score,
                    compress_lens,
                    idx_mod.candidate_topk_blocks,
                    idx_mod.candidate_block_size,
                )
            elif idx_mod.uses_candidates:
                assert self._shared_attn.candidates is not None
                cand = self._shared_attn.candidates
                if cand.device != x.device:
                    cand = cand.to(device=x.device, non_blocking=True)
                    self._shared_attn.candidates = cand
                index_score = index_score.masked_fill(~cand, -torch.inf)

            topk = min(idx_mod.index_topk, end_pos // ratio)
            idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            return torch.where(idxs < compress_lens, idxs + offset, -1).int()

    def _run_attention(self, lw: _LayerWeightsAndCache, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        cfg = self.cfg
        bsz, seqlen, _ = x.size()
        rd = cfg.rope_head_dim
        win = cfg.window_size
        freqs_cis = lw.freqs_cis[start_pos : start_pos + seqlen]

        with torch.cuda.device(lw.device):
            qr = _rms_norm(self._fp8_linear(x, lw.wq_a_w, lw.wq_a_s), lw.q_norm_w, cfg.norm_eps)
            q = self._fp8_linear(qr, lw.wq_b_w, lw.wq_b_s).unflatten(-1, (cfg.n_heads, cfg.head_dim))
            _apply_rotary_emb(q[..., -rd:], freqs_cis)

            # Sliding-window KV
            kv = _rms_norm(self._fp8_linear(x, lw.wkv_w, lw.wkv_s), lw.kv_norm_w, cfg.norm_eps)
            _apply_rotary_emb(kv[..., -rd:], freqs_cis)
            self._k.act_quant(kv, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE, True)
            if start_pos == 0:
                if seqlen <= win:
                    lw.window_kv_cache[:bsz, :seqlen] = kv
                else:
                    cutoff = seqlen % win
                    lw.window_kv_cache[:bsz, cutoff:win], lw.window_kv_cache[:bsz, :cutoff] = kv[:, -win:].split(
                        [win - cutoff, cutoff], dim=1
                    )
                window_kv = kv
            else:
                lw.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
                window_kv = lw.window_kv_cache[:bsz]
            topk_idxs = _get_window_topk_idxs(win, bsz, seqlen, start_pos, lw.device)

            # Optional compressed KV + Indexer
            if lw.compress_ratio > 0:
                ratio = lw.compress_ratio
                compress_len = (start_pos + seqlen) // ratio
                offset = int(window_kv.size(1))
                latent: torch.Tensor | None = None
                if lw.is_kv_source:
                    assert lw.compressor is not None and lw.compress_kv_cache is not None
                    latent = self._run_compressor(lw.compressor, x, start_pos)
                    self._shared_attn.compress_kv = lw.compress_kv_cache

                if lw.is_index_source:
                    if compress_len == 0:
                        compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=lw.device)
                    else:
                        assert lw.indexer is not None
                        compress_idxs = self._run_indexer(lw.indexer, lw.freqs_cis, x, qr, latent, start_pos, offset)
                    self._shared_attn.topk_idxs = compress_idxs
                else:
                    assert self._shared_attn.topk_idxs is not None
                    compress_idxs = self._shared_attn.topk_idxs
                    if compress_idxs.device != lw.device:
                        compress_idxs = compress_idxs.to(device=lw.device, non_blocking=True)
                        self._shared_attn.topk_idxs = compress_idxs

                if latent is not None:
                    assert lw.compress_kv_cache is not None
                    c_freqs = (
                        lw.freqs_cis[: seqlen - seqlen % ratio : ratio]
                        if start_pos == 0
                        else lw.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
                    )
                    _apply_rotary_emb(latent[..., -rd:], c_freqs)
                    self._k.fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
                    lw.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent

                assert self._shared_attn.compress_kv is not None
                comp_kv_full = self._shared_attn.compress_kv
                if comp_kv_full.device != lw.device:
                    comp_kv_full = comp_kv_full.to(device=lw.device, non_blocking=True)
                    self._shared_attn.compress_kv = comp_kv_full
                compress_kv = comp_kv_full[:bsz, :compress_len]
                kv_cat = torch.cat([window_kv, compress_kv], dim=1)
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
            else:
                kv_cat = window_kv

            o = self._sparse_attn_sm120(q, kv_cat, lw.attn_sink, topk_idxs, cfg.head_dim ** -0.5)
            _apply_rotary_emb(o[..., -rd:], freqs_cis, True)

            o = o.view(bsz, seqlen, cfg.o_groups, -1)
            self._k.act_quant(o, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE, True)
            o = torch.einsum("bsgd,grd->bsgr", o, lw.wo_a_bf16)
            return self._fp8_linear(o.flatten(2), lw.wo_b_w, lw.wo_b_s)

    def _run_shared_expert(self, lw: _LayerWeightsAndCache, x_flat: torch.Tensor) -> torch.Tensor:
        lim = self.cfg.swiglu_limit
        with torch.cuda.device(lw.device):
            qx, sx = self._k.act_quant(x_flat, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE)
            gate = self._k.fp8_gemm(qx, sx, lw.shared_w1_w, lw.shared_w1_s, SCALE_DTYPE, block_size=FP8_BLOCK_SIZE).float()
            up = self._k.fp8_gemm(qx, sx, lw.shared_w3_w, lw.shared_w3_s, SCALE_DTYPE, block_size=FP8_BLOCK_SIZE).float()
            if lim > 0.0:
                up = torch.clamp(up, min=-lim, max=lim)
                gate = torch.clamp(gate, max=lim)
            mid = (F.silu(gate) * up).to(x_flat.dtype)
            qm, sm = self._k.act_quant(mid, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE)
            return self._k.fp8_gemm(qm, sm, lw.shared_w2_w, lw.shared_w2_s, SCALE_DTYPE, block_size=FP8_BLOCK_SIZE)

    def _run_moe(self, lw: _LayerWeightsAndCache, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        shape = x.size()
        x_flat = x.view(-1, cfg.dim)
        lim = cfg.swiglu_limit

        with torch.cuda.device(lw.device):
            # Exact Gate matching inference/model.py
            logits = F.linear(x_flat.float(), lw.gate_w_f32)
            if cfg.score_func == "softmax":
                scores = logits.softmax(dim=-1)
            elif cfg.score_func == "sigmoid":
                scores = logits.sigmoid()
            elif cfg.score_func == "sqrtsoftplus":
                scores = F.softplus(logits).sqrt()
            else:
                raise ValueError(f"Unsupported MoE scoring_func={cfg.score_func!r}")
            indices = (scores + lw.gate_bias_f32).topk(cfg.n_activated_experts, dim=-1)[1]
            weights = scores.gather(1, indices)
            if cfg.norm_topk_prob and cfg.n_activated_experts > 1:
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            weights = weights * cfg.route_scale

            y = torch.zeros_like(x_flat, dtype=torch.float32)

            # Identify unique active experts for this layer's tokens.
            counts = torch.bincount(indices.flatten(), minlength=cfg.n_routed_experts).tolist()
            active_eids = [eid for eid, cnt in enumerate(counts) if cnt > 0]

            if active_eids:
                moe_cache = self.moe_caches[lw.device]
                compute_stream = torch.cuda.current_stream(lw.device)
                # Process in chunks if a long prefill touches more unique experts than VRAM slots.
                max_batch_experts = max(1, int(moe_cache.num_vram_slots))
                for c0 in range(0, len(active_eids), max_batch_experts):
                    batch_eids = active_eids[c0 : c0 + max_batch_experts]
                    views = moe_cache.get_experts(lw.layer_id, batch_eids, compute_stream=compute_stream)
                    if self.weight_mode == "mxfp4_native":
                        for eid, view in zip(batch_eids, views):
                            assert isinstance(view, ExpertMxfp4Views)
                            tok_idx, top_slot = torch.where(indices == eid)
                            x_e = x_flat[tok_idx]
                            w_e = weights[tok_idx, top_slot, None]
                            qx, sx = self._k.act_quant(x_e, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE)
                            gate = self._k.fp4_gemm(
                                qx, sx, view.w1_weight_fp4, view.w1_scale, SCALE_DTYPE, act_block_size=FP8_BLOCK_SIZE
                            ).float()
                            up = self._k.fp4_gemm(
                                qx, sx, view.w3_weight_fp4, view.w3_scale, SCALE_DTYPE, act_block_size=FP8_BLOCK_SIZE
                            ).float()
                            if lim > 0.0:
                                up = torch.clamp(up, min=-lim, max=lim)
                                gate = torch.clamp(gate, max=lim)
                            mid = (w_e * (F.silu(gate) * up)).to(x_flat.dtype)
                            qm, sm = self._k.act_quant(mid, FP8_BLOCK_SIZE, SCALE_FMT, SCALE_DTYPE)
                            out_e = self._k.fp4_gemm(
                                qm, sm, view.w2_weight_fp4, view.w2_scale, SCALE_DTYPE, act_block_size=FP8_BLOCK_SIZE
                            )
                            y[tok_idx] += out_e
                    else:
                        w13_k = self._sub4_kernels[(lw.device, "w13")]
                        w2_k = self._sub4_kernels[(lw.device, "w2")]
                        for eid, view in zip(batch_eids, views):
                            assert isinstance(view, ExpertSub4Views)
                            tok_idx, top_slot = torch.where(indices == eid)
                            x_e = x_flat[tok_idx]
                            w_e = weights[tok_idx, top_slot, None]
                            gate = w13_k.run(x_e, view.w1_streams)
                            up = w13_k.run(x_e, view.w3_streams)
                            if lim > 0.0:
                                up = torch.clamp(up, min=-lim, max=lim)
                                gate = torch.clamp(gate, max=lim)
                            mid = (w_e * (F.silu(gate) * up)).to(torch.bfloat16)
                            out_e = w2_k.run(mid, view.w2_streams)
                            y[tok_idx] += out_e
                    moe_cache.mark_compute_submitted(compute_stream)

            y += self._run_shared_expert(lw, x_flat)
            return y.type_as(x).view(shape)

    def run_layer(
        self,
        layer_id: int,
        h: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        engram_handle: EngramSafetensors1214PrefetchHandle | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute a single DeepSeek-V4.1-Flash-1214 block (plus Engram on layers 1 & 14)."""
        lw = self.layers[layer_id]
        with allow_compiler_frontend("deepseek_v41_flash_run_layer"), _default_dtype(torch.bfloat16):
            if h.device != lw.device:
                h = h.to(device=lw.device, non_blocking=True)
            if pre_mix.device != lw.device:
                pre_mix = pre_mix.to(device=lw.device, non_blocking=True)
            with torch.cuda.device(lw.device):
                if lw.engram is not None:
                    if engram_handle is None:
                        raise RuntimeError(f"Layer {layer_id} requires engram_handle for Engram lookup")
                    engram_dev = engram_handle.device
                    lookup = engram_handle.materialize_layer(
                        layer_id, compute_stream=torch.cuda.current_stream(engram_dev)
                    )
                    assert isinstance(lookup, torch.Tensor)
                    h = self._run_engram(lw, h, lookup)

                # Attention sub-block
                residual = h
                attn_pre, attn_post, attn_comb = self._hc_mixes(
                    h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base
                )
                x = self._hc_pre(h, pre_mix)
                x = _rms_norm(x, lw.attn_norm_w, self.cfg.norm_eps)
                x = self._run_attention(lw, x, start_pos)
                h = self._hc_post(x, residual, attn_post, attn_comb)

                # FFN (MoE) sub-block
                residual = h
                ffn_pre, ffn_post, ffn_comb = self._hc_mixes(
                    h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base
                )
                x = self._hc_pre(h, attn_pre)
                x = _rms_norm(x, lw.ffn_norm_w, self.cfg.norm_eps)
                x = self._run_moe(lw, x)
                h = self._hc_post(x, residual, ffn_post, ffn_comb)
                return h, ffn_pre

    def _compute_head_logits_fp32(self, h_last: torch.Tensor) -> torch.Tensor:
        """Exact FP32 logits matching ``ParallelHead`` without permanent FP32 copy of ``head.weight``."""
        assert self.head_weight_bf16 is not None
        x_f32 = h_last.float()
        vocab_size = int(self.head_weight_bf16.size(0))
        out = torch.empty((int(x_f32.size(0)), vocab_size), device=x_f32.device, dtype=torch.float32)
        for v0 in range(0, vocab_size, HEAD_LOGITS_VOCAB_CHUNK):
            v1 = min(vocab_size, v0 + HEAD_LOGITS_VOCAB_CHUNK)
            out[:, v0:v1] = F.linear(x_f32, self.head_weight_bf16[v0:v1].float())
        return out

    @torch.inference_mode()
    def forward_step(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Run all active layers on ``input_ids: [B, L]`` and return last-token FP32 logits ``[B, vocab]``."""
        if not self.load_embed_head or self.embed_weight is None or self.final_norm_weight is None:
            raise RuntimeError("forward_step requires load_embed_head=True")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if start_pos + int(input_ids.size(1)) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {start_pos + int(input_ids.size(1))} exceeds max_seq_len={self.max_seq_len}"
            )

        with allow_compiler_frontend("deepseek_v41_flash_run_step"), _default_dtype(torch.bfloat16):
            # Launch NVMe SSD Engram prefetch asynchronously BEFORE layer 0 compute.
            engram_handle: EngramSafetensors1214PrefetchHandle | None = None
            if self.engram_prefetcher is not None:
                engram_handle = self.engram_prefetcher.prefetch_step(input_ids, start_pos=start_pos)

            first_dev = self.devices[0]
            ids_gpu = input_ids.to(device=first_dev, dtype=torch.long)
            with torch.cuda.device(first_dev):
                h = F.embedding(ids_gpu, self.embed_weight)
                h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
                pre_mix = torch.zeros(
                    (int(h.size(0)), int(h.size(1)), self.cfg.hc_mult),
                    dtype=torch.float32,
                    device=first_dev,
                )
                pre_mix[:, :, 0] = 1.0

            for layer_id in self.active_layers:
                h, pre_mix = self.run_layer(layer_id, h, start_pos, pre_mix, engram_handle=engram_handle)

            last_dev = self.devices[-1]
            if h.device != last_dev:
                h = h.to(device=last_dev, non_blocking=True)
            if pre_mix.device != last_dev:
                pre_mix = pre_mix.to(device=last_dev, non_blocking=True)
            with torch.cuda.device(last_dev):
                h = self._hc_pre(h, pre_mix)
                h = _rms_norm(h, self.final_norm_weight, self.cfg.norm_eps)
                return self._compute_head_logits_fp32(h[:, -1])

    def encode_prompt(
        self,
        prompt: str,
        *,
        chat: bool = False,
        thinking_mode: Literal["chat", "thinking"] = "chat",
    ) -> list[int]:
        if chat:
            text = format_chat_prompt(prompt, thinking_mode=thinking_mode)
            ids = list(self.tokenizer.encode(text, add_special_tokens=False).ids)
        else:
            ids = list(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
            if not ids or ids[0] != self.cfg.bos_token_id:
                ids = [self.cfg.bos_token_id, *ids]
        return ids

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        chat: bool = False,
        thinking_mode: Literal["chat", "thinking"] = "chat",
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        stream_callback: Any | None = None,
    ) -> dict[str, Any]:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        prompt_ids = self.encode_prompt(prompt, chat=chat, thinking_mode=thinking_mode)
        if len(prompt_ids) + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt_len ({len(prompt_ids)}) + max_new_tokens ({max_new_tokens}) exceeds max_seq_len ({self.max_seq_len})"
            )

        self.reset_caches()
        for dev in self.devices:
            torch.cuda.synchronize(dev)

        with allow_compiler_frontend("deepseek_v41_flash_generate"), _default_dtype(torch.bfloat16):
            # Prefill
            t_pre0 = time.perf_counter()
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
            logits = self.forward_step(prompt_tensor, start_pos=0)
            next_tok = int(_sample_next_token(logits, temperature).item())
            for dev in self.devices:
                torch.cuda.synchronize(dev)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            generated_ids: list[int] = []
            stopped_on_eos = False
            decode_ms_list: list[float] = []
            cur_pos = len(prompt_ids)

            if max_new_tokens > 0:
                if next_tok == self.cfg.eos_token_id:
                    stopped_on_eos = True
                else:
                    generated_ids.append(next_tok)
                    if stream_callback is not None:
                        stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))

                while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                    t_dec0 = time.perf_counter()
                    step_ids = torch.tensor([[generated_ids[-1]]], dtype=torch.long)
                    logits = self.forward_step(step_ids, start_pos=cur_pos)
                    next_tok = int(_sample_next_token(logits, temperature).item())
                    for dev in self.devices:
                        torch.cuda.synchronize(dev)
                    decode_ms_list.append((time.perf_counter() - t_dec0) * 1000.0)
                    cur_pos += 1
                    if next_tok == self.cfg.eos_token_id:
                        stopped_on_eos = True
                        break
                    generated_ids.append(next_tok)
                    if stream_callback is not None:
                        stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        prefill_tok_s = (len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else 0.0
        decode_total_ms = sum(decode_ms_list)
        decode_ms_per_tok = (decode_total_ms / len(decode_ms_list)) if decode_ms_list else 0.0
        decode_tok_s = (len(decode_ms_list) / (decode_total_ms / 1000.0)) if decode_total_ms > 0.0 else 0.0

        engram_stats = (
            self.engram_prefetcher.stats(sync_h2d=True) if self.engram_prefetcher is not None else None
        )
        moe_stats_per_gpu = {str(dev): cache.stats() for dev, cache in self.moe_caches.items()}
        moe_agg = _aggregate_moe_stats(moe_stats_per_gpu)

        return {
            "prompt": prompt,
            "chat": chat,
            "thinking_mode": thinking_mode if chat else "raw",
            "prompt_tokens": len(prompt_ids),
            "prompt_ids": prompt_ids,
            "generated_tokens": len(generated_ids),
            "generated_ids": generated_ids,
            "generated_text": generated_text,
            "stopped_on_eos": stopped_on_eos,
            "weight_mode": self.weight_mode,
            "sub4_bits": self.sub4_bits if self.weight_mode == "sm120_sub4" else None,
            "devices": [str(d) for d in self.devices],
            "load_seconds": round(self.load_seconds, 3),
            "non_expert_gb": round(self.non_expert_bytes_loaded / 1e9, 3),
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "decode_steps": len(decode_ms_list),
            "decode_total_ms": round(decode_total_ms, 2),
            "decode_ms_per_tok": round(decode_ms_per_tok, 2),
            "decode_tok_s": round(decode_tok_s, 3),
            "engram_stats": _engram_stats_to_dict(engram_stats),
            "moe_stats_total": moe_agg,
            "moe_stats_per_gpu": {k: v.to_dict() for k, v in moe_stats_per_gpu.items()},
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for cache in self.moe_caches.values():
            try:
                cache.close()
            except Exception:
                pass
        self.moe_caches.clear()
        if self.engram_prefetcher is not None:
            try:
                self.engram_prefetcher.close()
            except Exception:
                pass
            self.engram_prefetcher = None
        if self.engram_store is not None:
            try:
                self.engram_store.close()
            except Exception:
                pass
            self.engram_store = None

    def __enter__(self) -> DeepSeekV41Flash1214Runner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _engram_stats_to_dict(st: EngramOffloadStats | None) -> dict[str, Any] | None:
    if st is None:
        return None
    return {
        "io_backend": st.io_backend,
        "steps": st.steps,
        "dram_hits": st.dram_hits,
        "dram_misses": st.dram_misses,
        "dram_hit_rate": round(float(st.dram_hit_rate), 4),
        "dram_evictions": st.dram_evictions,
        "ssd_read_bytes": st.ssd_read_bytes,
        "pcie_h2d_bytes": st.pcie_h2d_bytes,
        "ssd_read_ms": round(float(st.ssd_read_ms), 3),
        "h2d_ms": round(float(st.h2d_ms), 3),
        "vram_bytes": st.vram_bytes,
        "dram_bytes": st.dram_bytes,
        "ssd_bytes": st.ssd_bytes,
    }


def _aggregate_moe_stats(per_gpu: dict[str, Safetensors1214MoECacheStats]) -> dict[str, Any]:
    vram_hits = sum(s.vram_hits for s in per_gpu.values())
    ram_hits = sum(s.ram_hits for s in per_gpu.values())
    ssd_misses = sum(s.ssd_misses for s in per_gpu.values())
    total_reqs = vram_hits + ram_hits + ssd_misses
    evictions = sum(s.evictions for s in per_gpu.values())
    ssd_read_bytes = sum(s.ssd_read_bytes for s in per_gpu.values())
    pcie_h2d_bytes = sum(s.pcie_h2d_bytes for s in per_gpu.values())
    ssd_read_ms = sum(s.ssd_read_ms for s in per_gpu.values())
    h2d_ms = sum(s.h2d_ms for s in per_gpu.values())
    vram_bytes = sum(s.vram_bytes for s in per_gpu.values())
    ram_bytes = sum(s.ram_bytes for s in per_gpu.values())
    aot_cache_hits = sum(s.aot_cache_hits for s in per_gpu.values())
    aot_cache_writes = sum(getattr(s, "aot_cache_writes", 0) for s in per_gpu.values())
    sub4_quant_ms = sum(s.sub4_quant_ms for s in per_gpu.values())
    return {
        "vram_hits": vram_hits,
        "ram_hits": ram_hits,
        "ssd_misses": ssd_misses,
        "total_requests": total_reqs,
        "vram_hit_rate": round(vram_hits / total_reqs, 4) if total_reqs else 0.0,
        "ram_hit_rate": round(ram_hits / total_reqs, 4) if total_reqs else 0.0,
        "ssd_miss_rate": round(ssd_misses / total_reqs, 4) if total_reqs else 0.0,
        "evictions": evictions,
        "ssd_read_bytes": ssd_read_bytes,
        "pcie_h2d_bytes": pcie_h2d_bytes,
        "ssd_read_ms": round(ssd_read_ms, 2),
        "h2d_ms": round(h2d_ms, 2),
        "vram_bytes": vram_bytes,
        "ram_bytes": ram_bytes,
        "aot_cache_hits": aot_cache_hits,
        "aot_cache_writes": aot_cache_writes,
        "sub4_quant_ms": round(sub4_quant_ms, 2),
    }


def _print_report(result: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("DeepSeek-V4.1-Flash-1214 SM 120 Run Summary")
    print("=" * 78)
    mode_str = (
        f"{result['weight_mode']} (sub4_bits={result['sub4_bits']})"
        if result["weight_mode"] == "sm120_sub4"
        else result["weight_mode"]
    )
    print(f"Weight Mode   : {mode_str}")
    print(f"Devices       : {', '.join(result['devices'])}")
    print(f"Load Time     : {result['load_seconds']:.3f} s (non-expert={result['non_expert_gb']:.3f} GB)")
    print(f"Prompt ({result['prompt_tokens']} tok, {result['thinking_mode']}): {result['prompt']!r}")
    print(f"Generated ({result['generated_tokens']} tok, eos={result['stopped_on_eos']}):")
    print(result["generated_text"])
    print("-" * 78)
    print(
        f"Prefill       : {result['prefill_ms']:.2f} ms "
        f"({result['prefill_tok_s']:.2f} tok/s for {result['prompt_tokens']} tokens)"
    )
    print(
        f"Decode        : {result['decode_ms_per_tok']:.2f} ms/tok "
        f"({result['decode_tok_s']:.3f} tok/s over {result['decode_steps']} decode steps)"
    )
    eg = result["engram_stats"]
    if eg is not None:
        print(
            f"Engram ({eg['io_backend']}): dram_hit_rate={eg['dram_hit_rate']:.4f} "
            f"(hits={eg['dram_hits']}, misses={eg['dram_misses']}), "
            f"ssd_read={eg['ssd_read_bytes'] / 1e6:.3f} MB ({eg['ssd_read_ms']:.2f} ms), "
            f"h2d={eg['pcie_h2d_bytes'] / 1e6:.3f} MB ({eg['h2d_ms']:.2f} ms), "
            f"ssd_tables={eg['ssd_bytes'] / 1e9:.2f} GB"
        )
    mt = result["moe_stats_total"]
    print(
        f"MoE Total     : vram_hit={mt['vram_hit_rate']:.4f} ({mt['vram_hits']}), "
        f"ram_hit={mt['ram_hit_rate']:.4f} ({mt['ram_hits']}), "
        f"ssd_miss={mt['ssd_miss_rate']:.4f} ({mt['ssd_misses']}), evictions={mt['evictions']}"
    )
    print(
        f"MoE I/O       : ssd_read={mt['ssd_read_bytes'] / 1e9:.3f} GB ({mt['ssd_read_ms']:.1f} ms), "
        f"pcie_h2d={mt['pcie_h2d_bytes'] / 1e9:.3f} GB ({mt['h2d_ms']:.1f} ms), "
        f"vram_arena={mt['vram_bytes'] / (1024 ** 3):.2f} GiB, "
        f"ram_arena={mt['ram_bytes'] / (1024 ** 3):.2f} GiB"
    )
    if result["weight_mode"] == "sm120_sub4":
        print(
            f"MoE Sub4      : aot_cache_hits={mt['aot_cache_hits']}, "
            f"aot_cache_writes={mt['aot_cache_writes']}, "
            f"sub4_quant_ms={mt['sub4_quant_ms']:.1f} ms"
        )
    print("=" * 78)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run end-to-end 40-layer DeepSeek-V4.1-Flash-1214 text generation on CUDA SM 120."
    )
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default="/mnt/data/DeepSeek-V4.1-Flash-1214",
        help="Path to DeepSeek-V4.1-Flash-1214 checkpoint directory.",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default="The capital of France is",
        help="Input prompt text.",
    )
    p.add_argument(
        "--chat",
        action="store_true",
        help="Wrap --prompt with DeepSeek-V4.1 chat template.",
    )
    p.add_argument(
        "--thinking-mode",
        type=str,
        choices=("chat", "thinking"),
        default="chat",
        help="Chat template mode when --chat is set (default: chat).",
    )
    p.add_argument("--max-new-tokens", type=int, default=32, help="Maximum new tokens to generate.")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy).")
    p.add_argument(
        "--weight-mode",
        type=str,
        choices=("mxfp4_native", "sm120_sub4"),
        default="mxfp4_native",
        help="SM 120 MoE expert weight execution mode.",
    )
    p.add_argument(
        "--sub4-bits",
        type=int,
        choices=(2, 3),
        default=2,
        help="Bitwidth for --weight-mode sm120_sub4 (2 -> 2.25 bpw, 3 -> 3.25 bpw).",
    )
    p.add_argument(
        "--devices",
        type=str,
        default="0,1",
        help="Comma-separated SM 120 CUDA device indices (e.g. '0,1' or '0').",
    )
    p.add_argument(
        "--vram-expert-gb",
        type=float,
        default=18.0,
        help="Per-GPU VRAM budget in GiB for routed MoE expert cache.",
    )
    p.add_argument(
        "--ram-expert-gb",
        type=float,
        default=16.0,
        help="Per-GPU pinned DDR5 RAM budget in GiB for routed MoE expert cache.",
    )
    p.add_argument(
        "--engram-io-backend",
        type=str,
        choices=("io_uring", "pread", "mmap"),
        default="io_uring",
        help="NVMe SSD I/O backend for Engram shards 47-48.",
    )
    p.add_argument(
        "--moe-io-backend",
        type=str,
        choices=("io_uring", "pread"),
        default="io_uring",
        help="NVMe SSD I/O backend for cold MoE expert misses.",
    )
    p.add_argument(
        "--engram-dram-cache-mb",
        type=int,
        default=256,
        help="Bounded DRAM LRU cache budget in MiB for packed 264B Engram rows.",
    )
    p.add_argument(
        "--aot-cache-dir",
        type=str,
        default=None,
        help="Optional persistent SSD directory for packed sm120_sub4 expert blobs.",
    )
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Maximum sequence length for KV cache allocation.",
    )
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token-by-token stdout streaming during generation.",
    )
    p.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional file path to write structured run telemetry JSON.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    devices = _parse_devices_arg(args.devices)

    with DeepSeekV41Flash1214Runner(
        args.checkpoint_dir,
        devices=devices,
        weight_mode=args.weight_mode,
        sub4_bits=args.sub4_bits,
        vram_expert_gb=args.vram_expert_gb,
        ram_expert_gb=args.ram_expert_gb,
        engram_io_backend=args.engram_io_backend,
        moe_io_backend=args.moe_io_backend,
        engram_dram_cache_mb=args.engram_dram_cache_mb,
        aot_cache_dir=args.aot_cache_dir,
        max_seq_len=args.max_seq_len,
    ) as runner:
        stream_cb = None
        if not args.no_stream:
            print(f"[stream] {args.prompt}", end="", flush=True)

            def _cb(piece: str) -> None:
                print(piece, end="", flush=True)

            stream_cb = _cb

        result = runner.generate(
            args.prompt,
            chat=bool(args.chat),
            thinking_mode=args.thinking_mode,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stream_callback=stream_cb,
        )
        if not args.no_stream:
            print("", flush=True)

    _print_report(result)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
