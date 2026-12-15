#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end 40-layer DeepSeek-V4.1-Flash-1214 zero-float-dequant runner for CUDA SM 120.

Executes the full 40-layer DeepSeek-V4.1-Flash-1214 checkpoint directly from
``/mnt/data/DeepSeek-V4.1-Flash-1214`` across 1 or 2 RTX 5090 (SM 120) GPUs on our own
compiled zero-float-dequant SM 120 stack:
- Pipeline-parallel non-expert weight residency (~8.5 GB total with native MXFP8 ``wo_a``).
- Exact 1214 mathematics matching ``inference/model.py`` layer-by-layer:
  - 4-stream mHC via native SM 120 CUDA Sinkhorn (``emit_sm120_hc_sinkhorn_cuda``)
  - Direct zero-float-decode NVMe SSD Engram tables (layers 1 & 14, shards 47-48) via
    ``EngramSafetensors1214Prefetcher(..., output_mode="mxfp8_raw")`` -> native SM 120
    Blackwell MXFP8 TC GEMM (``act_mode="mxfp8_raw"``)
  - Low-rank YaRN RoPE attention: ``4x_i8`` SWAR ``RMSNorm`` (``attn_norm``, ``q_norm``),
    native SM 120 MXFP8 TC GEMMs (``wq_a``, ``wq_b``, ``wkv``, ``indexer.wq_b``, grouped
    ``groups=8`` ``wo_a``, ``wo_b``), native SM 120 CUDA ``sparse_attn`` with ``attn_sink``
    (all 64 heads in one launch)
  - All-40-layer MoE (384 routed experts + 1 shared expert, ``sqrtsoftplus`` gate,
    ``route_scale=1.5``, ``swiglu_limit=10.0``) executing end-to-end on ``INT8`` wires +
    Tier-2 ``4x_i8`` SWAR ``RMSNorm`` / ``SwiGLU`` / ``weighted_sum_k``, backed by 3-tier
    VRAM -> Pinned DDR5 -> SSD ``Safetensors1214MoECache``.
- Two explicit SM 120 weight execution modes (both zero-``I2F``/``F2I``):
  - ``--weight-mode mxfp4_native``: native SM 120 Blackwell MXFP4 TC GEMM (``act=i8 -> out=i8``)
    for routed experts + native MXFP8 TC GEMM for dense/attn/shared.
  - ``--weight-mode sm120_sub4``: SM 120 zero-``I2F``/``F2I`` ``StreamLutCode`` (2-bit or 3-bit,
    ``BLK64_FP16``) ``mma_s8_m16n8k32`` TC GEMM (``act=i8 -> out=i8``).
- Built-in startup PTX audit verifying 0 ``cvt.rn.f32.s/u``, 0 float-to-int ``cvt``, and 0
  ``cvt.rn.bf16.f32`` on all ``INT8``-wire Tier-1/Tier-2 kernels.

This CLI lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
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
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.engram_ssd_offload import (
    EngramIoBackendKind,
    EngramOffloadStats,
    EngramSafetensors1214PrefetchHandle,
    EngramSafetensors1214Prefetcher,
    EngramSafetensors1214Store,
)
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    Sm120JitKernelSource,
    emit_sm120_hc_sinkhorn_cuda,
    emit_sm120_sparse_attn_cuda,
    emit_sm120_swar_i8_gumbel_max_wire_cuda,
    emit_sm120_swar_i8_residual_add_wire_cuda,
    emit_sm120_swar_i8_rmsnorm_wire_cuda,
    emit_sm120_swar_i8_swiglu_wire_cuda,
    emit_sm120_swar_i8_weighted_sum_k_cuda,
    get_default_sm120_jit_cache,
)
from mesh_compiler.sm120_moe_offload import (
    ExpertMxfp4Views,
    ExpertSub4Views,
    Safetensors1214MoECache,
    Safetensors1214MoECacheStats,
    require_sm120_cuda,
)
from mesh_compiler.sm120_tc_jit import (
    Sm120WireGemmWorkspace,
    audit_sm120_ptx_zero_dequant,
    emit_sm120_mxfp4_gemm_cuda,
    emit_sm120_mxfp8_gemm_cuda,
    emit_sm120_sub4_i8_gemm_cuda,
    run_sm120_mxfp4_gemm,
    run_sm120_mxfp8_gemm,
    run_sm120_sub4_i8_gemm,
)

WeightMode = Literal["mxfp4_native", "sm120_sub4"]
MoEIoBackend = Literal["io_uring", "pread"]

FP8_BLOCK_SIZE = 32
HEAD_LOGITS_VOCAB_CHUNK = 16384
DEFAULT_GUMBEL_WINDOW = 16.0

_RE_PTX_I2F = re.compile(rb"\bcvt\.r[nzmp]\.f(?:16|32|64)\.[su](?:8|16|32|64)\b")
_RE_PTX_F2I = re.compile(rb"\bcvt\.r[nzmp]i\.[su](?:8|16|32|64)\.f(?:16|32|64)\b")
_RE_PTX_F32_TO_BF16 = re.compile(rb"\bcvt\.rn\.bf16\.f32\b")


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


def _strip_ptx_comments(ptx_bytes: bytes) -> bytes:
    lines: list[bytes] = []
    for line in ptx_bytes.splitlines():
        idx = line.find(b"//")
        lines.append(line if idx < 0 else line[:idx])
    return b"\n".join(lines)


def _audit_compiled_ptx(
    compiled: Sm120CompiledKernel,
    *,
    label: str,
    device: torch.device,
    is_i8_wire: bool,
) -> dict[str, Any]:
    """Strictly verify zero I2F, zero F2I, and zero f32->bf16 on INT8-wire kernels in compiled PTX."""
    compiler_audit = audit_sm120_ptx_zero_dequant(compiled, allow_bf16_out=not is_i8_wire)
    ptx_code = _strip_ptx_comments(compiled.ptx)
    i2f_ptx = len(_RE_PTX_I2F.findall(ptx_code))
    f2i_ptx = len(_RE_PTX_F2I.findall(ptx_code))
    bf16_ptx = len(_RE_PTX_F32_TO_BF16.findall(ptx_code)) if is_i8_wire else 0
    if isinstance(compiler_audit, dict):
        i2f_ptx = max(
            i2f_ptx,
            int(compiler_audit.get("i2f_count", compiler_audit.get("i2f", 0))),
        )
        f2i_ptx = max(
            f2i_ptx,
            int(compiler_audit.get("f2i_count", compiler_audit.get("f2i", 0))),
        )
        if is_i8_wire:
            bf16_ptx = max(
                bf16_ptx,
                int(
                    compiler_audit.get(
                        "f32_to_bf16_count",
                        compiler_audit.get("f32_to_bf16_rn", compiler_audit.get("bf16_out", 0)),
                    )
                ),
            )
    if i2f_ptx > 0 or f2i_ptx > 0 or (is_i8_wire and bf16_ptx > 0):
        raise RuntimeError(
            f"SM 120 zero-float-dequant PTX audit FAILED for {label!r} "
            f"({compiled.source.kernel_name!r} on {device}): "
            f"i2f_ptx={i2f_ptx}, f2i_ptx={f2i_ptx}, f32_to_bf16_on_i8_wire={bf16_ptx}"
        )
    return {
        "label": label,
        "kernel_name": compiled.source.kernel_name,
        "device": str(device),
        "is_i8_wire": is_i8_wire,
        "i2f_ptx": i2f_ptx,
        "f2i_ptx": f2i_ptx,
        "f32_to_bf16_on_i8_wire": bf16_ptx,
    }


@dataclass
class _DeviceKernelSuite:
    """All compiled SM 120 zero-float-dequant kernels and workspace for one RTX 5090 device."""

    device: torch.device
    workspace: Sm120WireGemmWorkspace
    # Tier-1 MXFP8 TC GEMM kernels
    mxfp8_i8_to_i8: Sm120CompiledKernel
    mxfp8_i8_to_bf16: Sm120CompiledKernel
    mxfp8_raw_to_bf16: Sm120CompiledKernel
    mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel
    # Tier-1 MoE routed expert TC GEMM kernel (either MXFP4 or sub-4-bit)
    mxfp4_i8_to_i8: Sm120CompiledKernel | None
    sub4_i8_to_i8: Sm120CompiledKernel | None
    # Tier-2 4x_i8 SWAR wire kernels
    swar_rmsnorm_bf16_dim: Sm120CompiledKernel
    swar_rmsnorm_i8_q: Sm120CompiledKernel
    swar_swiglu: Sm120CompiledKernel
    swar_residual_add: Sm120CompiledKernel
    swar_weighted_sum_k_bf16: Sm120CompiledKernel
    swar_gumbel_max: Sm120CompiledKernel
    # Native SM 120 sensitivity-floor kernels (zero external kernel framework)
    hc_sinkhorn: Sm120CompiledKernel
    sparse_attn: Sm120CompiledKernel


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
    wkv_w: torch.Tensor  # [25600, 6144] uint8 (F8_E4M3)
    wkv_s: torch.Tensor  # [800, 192] uint8 (F8_E8M0)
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
    wq_b_w: torch.Tensor  # [4096, 1280] uint8 (F8_E4M3)
    wq_b_s: torch.Tensor  # [128, 40] uint8 (F8_E8M0)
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
    # Attention (all MXFP8 stored natively as uint8 E4M3 + uint8 UE8M0)
    attn_sink: torch.Tensor  # [64] f32
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    wo_a_w: torch.Tensor  # [8, 1024, 4096] uint8 (native MXFP8)
    wo_a_s: torch.Tensor  # [8, 32, 128] uint8 (native UE8M0)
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


def _partition_layers(
    n_layers: int,
    devices: tuple[torch.device, ...],
    layer_range: tuple[int, int] | None = None,
) -> tuple[dict[int, torch.device], dict[torch.device, tuple[int, ...]]]:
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
    """Full 40-layer DeepSeek-V4.1-Flash-1214 zero-float-dequant SM 120 inference engine."""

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
        self._prng_state: int = 0x12345678

        tok_path = self.checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json at {tok_path}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        self.layer_to_device, self.device_to_layers = _partition_layers(
            self.cfg.n_layers, self.devices, layer_range=layer_range
        )
        self.active_layers: tuple[int, ...] = tuple(sorted(self.layer_to_device.keys()))
        self._active_engram_layers: tuple[int, ...] = tuple(
            l for l in self.cfg.engram_layer_ids if l in self.layer_to_device
        )

        self.engram_store: EngramSafetensors1214Store | None = None
        self.engram_prefetcher: EngramSafetensors1214Prefetcher | None = None
        self.moe_caches: dict[torch.device, Safetensors1214MoECache] = {}
        self._kernels: dict[torch.device, _DeviceKernelSuite] = {}
        self.layers: dict[int, _LayerWeightsAndCache] = {}
        self.embed_weight: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.head_weight_bf16: torch.Tensor | None = None
        self._shared_attn = _SharedAttentionState()
        self.non_expert_bytes_loaded: int = 0
        self.load_seconds: float = 0.0
        self.zero_float_dequant_audit: dict[str, Any] = {}

        t_start = time.perf_counter()
        try:
            with allow_compiler_frontend("deepseek_v41_flash_run_init"), _default_dtype(torch.bfloat16):
                # 1. Non-expert GPU weights (all MXFP8 incl. wo_a kept natively without float dequant).
                self._load_non_expert_weights()

                # 2. Direct in-place NVMe SSD Engram prefetcher in zero-float mxfp8_raw mode.
                if self._active_engram_layers:
                    engram_dev = self.layer_to_device[self._active_engram_layers[0]]
                    self.engram_store = EngramSafetensors1214Store.open(
                        self.checkpoint_dir,
                        layers=self._active_engram_layers,
                    )
                    self.engram_prefetcher = EngramSafetensors1214Prefetcher(
                        self.engram_store,
                        io_backend=engram_io_backend,
                        output_mode="mxfp8_raw",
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
                        mxfp4_weight_dtype="uint8",
                    )
                    self.moe_caches[dev] = cache

                # 4. JIT-compile & strictly PTX-audit all SM 120 Tier-1/Tier-2/Floor kernels per GPU.
                self._compile_and_audit_kernels()
        except Exception:
            self.close()
            raise

        self.load_seconds = time.perf_counter() - t_start

    def _next_seed(self) -> int:
        self._prng_state = (self._prng_state + 0x9E3779B9) & 0xFFFFFFFF
        return self._prng_state

    def _compile_and_audit_kernels(self) -> None:
        cfg = self.cfg
        jit_cache = get_default_sm120_jit_cache()

        sub4_codec_expr: Any = None
        if self.weight_mode == "sm120_sub4":
            for cache in self.moe_caches.values():
                if cache.sub4_codec_expr is not None:
                    sub4_codec_expr = cache.sub4_codec_expr
                    break
            if sub4_codec_expr is None:
                sub4_codec_expr = StreamLutCode(
                    bits_per_index=self.sub4_bits,
                    codebook_codomain=ExecCodomain.I8,
                    scale_fmt=ScaleFmt.BLK64_FP16,
                )

        # Emit architecture-independent SM 120 CUDA sources once, then compile per active GPU.
        src_mxfp8_i8_i8 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="i8",
            out_mode="i8",
            groups=1,
            kernel_name="ds1214_mxfp8_i8_to_i8",
        )
        src_mxfp8_i8_bf16 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="i8",
            out_mode="bf16",
            groups=1,
            kernel_name="ds1214_mxfp8_i8_to_bf16",
        )
        src_mxfp8_raw_bf16 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="mxfp8_raw",
            out_mode="bf16",
            groups=1,
            kernel_name="ds1214_mxfp8_raw_to_bf16",
        )
        src_mxfp8_wo_a = emit_sm120_mxfp8_gemm_cuda(
            act_mode="bf16",
            out_mode="i8",
            groups=cfg.o_groups,
            kernel_name=f"ds1214_mxfp8_wo_a_g{cfg.o_groups}_bf16_to_i8",
        )
        src_mxfp4_i8_i8: Sm120JitKernelSource | None = (
            emit_sm120_mxfp4_gemm_cuda(
                act_mode="i8",
                out_mode="i8",
                groups=1,
                kernel_name="ds1214_mxfp4_i8_to_i8",
            )
            if self.weight_mode == "mxfp4_native"
            else None
        )
        src_sub4_i8_i8: Sm120JitKernelSource | None = (
            emit_sm120_sub4_i8_gemm_cuda(
                sub4_codec_expr,
                out_mode="i8",
                kernel_name=f"ds1214_sub4_{self.sub4_bits}b_i8_to_i8",
            )
            if self.weight_mode == "sm120_sub4"
            else None
        )
        src_rmsnorm_bf16_dim = emit_sm120_swar_i8_rmsnorm_wire_cuda(
            cfg.dim,
            cfg.norm_eps,
            in_mode="bf16",
            weight_mode="bf16",
            kernel_name=f"ds1214_swar_i8_rmsnorm_bf16_d{cfg.dim}",
        )
        src_rmsnorm_i8_q = emit_sm120_swar_i8_rmsnorm_wire_cuda(
            cfg.q_lora_rank,
            cfg.norm_eps,
            in_mode="i8",
            weight_mode="bf16",
            kernel_name=f"ds1214_swar_i8_rmsnorm_i8_d{cfg.q_lora_rank}",
        )
        src_swiglu = emit_sm120_swar_i8_swiglu_wire_cuda(
            swiglu_limit=cfg.swiglu_limit,
            kernel_name="ds1214_swar_i8_swiglu",
        )
        src_res_add = emit_sm120_swar_i8_residual_add_wire_cuda(
            kernel_name="ds1214_swar_i8_residual_add",
        )
        moe_max_k = max(8, cfg.n_activated_experts + 1)
        src_wsum_bf16 = emit_sm120_swar_i8_weighted_sum_k_cuda(
            max_k=moe_max_k,
            out_mode="bf16",
            kernel_name=f"ds1214_swar_i8_wsum_k{moe_max_k}_bf16",
        )
        src_gumbel = emit_sm120_swar_i8_gumbel_max_wire_cuda(
            kernel_name="ds1214_swar_i8_gumbel_max",
        )
        src_hc_sinkhorn = emit_sm120_hc_sinkhorn_cuda(
            hc_mult=cfg.hc_mult,
            sinkhorn_iters=cfg.hc_sinkhorn_iters,
            eps=cfg.hc_eps,
            kernel_name=f"ds1214_hc_sinkhorn_m{cfg.hc_mult}_i{cfg.hc_sinkhorn_iters}",
        )
        src_sparse_attn = emit_sm120_sparse_attn_cuda(
            head_dim=cfg.head_dim,
            kernel_name=f"ds1214_sparse_attn_d{cfg.head_dim}",
        )

        audited_entries: list[dict[str, Any]] = []
        for dev in self.devices:
            dev_idx = 0 if dev.index is None else int(dev.index)
            with torch.cuda.device(dev):
                def _c(src: Sm120JitKernelSource) -> Sm120CompiledKernel:
                    return jit_cache.get_or_compile(src, device=dev_idx)

                k_mxfp8_i8_i8 = _c(src_mxfp8_i8_i8)
                k_mxfp8_i8_bf16 = _c(src_mxfp8_i8_bf16)
                k_mxfp8_raw_bf16 = _c(src_mxfp8_raw_bf16)
                k_mxfp8_wo_a = _c(src_mxfp8_wo_a)
                k_mxfp4_i8_i8 = _c(src_mxfp4_i8_i8) if src_mxfp4_i8_i8 is not None else None
                k_sub4_i8_i8 = _c(src_sub4_i8_i8) if src_sub4_i8_i8 is not None else None
                k_rmsnorm_bf16 = _c(src_rmsnorm_bf16_dim)
                k_rmsnorm_i8_q = _c(src_rmsnorm_i8_q)
                k_swiglu = _c(src_swiglu)
                k_res_add = _c(src_res_add)
                k_wsum_bf16 = _c(src_wsum_bf16)
                k_gumbel = _c(src_gumbel)
                k_hc_sinkhorn = _c(src_hc_sinkhorn)
                k_sparse_attn = _c(src_sparse_attn)

                audit_targets: list[tuple[str, Sm120CompiledKernel, bool]] = [
                    ("mxfp8_i8_to_i8", k_mxfp8_i8_i8, True),
                    ("mxfp8_i8_to_bf16", k_mxfp8_i8_bf16, False),
                    ("mxfp8_raw_to_bf16", k_mxfp8_raw_bf16, False),
                    ("mxfp8_wo_a_bf16_to_i8", k_mxfp8_wo_a, True),
                    ("swar_i8_rmsnorm_bf16", k_rmsnorm_bf16, True),
                    ("swar_i8_rmsnorm_i8", k_rmsnorm_i8_q, True),
                    ("swar_i8_swiglu", k_swiglu, True),
                    ("swar_i8_residual_add", k_res_add, True),
                    ("swar_i8_weighted_sum_k", k_wsum_bf16, True),
                    ("swar_i8_gumbel_max", k_gumbel, True),
                ]
                if k_mxfp4_i8_i8 is not None:
                    audit_targets.append(("mxfp4_i8_to_i8", k_mxfp4_i8_i8, True))
                if k_sub4_i8_i8 is not None:
                    audit_targets.append((f"sub4_{self.sub4_bits}b_i8_to_i8", k_sub4_i8_i8, True))

                for label, compiled_k, is_i8_wire in audit_targets:
                    audited_entries.append(
                        _audit_compiled_ptx(
                            compiled_k,
                            label=label,
                            device=dev,
                            is_i8_wire=is_i8_wire,
                        )
                    )

                self._kernels[dev] = _DeviceKernelSuite(
                    device=dev,
                    workspace=Sm120WireGemmWorkspace(),
                    mxfp8_i8_to_i8=k_mxfp8_i8_i8,
                    mxfp8_i8_to_bf16=k_mxfp8_i8_bf16,
                    mxfp8_raw_to_bf16=k_mxfp8_raw_bf16,
                    mxfp8_wo_a_bf16_to_i8=k_mxfp8_wo_a,
                    mxfp4_i8_to_i8=k_mxfp4_i8_i8,
                    sub4_i8_to_i8=k_sub4_i8_i8,
                    swar_rmsnorm_bf16_dim=k_rmsnorm_bf16,
                    swar_rmsnorm_i8_q=k_rmsnorm_i8_q,
                    swar_swiglu=k_swiglu,
                    swar_residual_add=k_res_add,
                    swar_weighted_sum_k_bf16=k_wsum_bf16,
                    swar_gumbel_max=k_gumbel,
                    hc_sinkhorn=k_hc_sinkhorn,
                    sparse_attn=k_sparse_attn,
                )

        tilelang_imported = any(
            mod == "tilelang" or mod.startswith("tilelang.") for mod in sys.modules
        )
        if tilelang_imported:
            raise RuntimeError("Prohibited external kernel dependency was imported; refusing to run.")

        total_i2f = sum(int(e["i2f_ptx"]) for e in audited_entries)
        total_f2i = sum(int(e["f2i_ptx"]) for e in audited_entries)
        total_bf16_i8 = sum(int(e["f32_to_bf16_on_i8_wire"]) for e in audited_entries)
        self.zero_float_dequant_audit = {
            "tilelang_imported": tilelang_imported,
            "engram_output_mode": "mxfp8_raw",
            "wo_a_mxfp8_native": True,
            "kernels_audited": len(audited_entries),
            "total_i2f_ptx": total_i2f,
            "total_f2i_ptx": total_f2i,
            "total_f32_to_bf16_on_i8_wire": total_bf16_i8,
            "audited_kernels": audited_entries,
        }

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

        def _pop_u8(key: str, dev: torch.device) -> torch.Tensor:
            return _pop_gpu(key, dev).view(torch.uint8).contiguous()

        for l in self.active_layers:
            dev = self.layer_to_device[l]
            p = f"layers.{l}"
            ratio = cfg.compress_ratios[l]
            is_kv_src = l in cfg.kv_source_layers
            is_idx_src = l in cfg.index_source_layers

            # Keep wo_a natively in MXFP8 (zero float dequantization): [8, 1024, 4096] & [8, 32, 128].
            wo_a_w = _pop_u8(f"{p}.attn.wo_a.weight", dev).view(cfg.o_groups, cfg.o_lora_rank, -1).contiguous()
            wo_a_s = (
                _pop_u8(f"{p}.attn.wo_a.scale", dev)
                .view(cfg.o_groups, cfg.o_lora_rank // FP8_BLOCK_SIZE, -1)
                .contiguous()
            )

            engram_mod: _EngramLayerWeights | None = None
            if l in cfg.engram_layer_ids:
                qw = _pop_gpu(f"{p}.engram.q_weight", dev, torch.float32)
                kw = _pop_gpu(f"{p}.engram.k_weight", dev, torch.float32)
                engram_mod = _EngramLayerWeights(
                    layer_id=l,
                    wkv_w=_pop_u8(f"{p}.engram.wkv.weight", dev),
                    wkv_s=_pop_u8(f"{p}.engram.wkv.scale", dev),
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
                    wq_b_w=_pop_u8(f"{p}.attn.indexer.wq_b.weight", dev),
                    wq_b_s=_pop_u8(f"{p}.attn.indexer.wq_b.scale", dev),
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
                wq_a_w=_pop_u8(f"{p}.attn.wq_a.weight", dev),
                wq_a_s=_pop_u8(f"{p}.attn.wq_a.scale", dev),
                wq_b_w=_pop_u8(f"{p}.attn.wq_b.weight", dev),
                wq_b_s=_pop_u8(f"{p}.attn.wq_b.scale", dev),
                wkv_w=_pop_u8(f"{p}.attn.wkv.weight", dev),
                wkv_s=_pop_u8(f"{p}.attn.wkv.scale", dev),
                wo_a_w=wo_a_w,
                wo_a_s=wo_a_s,
                wo_b_w=_pop_u8(f"{p}.attn.wo_b.weight", dev),
                wo_b_s=_pop_u8(f"{p}.attn.wo_b.scale", dev),
                gate_w_f32=_pop_gpu(f"{p}.ffn.gate.weight", dev, torch.float32),
                gate_bias_f32=_pop_gpu(f"{p}.ffn.gate.bias", dev, torch.float32),
                shared_w1_w=_pop_u8(f"{p}.ffn.shared_experts.w1.weight", dev),
                shared_w1_s=_pop_u8(f"{p}.ffn.shared_experts.w1.scale", dev),
                shared_w2_w=_pop_u8(f"{p}.ffn.shared_experts.w2.weight", dev),
                shared_w2_s=_pop_u8(f"{p}.ffn.shared_experts.w2.scale", dev),
                shared_w3_w=_pop_u8(f"{p}.ffn.shared_experts.w3.weight", dev),
                shared_w3_s=_pop_u8(f"{p}.ffn.shared_experts.w3.scale", dev),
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
            self._prng_state = 0x12345678
            self._shared_attn.reset()
            for lw in self.layers.values():
                lw.reset_cache()
            if self.engram_prefetcher is not None:
                self.engram_prefetcher.reset_hash_cache()

    def _swar_rmsnorm_bf16_to_i8(
        self,
        device: torch.device,
        x_bf16: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = x_bf16.contiguous().view(-1, self.cfg.dim)
        rows = int(x_2d.size(0))
        out_q = torch.empty((rows, self.cfg.dim), dtype=torch.int8, device=device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=device)
        if rows == 0:
            return out_q, out_sc
        ks = self._kernels[device]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        ks.swar_rmsnorm_bf16_dim.launch(
            (rows, 1, 1),
            [
                x_2d.data_ptr(),
                weight_bf16.data_ptr(),
                out_q.data_ptr(),
                out_sc.data_ptr(),
                rows,
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _swar_rmsnorm_i8_q(
        self,
        device: torch.device,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(x_i8.size(0))
        out_q = torch.empty((rows, self.cfg.q_lora_rank), dtype=torch.int8, device=device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=device)
        if rows == 0:
            return out_q, out_sc
        ks = self._kernels[device]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        ks.swar_rmsnorm_i8_q.launch(
            (rows, 1, 1),
            [
                x_i8.data_ptr(),
                x_sc.data_ptr(),
                weight_bf16.data_ptr(),
                out_q.data_ptr(),
                out_sc.data_ptr(),
                rows,
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _swar_swiglu_i8(
        self,
        device: torch.device,
        gate_q: torch.Tensor,
        gate_sc: torch.Tensor,
        up_q: torch.Tensor,
        up_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(gate_q.size(0)), int(gate_q.size(1))
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=device)
        if rows == 0:
            return out_q, out_sc
        ks = self._kernels[device]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        ks.swar_swiglu.launch(
            (rows, 1, 1),
            [
                gate_q.data_ptr(),
                gate_sc.data_ptr(),
                up_q.data_ptr(),
                up_sc.data_ptr(),
                out_q.data_ptr(),
                out_sc.data_ptr(),
                rows,
                dim,
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _swar_residual_add_i8(
        self,
        device: torch.device,
        acc_q: torch.Tensor,
        acc_sc: torch.Tensor,
        src_q: torch.Tensor,
        src_sc: torch.Tensor,
        *,
        row_weights: torch.Tensor | None = None,
        alpha: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(acc_q.size(0)), int(acc_q.size(1))
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=device)
        if rows == 0:
            return out_q, out_sc
        ks = self._kernels[device]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        ks.swar_residual_add.launch(
            (rows, 1, 1),
            [
                acc_q.data_ptr(),
                acc_sc.data_ptr(),
                src_q.data_ptr(),
                src_sc.data_ptr(),
                0 if row_weights is None else row_weights.data_ptr(),
                out_q.data_ptr(),
                out_sc.data_ptr(),
                rows,
                dim,
                float(alpha),
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _swar_weighted_sum_k_bf16(
        self,
        device: torch.device,
        x_q: torch.Tensor,
        x_sc: torch.Tensor,
        weights: torch.Tensor | None,
    ) -> torch.Tensor:
        rows, k_active, dim = int(x_q.size(0)), int(x_q.size(1)), int(x_q.size(2))
        out_bf16 = torch.empty((rows, dim), dtype=torch.bfloat16, device=device)
        if rows == 0:
            return out_bf16
        ks = self._kernels[device]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        ks.swar_weighted_sum_k_bf16.launch(
            (rows, 1, 1),
            [
                x_q.data_ptr(),
                x_sc.data_ptr(),
                0 if weights is None else weights.data_ptr(),
                out_bf16.data_ptr(),
                rows,
                k_active,
                dim,
            ],
            stream=stream_ptr,
        )
        return out_bf16

    def _mxfp8_i8_to_i8(
        self,
        device: torch.device,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels[device]
        out_q, out_sc = run_sm120_mxfp8_gemm(
            ks.mxfp8_i8_to_i8,
            act_mode="i8",
            out_mode="i8",
            a=a_i8,
            a_scale=a_sc,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=1,
            prng_seed=self._next_seed(),
            workspace=ks.workspace,
        )
        return out_q, out_sc

    def _mxfp8_i8_to_bf16(
        self,
        device: torch.device,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
    ) -> torch.Tensor:
        ks = self._kernels[device]
        return run_sm120_mxfp8_gemm(
            ks.mxfp8_i8_to_bf16,
            act_mode="i8",
            out_mode="bf16",
            a=a_i8,
            a_scale=a_sc,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=1,
            workspace=ks.workspace,
        )

    def _sparse_attn_sm120(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Native SM 120 CUDA sparse attention with ``attn_sink`` (all 64 heads in one launch)."""
        if topk_idxs.size(-1) == 0:
            return torch.zeros_like(q)
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        bsz, m_len, n_heads, _ = q_c.size()
        n_kv = int(kv_c.size(1))
        topk = int(idx_c.size(-1))
        out = torch.empty_like(q_c)
        ks = self._kernels[q_c.device]
        with torch.cuda.device(q_c.device):
            stream_ptr = torch.cuda.current_stream(q_c.device).cuda_stream
            ks.sparse_attn.launch(
                (int(n_heads), int(m_len), int(bsz)),
                [
                    q_c.data_ptr(),
                    kv_c.data_ptr(),
                    sink_c.data_ptr(),
                    idx_c.data_ptr(),
                    out.data_ptr(),
                    int(bsz),
                    int(m_len),
                    int(n_heads),
                    n_kv,
                    topk,
                    float(softmax_scale),
                ],
                stream=stream_ptr,
            )
        return out

    def _hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seqlen = int(x.size(0)), int(x.size(1))
        hc_mult = self.cfg.hc_mult
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        mixes = (F.linear(xf, hc_fn) * rsqrt).contiguous()
        n_tok = bsz * seqlen
        pre = torch.empty((bsz, seqlen, hc_mult), dtype=torch.float32, device=x.device)
        post = torch.empty((bsz, seqlen, hc_mult), dtype=torch.float32, device=x.device)
        comb = torch.empty((bsz, seqlen, hc_mult, hc_mult), dtype=torch.float32, device=x.device)
        ks = self._kernels[x.device]
        with torch.cuda.device(x.device):
            stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
            ks.hc_sinkhorn.launch(
                ((n_tok + 127) // 128, 1, 1),
                [
                    mixes.data_ptr(),
                    hc_scale.data_ptr(),
                    hc_base.data_ptr(),
                    pre.data_ptr(),
                    post.data_ptr(),
                    comb.data_ptr(),
                    n_tok,
                ],
                stream=stream_ptr,
            )
        return pre, post, comb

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
        engram_w_u8: torch.Tensor,
        engram_s_u8: torch.Tensor,
    ) -> torch.Tensor:
        assert lw.engram is not None
        bsz, seqlen = int(h.size(0)), int(h.size(1))
        w_u8 = engram_w_u8
        s_u8 = engram_s_u8
        if w_u8.device != lw.device:
            w_u8 = w_u8.to(device=lw.device, non_blocking=True)
        if s_u8.device != lw.device:
            s_u8 = s_u8.to(device=lw.device, non_blocking=True)
        ks = self._kernels[lw.device]
        kv_2d = run_sm120_mxfp8_gemm(
            ks.mxfp8_raw_to_bf16,
            act_mode="mxfp8_raw",
            out_mode="bf16",
            a=w_u8.contiguous(),
            a_scale=s_u8.contiguous(),
            w_fp8=lw.engram.wkv_w,
            w_scale=lw.engram.wkv_s,
            groups=1,
            workspace=ks.workspace,
        )
        kv = kv_2d.view(bsz, seqlen, -1)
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
        x_norm_bf16: torch.Tensor,
        qr_i8: torch.Tensor,
        qr_sc: torch.Tensor,
        latent: torch.Tensor | None,
        start_pos: int,
        offset: int,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x_norm_bf16.size()
        ratio = idx_mod.compress_ratio
        rd = idx_mod.rope_head_dim
        end_pos = start_pos + seqlen
        dev = x_norm_bf16.device
        with torch.cuda.device(dev):
            if idx_mod.owns_k and latent is not None:
                assert idx_mod.wk_w is not None and idx_mod.k_norm_w is not None and idx_mod.k_cache is not None
                freqs = (
                    freqs_cis[: seqlen - seqlen % ratio : ratio]
                    if start_pos == 0
                    else freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
                )
                k = _rms_norm(F.linear(latent, idx_mod.wk_w), idx_mod.k_norm_w, self.cfg.norm_eps)
                _apply_rotary_emb(k[..., -rd:], freqs)
                idx_mod.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
            if idx_mod.owns_k:
                self._shared_attn.index_k = idx_mod.k_cache

            q = self._mxfp8_i8_to_bf16(dev, qr_i8, qr_sc, idx_mod.wq_b_w, idx_mod.wq_b_s).view(
                bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim
            )
            _apply_rotary_emb(q[..., -rd:], freqs_cis[start_pos:end_pos])

            assert self._shared_attn.index_k is not None
            index_k_full = self._shared_attn.index_k
            if index_k_full.device != dev:
                index_k_full = index_k_full.to(device=dev, non_blocking=True)
                self._shared_attn.index_k = index_k_full
            index_k = index_k_full[:bsz, : end_pos // ratio]
            weights = F.linear(x_norm_bf16, idx_mod.weights_proj_w) * (
                idx_mod.softmax_scale * (idx_mod.n_heads ** -0.5)
            )
            index_score = torch.einsum("bshd,btd->bsht", q, index_k)
            index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)

            if start_pos == 0:
                compress_lens: torch.Tensor | int = (
                    torch.arange(1, seqlen + 1, device=dev) // ratio
                ).unsqueeze(-1)
                index_score.masked_fill_(
                    torch.arange(seqlen // ratio, device=dev) >= compress_lens, -torch.inf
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
                if cand.device != dev:
                    cand = cand.to(device=dev, non_blocking=True)
                    self._shared_attn.candidates = cand
                index_score = index_score.masked_fill(~cand, -torch.inf)

            topk = min(idx_mod.index_topk, end_pos // ratio)
            idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            return torch.where(idxs < compress_lens, idxs + offset, -1).int()

    def _run_attention(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        x_pre_bf16: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        bsz, seqlen, _ = x_pre_bf16.size()
        m_tok = bsz * seqlen
        rd = cfg.rope_head_dim
        win = cfg.window_size
        freqs_cis = lw.freqs_cis[start_pos : start_pos + seqlen]
        dev = lw.device
        ks = self._kernels[dev]

        with torch.cuda.device(dev):
            # INT8-wire path: attn_norm -> wq_a (i8->i8) -> q_norm (4x_i8 SWAR) -> wq_b (i8->bf16).
            qr_pre_i8, qr_pre_sc = self._mxfp8_i8_to_i8(dev, x_i8, x_sc, lw.wq_a_w, lw.wq_a_s)
            qr_i8, qr_sc = self._swar_rmsnorm_i8_q(dev, qr_pre_i8, qr_pre_sc, lw.q_norm_w)
            q = self._mxfp8_i8_to_bf16(dev, qr_i8, qr_sc, lw.wq_b_w, lw.wq_b_s).view(
                bsz, seqlen, cfg.n_heads, cfg.head_dim
            )
            _apply_rotary_emb(q[..., -rd:], freqs_cis)

            # Sliding-window KV: wkv (i8->bf16) -> kv_norm -> RoPE.
            kv_pre = self._mxfp8_i8_to_bf16(dev, x_i8, x_sc, lw.wkv_w, lw.wkv_s).view(
                bsz, seqlen, cfg.head_dim
            )
            kv = _rms_norm(kv_pre, lw.kv_norm_w, cfg.norm_eps)
            _apply_rotary_emb(kv[..., -rd:], freqs_cis)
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
            topk_idxs = _get_window_topk_idxs(win, bsz, seqlen, start_pos, dev)

            # Optional compressed KV + Indexer (BF16 sensitivity-floor compressor/weights_proj).
            if lw.compress_ratio > 0:
                ratio = lw.compress_ratio
                compress_len = (start_pos + seqlen) // ratio
                offset = int(window_kv.size(1))
                x_norm_bf16 = (
                    _rms_norm(x_pre_bf16, lw.attn_norm_w, cfg.norm_eps)
                    if (lw.is_kv_source or (lw.is_index_source and compress_len > 0))
                    else None
                )
                latent: torch.Tensor | None = None
                if lw.is_kv_source:
                    assert lw.compressor is not None and lw.compress_kv_cache is not None and x_norm_bf16 is not None
                    latent = self._run_compressor(lw.compressor, x_norm_bf16, start_pos)
                    self._shared_attn.compress_kv = lw.compress_kv_cache

                if lw.is_index_source:
                    if compress_len == 0:
                        compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=dev)
                    else:
                        assert lw.indexer is not None and x_norm_bf16 is not None
                        compress_idxs = self._run_indexer(
                            lw.indexer,
                            lw.freqs_cis,
                            x_norm_bf16,
                            qr_i8,
                            qr_sc,
                            latent,
                            start_pos,
                            offset,
                        )
                    self._shared_attn.topk_idxs = compress_idxs
                else:
                    assert self._shared_attn.topk_idxs is not None
                    compress_idxs = self._shared_attn.topk_idxs
                    if compress_idxs.device != dev:
                        compress_idxs = compress_idxs.to(device=dev, non_blocking=True)
                        self._shared_attn.topk_idxs = compress_idxs

                if latent is not None:
                    assert lw.compress_kv_cache is not None
                    c_freqs = (
                        lw.freqs_cis[: seqlen - seqlen % ratio : ratio]
                        if start_pos == 0
                        else lw.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
                    )
                    _apply_rotary_emb(latent[..., -rd:], c_freqs)
                    lw.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent

                assert self._shared_attn.compress_kv is not None
                comp_kv_full = self._shared_attn.compress_kv
                if comp_kv_full.device != dev:
                    comp_kv_full = comp_kv_full.to(device=dev, non_blocking=True)
                    self._shared_attn.compress_kv = comp_kv_full
                compress_kv = comp_kv_full[:bsz, :compress_len]
                kv_cat = torch.cat([window_kv, compress_kv], dim=1)
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
            else:
                kv_cat = window_kv

            o = self._sparse_attn_sm120(q, kv_cat, lw.attn_sink, topk_idxs, cfg.head_dim ** -0.5)
            _apply_rotary_emb(o[..., -rd:], freqs_cis, True)

            # Native grouped MXFP8 wo_a (groups=8, bf16->i8) -> wo_b (i8->bf16).
            o_grouped = o.contiguous().view(m_tok, cfg.o_groups, -1)
            oa_i8, oa_sc = run_sm120_mxfp8_gemm(
                ks.mxfp8_wo_a_bf16_to_i8,
                act_mode="bf16",
                out_mode="i8",
                a=o_grouped,
                w_fp8=lw.wo_a_w,
                w_scale=lw.wo_a_s,
                groups=cfg.o_groups,
                prng_seed=self._next_seed(),
                workspace=ks.workspace,
            )
            out_2d = self._mxfp8_i8_to_bf16(dev, oa_i8, oa_sc, lw.wo_b_w, lw.wo_b_s)
            return out_2d.view(bsz, seqlen, cfg.dim)

    def _run_shared_expert_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = lw.device
        with torch.cuda.device(dev):
            gate_q, gate_sc = self._mxfp8_i8_to_i8(dev, x_i8, x_sc, lw.shared_w1_w, lw.shared_w1_s)
            up_q, up_sc = self._mxfp8_i8_to_i8(dev, x_i8, x_sc, lw.shared_w3_w, lw.shared_w3_s)
            mid_q, mid_sc = self._swar_swiglu_i8(dev, gate_q, gate_sc, up_q, up_sc)
            return self._mxfp8_i8_to_i8(dev, mid_q, mid_sc, lw.shared_w2_w, lw.shared_w2_s)

    def _run_moe(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        x_pre_bf16: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        shape = x_pre_bf16.size()
        m_tok = int(x_i8.size(0))
        dev = lw.device
        ks = self._kernels[dev]

        with torch.cuda.device(dev):
            # Exact FP32 sensitivity-floor router gate (computed from x_pre_bf16, never dequantizing x_i8).
            gate_in = _rms_norm(x_pre_bf16, lw.ffn_norm_w, cfg.norm_eps).view(m_tok, cfg.dim).float()
            logits = F.linear(gate_in, lw.gate_w_f32)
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
            weights = (weights * cfg.route_scale).contiguous()

            # Zero-float-dequant INT8 wire slots for top-K routed experts + 1 shared expert.
            k_tot = cfg.n_activated_experts + 1
            moe_out_q = torch.zeros((m_tok, k_tot, cfg.dim), dtype=torch.int8, device=dev)
            moe_out_sc = torch.zeros((m_tok, k_tot), dtype=torch.float32, device=dev)
            moe_w = torch.empty((m_tok, k_tot), dtype=torch.float32, device=dev)
            moe_w[:, : cfg.n_activated_experts] = weights
            moe_w[:, cfg.n_activated_experts] = 1.0

            counts = torch.bincount(indices.flatten(), minlength=cfg.n_routed_experts).tolist()
            active_eids = [eid for eid, cnt in enumerate(counts) if cnt > 0]

            if active_eids:
                moe_cache = self.moe_caches[dev]
                compute_stream = torch.cuda.current_stream(dev)
                max_batch_experts = max(1, int(moe_cache.num_vram_slots))
                for c0 in range(0, len(active_eids), max_batch_experts):
                    batch_eids = active_eids[c0 : c0 + max_batch_experts]
                    views = moe_cache.get_experts(lw.layer_id, batch_eids, compute_stream=compute_stream)
                    if self.weight_mode == "mxfp4_native":
                        assert ks.mxfp4_i8_to_i8 is not None
                        k_fp4 = ks.mxfp4_i8_to_i8
                        for eid, view in zip(batch_eids, views):
                            assert isinstance(view, ExpertMxfp4Views)
                            tok_idx, top_slot = torch.where(indices == eid)
                            x_e_i8 = x_i8[tok_idx].contiguous()
                            x_e_sc = x_sc[tok_idx].contiguous()
                            gate_q, gate_sc = run_sm120_mxfp4_gemm(
                                k_fp4,
                                act_mode="i8",
                                out_mode="i8",
                                a=x_e_i8,
                                a_scale=x_e_sc,
                                w_fp4=view.w1_weight_fp4.view(torch.uint8),
                                w_scale=view.w1_scale.view(torch.uint8),
                                groups=1,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            up_q, up_sc = run_sm120_mxfp4_gemm(
                                k_fp4,
                                act_mode="i8",
                                out_mode="i8",
                                a=x_e_i8,
                                a_scale=x_e_sc,
                                w_fp4=view.w3_weight_fp4.view(torch.uint8),
                                w_scale=view.w3_scale.view(torch.uint8),
                                groups=1,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            mid_q, mid_sc = self._swar_swiglu_i8(dev, gate_q, gate_sc, up_q, up_sc)
                            out_q, out_sc = run_sm120_mxfp4_gemm(
                                k_fp4,
                                act_mode="i8",
                                out_mode="i8",
                                a=mid_q,
                                a_scale=mid_sc,
                                w_fp4=view.w2_weight_fp4.view(torch.uint8),
                                w_scale=view.w2_scale.view(torch.uint8),
                                groups=1,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            moe_out_q[tok_idx, top_slot] = out_q
                            moe_out_sc[tok_idx, top_slot] = out_sc
                    else:
                        assert ks.sub4_i8_to_i8 is not None
                        k_sub4 = ks.sub4_i8_to_i8
                        for eid, view in zip(batch_eids, views):
                            assert isinstance(view, ExpertSub4Views)
                            tok_idx, top_slot = torch.where(indices == eid)
                            x_e_i8 = x_i8[tok_idx].contiguous()
                            x_e_sc = x_sc[tok_idx].contiguous()
                            gate_q, gate_sc = run_sm120_sub4_i8_gemm(
                                k_sub4,
                                out_mode="i8",
                                a_i8=x_e_i8,
                                a_row_scale=x_e_sc,
                                streams=view.w1_streams,
                                n_dim=cfg.moe_inter_dim,
                                k_dim=cfg.dim,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            up_q, up_sc = run_sm120_sub4_i8_gemm(
                                k_sub4,
                                out_mode="i8",
                                a_i8=x_e_i8,
                                a_row_scale=x_e_sc,
                                streams=view.w3_streams,
                                n_dim=cfg.moe_inter_dim,
                                k_dim=cfg.dim,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            mid_q, mid_sc = self._swar_swiglu_i8(dev, gate_q, gate_sc, up_q, up_sc)
                            out_q, out_sc = run_sm120_sub4_i8_gemm(
                                k_sub4,
                                out_mode="i8",
                                a_i8=mid_q,
                                a_row_scale=mid_sc,
                                streams=view.w2_streams,
                                n_dim=cfg.dim,
                                k_dim=cfg.moe_inter_dim,
                                prng_seed=self._next_seed(),
                                workspace=ks.workspace,
                            )
                            moe_out_q[tok_idx, top_slot] = out_q
                            moe_out_sc[tok_idx, top_slot] = out_sc
                    moe_cache.mark_compute_submitted(compute_stream)

            # Shared expert on INT8 wire -> slot cfg.n_activated_experts.
            sh_q, sh_sc = self._run_shared_expert_i8(lw, x_i8, x_sc)
            moe_out_q[:, cfg.n_activated_experts] = sh_q
            moe_out_sc[:, cfg.n_activated_experts] = sh_sc

            # Single-pass 4x_i8 SWAR weighted combination directly to mHC boundary.
            y_bf16 = self._swar_weighted_sum_k_bf16(dev, moe_out_q, moe_out_sc, moe_w)
            return y_bf16.view(shape)

    def run_layer(
        self,
        layer_id: int,
        h: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        engram_handle: EngramSafetensors1214PrefetchHandle | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute a single DeepSeek-V4.1-Flash-1214 block (plus mxfp8_raw Engram on layers 1 & 14)."""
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
                    lookup_raw = engram_handle.materialize_layer(
                        layer_id, compute_stream=torch.cuda.current_stream(engram_dev)
                    )
                    if not (isinstance(lookup_raw, tuple) and len(lookup_raw) == 2):
                        raise RuntimeError(
                            f"Expected Engram output_mode='mxfp8_raw' (weight_u8, scale_u8) tuple, "
                            f"got {type(lookup_raw).__name__}"
                        )
                    h = self._run_engram(lw, h, lookup_raw[0], lookup_raw[1])

                # Attention sub-block (4x_i8 SWAR attn_norm -> INT8 wire -> native SM 120 MXFP8 & sparse_attn)
                residual = h
                attn_pre, attn_post, attn_comb = self._hc_mixes(
                    h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base
                )
                x_pre = self._hc_pre(h, pre_mix)
                x_i8, x_sc = self._swar_rmsnorm_bf16_to_i8(lw.device, x_pre, lw.attn_norm_w)
                x_attn = self._run_attention(lw, x_i8, x_sc, x_pre, start_pos)
                h = self._hc_post(x_attn, residual, attn_post, attn_comb)

                # FFN (MoE) sub-block (4x_i8 SWAR ffn_norm -> INT8 wire -> SWAR SwiGLU -> SWAR weighted_sum_k)
                residual = h
                ffn_pre, ffn_post, ffn_comb = self._hc_mixes(
                    h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base
                )
                x_pre = self._hc_pre(h, attn_pre)
                x_i8, x_sc = self._swar_rmsnorm_bf16_to_i8(lw.device, x_pre, lw.ffn_norm_w)
                x_moe = self._run_moe(lw, x_i8, x_sc, x_pre)
                h = self._hc_post(x_moe, residual, ffn_post, ffn_comb)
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

    def _sample_next_token(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Greedy argmax for temperature == 0.0; 4x_i8 SWAR Gumbel-Max for temperature > 0.0."""
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if temperature == 0.0:
            return logits.argmax(dim=-1)
        dev = logits.device
        logits_2d = logits.view(-1, int(logits.size(-1)))
        rows, vocab_size = int(logits_2d.size(0)), int(logits_2d.size(1))
        row_sc = (logits_2d.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).contiguous()
        logits_i8 = (logits_2d / row_sc.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
        out_ids = torch.empty((rows,), dtype=torch.int32, device=dev)
        ks = self._kernels[dev]
        with torch.cuda.device(dev):
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            ks.swar_gumbel_max.launch(
                (rows, 1, 1),
                [
                    logits_i8.data_ptr(),
                    row_sc.data_ptr(),
                    out_ids.data_ptr(),
                    rows,
                    vocab_size,
                    float(temperature),
                    DEFAULT_GUMBEL_WINDOW,
                    self._next_seed(),
                ],
                stream=stream_ptr,
            )
        return out_ids.to(torch.long)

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
            t_pre0 = time.perf_counter()
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
            logits = self.forward_step(prompt_tensor, start_pos=0)
            next_tok = int(self._sample_next_token(logits, temperature).item())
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
                    next_tok = int(self._sample_next_token(logits, temperature).item())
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

        audit_summary = {
            **self.zero_float_dequant_audit,
            "tilelang_imported": any(
                mod == "tilelang" or mod.startswith("tilelang.") for mod in sys.modules
            ),
        }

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
            "zero_float_dequant_audit": audit_summary,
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
        "output_mode": "mxfp8_raw",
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
    print("DeepSeek-V4.1-Flash-1214 SM 120 Zero-Float-Dequant Run Summary")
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
    za = result.get("zero_float_dequant_audit")
    if za is not None:
        print(
            "Zero-Dequant  : "
            f"tilelang_imported={str(za['tilelang_imported']).lower()}, "
            f"engram_output_mode={za['engram_output_mode']!r}, "
            f"wo_a_mxfp8_native={str(za['wo_a_mxfp8_native']).lower()}, "
            f"kernels_audited={za['kernels_audited']}, "
            f"total_i2f_ptx={za['total_i2f_ptx']}, "
            f"total_f2i_ptx={za['total_f2i_ptx']}, "
            f"total_f32_to_bf16_on_i8_wire={za['total_f32_to_bf16_on_i8_wire']}"
        )
    eg = result["engram_stats"]
    if eg is not None:
        print(
            f"Engram ({eg['io_backend']}, {eg['output_mode']}): dram_hit_rate={eg['dram_hit_rate']:.4f} "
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
        description="Run end-to-end 40-layer DeepSeek-V4.1-Flash-1214 zero-float-dequant generation on CUDA SM 120."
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
