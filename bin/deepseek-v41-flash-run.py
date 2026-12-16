#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end 40-layer DeepSeek-V4.1-Flash-1214 100% zero-float-dequant runner for CUDA SM 120.

Executes the full 40-layer DeepSeek-V4.1-Flash-1214 checkpoint directly from
``/mnt/data/DeepSeek-V4.1-Flash-1214`` across 1 or 2 RTX 5090 (SM 120) GPUs on our
compiled zero-float-dequant SM 120 stack (ZERO PyTorch ``F.linear``, ZERO ``_rms_norm``,
ZERO ``view_as_complex`` RoPE, ZERO BF16 activation tensors in the 40-layer decode loop!):
- Boundary #1: ``Q1.14`` fixed-point RoPE + fused ``NVFP4`` KV norm/RoPE/quant
  (``run_sm120_kv_norm_rope_nvfp4``) + ``INT8`` ``Q`` RoPE (``run_sm120_q_rope_i8``) +
  ``INT8`` ``Q`` NVFP4 sparse attention with fused ``Q1.14`` inverse RoPE
  (``run_sm120_nvfp4_sparse_attn_i8(q_is_i8=True, rope_is_q14=True)``) -> grouped ``wo_a`` -> ``wo_b``.
- Boundary #2: Block-64 ``INT8`` + ``UE8M0`` residual stream ``(h_q, h_s)`` across all 40 layers
  from pre-quantized ``embed`` (``run_sm120_quant_blk64_i8``, halving embed VRAM) through
  fused ``run_sm120_hc_mix_pre_norm`` and in-place ``run_sm120_hc_post_blk64_i8``.
- Boundary #3 & Speedup #1: Split-K decode GEMV (``bm=16``) + dyadic ``UE8M0`` 4xi8 epilogue +
  fused shared expert ``run_sm120_moe_fused_w13_swiglu(weight_kind="mxfp8", w_scale_row_block=32)`` +
  2-launch zero-CPU-sync Grouped Indirect MoE (``run_sm120_moe_grouped_w13_swiglu`` +
  ``run_sm120_moe_grouped_w2_reduce(out_mode="i8", shared_i8=...)``).
- Boundary #4: Compiled ``INT8`` MoE Router (``run_sm120_moe_router_i8``), Engram QK-gate
  (``mxfp8_raw -> i8`` + ``run_sm120_engram_qk_gate_blk64_i8``), KV Compressor
  (``run_sm120_compressor_i8``), Sparse Indexer (``run_sm120_indexer_i8``), and
  per-channel ``INT8`` ``lm_head`` (``run_sm120_i8_perchannel_gemm(..., out_mode="i32")``) ->
  ``run_sm120_gumbel_max_i32``.
- Speedups #2 & #3: Flat AOT Sub-4 zero-quant loading (``--aot-cache-dir``), VRAM+DDR5 bulk
  preloading (``--preload-experts``), async next-layer H2D prefetch, ``--cuda-graph`` decode
  capture, ``--profile-breakdown``, and VRAM-resident Sub-4 zero-BF16 ``--dspark``.

This CLI lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any, Iterator, Literal, Sequence

_BIN_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BIN_DIR.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))
if str(_BIN_DIR) not in sys.path:
    sys.path.insert(0, str(_BIN_DIR))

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
from mesh_compiler.sm120_compiler_passes import (
    FusedEpilogueGemm,
    FusedHorizontalGemm,
    FusionPassResult,
    run_sm120_fusion_pass,
)
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    Sm120JitKernelSource,
    emit_sm120_compressor_i8_cuda,
    emit_sm120_engram_qk_gate_blk64_i8_cuda,
    emit_sm120_gumbel_max_i32_cuda,
    emit_sm120_hc_mix_pre_norm_cuda,
    emit_sm120_hc_post_blk64_i8_cuda,
    emit_sm120_hc_sinkhorn_cuda,
    emit_sm120_indexer_i8_cuda,
    emit_sm120_kv_norm_rope_nvfp4_cuda,
    emit_sm120_kv_quant_nvfp4_cuda,
    emit_sm120_moe_router_i8_cuda,
    emit_sm120_nvfp4_sparse_attn_cuda,
    emit_sm120_q_rope_i8_cuda,
    emit_sm120_quant_blk64_i8_cuda,
    emit_sm120_sparse_attn_cuda,
    emit_sm120_swar_i8_gumbel_max_wire_cuda,
    emit_sm120_swar_i8_rmsnorm_wire_cuda,
    emit_sm120_swar_i8_swiglu_wire_cuda,
    emit_sm120_swar_i8_weighted_sum_k_cuda,
    emit_sm120_swar_rmsnorm_blk64_cuda,
    get_default_sm120_jit_cache,
    precompute_rope_q14_tables,
    quantize_per_channel_i8,
    run_sm120_compressor_i8,
    run_sm120_engram_qk_gate_blk64_i8,
    run_sm120_gumbel_max_i32,
    run_sm120_hc_mix_pre_norm,
    run_sm120_hc_post_blk64_i8,
    run_sm120_indexer_i8,
    run_sm120_kv_norm_rope_nvfp4,
    run_sm120_moe_router_i8,
    run_sm120_nvfp4_sparse_attn_i8,
    run_sm120_q_rope_i8,
    run_sm120_quant_blk64_i8,
    run_sm120_swar_rmsnorm_blk64,
)
from mesh_compiler.sm120_moe_offload import (
    DEFAULT_SALIENCE_CLAMP,
    DEFAULT_SALIENCE_POWER,
    DEFAULT_SALIENCE_W2_MODE,
    DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
    Fwht64BasisKind,
    GpuMoESlabInfo,
    Safetensors1214MoECache,
    Safetensors1214MoECacheStats,
    SalienceW2ModeKind,
    _VALID_FWHT64_BASES,
    _VALID_SALIENCE_W2_MODES,
    extract_codec_fwht64_mask,
    normalize_fwht64_basis,
    normalize_salience_w2_mode,
    parse_salience_clamp,
    require_sm120_cuda,
)
import mesh_compiler.sm120_tc_jit as _sm120_tc_jit_mod
from mesh_compiler.sm120_tc_jit import (
    Sm120WireGemmWorkspace,
    audit_sm120_ptx_zero_dequant,
    emit_sm120_i8_perchannel_gemm_cuda,
    emit_sm120_moe_fused_w13_swiglu_cuda,
    emit_sm120_moe_grouped_w13_swiglu_cuda,
    emit_sm120_moe_grouped_w2_reduce_cuda,
    emit_sm120_mxfp4_gemm_cuda,
    emit_sm120_mxfp8_gemm_cuda,
    emit_sm120_sub4_i8_gemm_cuda,
    run_sm120_i8_perchannel_gemm,
    run_sm120_moe_fused_w13_swiglu,
    run_sm120_moe_grouped_w13_swiglu,
    run_sm120_moe_grouped_w2_reduce,
    run_sm120_mxfp8_gemm,
)
from mesh_compiler.tile_morphism_ir import (
    WireFormat,
    WireOpKind,
    WireOpNode,
)

WeightMode = Literal["mxfp4_native", "sm120_sub4"]
MoEIoBackend = Literal["io_uring", "pread"]
KvCacheMode = Literal["nvfp4", "bf16"]
Sub4CodecName = Literal[
    "lut3b",
    "lut2b",
    "trit5_mr2x2",
    "swar_tans_mr2x2",
    "trit5_sparse_outlier",
    "lut2b_sparse_outlier",
    "bitplane_ternary_sparse_outlier",
    "bitplane_ternary",
    "tq1_0_sparse_outlier",
    "tq1_0",
]
Layer0Mode = Literal["mxfp4_native", "lut3b", "same"]

_PHASE3_ROTATED_CODECS: frozenset[str] = frozenset(
    {
        "trit5_mr2x2",
        "swar_tans_mr2x2",
        "trit5_sparse_outlier",
        "lut2b_sparse_outlier",
        "bitplane_ternary_sparse_outlier",
        "bitplane_ternary",
        "tq1_0_sparse_outlier",
        "tq1_0",
    }
)
_ALL_SUB4_CODECS: tuple[str, ...] = (
    "lut3b",
    "lut2b",
    "trit5_mr2x2",
    "swar_tans_mr2x2",
    "trit5_sparse_outlier",
    "lut2b_sparse_outlier",
    "bitplane_ternary_sparse_outlier",
    "bitplane_ternary",
    "tq1_0_sparse_outlier",
    "tq1_0",
)

_EMIT_MXFP8_PARAMS = inspect.signature(emit_sm120_mxfp8_gemm_cuda).parameters
_RUN_MXFP8_PARAMS = inspect.signature(run_sm120_mxfp8_gemm).parameters
_EMIT_FUSED_W13_PARAMS = inspect.signature(emit_sm120_moe_fused_w13_swiglu_cuda).parameters
_RUN_FUSED_W13_PARAMS = inspect.signature(run_sm120_moe_fused_w13_swiglu).parameters
_EMIT_GROUPED_W13_PARAMS = inspect.signature(emit_sm120_moe_grouped_w13_swiglu_cuda).parameters
_RUN_GROUPED_W13_PARAMS = inspect.signature(run_sm120_moe_grouped_w13_swiglu).parameters
_EMIT_GROUPED_W2_PARAMS = inspect.signature(emit_sm120_moe_grouped_w2_reduce_cuda).parameters
_RUN_GROUPED_W2_PARAMS = inspect.signature(run_sm120_moe_grouped_w2_reduce).parameters

_TC_MXFP8_HAS_BLK64: bool = (
    "blk64_i8" in str(_EMIT_MXFP8_PARAMS.get("out_mode", ""))
    and "blk64_i8" in str(_EMIT_MXFP8_PARAMS.get("act_mode", ""))
)
_TC_MOE_HAS_BLK64: bool = (
    "blk64_i8" in str(_EMIT_GROUPED_W13_PARAMS.get("out_mode", ""))
    and "blk64_i8" in str(_EMIT_GROUPED_W13_PARAMS.get("act_mode", ""))
    and "blk64_i8" in str(_EMIT_GROUPED_W2_PARAMS.get("act_mode", ""))
    and "blk64_i8" in str(_EMIT_GROUPED_W2_PARAMS.get("out_mode", ""))
)
_TC_FUSED_W13_HAS_BLK64: bool = (
    "blk64_i8" in str(_EMIT_FUSED_W13_PARAMS.get("act_mode", ""))
    and "blk64_i8" in str(_EMIT_FUSED_W13_PARAMS.get("out_mode", ""))
)
_TC_MXFP8_HAS_EPILOGUE: bool = "epilogue" in _EMIT_MXFP8_PARAMS and "epilogue" in _RUN_MXFP8_PARAMS
_TC_W2_HAS_EPILOGUE: bool = "epilogue" in _EMIT_GROUPED_W2_PARAMS and "epilogue" in _RUN_GROUPED_W2_PARAMS
_TC_MXFP8_HAS_TMA_WS: bool = "use_tma_ws" in _EMIT_MXFP8_PARAMS
_TC_SUB4_HAS_TMA_WS: bool = (
    "use_tma_ws" in _EMIT_GROUPED_W13_PARAMS and "use_tma_ws" in _EMIT_GROUPED_W2_PARAMS
)
_TC_FUSED_W13_HAS_TMA_WS: bool = "use_tma_ws" in _EMIT_FUSED_W13_PARAMS
_TC_HAS_FUSED_DUAL_GEMM: bool = (
    hasattr(_sm120_tc_jit_mod, "emit_sm120_mxfp8_fused_dual_gemm_cuda")
    and hasattr(_sm120_tc_jit_mod, "run_sm120_mxfp8_fused_dual_gemm")
)

FP8_BLOCK_SIZE = 32
NVFP4_SCALE_BLOCK = 16
HEAD_LOGITS_VOCAB_CHUNK = 16384
DEFAULT_GUMBEL_WINDOW = 16.0
Q15_16_INV_SCALE = 1.0 / 65536.0
_QUANT_CHUNK_ROWS = 16384

_RE_PTX_I2F = re.compile(rb"\bcvt\.r[nzmp]\.f(?:16|32|64)\.[su](?:8|16|32|64)\b")
_RE_PTX_F2I = re.compile(rb"\bcvt\.r[nzmp]i\.[su](?:8|16|32|64)\.f(?:16|32|64)\b")
_RE_PTX_F32_TO_BF16 = re.compile(rb"\bcvt\.rn\.bf16\.f32\b")

_PROFILE_PHASES: tuple[str, ...] = (
    "hc_norm",
    "engram",
    "attn",
    "router",
    "moe_shared",
    "moe_miss",
    "moe_routed",
    "lm_head",
    "dspark_draft",
    "dspark_verify",
)


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


class _DecodeProfiler:
    """Low-overhead CUDA-event breakdown profiler for ``--profile-breakdown``."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.totals_ms: dict[str, float] = {k: 0.0 for k in _PROFILE_PHASES}
        self._pending: list[tuple[str, int, torch.cuda.Event, torch.cuda.Event]] = []
        self._free_events: dict[int, list[torch.cuda.Event]] = {}
        self._active: bool = False

    def reset(self) -> None:
        self.flush()
        for k in self.totals_ms:
            self.totals_ms[k] = 0.0

    def set_active(self, active: bool) -> None:
        self._active = bool(active and self.enabled)

    def _acquire(self, dev_idx: int) -> torch.cuda.Event:
        bucket = self._free_events.get(dev_idx)
        if bucket:
            return bucket.pop()
        return torch.cuda.Event(enable_timing=True)

    @contextmanager
    def phase(self, name: str, device: torch.device | None = None) -> Iterator[None]:
        if not self._active:
            yield
            return
        if device is None:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self.totals_ms[name] += (time.perf_counter() - t0) * 1000.0
            return
        dev_idx = 0 if device.index is None else int(device.index)
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                yield
                return
            stream = torch.cuda.current_stream(device)
            ev0 = self._acquire(dev_idx)
            ev1 = self._acquire(dev_idx)
            ev0.record(stream)
            try:
                yield
            finally:
                ev1.record(stream)
                self._pending.append((name, dev_idx, ev0, ev1))

    def add_host_ms(self, name: str, ms: float) -> None:
        if self._active:
            self.totals_ms[name] += float(ms)

    def flush(self) -> None:
        if not self._pending:
            return
        for name, dev_idx, ev0, ev1 in self._pending:
            ev1.synchronize()
            self.totals_ms[name] += float(ev0.elapsed_time(ev1))
            bucket = self._free_events.setdefault(dev_idx, [])
            bucket.append(ev0)
            bucket.append(ev1)
        self._pending.clear()

    def report(self, n_tokens: int) -> dict[str, Any]:
        self.flush()
        denom = max(1, int(n_tokens))
        per_tok = {k: round(v / denom, 3) for k, v in self.totals_ms.items()}
        totals = {k: round(v, 2) for k, v in self.totals_ms.items()}
        return {
            "tokens": int(n_tokens),
            "ms_per_tok": per_tok,
            "total_ms": totals,
            "sum_ms_per_tok": round(sum(self.totals_ms.values()) / denom, 3),
        }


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
    dspark_target_layer_ids: tuple[int, ...]
    dspark_block_size: int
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
        dspark_layers = tuple(int(v) for v in tc.get("dspark_target_layer_ids", (37, 38, 39)))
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
            dspark_target_layer_ids=dspark_layers,
            dspark_block_size=int(tc.get("dspark_block_size", 5)),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 2)),
        )


def _get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact sliding-window KV indices for prefill, 1-token decode, and multi-token verify."""
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    elif seqlen == 1:
        oldest = start_pos % window_size + 1
        idxs = torch.cat(
            [
                torch.arange(oldest, window_size, device=device),
                torch.arange(oldest, device=device),
            ]
        )
        idxs = torch.where(idxs > start_pos, -1, idxs).unsqueeze(0)
    else:
        base_len = min(start_pos, window_size)
        total_len = base_len + seqlen
        width = min(total_len, window_size)
        end = base_len + torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(width, device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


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
            int(compiler_audit.get("i2f_ptx", compiler_audit.get("i2f_count", compiler_audit.get("i2f", 0)))),
        )
        f2i_ptx = max(
            f2i_ptx,
            int(compiler_audit.get("f2i_ptx", compiler_audit.get("f2i_count", compiler_audit.get("f2i", 0)))),
        )
        if is_i8_wire:
            bf16_ptx = max(
                bf16_ptx,
                int(compiler_audit.get("bf16_cvt_ptx", 0)),
                int(compiler_audit.get("f32_to_bf16_rn_src", 0)),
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


def _quantize_2d_table_blk64(
    weight: torch.Tensor,
    compiled: Sm120CompiledKernel,
    *,
    prng_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = int(weight.size(0)), int(weight.size(1))
    dev = weight.device
    out_q = torch.empty((rows, dim), dtype=torch.int8, device=dev)
    out_s = torch.empty((rows, dim // 64), dtype=torch.uint8, device=dev)
    with torch.cuda.device(dev):
        for r0 in range(0, rows, _QUANT_CHUNK_ROWS):
            r1 = min(rows, r0 + _QUANT_CHUNK_ROWS)
            run_sm120_quant_blk64_i8(
                weight[r0:r1],
                prng_seed=prng_seed,
                out_q=out_q[r0:r1],
                out_s=out_s[r0:r1],
                compiled=compiled,
            )
    return out_q, out_s


def _quantize_2d_table_perchannel_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = int(weight.size(0)), int(weight.size(1))
    dev = weight.device
    w_i8 = torch.empty((rows, dim), dtype=torch.int8, device=dev)
    w_sc = torch.empty((rows,), dtype=torch.float32, device=dev)
    with torch.cuda.device(dev):
        for r0 in range(0, rows, _QUANT_CHUNK_ROWS):
            r1 = min(rows, r0 + _QUANT_CHUNK_ROWS)
            q_c, s_c = quantize_per_channel_i8(weight[r0:r1])
            w_i8[r0:r1].copy_(q_c)
            w_sc[r0:r1].copy_(s_c)
    return w_i8, w_sc


class _Nvfp4AttnWorkspace:
    """Self-resetting per-device scratchpad for ``emit_sm120_nvfp4_sparse_attn_cuda(out_mode='i8')``."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._max_rows: int = 0
        self._row_width: int = 0
        self.tmp_f32: torch.Tensor | None = None
        self.tmp_amax_u32: torch.Tensor | None = None
        self.tmp_done: torch.Tensor | None = None

    def ensure(self, rows: int, row_width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self.tmp_f32 is None
            or self.tmp_amax_u32 is None
            or self.tmp_done is None
            or rows > self._max_rows
            or row_width > self._row_width
        ):
            self._max_rows = max(rows, self._max_rows, 16)
            self._row_width = max(row_width, self._row_width)
            with torch.cuda.device(self.device):
                self.tmp_f32 = torch.empty((self._max_rows, self._row_width), dtype=torch.float32, device=self.device)
                self.tmp_amax_u32 = torch.zeros((self._max_rows,), dtype=torch.int32, device=self.device)
                self.tmp_done = torch.zeros((self._max_rows,), dtype=torch.int32, device=self.device)
        return self.tmp_f32, self.tmp_amax_u32, self.tmp_done


@dataclass
class _Nvfp4KvCache:
    """Packed NVFP4 KV cache (``E2M1x2`` + ``UE4M3``/16 + per-row ``gscale``)."""

    fp4: torch.Tensor  # [B, L, D // 2] uint8
    sf: torch.Tensor  # [B, L, D // 16] uint8
    gscale: torch.Tensor  # [B, L] float32

    @property
    def device(self) -> torch.device:
        return self.fp4.device

    @property
    def seq_len(self) -> int:
        return int(self.fp4.size(1))

    def zero_(self) -> None:
        self.fp4.zero_()
        self.sf.zero_()
        self.gscale.zero_()

    def slice_batch_len(self, bsz: int, length: int) -> _Nvfp4KvCache:
        return _Nvfp4KvCache(
            fp4=self.fp4[:bsz, :length],
            sf=self.sf[:bsz, :length],
            gscale=self.gscale[:bsz, :length],
        )

    def to_device(self, dev: torch.device) -> _Nvfp4KvCache:
        if self.device == dev:
            return self
        return _Nvfp4KvCache(
            fp4=self.fp4.to(device=dev, non_blocking=True),
            sf=self.sf.to(device=dev, non_blocking=True),
            gscale=self.gscale.to(device=dev, non_blocking=True),
        )

    @staticmethod
    def cat_seq(parts: Sequence[_Nvfp4KvCache]) -> _Nvfp4KvCache:
        return _Nvfp4KvCache(
            fp4=torch.cat([p.fp4 for p in parts], dim=1).contiguous(),
            sf=torch.cat([p.sf for p in parts], dim=1).contiguous(),
            gscale=torch.cat([p.gscale for p in parts], dim=1).contiguous(),
        )


@dataclass
class _SpecVerifySnapshot:
    """Exact pre-verify snapshot of ring-buffer slots & compressor states for O(1) rollback."""

    window_slots: dict[int, tuple[list[int], Any]]
    compressor_states: dict[int, list[tuple[torch.Tensor, torch.Tensor]]]


@dataclass
class _DeviceKernelSuite:
    """All compiled SM 120 zero-float-dequant kernels and workspaces for one RTX 5090 device."""

    device: torch.device
    workspace: Sm120WireGemmWorkspace
    attn_workspace: _Nvfp4AttnWorkspace
    # Tier-1 MXFP8 TC GEMMs (Split-K decode bm=16)
    mxfp8_i8_to_i8: Sm120CompiledKernel
    mxfp8_raw_to_i8: Sm120CompiledKernel
    mxfp8_wo_a_i8_to_i8: Sm120CompiledKernel
    # Fused shared expert & 2-launch Grouped Indirect MoE
    shared_w13_swiglu: Sm120CompiledKernel
    moe_grouped_w13_mxfp4: Sm120CompiledKernel | None
    moe_grouped_w2_mxfp4: Sm120CompiledKernel | None
    moe_grouped_w13_sub4: Sm120CompiledKernel | None
    moe_grouped_w2_sub4: Sm120CompiledKernel | None
    moe_grouped_w13_prot_sub4: Sm120CompiledKernel | None
    moe_grouped_w2_prot_sub4: Sm120CompiledKernel | None
    # Per-channel INT8 IMMA (lm_head i32, indexer wk i8)
    i8_pc_i32: Sm120CompiledKernel
    i8_pc_i8: Sm120CompiledKernel
    # Boundary #1/#2/#4 compiled wire kernels (0 I2F, 0 F2I, 0 BF16)
    quant_blk64_bf16: Sm120CompiledKernel
    hc_mix_pre_norm: Sm120CompiledKernel
    hc_post_blk64_i8: Sm120CompiledKernel
    swar_rmsnorm_i8_q: Sm120CompiledKernel
    swar_rmsnorm_i8_idx_k: Sm120CompiledKernel
    kv_norm_rope_nvfp4: Sm120CompiledKernel
    q_rope_i8_attn: Sm120CompiledKernel
    q_rope_i8_idx: Sm120CompiledKernel
    nvfp4_sparse_attn_i8: Sm120CompiledKernel
    moe_router_i8: Sm120CompiledKernel
    engram_qk_gate: Sm120CompiledKernel
    compressor_i8_by_ratio: dict[int, Sm120CompiledKernel]
    indexer_i8: Sm120CompiledKernel
    gumbel_max_i32: Sm120CompiledKernel
    # Reusable tiny GPU scratch buffers
    dst_slot_buf: torch.Tensor
    q16_scale_buf: torch.Tensor
    # Pass #1 blk64_i8 + Pass #3 fused kernels (compiled when enabled by fusion_plan / use_blk64_wires)
    mxfp8_blk64_to_blk64: Sm120CompiledKernel | None = None
    mxfp8_raw_to_blk64: Sm120CompiledKernel | None = None
    mxfp8_wo_a_i8_to_blk64: Sm120CompiledKernel | None = None
    fused_wq_a_wkv: Sm120CompiledKernel | None = None
    fused_wq_a_wkv_ep2: str = "none"
    fused_wkv_kvnorm: Sm120CompiledKernel | None = None
    fused_wq_b_qrope: Sm120CompiledKernel | None = None
    fused_wo_b_hc_post: Sm120CompiledKernel | None = None
    moe_grouped_w2_mxfp4_hc: Sm120CompiledKernel | None = None
    moe_grouped_w2_sub4_hc: Sm120CompiledKernel | None = None
    moe_grouped_w2_prot_sub4_hc: Sm120CompiledKernel | None = None
    hc_mix_pre_norm_blk64: Sm120CompiledKernel | None = None
    hc_post_blk64_from_blk64: Sm120CompiledKernel | None = None
    swar_rmsnorm_blk64_q: Sm120CompiledKernel | None = None
    kv_norm_rope_nvfp4_blk64: Sm120CompiledKernel | None = None
    q_rope_blk64_attn: Sm120CompiledKernel | None = None
    q_rope_blk64_idx: Sm120CompiledKernel | None = None
    moe_router_blk64: Sm120CompiledKernel | None = None
    engram_qk_gate_blk64: Sm120CompiledKernel | None = None
    compressor_blk64_by_ratio: dict[int, Sm120CompiledKernel] | None = None
    indexer_blk64: Sm120CompiledKernel | None = None
    # Legacy bf16-mode kernels (only compiled if kv_cache_mode="bf16")
    mxfp8_i8_to_bf16: Sm120CompiledKernel | None = None
    mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel | None = None
    sparse_attn_bf16: Sm120CompiledKernel | None = None


@dataclass
class _SharedAttentionState:
    compress_kv: _Nvfp4KvCache | None = None
    index_k_i8: torch.Tensor | None = None
    index_k_sc: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates_u8: torch.Tensor | None = None

    def reset(self) -> None:
        self.compress_kv = None
        self.index_k_i8 = None
        self.index_k_sc = None
        self.topk_idxs = None
        self.candidates_u8 = None


@dataclass
class _EngramLayerWeights:
    layer_id: int
    wkv_w: torch.Tensor  # [25600, 6144] uint8 (F8_E4M3)
    wkv_s: torch.Tensor  # [800, 192] uint8 (F8_E8M0)
    qk_weight_f32: torch.Tensor  # [4, 5120] float32


@dataclass
class _CompressorState:
    compress_ratio: int
    norm_w: torch.Tensor  # [512] bf16 raw pointer into compiled CUDA kernel
    wkv_i8: torch.Tensor  # [512, 5120] int8
    wkv_sc: torch.Tensor  # [512] float32
    wgate_i8: torch.Tensor | None  # [512, 5120] int8 if ratio > 1
    wgate_sc: torch.Tensor | None  # [512] float32 if ratio > 1
    x_i8_buf: torch.Tensor | None  # [B, ratio, 5120] int8 rolling token buffer
    x_sc_buf: torch.Tensor | None  # [B, ratio] float32 rolling scale buffer

    def reset_cache(self) -> None:
        if self.x_i8_buf is not None:
            self.x_i8_buf.zero_()
        if self.x_sc_buf is not None:
            self.x_sc_buf.zero_()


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
    wp_i8: torch.Tensor  # [32, 5120] int8
    wp_sc: torch.Tensor  # [32] float32
    wk_i8: torch.Tensor | None  # [128, 512] int8
    wk_sc: torch.Tensor | None  # [128] float32
    k_norm_w: torch.Tensor | None  # [128] bf16 raw pointer into compiled swar_rmsnorm
    k_cache_i8: torch.Tensor | None  # [B, max_seq_len // ratio, 128] int8
    k_cache_sc: torch.Tensor | None  # [B, max_seq_len // ratio] float32

    def reset_cache(self) -> None:
        if self.k_cache_i8 is not None:
            self.k_cache_i8.zero_()
        if self.k_cache_sc is not None:
            self.k_cache_sc.zero_()


@dataclass
class _LayerWeightsAndCache:
    layer_id: int
    device: torch.device
    compress_ratio: int
    is_kv_source: bool
    is_index_source: bool
    # Norms (raw bf16 weights read only inside compiled SM 120 CUDA kernels)
    attn_norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    kv_norm_w: torch.Tensor
    # mHC (pre-quantized INT8 hc_fn + F32 base/scale)
    hc_attn_fn_q: torch.Tensor
    hc_attn_fn_sc: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn_q: torch.Tensor
    hc_ffn_fn_sc: torch.Tensor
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
    wo_a_w: torch.Tensor  # [8, 1024, 4096] uint8
    wo_a_s: torch.Tensor  # [8, 32, 128] uint8
    wo_b_w: torch.Tensor
    wo_b_s: torch.Tensor
    # MoE router (pre-quantized INT8 + F32 bias) & shared expert (MXFP8)
    gate_w_i8: torch.Tensor  # [384, 5120] int8
    gate_w_sc: torch.Tensor  # [384] f32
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
    # KV caches (NVFP4 packed)
    window_kv_cache: _Nvfp4KvCache
    compress_kv_cache: _Nvfp4KvCache | None
    rope_cos_i16: torch.Tensor  # [max_seq_len, 32] int16
    rope_sin_i16: torch.Tensor  # [max_seq_len, 32] int16

    def reset_cache(self) -> None:
        self.window_kv_cache.zero_()
        if self.compress_kv_cache is not None:
            self.compress_kv_cache.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.indexer is not None:
            self.indexer.reset_cache()


@dataclass
class _LayerCudaGraphEntry:
    """Captured steady-state ``M=1`` decode CUDA Graph for one ``compress_ratio=0`` layer."""

    layer_id: int
    full_layer: bool  # True if MoE was also captured (all-VRAM-resident); False if Attn+mHC+Router+Shared only
    graph: torch.cuda.CUDAGraph
    h_q_in: torch.Tensor  # [1, 1, 4, 5120] int8
    h_s_in: torch.Tensor  # [1, 1, 4, 80] uint8
    pre_in: torch.Tensor  # [1, 1, 4] f32
    cos_in: torch.Tensor  # [1, 32] int16
    sin_in: torch.Tensor  # [1, 32] int16
    slot_in: torch.Tensor  # [1] int32
    topk_idxs_in: torch.Tensor  # [1, 1, win] int32
    # Outputs when full_layer=True: h_q_in, h_s_in updated in place + ffn_pre_out
    ffn_pre_out: torch.Tensor  # [1, 1, 4] f32
    # Extra outputs when full_layer=False (so host can run ensure_experts_for_gpu_routing + grouped MoE + hc_post):
    ffn_post_out: torch.Tensor | None = None
    ffn_comb_out: torch.Tensor | None = None
    x_ffn_i8_out: torch.Tensor | None = None
    x_ffn_sc_out: torch.Tensor | None = None
    router_idx_out: torch.Tensor | None = None
    router_wt_out: torch.Tensor | None = None
    shared_i8_out: torch.Tensor | None = None
    shared_sc_out: torch.Tensor | None = None


@dataclass
class _HeadCudaGraphEntry:
    """Captured steady-state ``M=1`` final norm + INT8 ``lm_head`` CUDA Graph."""

    graph: torch.cuda.CUDAGraph
    h_q_in: torch.Tensor  # [1, 1, 4, 5120] int8
    h_s_in: torch.Tensor  # [1, 1, 4, 80] uint8
    pre_in: torch.Tensor  # [1, 1, 4] f32
    logits_i32_out: torch.Tensor  # [1, vocab] int32


@dataclass
class _FfnCudaGraphEntry:
    """Captured steady-state ``M=1`` FFN sub-block CUDA Graph (all layers 1..39)."""

    layer_id: int
    full_ffn: bool
    graph: torch.cuda.CUDAGraph
    h_q_in: torch.Tensor  # [1, 1, 4, 5120] int8
    h_s_in: torch.Tensor  # [1, 1, 4, 80] uint8
    pre_in: torch.Tensor  # [1, 1, 4] f32
    ffn_pre_out: torch.Tensor  # [1, 1, 4] f32
    ffn_post_out: torch.Tensor | None = None
    ffn_comb_out: torch.Tensor | None = None
    x_ffn_i8_out: torch.Tensor | None = None
    x_ffn_sc_out: torch.Tensor | None = None
    router_idx_out: torch.Tensor | None = None
    router_wt_out: torch.Tensor | None = None
    shared_i8_out: torch.Tensor | None = None
    shared_sc_out: torch.Tensor | None = None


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


def _grouped_moe_emitter_accepts_copacked(fn: Any) -> bool:
    return "copacked" in inspect.signature(fn).parameters


def _build_run_layer_fusion_plan(
    cfg: DeepSeekV41Flash1214Config,
    *,
    enable_blk64: bool,
    enable_horizontal: bool = True,
    enable_epilogue: bool = True,
) -> FusionPassResult:
    """Build full layer (Attention + FFN) ``WireOpNode`` DAG and run compiler Pass #1 + Pass #3."""
    wf_init = WireFormat.BLK64_I8_UE8M0 if enable_blk64 else WireFormat.ROW_I8_F32
    nodes = [
        WireOpNode(
            op_id="wq_a", kind=WireOpKind.GEMM, inputs=("x_attn",), outputs=("qr_raw",),
            m=1, n=cfg.q_lora_rank, k=cfg.dim, input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8", weight_id="attn.wq_a",
        ),
        WireOpNode(
            op_id="q_norm", kind=WireOpKind.NORM, inputs=("qr_raw",), outputs=("qr_norm",),
            m=1, n=cfg.q_lora_rank, k=cfg.q_lora_rank, input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.ROW_I8_F32,
        ),
        WireOpNode(
            op_id="wkv", kind=WireOpKind.GEMM, inputs=("x_attn",), outputs=("kv_raw",),
            m=1, n=cfg.head_dim, k=cfg.dim, input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8", weight_id="attn.wkv",
        ),
        WireOpNode(
            op_id="kv_norm_rope", kind=WireOpKind.KV_NORM_ROPE_PACK, inputs=("kv_raw",), outputs=("kv_nvfp4",),
            m=1, n=cfg.head_dim, k=cfg.head_dim, input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.BLK16_NVFP4,
            can_fuse_epilogue=bool(enable_epilogue), attrs=(("head_dim", cfg.head_dim),),
        ),
        WireOpNode(
            op_id="wq_b", kind=WireOpKind.GEMM, inputs=("qr_norm",), outputs=("q_raw",),
            m=1, n=cfg.n_heads * cfg.head_dim, k=cfg.q_lora_rank, h_q=cfg.n_heads,
            input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32, weight_codec="mxfp8", weight_id="attn.wq_b",
        ),
        WireOpNode(
            op_id="q_rope", kind=WireOpKind.ROPE, inputs=("q_raw",), outputs=("q_rope",),
            m=1, n=cfg.n_heads * cfg.head_dim, k=cfg.n_heads * cfg.head_dim, h_q=cfg.n_heads,
            input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.ROW_I8_F32,
            can_fuse_epilogue=bool(enable_epilogue), attrs=(("head_dim", cfg.head_dim), ("q_sc_per_head", True)),
        ),
        WireOpNode(
            op_id="wo_a", kind=WireOpKind.GEMM, inputs=("attn_o",), outputs=("o_mid",),
            m=1, n=cfg.o_groups * cfg.o_lora_rank, k=cfg.n_heads * cfg.head_dim,
            input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.ROW_I8_F32, weight_codec="mxfp8", weight_id="attn.wo_a",
        ),
        WireOpNode(
            op_id="wo_b", kind=WireOpKind.GEMM, inputs=("o_mid",), outputs=("y_attn",),
            m=1, n=cfg.dim, k=cfg.o_groups * cfg.o_lora_rank,
            input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32, weight_codec="mxfp8", weight_id="attn.wo_b",
        ),
        WireOpNode(
            op_id="hc_post_attn", kind=WireOpKind.HC_POST, inputs=("y_attn", "h_stream"), outputs=("h_stream_1",),
            m=1, n=cfg.dim, k=cfg.dim, input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.BLK64_I8_UE8M0,
            can_fuse_epilogue=bool(enable_epilogue),
        ),
        WireOpNode(
            op_id="grouped_w13", kind=WireOpKind.GROUPED_MOE_W13, inputs=("x_ffn",), outputs=("moe_mid",),
            m=1, n=cfg.moe_inter_dim, k=cfg.dim, input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="sub4", weight_id="ffn.w13",
        ),
        WireOpNode(
            op_id="grouped_w2", kind=WireOpKind.GROUPED_MOE_W2, inputs=("moe_mid",), outputs=("y_moe",),
            m=1, n=cfg.dim, k=cfg.moe_inter_dim, input_wire_format=wf_init, output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="sub4", weight_id="ffn.w2",
        ),
        WireOpNode(
            op_id="hc_post_ffn", kind=WireOpKind.HC_POST, inputs=("y_moe", "h_stream_1"), outputs=("h_stream_2",),
            m=1, n=cfg.dim, k=cfg.dim, input_wire_format=WireFormat.ROW_I8_F32, output_wire_format=WireFormat.BLK64_I8_UE8M0,
            can_fuse_epilogue=bool(enable_epilogue),
        ),
    ]
    return run_sm120_fusion_pass(nodes, promote_block64=enable_blk64)


class DeepSeekV41Flash1214Runner:
    """Full 40-layer DeepSeek-V4.1-Flash-1214 100% compiler-emitted zero-float-dequant SM 120 engine."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        devices: Sequence[int | str | torch.device] = (0, 1),
        weight_mode: WeightMode = "mxfp4_native",
        sub4_bits: int = 2,
        sub4_codec: Sub4CodecName | None = None,
        use_fwht64: bool | None = None,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Layer0Mode = "mxfp4_native",
        sub4_sparse_k: int = 2,
        sub4_copacked: bool | None = None,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        kv_cache_mode: KvCacheMode = "nvfp4",
        use_dspark: bool = False,
        dspark_weight_mode: WeightMode = "sm120_sub4",
        dspark_sub4_codec: str = "trit5_sparse_outlier",
        dspark_sub4_sparse_k: int = 2,
        dspark_fwht64: bool = True,
        dspark_copacked: bool | None = None,
        dspark_confidence_threshold: float | None = None,
        dspark_ram_offload: bool = False,
        vram_expert_gb: float = 18.0,
        ram_expert_gb: float = 16.0,
        engram_io_backend: EngramIoBackendKind = "io_uring",
        moe_io_backend: MoEIoBackend = "io_uring",
        engram_dram_cache_mb: int = 256,
        aot_cache_dir: str | Path | None = None,
        preload_experts: bool = False,
        cuda_graph: bool = False,
        profile_breakdown: bool = False,
        use_blk64_wires: bool | None = None,
        use_fusion_pass: bool | None = None,
        use_tma_ws: bool | None = None,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        layer_range: tuple[int, int] | None = None,
        load_embed_head: bool = True,
    ) -> None:
        if weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"Unsupported weight_mode={weight_mode!r}; expected 'mxfp4_native' or 'sm120_sub4'")
        if sub4_bits not in (2, 3):
            raise ValueError(f"Unsupported sub4_bits={sub4_bits}; expected 2 or 3")
        if sub4_codec is not None and sub4_codec not in _ALL_SUB4_CODECS:
            raise ValueError(f"Unsupported sub4_codec={sub4_codec!r}; expected one of {_ALL_SUB4_CODECS}")
        if layer0_mode not in ("mxfp4_native", "lut3b", "same"):
            raise ValueError(f"Unsupported layer0_mode={layer0_mode!r}; expected 'mxfp4_native', 'lut3b', or 'same'")
        if kv_cache_mode != "nvfp4":
            raise NotImplementedError(
                f"TODO: Wave 2 zero-BF16 DeepSeekV41Flash1214Runner targets kv_cache_mode='nvfp4' on SM 120; got {kv_cache_mode!r}."
            )
        if engram_io_backend not in ("io_uring", "pread", "mmap"):
            raise ValueError(f"Unsupported engram_io_backend={engram_io_backend!r}")
        if moe_io_backend not in ("io_uring", "pread"):
            raise ValueError(f"Unsupported moe_io_backend={moe_io_backend!r}")
        if max_seq_len < 16 or max_batch_size < 1:
            raise ValueError(f"Invalid max_seq_len={max_seq_len} / max_batch_size={max_batch_size}")

        if not devices:
            raise ValueError("devices must be non-empty")
        self.devices: tuple[torch.device, ...] = tuple(require_sm120_cuda(d) for d in devices)

        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")
        self.cfg = DeepSeekV41Flash1214Config.from_checkpoint(self.checkpoint_dir)
        self.weight_mode: WeightMode = weight_mode
        self.sub4_bits = int(sub4_bits)
        self.resolved_sub4_codec: Sub4CodecName | None = (
            (sub4_codec if sub4_codec is not None else ("lut3b" if self.sub4_bits == 3 else "lut2b"))
            if self.weight_mode == "sm120_sub4"
            else None
        )
        if self.weight_mode == "sm120_sub4":
            self.use_fwht64: bool = (
                bool(use_fwht64)
                if use_fwht64 is not None
                else (self.resolved_sub4_codec in _PHASE3_ROTATED_CODECS)
            )
            self.layer0_mode: Layer0Mode = layer0_mode
        else:
            self.use_fwht64 = False
            self.layer0_mode = "mxfp4_native"
        self.fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(fwht64_basis)
        self.salience_path: Path | None = None if salience_path is None else Path(salience_path)
        self.salience_power: float = float(salience_power)
        self.salience_clamp: tuple[float, float] = parse_salience_clamp(salience_clamp)
        self.salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(salience_w2_mode)
        self.salience_w2_prior_tokens: float = float(salience_w2_prior_tokens)
        self.sub4_sparse_k = int(sub4_sparse_k)
        self._sub4_copacked_req: bool | None = sub4_copacked
        self.sub4_copacked: bool = False
        self.sub4_layout_id: str | None = None
        self.kv_cache_mode: KvCacheMode = kv_cache_mode
        self.use_dspark = bool(use_dspark)
        self.dspark_weight_mode: WeightMode = dspark_weight_mode
        self.dspark_sub4_codec = str(dspark_sub4_codec)
        self.dspark_sub4_sparse_k = int(dspark_sub4_sparse_k)
        self.dspark_fwht64 = bool(dspark_fwht64)
        self._dspark_copacked_req: bool | None = dspark_copacked if dspark_copacked is not None else sub4_copacked
        self.dspark_confidence_threshold = dspark_confidence_threshold
        self.dspark_ram_offload = bool(dspark_ram_offload)
        self.aot_cache_dir = None if aot_cache_dir is None else Path(aot_cache_dir)
        self.preload_experts_enabled = bool(preload_experts)
        self.cuda_graph_enabled = bool(cuda_graph)
        self.profile_breakdown_enabled = bool(profile_breakdown)
        tc_full_blk64 = _TC_MXFP8_HAS_BLK64 and _TC_MOE_HAS_BLK64 and _TC_FUSED_W13_HAS_BLK64
        if use_blk64_wires is True and not tc_full_blk64:
            raise NotImplementedError(
                "--blk64-wires explicitly requested, but sm120_tc_jit does not support full blk64_i8 wires yet."
            )
        self.use_blk64_wires: bool = tc_full_blk64 if use_blk64_wires is None else bool(use_blk64_wires)
        self.wire_mode: Literal["i8", "blk64_i8"] = "blk64_i8" if self.use_blk64_wires else "i8"
        tc_can_fuse = _TC_MXFP8_HAS_EPILOGUE or _TC_HAS_FUSED_DUAL_GEMM or _TC_W2_HAS_EPILOGUE
        if use_fusion_pass is True and not tc_can_fuse:
            raise NotImplementedError(
                "--fusion-pass explicitly requested, but sm120_tc_jit does not expose epilogue/dual-GEMM fusion yet."
            )
        self.use_fusion_pass: bool = tc_can_fuse if use_fusion_pass is None else bool(use_fusion_pass)
        if use_tma_ws is True and not (_TC_MXFP8_HAS_TMA_WS or _TC_SUB4_HAS_TMA_WS):
            raise NotImplementedError(
                "--tma-ws explicitly requested, but sm120_tc_jit does not support use_tma_ws yet."
            )
        self.use_tma_ws: bool | None = use_tma_ws
        self.layer_fusion_plan: FusionPassResult = _build_run_layer_fusion_plan(
            self.cfg,
            enable_blk64=self.use_blk64_wires,
            enable_horizontal=(self.use_fusion_pass and _TC_HAS_FUSED_DUAL_GEMM),
            enable_epilogue=(self.use_fusion_pass and (_TC_MXFP8_HAS_EPILOGUE or _TC_W2_HAS_EPILOGUE)),
        )
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = int(max_batch_size)
        self.load_embed_head = bool(load_embed_head)
        self._closed = False
        self._prng_state: int = 0x12345678
        self.pytorch_hot_path_bf16_ops: int = 0

        if self.use_dspark and not self.load_embed_head:
            raise ValueError("use_dspark=True requires load_embed_head=True")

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
        self._next_layer_on_dev: dict[int, int] = {}
        for dev_ls in self.device_to_layers.values():
            for idx_l in range(len(dev_ls) - 1):
                self._next_layer_on_dev[dev_ls[idx_l]] = dev_ls[idx_l + 1]

        self.engram_store: EngramSafetensors1214Store | None = None
        self.engram_prefetcher: EngramSafetensors1214Prefetcher | None = None
        self.moe_caches: dict[torch.device, Safetensors1214MoECache] = {}
        self._kernels: dict[torch.device, _DeviceKernelSuite] = {}
        self.layers: dict[int, _LayerWeightsAndCache] = {}
        self.embed_q: torch.Tensor | None = None
        self.embed_s: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.head_w_i8: torch.Tensor | None = None
        self.head_w_sc: torch.Tensor | None = None
        self.dspark: Any | None = None
        self._shared_attn = _SharedAttentionState()
        self._profiler = _DecodeProfiler(self.profile_breakdown_enabled)
        self._last_active_eids: dict[int, list[int]] = {}
        self._layer_graphs: dict[int, _LayerCudaGraphEntry] = {}
        self._ffn_graphs: dict[int, _FfnCudaGraphEntry] = {}
        self._head_graph: _HeadCudaGraphEntry | None = None
        self._cg_workspaces: dict[torch.device, Sm120WireGemmWorkspace] = {}
        self._cg_attn_workspaces: dict[torch.device, _Nvfp4AttnWorkspace] = {}
        self._cuda_graph_replays: int = 0
        self.preload_summary: dict[str, Any] | None = None
        self.non_expert_bytes_loaded: int = 0
        self.load_seconds: float = 0.0
        self.zero_float_dequant_audit: dict[str, Any] = {}

        t_start = time.perf_counter()
        try:
            with allow_compiler_frontend("deepseek_v41_flash_run_init"):
                # 1. Direct in-place NVMe SSD Engram prefetcher in zero-float mxfp8_raw mode.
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

                # 2. 3-tier VRAM -> Pinned DDR5 -> SSD MoE Expert Cache per active GPU (with flat AOT detection).
                vram_bytes = int(round(float(vram_expert_gb) * (1024 ** 3)))
                ram_bytes = int(round(float(ram_expert_gb) * (1024 ** 3)))
                for dev, dev_layers in self.device_to_layers.items():
                    if not dev_layers:
                        continue
                    dev_protected = (
                        tuple(l for l in (0,) if l in dev_layers)
                        if (self.weight_mode == "sm120_sub4" and self.layer0_mode != "same")
                        else ()
                    )
                    open_kwargs: dict[str, Any] = {
                        "layers": dev_layers,
                        "device": dev,
                        "vram_budget_bytes": vram_bytes,
                        "ram_budget_bytes": ram_bytes,
                        "weight_mode": self.weight_mode,
                        "sub4_bits": self.sub4_bits,
                        "io_backend": moe_io_backend,
                        "aot_cache_dir": aot_cache_dir,
                        "min_vram_slots": self.cfg.n_activated_experts,
                        "mxfp4_weight_dtype": "uint8",
                    }
                    if self.weight_mode == "sm120_sub4":
                        open_kwargs["sub4_codec"] = self.resolved_sub4_codec
                        open_kwargs["use_fwht64"] = self.use_fwht64
                        open_kwargs["fwht64_basis"] = self.fwht64_basis
                        open_kwargs["layer0_mode"] = self.layer0_mode if dev_protected else "same"
                        open_kwargs["protected_layers"] = dev_protected
                        open_kwargs["sub4_sparse_k"] = self.sub4_sparse_k
                        open_kwargs["copacked"] = self._sub4_copacked_req
                        if self.salience_path is not None:
                            open_kwargs["salience_path"] = self.salience_path
                            open_kwargs["salience_power"] = self.salience_power
                            open_kwargs["salience_clamp"] = self.salience_clamp
                            open_kwargs["salience_w2_mode"] = self.salience_w2_mode
                            open_kwargs["salience_w2_prior_tokens"] = self.salience_w2_prior_tokens
                    cache = Safetensors1214MoECache.open(self.checkpoint_dir, **open_kwargs)
                    self.moe_caches[dev] = cache
                    if self.weight_mode == "sm120_sub4" and self.sub4_layout_id is None:
                        self.sub4_copacked = bool(getattr(cache, "sub4_copacked", False))
                        self.sub4_layout_id = getattr(cache, "sub4_layout_id", None)

                # 3. JIT-compile & strictly PTX-audit ALL SM 120 zero-float-dequant kernels per GPU.
                self._compile_and_audit_kernels()

                # 4. Load non-expert GPU weights & pre-quantize embed/head/hc_fn/gate/compressor/indexer.
                self._load_non_expert_weights()

                # 5. Optional bulk preload of VRAM + exclusive Pinned DDR5 experts (--preload-experts).
                if self.preload_experts_enabled:
                    per_dev_pre: dict[str, Any] = {}
                    for dev, cache in self.moe_caches.items():
                        per_dev_pre[str(dev)] = cache.preload_experts(
                            fill_vram=True,
                            fill_ram=True,
                            interleave_layers=True,
                            sync=True,
                        )
                    self.preload_summary = per_dev_pre

                # 6. Optional fast VRAM-resident Sub-4 zero-BF16 DSpark speculative engine (mtp.0..2).
                if self.use_dspark:
                    assert self.embed_q is not None and self.embed_s is not None
                    assert self.head_w_i8 is not None and self.head_w_sc is not None
                    from deepseek_v41_dspark import DSparkSpeculativeEngine

                    ds_fc_params = inspect.signature(DSparkSpeculativeEngine.from_checkpoint).parameters
                    ds_extra: dict[str, Any] = {}
                    if "use_blk64_wires" in ds_fc_params:
                        ds_extra["use_blk64_wires"] = self.use_blk64_wires
                    if "use_fusion_pass" in ds_fc_params:
                        ds_extra["use_fusion_pass"] = self.use_fusion_pass
                    if "use_tma_ws" in ds_fc_params:
                        ds_extra["use_tma_ws"] = self.use_tma_ws
                    if "mtp_fwht64_basis" in ds_fc_params:
                        ds_extra["mtp_fwht64_basis"] = self.fwht64_basis

                    self.dspark = DSparkSpeculativeEngine.from_checkpoint(
                        self.checkpoint_dir,
                        device=self.devices[-1],
                        embed_blk64=(self.embed_q, self.embed_s),
                        head_i8=(self.head_w_i8, self.head_w_sc),
                        swar_ops=self._kernels[self.devices[-1]],
                        kv_cache_mode=self.kv_cache_mode,
                        ram_offload_mtp_experts=self.dspark_ram_offload,
                        mtp_weight_mode=self.dspark_weight_mode,
                        mtp_sub4_codec=self.dspark_sub4_codec,
                        mtp_sub4_sparse_k=self.dspark_sub4_sparse_k,
                        mtp_fwht64=self.dspark_fwht64,
                        mtp_copacked=self._dspark_copacked_req,
                        aot_cache_dir=aot_cache_dir,
                        zero_bf16_wire=True,
                        max_seq_len=self.max_seq_len,
                        max_batch_size=self.max_batch_size,
                        **ds_extra,
                    )
                    self._merge_dspark_ptx_audit()
        except Exception:
            self.close()
            raise

        self.load_seconds = time.perf_counter() - t_start

    def _next_seed(self) -> int:
        self._prng_state = (self._prng_state + 0x9E3779B9) & 0xFFFFFFFF
        return self._prng_state

    @staticmethod
    def _wire_seed() -> int:
        return 0

    def _merge_dspark_ptx_audit(self) -> None:
        if self.dspark is None or not hasattr(self.dspark, "ptx_audit_report"):
            return
        rep = self.dspark.ptx_audit_report()
        if not isinstance(rep, dict):
            return
        d_i2f = int(rep.get("total_i2f_ptx", 0))
        d_f2i = int(rep.get("total_f2i_ptx", 0))
        d_bf16 = int(rep.get("total_f32_to_bf16_on_i8_wire", 0))
        if d_i2f > 0 or d_f2i > 0 or d_bf16 > 0:
            raise RuntimeError(
                f"DSpark SM 120 zero-float-dequant PTX audit FAILED: "
                f"i2f={d_i2f}, f2i={d_f2i}, f32_to_bf16_on_i8_wire={d_bf16}"
            )
        self.zero_float_dequant_audit["dspark_kernels_audited"] = int(rep.get("kernels_audited", 0))
        self.zero_float_dequant_audit["kernels_audited"] = (
            int(self.zero_float_dequant_audit["kernels_audited"]) + int(rep.get("kernels_audited", 0))
        )

    def _compile_and_audit_kernels(self) -> None:
        cfg = self.cfg
        jit_cache = get_default_sm120_jit_cache()

        sub4_codec_expr: Any = None
        protected_codec_expr: Any = None
        any_protected_mxfp4 = False
        if self.weight_mode == "sm120_sub4":
            for cache in self.moe_caches.values():
                if sub4_codec_expr is None and cache.sub4_codec_expr is not None:
                    sub4_codec_expr = cache.sub4_codec_expr
                if protected_codec_expr is None and getattr(cache, "protected_codec_expr", None) is not None:
                    protected_codec_expr = cache.protected_codec_expr
                if getattr(cache, "protected_layers", ()) and getattr(cache, "layer0_mode", "same") == "mxfp4_native":
                    any_protected_mxfp4 = True
            if sub4_codec_expr is None:
                sub4_codec_expr = StreamLutCode(
                    bits_per_index=self.sub4_bits,
                    codebook_codomain=ExecCodomain.I8,
                    scale_fmt=ScaleFmt.BLK64_FP16,
                )

        # Active non-zero compress ratios across active layers.
        active_comp_ratios = sorted(
            {cfg.compress_ratios[l] for l in self.active_layers if l in cfg.kv_source_layers and cfg.compress_ratios[l] > 0}
        )

        # Emit architecture-independent SM 120 CUDA sources once (all zero-I2F, zero-F2I, zero-BF16-out!).
        wm = self.wire_mode
        blk_tag = "_blk64" if self.use_blk64_wires else ""
        mxfp8_tma_kw: dict[str, Any] = {}
        sub4_tma_kw: dict[str, Any] = {"use_tma_ws": self.use_tma_ws} if _TC_SUB4_HAS_TMA_WS else {}
        sh_w13_blk_kw: dict[str, Any] = (
            {"act_mode": "blk64_i8", "out_mode": "blk64_i8"} if self.use_blk64_wires else {}
        )
        gw13_blk_kw: dict[str, Any] = (
            {"act_mode": "blk64_i8", "out_mode": "blk64_i8"} if self.use_blk64_wires else {}
        )
        gw2_blk_kw: dict[str, Any] = (
            {"act_mode": "blk64_i8", "shared_mode": "blk64_i8"} if self.use_blk64_wires else {}
        )

        # Inspect Pass #3 fusion plan to see which fused kernels the compiler selected.
        plan_has_dual_wq_a_wkv = False
        plan_dual_ep2 = "none"
        plan_has_wkv_kvnorm = False
        plan_has_wq_b_qrope = False
        plan_has_wo_b_hc = False
        plan_has_w2_hc = False
        if self.use_fusion_pass:
            for step in self.layer_fusion_plan.plan:
                if step.kind == "horizontal_gemm" and isinstance(step.node, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                    if tuple(m.op_id for m in step.node.members) == ("wq_a", "wkv"):
                        plan_has_dual_wq_a_wkv = True
                        if (
                            len(step.node.branch_epilogues) >= 2
                            and step.node.branch_epilogues[1] is not None
                            and step.node.branch_epilogues[1].epilogue_kind == WireOpKind.KV_NORM_ROPE_PACK
                            and _TC_MXFP8_HAS_EPILOGUE
                        ):
                            plan_dual_ep2 = "kv_norm_rope_nvfp4"
                elif step.kind == "epilogue_gemm" and isinstance(step.node, FusedEpilogueGemm):
                    prod = step.node.producer
                    e_k = step.node.epilogue_spec.epilogue_kind
                    if isinstance(prod, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                        if tuple(m.op_id for m in prod.members) == ("wq_a", "wkv"):
                            plan_has_dual_wq_a_wkv = True
                            if e_k == WireOpKind.KV_NORM_ROPE_PACK and _TC_MXFP8_HAS_EPILOGUE:
                                plan_dual_ep2 = "kv_norm_rope_nvfp4"
                    elif isinstance(prod, WireOpNode):
                        b_id = prod.op_id
                        if b_id == "wkv" and e_k == WireOpKind.KV_NORM_ROPE_PACK and _TC_MXFP8_HAS_EPILOGUE:
                            plan_has_wkv_kvnorm = True
                        elif b_id == "wq_b" and e_k == WireOpKind.ROPE and _TC_MXFP8_HAS_EPILOGUE:
                            plan_has_wq_b_qrope = True
                        elif b_id == "wo_b" and e_k == WireOpKind.HC_POST and _TC_MXFP8_HAS_EPILOGUE:
                            plan_has_wo_b_hc = True
                        elif b_id == "grouped_w2" and e_k == WireOpKind.HC_POST and _TC_W2_HAS_EPILOGUE:
                            plan_has_w2_hc = True

        src_mxfp8_i8_i8 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="i8", out_mode="i8", groups=1, bm=16, kernel_name="ds1214_mxfp8_i8_to_i8_bm16", **mxfp8_tma_kw
        )
        src_mxfp8_blk64: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode="blk64_i8", out_mode="blk64_i8", groups=1, bm=16,
                kernel_name="ds1214_mxfp8_blk64_to_blk64_bm16", **mxfp8_tma_kw,
            )
            if self.use_blk64_wires
            else None
        )
        src_mxfp8_raw_i8 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="mxfp8_raw", out_mode="i8", groups=1, bm=16, kernel_name="ds1214_mxfp8_raw_to_i8_bm16", **mxfp8_tma_kw
        )
        src_mxfp8_raw_blk64: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode="mxfp8_raw", out_mode="blk64_i8", groups=1, bm=16,
                kernel_name="ds1214_mxfp8_raw_to_blk64_bm16", **mxfp8_tma_kw,
            )
            if self.use_blk64_wires
            else None
        )
        src_mxfp8_wo_a_i8 = emit_sm120_mxfp8_gemm_cuda(
            act_mode="i8", out_mode="i8", groups=cfg.o_groups, bm=16,
            kernel_name=f"ds1214_mxfp8_wo_a_g{cfg.o_groups}_i8_to_i8_bm16", **mxfp8_tma_kw,
        )
        src_mxfp8_wo_a_blk64: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode="i8", out_mode="blk64_i8", groups=cfg.o_groups, bm=16,
                kernel_name=f"ds1214_mxfp8_wo_a_g{cfg.o_groups}_i8_to_blk64_bm16", **mxfp8_tma_kw,
            )
            if self.use_blk64_wires
            else None
        )
        src_shared_w13 = emit_sm120_moe_fused_w13_swiglu_cuda(
            weight_kind="mxfp8", swiglu_limit=cfg.swiglu_limit, w_scale_row_block=FP8_BLOCK_SIZE, bm=16,
            kernel_name=f"ds1214_shared_w13_swiglu_mxfp8{blk_tag}", **sh_w13_blk_kw,
        )

        # Pass #3 fused attention sources (compiled strictly per layer_fusion_plan).
        src_fused_dual: Sm120JitKernelSource | None = (
            _sm120_tc_jit_mod.emit_sm120_mxfp8_fused_dual_gemm_cuda(
                act_mode=wm, out_mode1=wm, out_mode2=wm, epilogue1="none", epilogue2=plan_dual_ep2,
                head_dim2=cfg.head_dim, norm_eps=cfg.norm_eps, kv_norm_weight_mode="bf16", bm=16,
                kernel_name=f"ds1214_dual_wq_a_wkv_{wm}_{plan_dual_ep2}", **mxfp8_tma_kw,
            )
            if plan_has_dual_wq_a_wkv
            else None
        )
        src_fused_wkv_kvnorm: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode=wm, out_mode=wm, epilogue="kv_norm_rope_nvfp4", head_dim=cfg.head_dim,
                norm_eps=cfg.norm_eps, kv_norm_weight_mode="bf16", bm=16,
                kernel_name=f"ds1214_wkv_kvnorm_rope_{wm}", **mxfp8_tma_kw,
            )
            if plan_has_wkv_kvnorm
            else None
        )
        src_fused_wq_b_qrope: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode=wm, out_mode="i8", epilogue="q14_rope", head_dim=cfg.head_dim,
                q_sc_per_head=True, rope_inverse=False, bm=16,
                kernel_name=f"ds1214_wq_b_q14_rope_{wm}", **mxfp8_tma_kw,
            )
            if plan_has_wq_b_qrope
            else None
        )
        src_fused_wo_b_hc: Sm120JitKernelSource | None = (
            emit_sm120_mxfp8_gemm_cuda(
                act_mode=wm, out_mode=wm, epilogue="hc_post_blk64", hc_mult=cfg.hc_mult, bm=16,
                kernel_name=f"ds1214_wo_b_hc_post_{wm}", **mxfp8_tma_kw,
            )
            if plan_has_wo_b_hc
            else None
        )

        need_mxfp4_grouped = (self.weight_mode == "mxfp4_native") or any_protected_mxfp4
        src_gw13_mxfp4: Sm120JitKernelSource | None = (
            emit_sm120_moe_grouped_w13_swiglu_cuda(
                weight_kind="mxfp4", swiglu_limit=cfg.swiglu_limit, w_scale_row_block=1,
                kernel_name=f"ds1214_moe_grouped_w13_mxfp4{blk_tag}", **gw13_blk_kw,
            )
            if need_mxfp4_grouped
            else None
        )
        src_gw2_mxfp4: Sm120JitKernelSource | None = (
            emit_sm120_moe_grouped_w2_reduce_cuda(
                weight_kind="mxfp4", out_mode=wm, w_scale_row_block=1,
                kernel_name=f"ds1214_moe_grouped_w2_mxfp4_{wm}", **gw2_blk_kw,
            )
            if need_mxfp4_grouped
            else None
        )
        src_gw2_mxfp4_hc: Sm120JitKernelSource | None = (
            emit_sm120_moe_grouped_w2_reduce_cuda(
                weight_kind="mxfp4", out_mode=wm, w_scale_row_block=1,
                epilogue="hc_post_blk64", hc_mult=cfg.hc_mult,
                kernel_name=f"ds1214_moe_grouped_w2_mxfp4_{wm}_hc", **gw2_blk_kw,
            )
            if (need_mxfp4_grouped and plan_has_w2_hc)
            else None
        )

        codec_tag = self.resolved_sub4_codec or f"{self.sub4_bits}b"
        fwht_tag = (
            f"_fwht64_{self.fwht64_basis}"
            if (self.use_fwht64 and self.fwht64_basis != "rad")
            else ("_fwht64" if self.use_fwht64 else "")
        )
        sub4_rad_mask = (
            extract_codec_fwht64_mask(sub4_codec_expr)
            if (self.use_fwht64 and sub4_codec_expr is not None)
            else None
        )
        prot_rad_mask = (
            extract_codec_fwht64_mask(protected_codec_expr)
            if (self.use_fwht64 and protected_codec_expr is not None)
            else sub4_rad_mask
        )
        bulk_copacked = any(bool(getattr(c, "sub4_copacked", False)) for c in self.moe_caches.values())
        prot_copacked = any(
            bool(getattr(getattr(c, "_protected_cache", None), "sub4_copacked", False))
            for c in self.moe_caches.values()
        )
        accepts_copacked_w13 = _grouped_moe_emitter_accepts_copacked(emit_sm120_moe_grouped_w13_swiglu_cuda)
        accepts_copacked_w2 = _grouped_moe_emitter_accepts_copacked(emit_sm120_moe_grouped_w2_reduce_cuda)
        copack_tag = "_copack" if (bulk_copacked and accepts_copacked_w13 and accepts_copacked_w2) else ""
        prot_copack_tag = "_copack" if (prot_copacked and accepts_copacked_w13 and accepts_copacked_w2) else ""

        src_gw13_sub4: Sm120JitKernelSource | None = None
        src_gw2_sub4: Sm120JitKernelSource | None = None
        src_gw2_sub4_hc: Sm120JitKernelSource | None = None
        if self.weight_mode == "sm120_sub4":
            gw13_sub4_kw: dict[str, Any] = {
                "weight_kind": "sub4",
                "weight_codec": sub4_codec_expr,
                "swiglu_limit": cfg.swiglu_limit,
                "fwht64_act": self.use_fwht64,
                "fwht64_rad_mask": sub4_rad_mask,
                "kernel_name": f"ds1214_moe_grouped_w13_{codec_tag}{fwht_tag}{copack_tag}{blk_tag}",
                **gw13_blk_kw,
                **(sub4_tma_kw if bulk_copacked else {}),
            }
            if accepts_copacked_w13:
                gw13_sub4_kw["copacked"] = bulk_copacked
            gw2_sub4_kw: dict[str, Any] = {
                "weight_kind": "sub4",
                "weight_codec": sub4_codec_expr,
                "out_mode": wm,
                "fwht64_act": self.use_fwht64,
                "fwht64_rad_mask": sub4_rad_mask,
                "kernel_name": f"ds1214_moe_grouped_w2_{codec_tag}{fwht_tag}{copack_tag}_{wm}",
                **gw2_blk_kw,
                **(sub4_tma_kw if bulk_copacked else {}),
            }
            if accepts_copacked_w2:
                gw2_sub4_kw["copacked"] = bulk_copacked
            src_gw13_sub4 = emit_sm120_moe_grouped_w13_swiglu_cuda(**gw13_sub4_kw)
            src_gw2_sub4 = emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_sub4_kw)
            if plan_has_w2_hc:
                gw2_sub4_hc_kw = dict(gw2_sub4_kw)
                gw2_sub4_hc_kw["epilogue"] = "hc_post_blk64"
                gw2_sub4_hc_kw["hc_mult"] = cfg.hc_mult
                gw2_sub4_hc_kw["kernel_name"] = f"ds1214_moe_grouped_w2_{codec_tag}{fwht_tag}{copack_tag}_{wm}_hc"
                src_gw2_sub4_hc = emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_sub4_hc_kw)

        src_gw13_prot: Sm120JitKernelSource | None = None
        src_gw2_prot: Sm120JitKernelSource | None = None
        src_gw2_prot_hc: Sm120JitKernelSource | None = None
        if self.weight_mode == "sm120_sub4" and protected_codec_expr is not None:
            gw13_prot_kw: dict[str, Any] = {
                "weight_kind": "sub4",
                "weight_codec": protected_codec_expr,
                "swiglu_limit": cfg.swiglu_limit,
                "fwht64_act": self.use_fwht64,
                "fwht64_rad_mask": prot_rad_mask,
                "kernel_name": f"ds1214_moe_grouped_w13_prot_{self.layer0_mode}{fwht_tag}{prot_copack_tag}{blk_tag}",
                **gw13_blk_kw,
                **(sub4_tma_kw if prot_copacked else {}),
            }
            if accepts_copacked_w13:
                gw13_prot_kw["copacked"] = prot_copacked
            gw2_prot_kw: dict[str, Any] = {
                "weight_kind": "sub4",
                "weight_codec": protected_codec_expr,
                "out_mode": wm,
                "fwht64_act": self.use_fwht64,
                "fwht64_rad_mask": prot_rad_mask,
                "kernel_name": f"ds1214_moe_grouped_w2_prot_{self.layer0_mode}{fwht_tag}{prot_copack_tag}_{wm}",
                **gw2_blk_kw,
                **(sub4_tma_kw if prot_copacked else {}),
            }
            if accepts_copacked_w2:
                gw2_prot_kw["copacked"] = prot_copacked
            src_gw13_prot = emit_sm120_moe_grouped_w13_swiglu_cuda(**gw13_prot_kw)
            src_gw2_prot = emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_prot_kw)
            if plan_has_w2_hc:
                gw2_prot_hc_kw = dict(gw2_prot_kw)
                gw2_prot_hc_kw["epilogue"] = "hc_post_blk64"
                gw2_prot_hc_kw["hc_mult"] = cfg.hc_mult
                gw2_prot_hc_kw["kernel_name"] = f"ds1214_moe_grouped_w2_prot_{self.layer0_mode}{fwht_tag}{prot_copack_tag}_{wm}_hc"
                src_gw2_prot_hc = emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_prot_hc_kw)

        src_i8_pc_i32 = emit_sm120_i8_perchannel_gemm_cuda(
            out_mode="i32", bm=16, i32_frac_bits=16, kernel_name="ds1214_i8_pc_i32"
        )
        src_i8_pc_i8 = emit_sm120_i8_perchannel_gemm_cuda(
            out_mode="i8", bm=16, kernel_name="ds1214_i8_pc_i8"
        )
        src_quant_blk64 = emit_sm120_quant_blk64_i8_cuda(in_dtype="bf16", kernel_name="ds1214_quant_blk64_bf16")
        src_hc_mix = emit_sm120_hc_mix_pre_norm_cuda(
            dim=cfg.dim, hc_mult=cfg.hc_mult, sinkhorn_iters=cfg.hc_sinkhorn_iters,
            norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, weight_mode="bf16", out_mode="i8",
            kernel_name=f"ds1214_hc_mix_pre_norm_d{cfg.dim}_hc{cfg.hc_mult}",
        )
        src_hc_mix_blk64: Sm120JitKernelSource | None = (
            emit_sm120_hc_mix_pre_norm_cuda(
                dim=cfg.dim, hc_mult=cfg.hc_mult, sinkhorn_iters=cfg.hc_sinkhorn_iters,
                norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, weight_mode="bf16", out_mode="blk64_i8",
                kernel_name=f"ds1214_hc_mix_pre_norm_blk64_d{cfg.dim}_hc{cfg.hc_mult}",
            )
            if self.use_blk64_wires
            else None
        )
        src_hc_post = emit_sm120_hc_post_blk64_i8_cuda(
            hc_mult=cfg.hc_mult, act_mode="i8", kernel_name=f"ds1214_hc_post_blk64_hc{cfg.hc_mult}"
        )
        src_hc_post_from_blk64: Sm120JitKernelSource | None = (
            emit_sm120_hc_post_blk64_i8_cuda(
                hc_mult=cfg.hc_mult, act_mode="blk64_i8", kernel_name=f"ds1214_hc_post_blk64_yblk64_hc{cfg.hc_mult}"
            )
            if self.use_blk64_wires
            else None
        )
        src_rmsnorm_i8_q = emit_sm120_swar_i8_rmsnorm_wire_cuda(
            cfg.q_lora_rank, cfg.norm_eps, in_mode="i8", weight_mode="bf16",
            kernel_name=f"ds1214_swar_i8_rmsnorm_i8_d{cfg.q_lora_rank}",
        )
        src_rmsnorm_blk64_q: Sm120JitKernelSource | None = (
            emit_sm120_swar_rmsnorm_blk64_cuda(
                cfg.q_lora_rank, cfg.norm_eps, act_mode="blk64_i8", out_mode="blk64_i8", weight_mode="bf16",
                kernel_name=f"ds1214_swar_rmsnorm_blk64_d{cfg.q_lora_rank}",
            )
            if self.use_blk64_wires
            else None
        )
        src_rmsnorm_i8_idx_k = emit_sm120_swar_i8_rmsnorm_wire_cuda(
            cfg.index_head_dim, cfg.norm_eps, in_mode="i8", weight_mode="bf16",
            kernel_name=f"ds1214_swar_i8_rmsnorm_i8_d{cfg.index_head_dim}",
        )
        src_kv_norm_rope = emit_sm120_kv_norm_rope_nvfp4_cuda(
            head_dim=cfg.head_dim, eps=cfg.norm_eps, weight_mode="bf16", act_mode="i8",
            kernel_name=f"ds1214_kv_norm_rope_nvfp4_d{cfg.head_dim}",
        )
        src_kv_norm_rope_blk64: Sm120JitKernelSource | None = (
            emit_sm120_kv_norm_rope_nvfp4_cuda(
                head_dim=cfg.head_dim, eps=cfg.norm_eps, weight_mode="bf16", act_mode="blk64_i8",
                kernel_name=f"ds1214_kv_norm_rope_nvfp4_blk64_d{cfg.head_dim}",
            )
            if self.use_blk64_wires
            else None
        )
        src_q_rope_attn = emit_sm120_q_rope_i8_cuda(
            head_dim=cfg.head_dim, inverse=False, act_mode="i8", kernel_name=f"ds1214_q_rope_i8_d{cfg.head_dim}"
        )
        src_q_rope_attn_blk64: Sm120JitKernelSource | None = (
            emit_sm120_q_rope_i8_cuda(
                head_dim=cfg.head_dim, inverse=False, act_mode="blk64_i8", kernel_name=f"ds1214_q_rope_blk64_d{cfg.head_dim}"
            )
            if self.use_blk64_wires
            else None
        )
        src_q_rope_idx = emit_sm120_q_rope_i8_cuda(
            head_dim=cfg.index_head_dim, inverse=False, act_mode="i8", kernel_name=f"ds1214_q_rope_i8_d{cfg.index_head_dim}"
        )
        src_q_rope_idx_blk64: Sm120JitKernelSource | None = (
            emit_sm120_q_rope_i8_cuda(
                head_dim=cfg.index_head_dim, inverse=False, act_mode="blk64_i8",
                kernel_name=f"ds1214_q_rope_blk64_d{cfg.index_head_dim}",
            )
            if self.use_blk64_wires
            else None
        )
        src_nvfp4_sa = emit_sm120_nvfp4_sparse_attn_cuda(
            head_dim=cfg.head_dim, out_mode="i8", q_is_i8=True, q_sc_per_head=True, rope_is_q14=True,
            kernel_name=f"ds1214_nvfp4_sparse_attn_i8_qi8_q14_d{cfg.head_dim}",
        )
        src_moe_router = emit_sm120_moe_router_i8_cuda(
            dim=cfg.dim, n_experts=cfg.n_routed_experts, topk=cfg.n_activated_experts,
            score_func=cfg.score_func,  # type: ignore[arg-type]
            norm_topk_prob=cfg.norm_topk_prob, route_scale=cfg.route_scale, act_mode="i8",
            kernel_name=f"ds1214_moe_router_i8_e{cfg.n_routed_experts}_k{cfg.n_activated_experts}",
        )
        src_moe_router_blk64: Sm120JitKernelSource | None = (
            emit_sm120_moe_router_i8_cuda(
                dim=cfg.dim, n_experts=cfg.n_routed_experts, topk=cfg.n_activated_experts,
                score_func=cfg.score_func,  # type: ignore[arg-type]
                norm_topk_prob=cfg.norm_topk_prob, route_scale=cfg.route_scale, act_mode="blk64_i8",
                kernel_name=f"ds1214_moe_router_blk64_e{cfg.n_routed_experts}_k{cfg.n_activated_experts}",
            )
            if self.use_blk64_wires
            else None
        )
        src_engram_gate = emit_sm120_engram_qk_gate_blk64_i8_cuda(
            dim=cfg.dim, hc_mult=cfg.hc_mult, eps=cfg.norm_eps, qk_weight_mode="f32", kv_mode="i8",
            kernel_name=f"ds1214_engram_qk_gate_blk64_d{cfg.dim}_hc{cfg.hc_mult}",
        )
        src_engram_gate_blk64: Sm120JitKernelSource | None = (
            emit_sm120_engram_qk_gate_blk64_i8_cuda(
                dim=cfg.dim, hc_mult=cfg.hc_mult, eps=cfg.norm_eps, qk_weight_mode="f32", kv_mode="blk64_i8",
                kernel_name=f"ds1214_engram_qk_gate_blk64_kvblk64_d{cfg.dim}_hc{cfg.hc_mult}",
            )
            if self.use_blk64_wires
            else None
        )
        src_comp_by_ratio: dict[int, Sm120JitKernelSource] = {
            r: emit_sm120_compressor_i8_cuda(
                dim=cfg.dim, head_dim=cfg.head_dim, compress_ratio=r, eps=cfg.norm_eps, weight_mode="bf16", act_mode="i8",
                kernel_name=f"ds1214_compressor_i8_r{r}",
            )
            for r in active_comp_ratios
        }
        src_comp_blk64_by_ratio: dict[int, Sm120JitKernelSource] = (
            {
                r: emit_sm120_compressor_i8_cuda(
                    dim=cfg.dim, head_dim=cfg.head_dim, compress_ratio=r, eps=cfg.norm_eps,
                    weight_mode="bf16", act_mode="blk64_i8", kernel_name=f"ds1214_compressor_blk64_r{r}",
                )
                for r in active_comp_ratios
            }
            if self.use_blk64_wires
            else {}
        )
        src_indexer = emit_sm120_indexer_i8_cuda(
            n_heads=cfg.index_n_heads, head_dim=cfg.index_head_dim, fuse_weights_proj=True, x_dim=cfg.dim, x_act_mode="i8",
            kernel_name=f"ds1214_indexer_i8_h{cfg.index_n_heads}_d{cfg.index_head_dim}",
        )
        src_indexer_blk64: Sm120JitKernelSource | None = (
            emit_sm120_indexer_i8_cuda(
                n_heads=cfg.index_n_heads, head_dim=cfg.index_head_dim, fuse_weights_proj=True, x_dim=cfg.dim,
                x_act_mode="blk64_i8", kernel_name=f"ds1214_indexer_blk64_h{cfg.index_n_heads}_d{cfg.index_head_dim}",
            )
            if self.use_blk64_wires
            else None
        )
        src_gumbel_i32 = emit_sm120_gumbel_max_i32_cuda(kernel_name="ds1214_gumbel_max_i32")

        audited_entries: list[dict[str, Any]] = []
        for dev in self.devices:
            dev_idx = 0 if dev.index is None else int(dev.index)
            with torch.cuda.device(dev):
                def _c(src: Sm120JitKernelSource) -> Sm120CompiledKernel:
                    return jit_cache.get_or_compile(src, device=dev_idx)

                k_mxfp8_i8 = _c(src_mxfp8_i8_i8)
                k_mxfp8_blk64 = _c(src_mxfp8_blk64) if src_mxfp8_blk64 is not None else None
                k_mxfp8_raw_i8 = _c(src_mxfp8_raw_i8)
                k_mxfp8_raw_blk64 = _c(src_mxfp8_raw_blk64) if src_mxfp8_raw_blk64 is not None else None
                k_wo_a_i8 = _c(src_mxfp8_wo_a_i8)
                k_wo_a_blk64 = _c(src_mxfp8_wo_a_blk64) if src_mxfp8_wo_a_blk64 is not None else None
                k_sh_w13 = _c(src_shared_w13)
                k_fused_dual = _c(src_fused_dual) if src_fused_dual is not None else None
                k_fused_wkv = _c(src_fused_wkv_kvnorm) if src_fused_wkv_kvnorm is not None else None
                k_fused_wqb = _c(src_fused_wq_b_qrope) if src_fused_wq_b_qrope is not None else None
                k_fused_wob = _c(src_fused_wo_b_hc) if src_fused_wo_b_hc is not None else None
                k_gw13_fp4 = _c(src_gw13_mxfp4) if src_gw13_mxfp4 is not None else None
                k_gw2_fp4 = _c(src_gw2_mxfp4) if src_gw2_mxfp4 is not None else None
                k_gw2_fp4_hc = _c(src_gw2_mxfp4_hc) if src_gw2_mxfp4_hc is not None else None
                k_gw13_sub4 = _c(src_gw13_sub4) if src_gw13_sub4 is not None else None
                k_gw2_sub4 = _c(src_gw2_sub4) if src_gw2_sub4 is not None else None
                k_gw2_sub4_hc = _c(src_gw2_sub4_hc) if src_gw2_sub4_hc is not None else None
                k_gw13_prot = _c(src_gw13_prot) if src_gw13_prot is not None else None
                k_gw2_prot = _c(src_gw2_prot) if src_gw2_prot is not None else None
                k_gw2_prot_hc = _c(src_gw2_prot_hc) if src_gw2_prot_hc is not None else None
                k_i8_i32 = _c(src_i8_pc_i32)
                k_i8_i8 = _c(src_i8_pc_i8)
                k_qblk64 = _c(src_quant_blk64)
                k_hc_mix = _c(src_hc_mix)
                k_hc_mix_b64 = _c(src_hc_mix_blk64) if src_hc_mix_blk64 is not None else None
                k_hc_post = _c(src_hc_post)
                k_hc_post_b64 = _c(src_hc_post_from_blk64) if src_hc_post_from_blk64 is not None else None
                k_rms_q = _c(src_rmsnorm_i8_q)
                k_rms_q_b64 = _c(src_rmsnorm_blk64_q) if src_rmsnorm_blk64_q is not None else None
                k_rms_ik = _c(src_rmsnorm_i8_idx_k)
                k_kv_nr = _c(src_kv_norm_rope)
                k_kv_nr_b64 = _c(src_kv_norm_rope_blk64) if src_kv_norm_rope_blk64 is not None else None
                k_qr_attn = _c(src_q_rope_attn)
                k_qr_attn_b64 = _c(src_q_rope_attn_blk64) if src_q_rope_attn_blk64 is not None else None
                k_qr_idx = _c(src_q_rope_idx)
                k_qr_idx_b64 = _c(src_q_rope_idx_blk64) if src_q_rope_idx_blk64 is not None else None
                k_nvfp4_sa = _c(src_nvfp4_sa)
                k_router = _c(src_moe_router)
                k_router_b64 = _c(src_moe_router_blk64) if src_moe_router_blk64 is not None else None
                k_engram = _c(src_engram_gate)
                k_engram_b64 = _c(src_engram_gate_blk64) if src_engram_gate_blk64 is not None else None
                k_comps = {r: _c(s) for r, s in src_comp_by_ratio.items()}
                k_comps_b64 = {r: _c(s) for r, s in src_comp_blk64_by_ratio.items()}
                k_indexer = _c(src_indexer)
                k_indexer_b64 = _c(src_indexer_blk64) if src_indexer_blk64 is not None else None
                k_gumbel = _c(src_gumbel_i32)

                audit_targets: list[tuple[str, Sm120CompiledKernel]] = [
                    ("mxfp8_i8_to_i8", k_mxfp8_i8),
                    ("mxfp8_raw_to_i8", k_mxfp8_raw_i8),
                    ("mxfp8_wo_a_i8_to_i8", k_wo_a_i8),
                    ("shared_w13_swiglu", k_sh_w13),
                    ("i8_pc_i32", k_i8_i32),
                    ("i8_pc_i8", k_i8_i8),
                    ("quant_blk64_bf16", k_qblk64),
                    ("hc_mix_pre_norm", k_hc_mix),
                    ("hc_post_blk64_i8", k_hc_post),
                    ("swar_rmsnorm_i8_q", k_rms_q),
                    ("swar_rmsnorm_i8_idx_k", k_rms_ik),
                    ("kv_norm_rope_nvfp4", k_kv_nr),
                    ("q_rope_i8_attn", k_qr_attn),
                    ("q_rope_i8_idx", k_qr_idx),
                    ("nvfp4_sparse_attn_i8", k_nvfp4_sa),
                    ("moe_router_i8", k_router),
                    ("engram_qk_gate", k_engram),
                    ("indexer_i8", k_indexer),
                    ("gumbel_max_i32", k_gumbel),
                ]
                for opt_lbl, opt_k in (
                    ("mxfp8_blk64_to_blk64", k_mxfp8_blk64),
                    ("mxfp8_raw_to_blk64", k_mxfp8_raw_blk64),
                    ("mxfp8_wo_a_i8_to_blk64", k_wo_a_blk64),
                    ("fused_wq_a_wkv", k_fused_dual),
                    ("fused_wkv_kvnorm", k_fused_wkv),
                    ("fused_wq_b_qrope", k_fused_wqb),
                    ("fused_wo_b_hc_post", k_fused_wob),
                    ("hc_mix_pre_norm_blk64", k_hc_mix_b64),
                    ("hc_post_blk64_from_blk64", k_hc_post_b64),
                    ("swar_rmsnorm_blk64_q", k_rms_q_b64),
                    ("kv_norm_rope_nvfp4_blk64", k_kv_nr_b64),
                    ("q_rope_blk64_attn", k_qr_attn_b64),
                    ("q_rope_blk64_idx", k_qr_idx_b64),
                    ("moe_router_blk64", k_router_b64),
                    ("engram_qk_gate_blk64", k_engram_b64),
                    ("indexer_blk64", k_indexer_b64),
                ):
                    if opt_k is not None:
                        audit_targets.append((opt_lbl, opt_k))
                for r, kc in sorted(k_comps.items()):
                    audit_targets.append((f"compressor_i8_r{r}", kc))
                for r, kc in sorted(k_comps_b64.items()):
                    audit_targets.append((f"compressor_blk64_r{r}", kc))
                if k_gw13_fp4 is not None and k_gw2_fp4 is not None:
                    audit_targets.append(("moe_grouped_w13_mxfp4", k_gw13_fp4))
                    audit_targets.append(("moe_grouped_w2_mxfp4", k_gw2_fp4))
                if k_gw2_fp4_hc is not None:
                    audit_targets.append(("moe_grouped_w2_mxfp4_hc", k_gw2_fp4_hc))
                if k_gw13_sub4 is not None and k_gw2_sub4 is not None:
                    audit_targets.append((f"moe_grouped_w13_{codec_tag}{fwht_tag}", k_gw13_sub4))
                    audit_targets.append((f"moe_grouped_w2_{codec_tag}{fwht_tag}", k_gw2_sub4))
                if k_gw2_sub4_hc is not None:
                    audit_targets.append((f"moe_grouped_w2_{codec_tag}{fwht_tag}_hc", k_gw2_sub4_hc))
                if k_gw13_prot is not None and k_gw2_prot is not None:
                    audit_targets.append((f"moe_grouped_w13_prot_{self.layer0_mode}{fwht_tag}", k_gw13_prot))
                    audit_targets.append((f"moe_grouped_w2_prot_{self.layer0_mode}{fwht_tag}", k_gw2_prot))
                if k_gw2_prot_hc is not None:
                    audit_targets.append((f"moe_grouped_w2_prot_{self.layer0_mode}{fwht_tag}_hc", k_gw2_prot_hc))

                for label, compiled_k in audit_targets:
                    audited_entries.append(
                        _audit_compiled_ptx(compiled_k, label=label, device=dev, is_i8_wire=True)
                    )

                self._kernels[dev] = _DeviceKernelSuite(
                    device=dev,
                    workspace=Sm120WireGemmWorkspace(dev),
                    attn_workspace=_Nvfp4AttnWorkspace(dev),
                    mxfp8_i8_to_i8=k_mxfp8_i8,
                    mxfp8_raw_to_i8=k_mxfp8_raw_i8,
                    mxfp8_wo_a_i8_to_i8=k_wo_a_i8,
                    shared_w13_swiglu=k_sh_w13,
                    moe_grouped_w13_mxfp4=k_gw13_fp4,
                    moe_grouped_w2_mxfp4=k_gw2_fp4,
                    moe_grouped_w13_sub4=k_gw13_sub4,
                    moe_grouped_w2_sub4=k_gw2_sub4,
                    moe_grouped_w13_prot_sub4=k_gw13_prot,
                    moe_grouped_w2_prot_sub4=k_gw2_prot,
                    i8_pc_i32=k_i8_i32,
                    i8_pc_i8=k_i8_i8,
                    quant_blk64_bf16=k_qblk64,
                    hc_mix_pre_norm=k_hc_mix,
                    hc_post_blk64_i8=k_hc_post,
                    swar_rmsnorm_i8_q=k_rms_q,
                    swar_rmsnorm_i8_idx_k=k_rms_ik,
                    kv_norm_rope_nvfp4=k_kv_nr,
                    q_rope_i8_attn=k_qr_attn,
                    q_rope_i8_idx=k_qr_idx,
                    nvfp4_sparse_attn_i8=k_nvfp4_sa,
                    moe_router_i8=k_router,
                    engram_qk_gate=k_engram,
                    compressor_i8_by_ratio=k_comps,
                    indexer_i8=k_indexer,
                    gumbel_max_i32=k_gumbel,
                    dst_slot_buf=torch.zeros((1,), dtype=torch.int32, device=dev),
                    q16_scale_buf=torch.full((max(16, self.max_batch_size * 16),), Q15_16_INV_SCALE, dtype=torch.float32, device=dev),
                    mxfp8_blk64_to_blk64=k_mxfp8_blk64,
                    mxfp8_raw_to_blk64=k_mxfp8_raw_blk64,
                    mxfp8_wo_a_i8_to_blk64=k_wo_a_blk64,
                    fused_wq_a_wkv=k_fused_dual,
                    fused_wq_a_wkv_ep2=plan_dual_ep2,
                    fused_wkv_kvnorm=k_fused_wkv,
                    fused_wq_b_qrope=k_fused_wqb,
                    fused_wo_b_hc_post=k_fused_wob,
                    moe_grouped_w2_mxfp4_hc=k_gw2_fp4_hc,
                    moe_grouped_w2_sub4_hc=k_gw2_sub4_hc,
                    moe_grouped_w2_prot_sub4_hc=k_gw2_prot_hc,
                    hc_mix_pre_norm_blk64=k_hc_mix_b64,
                    hc_post_blk64_from_blk64=k_hc_post_b64,
                    swar_rmsnorm_blk64_q=k_rms_q_b64,
                    kv_norm_rope_nvfp4_blk64=k_kv_nr_b64,
                    q_rope_blk64_attn=k_qr_attn_b64,
                    q_rope_blk64_idx=k_qr_idx_b64,
                    moe_router_blk64=k_router_b64,
                    engram_qk_gate_blk64=k_engram_b64,
                    compressor_blk64_by_ratio=k_comps_b64,
                    indexer_blk64=k_indexer_b64,
                )

        tilelang_imported = any(mod == "tilelang" or mod.startswith("tilelang.") for mod in sys.modules)
        if tilelang_imported:
            raise RuntimeError("Prohibited external kernel dependency was imported; refusing to run.")

        total_i2f = sum(int(e["i2f_ptx"]) for e in audited_entries)
        total_f2i = sum(int(e["f2i_ptx"]) for e in audited_entries)
        total_bf16_i8 = sum(int(e["f32_to_bf16_on_i8_wire"]) for e in audited_entries)
        self.zero_float_dequant_audit = {
            "tilelang_imported": tilelang_imported,
            "engram_output_mode": "mxfp8_raw",
            "wo_a_mxfp8_native": True,
            "kv_cache_mode": self.kv_cache_mode,
            "zero_bf16_hot_path": True,
            "phase3_codec": self.resolved_sub4_codec,
            "use_fwht64": self.use_fwht64,
            "sub4_copacked": self.sub4_copacked,
            "sub4_layout": self.sub4_layout_id,
            "layer0_mode": self.layer0_mode,
            "blk64_wires_enabled": self.use_blk64_wires,
            "fusion_pass_enabled": self.use_fusion_pass,
            "fusion_launches_saved_per_layer": int(self.layer_fusion_plan.launches_saved) if self.use_fusion_pass else 0,
            "fusion_barriers_eliminated_per_layer": int(self.layer_fusion_plan.barriers_eliminated),
            "use_tma_ws": self.use_tma_ws,
            "dspark_enabled": self.use_dspark,
            "kernels_audited": len(audited_entries),
            "total_i2f_ptx": total_i2f,
            "total_f2i_ptx": total_f2i,
            "total_f32_to_bf16_on_i8_wire": total_bf16_i8,
            "pytorch_hot_path_bf16_ops": 0,
            "audited_kernels": audited_entries,
        }

    def _alloc_kv_cache(self, max_len: int, dev: torch.device) -> _Nvfp4KvCache:
        return _Nvfp4KvCache(
            fp4=torch.zeros((self.max_batch_size, max_len, self.cfg.head_dim // 2), dtype=torch.uint8, device=dev),
            sf=torch.zeros(
                (self.max_batch_size, max_len, self.cfg.head_dim // NVFP4_SCALE_BLOCK),
                dtype=torch.uint8,
                device=dev,
            ),
            gscale=torch.zeros((self.max_batch_size, max_len), dtype=torch.float32, device=dev),
        )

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
            raw_embed = gpu_tensors.pop("embed.weight").to(dtype=torch.bfloat16).contiguous()
            self.embed_q, self.embed_s = _quantize_2d_table_blk64(
                raw_embed, self._kernels[first_dev].quant_blk64_bf16
            )
            del raw_embed

            self.final_norm_weight = gpu_tensors.pop("norm.weight").to(dtype=torch.bfloat16).contiguous()

            raw_head = gpu_tensors.pop("head.weight").to(dtype=torch.bfloat16).contiguous()
            self.head_w_i8, self.head_w_sc = _quantize_2d_table_perchannel_i8(raw_head)
            del raw_head

        cfg = self.cfg
        rope_cache: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}

        def _get_rope_q14(dev: torch.device, is_compressed: bool) -> tuple[torch.Tensor, torch.Tensor]:
            key = (dev, is_compressed)
            if key not in rope_cache:
                orig_len, theta = (
                    (cfg.original_seq_len, cfg.compress_rope_theta)
                    if is_compressed
                    else (0, cfg.rope_theta)
                )
                rope_cache[key] = precompute_rope_q14_tables(
                    cfg.rope_head_dim,
                    self.max_seq_len,
                    original_seq_len=orig_len,
                    base=theta,
                    factor=cfg.rope_factor,
                    beta_fast=cfg.beta_fast,
                    beta_slow=cfg.beta_slow,
                    device=dev,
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

            with torch.cuda.device(dev):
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
                    del qw, kw

                comp_mod: _CompressorState | None = None
                if is_kv_src:
                    raw_cwkv = _pop_gpu(f"{p}.attn.compressor.wkv.weight", dev, torch.float32)
                    cwkv_i8, cwkv_sc = quantize_per_channel_i8(raw_cwkv)
                    del raw_cwkv
                    if ratio > 1:
                        raw_cwgate = _pop_gpu(f"{p}.attn.compressor.wgate.weight", dev, torch.float32)
                        cwgate_i8, cwgate_sc = quantize_per_channel_i8(raw_cwgate)
                        del raw_cwgate
                        x_i8_buf: torch.Tensor | None = torch.zeros(
                            (self.max_batch_size, ratio, cfg.dim), dtype=torch.int8, device=dev
                        )
                        x_sc_buf: torch.Tensor | None = (
                            torch.zeros((self.max_batch_size, ratio, cfg.dim // 64), dtype=torch.uint8, device=dev)
                            if self.use_blk64_wires
                            else torch.zeros((self.max_batch_size, ratio), dtype=torch.float32, device=dev)
                        )
                    else:
                        cwgate_i8, cwgate_sc = None, None
                        x_i8_buf, x_sc_buf = None, None
                    comp_mod = _CompressorState(
                        compress_ratio=ratio,
                        norm_w=_pop_gpu(f"{p}.attn.compressor.norm.weight", dev, torch.bfloat16),
                        wkv_i8=cwkv_i8,
                        wkv_sc=cwkv_sc,
                        wgate_i8=cwgate_i8,
                        wgate_sc=cwgate_sc,
                        x_i8_buf=x_i8_buf,
                        x_sc_buf=x_sc_buf,
                    )

                idx_mod: _IndexerState | None = None
                if is_idx_src:
                    owns_k = is_kv_src
                    raw_wp = _pop_gpu(f"{p}.attn.indexer.weights_proj.weight", dev, torch.float32)
                    wp_i8, wp_sc = quantize_per_channel_i8(raw_wp)
                    del raw_wp
                    if owns_k:
                        raw_wk = _pop_gpu(f"{p}.attn.indexer.wk.weight", dev, torch.float32)
                        wk_i8: torch.Tensor | None
                        wk_sc: torch.Tensor | None
                        wk_i8, wk_sc = quantize_per_channel_i8(raw_wk)
                        del raw_wk
                        kn_w: torch.Tensor | None = _pop_gpu(f"{p}.attn.indexer.k_norm.weight", dev, torch.bfloat16)
                        k_cache_i8: torch.Tensor | None = torch.zeros(
                            (self.max_batch_size, self.max_seq_len // ratio, cfg.index_head_dim),
                            dtype=torch.int8,
                            device=dev,
                        )
                        k_cache_sc: torch.Tensor | None = torch.zeros(
                            (self.max_batch_size, self.max_seq_len // ratio),
                            dtype=torch.float32,
                            device=dev,
                        )
                    else:
                        wk_i8, wk_sc, kn_w, k_cache_i8, k_cache_sc = None, None, None, None, None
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
                        wp_i8=wp_i8,
                        wp_sc=wp_sc,
                        wk_i8=wk_i8,
                        wk_sc=wk_sc,
                        k_norm_w=kn_w,
                        k_cache_i8=k_cache_i8,
                        k_cache_sc=k_cache_sc,
                    )

                raw_hc_attn_fn = _pop_gpu(f"{p}.hc_attn_fn", dev, torch.float32)
                hc_attn_fn_q, hc_attn_fn_sc = quantize_per_channel_i8(raw_hc_attn_fn)
                del raw_hc_attn_fn

                raw_hc_ffn_fn = _pop_gpu(f"{p}.hc_ffn_fn", dev, torch.float32)
                hc_ffn_fn_q, hc_ffn_fn_sc = quantize_per_channel_i8(raw_hc_ffn_fn)
                del raw_hc_ffn_fn

                raw_gate_w = _pop_gpu(f"{p}.ffn.gate.weight", dev, torch.float32)
                gate_w_i8, gate_w_sc = quantize_per_channel_i8(raw_gate_w)
                del raw_gate_w

                window_kv_cache = self._alloc_kv_cache(cfg.window_size, dev)
                compress_kv_cache = self._alloc_kv_cache(self.max_seq_len // ratio, dev) if is_kv_src else None
                rope_cos_i16, rope_sin_i16 = _get_rope_q14(dev, ratio > 0)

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
                    hc_attn_fn_q=hc_attn_fn_q,
                    hc_attn_fn_sc=hc_attn_fn_sc,
                    hc_attn_base=_pop_gpu(f"{p}.hc_attn_base", dev, torch.float32),
                    hc_attn_scale=_pop_gpu(f"{p}.hc_attn_scale", dev, torch.float32),
                    hc_ffn_fn_q=hc_ffn_fn_q,
                    hc_ffn_fn_sc=hc_ffn_fn_sc,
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
                    gate_w_i8=gate_w_i8,
                    gate_w_sc=gate_w_sc,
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
                    rope_cos_i16=rope_cos_i16,
                    rope_sin_i16=rope_sin_i16,
                )

        if gpu_tensors:
            raise RuntimeError(f"Unconsumed checkpoint tensors after loading: {sorted(gpu_tensors)[:8]}")

    def reset_caches(self) -> None:
        with allow_compiler_frontend("deepseek_v41_flash_run_reset"):
            self._prng_state = 0x12345678
            self._shared_attn.reset()
            self._last_active_eids.clear()
            for lw in self.layers.values():
                lw.reset_cache()
            if self.engram_prefetcher is not None:
                self.engram_prefetcher.reset_hash_cache()
            if self.dspark is not None:
                self.dspark.reset_caches()
                if hasattr(self.dspark, "reset_stats"):
                    self.dspark.reset_stats()

    # ------------------------------------------------------------------
    # Compiled SM 120 zero-float-dequant primitive launchers
    # ------------------------------------------------------------------

    def _swar_rmsnorm_i8(
        self,
        device: torch.device,
        kernel: Sm120CompiledKernel,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        weight_bf16: torch.Tensor,
        dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(x_i8.size(0))
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=device)
        if rows == 0:
            return out_q, out_sc
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        kernel.launch(
            (rows, 1, 1),
            [
                x_i8.data_ptr(),
                x_sc.data_ptr(),
                weight_bf16.data_ptr(),
                out_q.data_ptr(),
                out_sc.data_ptr(),
                rows,
                self._wire_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _mxfp8_i8_to_i8(
        self,
        device: torch.device,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
        *,
        workspace: Sm120WireGemmWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels[device]
        ws = ks.workspace if workspace is None else workspace
        if self.use_blk64_wires and a_sc.dtype == torch.uint8 and ks.mxfp8_blk64_to_blk64 is not None:
            return run_sm120_mxfp8_gemm(
                ks.mxfp8_blk64_to_blk64,
                act_mode="blk64_i8",
                out_mode="blk64_i8",
                a=a_i8,
                a_scale=a_sc,
                w_fp8=w_u8,
                w_scale=s_u8,
                groups=1,
                prng_seed=self._wire_seed(),
                workspace=ws,
            )
        return run_sm120_mxfp8_gemm(
            ks.mxfp8_i8_to_i8,
            act_mode="i8",
            out_mode="i8",
            a=a_i8,
            a_scale=a_sc,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=1,
            prng_seed=self._wire_seed(),
            workspace=ws,
        )

    def _select_grouped_moe_kernels(
        self, ks: _DeviceKernelSuite, slab: GpuMoESlabInfo, *, fuse_hc_post: bool = False
    ) -> tuple[Sm120CompiledKernel, Sm120CompiledKernel, bool]:
        if slab.weight_mode == "mxfp4_native":
            assert ks.moe_grouped_w13_mxfp4 is not None and ks.moe_grouped_w2_mxfp4 is not None
            if fuse_hc_post and ks.moe_grouped_w2_mxfp4_hc is not None:
                return ks.moe_grouped_w13_mxfp4, ks.moe_grouped_w2_mxfp4_hc, True
            return ks.moe_grouped_w13_mxfp4, ks.moe_grouped_w2_mxfp4, False
        if slab.is_protected and ks.moe_grouped_w13_prot_sub4 is not None and ks.moe_grouped_w2_prot_sub4 is not None:
            if fuse_hc_post and ks.moe_grouped_w2_prot_sub4_hc is not None:
                return ks.moe_grouped_w13_prot_sub4, ks.moe_grouped_w2_prot_sub4_hc, True
            return ks.moe_grouped_w13_prot_sub4, ks.moe_grouped_w2_prot_sub4, False
        assert ks.moe_grouped_w13_sub4 is not None and ks.moe_grouped_w2_sub4 is not None
        if fuse_hc_post and ks.moe_grouped_w2_sub4_hc is not None:
            return ks.moe_grouped_w13_sub4, ks.moe_grouped_w2_sub4_hc, True
        return ks.moe_grouped_w13_sub4, ks.moe_grouped_w2_sub4, False

    # ------------------------------------------------------------------
    # Boundary #4: Compiled Engram, Compressor, Indexer (ZERO BF16 / F.linear)
    # ------------------------------------------------------------------

    def _run_engram_blk64(
        self,
        lw: _LayerWeightsAndCache,
        h_q: torch.Tensor,
        h_s: torch.Tensor,
        engram_w_u8: torch.Tensor,
        engram_s_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert lw.engram is not None
        w_u8 = engram_w_u8 if engram_w_u8.device == lw.device else engram_w_u8.to(device=lw.device, non_blocking=True)
        s_u8 = engram_s_u8 if engram_s_u8.device == lw.device else engram_s_u8.to(device=lw.device, non_blocking=True)
        ks = self._kernels[lw.device]
        if self.use_blk64_wires:
            assert ks.mxfp8_raw_to_blk64 is not None and ks.engram_qk_gate_blk64 is not None
            kv_i8, kv_sc = run_sm120_mxfp8_gemm(
                ks.mxfp8_raw_to_blk64,
                act_mode="mxfp8_raw",
                out_mode="blk64_i8",
                a=w_u8.contiguous(),
                a_scale=s_u8.contiguous(),
                w_fp8=lw.engram.wkv_w,
                w_scale=lw.engram.wkv_s,
                groups=1,
                prng_seed=self._wire_seed(),
                workspace=ks.workspace,
            )
            return run_sm120_engram_qk_gate_blk64_i8(
                kv_i8,
                kv_sc,
                h_q,
                h_s,
                lw.engram.qk_weight_f32,
                eps=self.cfg.norm_eps,
                kv_mode="blk64_i8",
                inplace=True,
                prng_seed=self._wire_seed(),
                compiled=ks.engram_qk_gate_blk64,
            )
        kv_i8, kv_sc = run_sm120_mxfp8_gemm(
            ks.mxfp8_raw_to_i8,
            act_mode="mxfp8_raw",
            out_mode="i8",
            a=w_u8.contiguous(),
            a_scale=s_u8.contiguous(),
            w_fp8=lw.engram.wkv_w,
            w_scale=lw.engram.wkv_s,
            groups=1,
            prng_seed=self._wire_seed(),
            workspace=ks.workspace,
        )
        return run_sm120_engram_qk_gate_blk64_i8(
            kv_i8,
            kv_sc,
            h_q,
            h_s,
            lw.engram.qk_weight_f32,
            eps=self.cfg.norm_eps,
            kv_mode="i8",
            inplace=True,
            prng_seed=self._wire_seed(),
            compiled=ks.engram_qk_gate,
        )

    def _run_compressor_i8(
        self,
        lw: _LayerWeightsAndCache,
        comp: _CompressorState,
        x_i8: torch.Tensor,  # [B, S, 5120] int8
        x_sc: torch.Tensor,  # [B, S] float32
        start_pos: int,
        need_latent: bool,
        spec_snapshot: _SpecVerifySnapshot | None = None,
    ) -> tuple[_Nvfp4KvCache, torch.Tensor | None, torch.Tensor | None] | None:
        """100% compiled INT8 KV compressor -> NVFP4 compressed KV + optional pre-RoPE INT8 latent."""
        bsz, seqlen, dim = int(x_i8.size(0)), int(x_i8.size(1)), int(x_i8.size(2))
        ratio = comp.compress_ratio
        rd = self.cfg.rope_head_dim
        ks = self._kernels[lw.device]
        is_b64 = x_sc.dtype == torch.uint8
        k_comp = (
            ks.compressor_blk64_by_ratio[ratio]
            if (is_b64 and ks.compressor_blk64_by_ratio is not None and ratio in ks.compressor_blk64_by_ratio)
            else ks.compressor_i8_by_ratio[ratio]
        )

        if ratio == 1:
            c_cos = lw.rope_cos_i16[start_pos : start_pos + seqlen]
            c_sin = lw.rope_sin_i16[start_pos : start_pos + seqlen]
            res = run_sm120_compressor_i8(
                x_i8,
                x_sc,
                comp.wkv_i8,
                comp.wkv_sc,
                comp.norm_w,
                act_mode="blk64_i8" if is_b64 else "i8",
                cos_i16=c_cos,
                sin_i16=c_sin,
                rope_dim=rd,
                eps=self.cfg.norm_eps,
                prng_seed=self._wire_seed(),
                return_latent=need_latent,
                compiled=k_comp,
            )
            if need_latent:
                fp4, sf, gs, lat_i8, lat_sc = res
                return _Nvfp4KvCache(fp4=fp4, sf=sf, gscale=gs), lat_i8, lat_sc
            fp4, sf, gs = res
            return _Nvfp4KvCache(fp4=fp4, sf=sf, gscale=gs), None, None

        assert comp.wgate_i8 is not None and comp.wgate_sc is not None
        assert comp.x_i8_buf is not None and comp.x_sc_buf is not None

        if start_pos == 0:
            n_full = seqlen // ratio
            rem = seqlen % ratio
            cutoff = n_full * ratio
            if rem > 0:
                comp.x_i8_buf[:bsz, :rem].copy_(x_i8[:, cutoff:])
                comp.x_sc_buf[:bsz, :rem].copy_(x_sc[:, cutoff:])
            if n_full == 0:
                return None
            x_blk_i8 = x_i8[:, :cutoff].reshape(bsz, n_full, ratio, dim).contiguous()
            x_blk_sc = (
                x_sc[:, :cutoff].reshape(bsz, n_full, ratio, -1).contiguous()
                if is_b64
                else x_sc[:, :cutoff].reshape(bsz, n_full, ratio).contiguous()
            )
            c_cos = lw.rope_cos_i16[0 : n_full * ratio : ratio].contiguous()
            c_sin = lw.rope_sin_i16[0 : n_full * ratio : ratio].contiguous()
        elif seqlen == 1 and spec_snapshot is None:
            slot = start_pos % ratio
            comp.x_i8_buf[:bsz, slot].copy_(x_i8[:, 0])
            comp.x_sc_buf[:bsz, slot].copy_(x_sc[:, 0])
            if (start_pos + 1) % ratio != 0:
                return None
            c_start = start_pos // ratio
            x_blk_i8 = comp.x_i8_buf[:bsz].unsqueeze(1).contiguous()
            x_blk_sc = comp.x_sc_buf[:bsz].unsqueeze(1).contiguous()
            c_cos = lw.rope_cos_i16[c_start * ratio : (c_start + 1) * ratio : ratio].contiguous()
            c_sin = lw.rope_sin_i16[c_start * ratio : (c_start + 1) * ratio : ratio].contiguous()
        else:
            step_states: list[tuple[torch.Tensor, torch.Tensor]] = []
            blks_i8: list[torch.Tensor] = []
            blks_sc: list[torch.Tensor] = []
            for i in range(seqlen):
                pos_i = start_pos + i
                slot = pos_i % ratio
                comp.x_i8_buf[:bsz, slot].copy_(x_i8[:, i])
                comp.x_sc_buf[:bsz, slot].copy_(x_sc[:, i])
                if (pos_i + 1) % ratio == 0:
                    blks_i8.append(comp.x_i8_buf[:bsz].clone())
                    blks_sc.append(comp.x_sc_buf[:bsz].clone())
                if spec_snapshot is not None:
                    step_states.append((comp.x_i8_buf[:bsz].clone(), comp.x_sc_buf[:bsz].clone()))
            if spec_snapshot is not None:
                spec_snapshot.compressor_states[lw.layer_id] = step_states
            if not blks_i8:
                return None
            n_full = len(blks_i8)
            c_start = start_pos // ratio
            x_blk_i8 = torch.stack(blks_i8, dim=1).contiguous()
            x_blk_sc = torch.stack(blks_sc, dim=1).contiguous()
            c_cos = lw.rope_cos_i16[c_start * ratio : (c_start + n_full) * ratio : ratio].contiguous()
            c_sin = lw.rope_sin_i16[c_start * ratio : (c_start + n_full) * ratio : ratio].contiguous()

        res = run_sm120_compressor_i8(
            x_blk_i8,
            x_blk_sc,
            comp.wkv_i8,
            comp.wkv_sc,
            comp.norm_w,
            wgate_i8=comp.wgate_i8,
            wgate_sc=comp.wgate_sc,
            act_mode="blk64_i8" if is_b64 else "i8",
            cos_i16=c_cos,
            sin_i16=c_sin,
            rope_dim=rd,
            eps=self.cfg.norm_eps,
            prng_seed=self._wire_seed(),
            return_latent=need_latent,
            compiled=k_comp,
        )
        if need_latent:
            fp4, sf, gs, lat_i8, lat_sc = res
            return _Nvfp4KvCache(fp4=fp4, sf=sf, gscale=gs), lat_i8, lat_sc
        fp4, sf, gs = res
        return _Nvfp4KvCache(fp4=fp4, sf=sf, gscale=gs), None, None

    def _run_indexer_i8(
        self,
        lw: _LayerWeightsAndCache,
        idx_mod: _IndexerState,
        x_i8: torch.Tensor,  # [B, S, 5120] int8
        x_sc: torch.Tensor,  # [B, S] f32
        qr_i8: torch.Tensor,  # [B*S, q_lora_rank] int8
        qr_sc: torch.Tensor,  # [B*S] f32
        latent_i8: torch.Tensor | None,  # [B, n_lat, 512] int8
        latent_sc: torch.Tensor | None,  # [B, n_lat] f32
        start_pos: int,
        offset: int,
    ) -> torch.Tensor:
        """100% compiled INT8 sparse indexer (zero F.linear, zero einsum, zero BF16)."""
        bsz, seqlen = int(x_i8.size(0)), int(x_i8.size(1))
        ratio = idx_mod.compress_ratio
        rd = idx_mod.rope_head_dim
        end_pos = start_pos + seqlen
        dev = lw.device
        ks = self._kernels[dev]

        with torch.cuda.device(dev):
            if idx_mod.owns_k and latent_i8 is not None and latent_sc is not None:
                assert (
                    idx_mod.wk_i8 is not None
                    and idx_mod.wk_sc is not None
                    and idx_mod.k_norm_w is not None
                    and idx_mod.k_cache_i8 is not None
                    and idx_mod.k_cache_sc is not None
                )
                c_start = start_pos // ratio
                n_lat = int(latent_i8.size(1))
                k_pre_i8, k_pre_sc = run_sm120_i8_perchannel_gemm(
                    ks.i8_pc_i8,
                    out_mode="i8",
                    a_i8=latent_i8.reshape(bsz * n_lat, self.cfg.head_dim),
                    w_i8=idx_mod.wk_i8,
                    a_row_scale=latent_sc.reshape(bsz * n_lat),
                    w_col_scale=idx_mod.wk_sc,
                    prng_seed=self._wire_seed(),
                    workspace=ks.workspace,
                )
                k_norm_i8, k_norm_sc = self._swar_rmsnorm_i8(
                    dev, ks.swar_rmsnorm_i8_idx_k, k_pre_i8, k_pre_sc, idx_mod.k_norm_w, idx_mod.index_head_dim
                )
                c_cos = lw.rope_cos_i16[c_start * ratio : (c_start + n_lat) * ratio : ratio].contiguous()
                c_sin = lw.rope_sin_i16[c_start * ratio : (c_start + n_lat) * ratio : ratio].contiguous()
                k_rope_i8, k_rope_sc = run_sm120_q_rope_i8(
                    k_norm_i8.view(bsz, n_lat, 1, idx_mod.index_head_dim),
                    k_norm_sc.view(bsz, n_lat),
                    c_cos,
                    c_sin,
                    rope_dim=rd,
                    inverse=False,
                    prng_seed=self._wire_seed(),
                    compiled=ks.q_rope_i8_idx,
                )
                idx_mod.k_cache_i8[:bsz, c_start : c_start + n_lat].copy_(k_rope_i8.squeeze(2))
                idx_mod.k_cache_sc[:bsz, c_start : c_start + n_lat].copy_(k_rope_sc.squeeze(2))
            if idx_mod.owns_k:
                self._shared_attn.index_k_i8 = idx_mod.k_cache_i8
                self._shared_attn.index_k_sc = idx_mod.k_cache_sc

            # Indexer Q: MXFP8 wq_b -> Q1.14 RoPE (i8 or blk64_i8).
            iq_pre_i8, iq_pre_sc = self._mxfp8_i8_to_i8(dev, qr_i8, qr_sc, idx_mod.wq_b_w, idx_mod.wq_b_s)
            q_cos = lw.rope_cos_i16[start_pos:end_pos]
            q_sin = lw.rope_sin_i16[start_pos:end_pos]
            iq_is_b64 = iq_pre_sc.dtype == torch.uint8
            iq_rope_i8, iq_rope_sc = run_sm120_q_rope_i8(
                iq_pre_i8.view(bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim),
                iq_pre_sc.view(bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim // 64) if iq_is_b64 else iq_pre_sc.view(bsz, seqlen),
                q_cos,
                q_sin,
                rope_dim=rd,
                inverse=False,
                act_mode="blk64_i8" if iq_is_b64 else "i8",
                prng_seed=self._wire_seed(),
                compiled=ks.q_rope_blk64_idx if (iq_is_b64 and ks.q_rope_blk64_idx is not None) else ks.q_rope_i8_idx,
            )

            assert self._shared_attn.index_k_i8 is not None and self._shared_attn.index_k_sc is not None
            ik_i8 = self._shared_attn.index_k_i8
            ik_sc = self._shared_attn.index_k_sc
            if ik_i8.device != dev:
                ik_i8 = ik_i8.to(device=dev, non_blocking=True)
                ik_sc = ik_sc.to(device=dev, non_blocking=True)
                self._shared_attn.index_k_i8 = ik_i8
                self._shared_attn.index_k_sc = ik_sc
            n_k = end_pos // ratio
            index_k_i8 = ik_i8[:bsz, :n_k]
            index_k_sc = ik_sc[:bsz, :n_k]

            comp_lens: torch.Tensor | None = None
            if seqlen > 1:
                comp_lens = (
                    (torch.arange(start_pos + 1, end_pos + 1, device=dev, dtype=torch.int32) // ratio)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                    .contiguous()
                )

            cand_mask: torch.Tensor | None = None
            if idx_mod.uses_candidates:
                assert self._shared_attn.candidates_u8 is not None
                cand_mask = self._shared_attn.candidates_u8
                if cand_mask.device != dev:
                    cand_mask = cand_mask.to(device=dev, non_blocking=True)
                    self._shared_attn.candidates_u8 = cand_mask

            topk = min(idx_mod.index_topk, n_k)
            w_scale = idx_mod.softmax_scale * (idx_mod.n_heads ** -0.5)
            x_is_b64 = x_sc.dtype == torch.uint8
            res = run_sm120_indexer_i8(
                iq_rope_i8,
                iq_rope_sc,
                index_k_i8,
                index_k_sc,
                x_i8=x_i8,
                x_sc=x_sc,
                x_act_mode="blk64_i8" if x_is_b64 else "i8",
                wp_i8=idx_mod.wp_i8,
                wp_sc=idx_mod.wp_sc,
                weight_scale=w_scale,
                cand_mask=cand_mask,
                compress_lens=comp_lens,
                topk=topk,
                idx_offset=offset,
                cand_topk_blocks=idx_mod.candidate_topk_blocks if idx_mod.is_candidate_source else 0,
                cand_block_size=idx_mod.candidate_block_size if idx_mod.is_candidate_source else 0,
                return_cand=idx_mod.is_candidate_source,
                compiled=ks.indexer_blk64 if (x_is_b64 and ks.indexer_blk64 is not None) else ks.indexer_i8,
            )
            if idx_mod.is_candidate_source:
                topk_out, cand_out = res
                self._shared_attn.candidates_u8 = cand_out
                return topk_out
            return res

    # ------------------------------------------------------------------
    # Sliding-window KV cache update & speculative rollback
    # ------------------------------------------------------------------

    def _update_window_kv_cache_nvfp4(
        self,
        lw: _LayerWeightsAndCache,
        kv_q: _Nvfp4KvCache,
        bsz: int,
        seqlen: int,
        start_pos: int,
        spec_snapshot: _SpecVerifySnapshot | None,
    ) -> _Nvfp4KvCache:
        win = self.cfg.window_size
        cache = lw.window_kv_cache
        if start_pos == 0:
            if seqlen <= win:
                cache.fp4[:bsz, :seqlen].copy_(kv_q.fp4)
                cache.sf[:bsz, :seqlen].copy_(kv_q.sf)
                cache.gscale[:bsz, :seqlen].copy_(kv_q.gscale)
            else:
                cutoff = seqlen % win
                for dst, src in ((cache.fp4, kv_q.fp4), (cache.sf, kv_q.sf), (cache.gscale, kv_q.gscale)):
                    p0, p1 = src[:, -win:].split([win - cutoff, cutoff], dim=1)
                    dst[:bsz, cutoff:win].copy_(p0)
                    dst[:bsz, :cutoff].copy_(p1)
            return kv_q
        if seqlen == 1:
            slot = start_pos % win
            if spec_snapshot is not None:
                saved = _Nvfp4KvCache(
                    fp4=cache.fp4[:bsz, slot : slot + 1].clone(),
                    sf=cache.sf[:bsz, slot : slot + 1].clone(),
                    gscale=cache.gscale[:bsz, slot : slot + 1].clone(),
                )
                spec_snapshot.window_slots[lw.layer_id] = ([slot], saved)
            cache.fp4[:bsz, slot].copy_(kv_q.fp4.squeeze(1))
            cache.sf[:bsz, slot].copy_(kv_q.sf.squeeze(1))
            cache.gscale[:bsz, slot].copy_(kv_q.gscale.squeeze(1))
            return cache.slice_batch_len(bsz, win)
        # Multi-token incremental verify: build chronological [prev_window, new_kv] before ring write.
        if start_pos < win:
            prev = cache.slice_batch_len(bsz, start_pos)
            window_kv = _Nvfp4KvCache.cat_seq((prev, kv_q))
        else:
            oldest = start_pos % win
            prev = _Nvfp4KvCache(
                fp4=torch.cat([cache.fp4[:bsz, oldest:win], cache.fp4[:bsz, :oldest]], dim=1),
                sf=torch.cat([cache.sf[:bsz, oldest:win], cache.sf[:bsz, :oldest]], dim=1),
                gscale=torch.cat([cache.gscale[:bsz, oldest:win], cache.gscale[:bsz, :oldest]], dim=1),
            )
            window_kv = _Nvfp4KvCache.cat_seq((prev, kv_q))
        slots = [(start_pos + i) % win for i in range(seqlen)]
        if spec_snapshot is not None:
            saved = _Nvfp4KvCache(
                fp4=torch.stack([cache.fp4[:bsz, s].clone() for s in slots], dim=1),
                sf=torch.stack([cache.sf[:bsz, s].clone() for s in slots], dim=1),
                gscale=torch.stack([cache.gscale[:bsz, s].clone() for s in slots], dim=1),
            )
            spec_snapshot.window_slots[lw.layer_id] = (slots, saved)
        for i, s in enumerate(slots):
            cache.fp4[:bsz, s].copy_(kv_q.fp4[:, i])
            cache.sf[:bsz, s].copy_(kv_q.sf[:, i])
            cache.gscale[:bsz, s].copy_(kv_q.gscale[:, i])
        return window_kv

    def _rollback_spec_snapshot(
        self,
        snap: _SpecVerifySnapshot,
        *,
        start_pos: int,
        seqlen: int,
        accepted_len: int,
        bsz: int,
    ) -> None:
        """Restore rejected draft-token KV / Compressor / Indexer / Engram slots bit-for-bit."""
        if accepted_len >= seqlen:
            return
        new_pos = start_pos + accepted_len
        with allow_compiler_frontend("deepseek_v41_flash_rollback"):
            for lid, (slots, saved) in snap.window_slots.items():
                lw = self.layers[lid]
                assert isinstance(saved, _Nvfp4KvCache)
                with torch.cuda.device(lw.device):
                    for i in range(accepted_len, seqlen):
                        s = slots[i]
                        lw.window_kv_cache.fp4[:bsz, s].copy_(saved.fp4[:, i])
                        lw.window_kv_cache.sf[:bsz, s].copy_(saved.sf[:, i])
                        lw.window_kv_cache.gscale[:bsz, s].copy_(saved.gscale[:, i])

            for lid, step_states in snap.compressor_states.items():
                lw = self.layers[lid]
                assert lw.compressor is not None
                assert lw.compressor.x_i8_buf is not None and lw.compressor.x_sc_buf is not None
                with torch.cuda.device(lw.device):
                    rest_i8, rest_sc = step_states[accepted_len - 1]
                    lw.compressor.x_i8_buf[:bsz].copy_(rest_i8)
                    lw.compressor.x_sc_buf[:bsz].copy_(rest_sc)

            for lw in self.layers.values():
                if lw.compress_ratio <= 0:
                    continue
                c_keep = new_pos // lw.compress_ratio
                c_end = (start_pos + seqlen) // lw.compress_ratio
                if c_end > c_keep:
                    with torch.cuda.device(lw.device):
                        if lw.compress_kv_cache is not None:
                            lw.compress_kv_cache.fp4[:bsz, c_keep:c_end].zero_()
                            lw.compress_kv_cache.sf[:bsz, c_keep:c_end].zero_()
                            lw.compress_kv_cache.gscale[:bsz, c_keep:c_end].zero_()
                        if lw.indexer is not None and lw.indexer.k_cache_i8 is not None and lw.indexer.k_cache_sc is not None:
                            lw.indexer.k_cache_i8[:bsz, c_keep:c_end].zero_()
                            lw.indexer.k_cache_sc[:bsz, c_keep:c_end].zero_()

            if self.engram_prefetcher is not None:
                hasher = self.engram_prefetcher.hasher
                hasher.cache[:bsz, new_pos : start_pos + seqlen] = hasher.pad_id

    # ------------------------------------------------------------------
    # Boundary #1: Zero-BF16 Attention (Q1.14 RoPE + NVFP4 KV + INT8 Q)
    # ------------------------------------------------------------------

    def _run_attention_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,  # [B, S, 5120] int8
        x_sc: torch.Tensor,  # [B, S] f32 or [B, S, 80] uint8 (blk64_i8)
        start_pos: int,
        spec_snapshot: _SpecVerifySnapshot | None = None,
        *,
        h_q: torch.Tensor | None = None,
        h_s: torch.Tensor | None = None,
        attn_post: torch.Tensor | None = None,
        attn_comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """100% zero-BF16 Attention (Pass #1 blk64_i8 + Pass #3 horizontal & epilogue fusion)."""
        cfg = self.cfg
        bsz, seqlen = int(x_i8.size(0)), int(x_i8.size(1))
        m_tok = bsz * seqlen
        rd = cfg.rope_head_dim
        win = cfg.window_size
        dev = lw.device
        ks = self._kernels[dev]
        cos_i16 = lw.rope_cos_i16[start_pos : start_pos + seqlen]
        sin_i16 = lw.rope_sin_i16[start_pos : start_pos + seqlen]
        is_b64 = x_sc.dtype == torch.uint8
        wm: Literal["i8", "blk64_i8"] = "blk64_i8" if is_b64 else "i8"
        x_i8_2d = x_i8.view(m_tok, cfg.dim)
        x_sc_2d = x_sc.view(m_tok, cfg.dim // 64) if is_b64 else x_sc.view(m_tok)
        is_m1_ring = (bsz == 1 and seqlen == 1 and start_pos > 0 and spec_snapshot is None)
        if is_m1_ring:
            ks.dst_slot_buf.fill_(start_pos % win)

        with torch.cuda.device(dev):
            # 1. Pass #3 Horizontal dual-GEMM (wq_a + wkv [+ kv_norm_rope_nvfp4]) OR Pass #1 blk64_i8 / i8!
            kv_packed = False
            kv_fp4_f: torch.Tensor | None = None
            kv_sf_f: torch.Tensor | None = None
            kv_gs_f: torch.Tensor | None = None
            kv_pre_i8: torch.Tensor | None = None
            kv_pre_sc: torch.Tensor | None = None

            if ks.fused_wq_a_wkv is not None:
                if ks.fused_wq_a_wkv_ep2 == "kv_norm_rope_nvfp4":
                    res1, res2 = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=wm, out_mode1=wm, out_mode2=wm,
                        a=x_i8_2d, a_scale=x_sc_2d,
                        w1_fp8=lw.wq_a_w, w1_scale=lw.wq_a_s,
                        w2_fp8=lw.wkv_w, w2_scale=lw.wkv_s,
                        epilogue1="none", epilogue2="kv_norm_rope_nvfp4",
                        prng_seed=self._wire_seed(), workspace=ks.workspace,
                        cos_i16=cos_i16, sin_i16=sin_i16, rope_dim=rd, kv_norm_w=lw.kv_norm_w,
                        dst_slots=ks.dst_slot_buf if is_m1_ring else None,
                        out2_fp4=lw.window_kv_cache.fp4[0] if is_m1_ring else None,
                        out2_sf=lw.window_kv_cache.sf[0] if is_m1_ring else None,
                        out2_gscale=lw.window_kv_cache.gscale[0] if is_m1_ring else None,
                    )
                    qr_pre_i8, qr_pre_sc = res1
                    if not is_m1_ring:
                        kv_fp4_f = res2[0].view(bsz, seqlen, cfg.head_dim // 2)
                        kv_sf_f = res2[1].view(bsz, seqlen, cfg.head_dim // 16)
                        kv_gs_f = res2[2].view(bsz, seqlen)
                    kv_packed = True
                else:
                    res1, res2 = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=wm, out_mode1=wm, out_mode2=wm,
                        a=x_i8_2d, a_scale=x_sc_2d,
                        w1_fp8=lw.wq_a_w, w1_scale=lw.wq_a_s,
                        w2_fp8=lw.wkv_w, w2_scale=lw.wkv_s,
                        epilogue1="none", epilogue2="none",
                        prng_seed=self._wire_seed(), workspace=ks.workspace,
                    )
                    qr_pre_i8, qr_pre_sc = res1
                    kv_pre_i8, kv_pre_sc = res2
            else:
                qr_pre_i8, qr_pre_sc = self._mxfp8_i8_to_i8(dev, x_i8_2d, x_sc_2d, lw.wq_a_w, lw.wq_a_s)
                if ks.fused_wkv_kvnorm is not None:
                    res_kv = run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=wm, out_mode=wm, a=x_i8_2d, a_scale=x_sc_2d,
                        w_fp8=lw.wkv_w, w_scale=lw.wkv_s,
                        epilogue="kv_norm_rope_nvfp4", head_dim=cfg.head_dim,
                        cos_i16=cos_i16, sin_i16=sin_i16, rope_dim=rd, kv_norm_w=lw.kv_norm_w,
                        dst_slots=ks.dst_slot_buf if is_m1_ring else None,
                        out_fp4=lw.window_kv_cache.fp4[0] if is_m1_ring else None,
                        out_sf=lw.window_kv_cache.sf[0] if is_m1_ring else None,
                        out_gscale=lw.window_kv_cache.gscale[0] if is_m1_ring else None,
                        prng_seed=self._wire_seed(), workspace=ks.workspace,
                    )
                    if not is_m1_ring:
                        kv_fp4_f = res_kv[0].view(bsz, seqlen, cfg.head_dim // 2)
                        kv_sf_f = res_kv[1].view(bsz, seqlen, cfg.head_dim // 16)
                        kv_gs_f = res_kv[2].view(bsz, seqlen)
                    kv_packed = True
                else:
                    kv_pre_i8, kv_pre_sc = self._mxfp8_i8_to_i8(dev, x_i8_2d, x_sc_2d, lw.wkv_w, lw.wkv_s)

            if is_b64 and ks.swar_rmsnorm_blk64_q is not None:
                qr_i8, qr_sc = run_sm120_swar_rmsnorm_blk64(
                    qr_pre_i8, qr_pre_sc, lw.q_norm_w, eps=cfg.norm_eps,
                    act_mode="blk64_i8", out_mode="blk64_i8", prng_seed=self._wire_seed(),
                    compiled=ks.swar_rmsnorm_blk64_q,
                )
            else:
                qr_i8, qr_sc = self._swar_rmsnorm_i8(dev, ks.swar_rmsnorm_i8_q, qr_pre_i8, qr_pre_sc, lw.q_norm_w, cfg.q_lora_rank)

            if ks.fused_wq_b_qrope is not None:
                q_rope_i8, q_rope_sc = run_sm120_mxfp8_gemm(
                    ks.fused_wq_b_qrope,
                    act_mode=wm, out_mode="i8", a=qr_i8, a_scale=qr_sc,
                    w_fp8=lw.wq_b_w, w_scale=lw.wq_b_s,
                    epilogue="q14_rope", head_dim=cfg.head_dim,
                    cos_i16=cos_i16, sin_i16=sin_i16, rope_dim=rd,
                    prng_seed=self._wire_seed(), workspace=ks.workspace,
                )
                q_rope_i8 = q_rope_i8.view(bsz, seqlen, cfg.n_heads, cfg.head_dim)
                q_rope_sc = q_rope_sc.view(bsz, seqlen, cfg.n_heads)
            else:
                q_pre_i8, q_pre_sc = self._mxfp8_i8_to_i8(dev, qr_i8, qr_sc, lw.wq_b_w, lw.wq_b_s)
                q_rope_i8, q_rope_sc = run_sm120_q_rope_i8(
                    q_pre_i8.view(bsz, seqlen, cfg.n_heads, cfg.head_dim),
                    q_pre_sc.view(bsz, seqlen, cfg.n_heads, cfg.head_dim // 64) if is_b64 else q_pre_sc.view(bsz, seqlen),
                    cos_i16,
                    sin_i16,
                    rope_dim=rd,
                    inverse=False,
                    act_mode="blk64_i8" if is_b64 else "i8",
                    prng_seed=self._wire_seed(),
                    compiled=ks.q_rope_blk64_attn if (is_b64 and ks.q_rope_blk64_attn is not None) else ks.q_rope_i8_attn,
                )

            # 2. Sliding-window KV (finalize NVFP4 cache update if not fused in-place).
            if is_m1_ring:
                if not kv_packed:
                    assert kv_pre_i8 is not None and kv_pre_sc is not None
                    run_sm120_kv_norm_rope_nvfp4(
                        kv_pre_i8.view(1, 1, cfg.head_dim),
                        kv_pre_sc.view(1, 1, cfg.head_dim // 64) if is_b64 else kv_pre_sc.view(1, 1),
                        lw.kv_norm_w,
                        cos_i16,
                        sin_i16,
                        eps=cfg.norm_eps,
                        act_mode="blk64_i8" if is_b64 else "i8",
                        rope_dim=rd,
                        dst_slots=ks.dst_slot_buf,
                        out_fp4=lw.window_kv_cache.fp4[0],
                        out_sf=lw.window_kv_cache.sf[0],
                        out_gscale=lw.window_kv_cache.gscale[0],
                        compiled=ks.kv_norm_rope_nvfp4_blk64 if (is_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4,
                    )
                window_kv = lw.window_kv_cache.slice_batch_len(1, win)
            else:
                if kv_packed:
                    assert kv_fp4_f is not None and kv_sf_f is not None and kv_gs_f is not None
                    kv_fp4, kv_sf, kv_gs = kv_fp4_f, kv_sf_f, kv_gs_f
                else:
                    assert kv_pre_i8 is not None and kv_pre_sc is not None
                    kv_fp4, kv_sf, kv_gs = run_sm120_kv_norm_rope_nvfp4(
                        kv_pre_i8.view(bsz, seqlen, cfg.head_dim),
                        kv_pre_sc.view(bsz, seqlen, cfg.head_dim // 64) if is_b64 else kv_pre_sc.view(bsz, seqlen),
                        lw.kv_norm_w,
                        cos_i16,
                        sin_i16,
                        eps=cfg.norm_eps,
                        act_mode="blk64_i8" if is_b64 else "i8",
                        rope_dim=rd,
                        compiled=ks.kv_norm_rope_nvfp4_blk64 if (is_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4,
                    )
                window_kv = self._update_window_kv_cache_nvfp4(
                    lw, _Nvfp4KvCache(fp4=kv_fp4, sf=kv_sf, gscale=kv_gs), bsz, seqlen, start_pos, spec_snapshot
                )

            window_kv_len = window_kv.seq_len
            topk_idxs = _get_window_topk_idxs(win, bsz, seqlen, start_pos, dev)

            # 3. Optional compiled INT8 Compressor + Indexer.
            if lw.compress_ratio > 0:
                ratio = lw.compress_ratio
                compress_len = (start_pos + seqlen) // ratio
                offset = window_kv_len
                latent_i8: torch.Tensor | None = None
                latent_sc: torch.Tensor | None = None

                if lw.is_kv_source:
                    assert lw.compressor is not None and lw.compress_kv_cache is not None
                    need_lat = bool(lw.is_index_source and lw.indexer is not None and lw.indexer.owns_k)
                    comp_out = self._run_compressor_i8(
                        lw, lw.compressor, x_i8, x_sc, start_pos, need_latent=need_lat, spec_snapshot=spec_snapshot
                    )
                    if comp_out is not None:
                        c_kv_q, latent_i8, latent_sc = comp_out
                        c_start = start_pos // ratio
                        n_lat = c_kv_q.seq_len
                        lw.compress_kv_cache.fp4[:bsz, c_start : c_start + n_lat].copy_(c_kv_q.fp4)
                        lw.compress_kv_cache.sf[:bsz, c_start : c_start + n_lat].copy_(c_kv_q.sf)
                        lw.compress_kv_cache.gscale[:bsz, c_start : c_start + n_lat].copy_(c_kv_q.gscale)
                    self._shared_attn.compress_kv = lw.compress_kv_cache

                if lw.is_index_source:
                    if compress_len == 0:
                        compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=dev)
                    else:
                        assert lw.indexer is not None
                        compress_idxs = self._run_indexer_i8(
                            lw, lw.indexer, x_i8, x_sc, qr_i8, qr_sc, latent_i8, latent_sc, start_pos, offset
                        )
                    self._shared_attn.topk_idxs = compress_idxs
                else:
                    assert self._shared_attn.topk_idxs is not None
                    compress_idxs = self._shared_attn.topk_idxs
                    if compress_idxs.device != dev:
                        compress_idxs = compress_idxs.to(device=dev, non_blocking=True)
                        self._shared_attn.topk_idxs = compress_idxs

                assert self._shared_attn.compress_kv is not None
                comp_kv_full = self._shared_attn.compress_kv
                if comp_kv_full.device != dev:
                    comp_kv_full = comp_kv_full.to_device(dev)
                    self._shared_attn.compress_kv = comp_kv_full
                compress_kv = comp_kv_full.slice_batch_len(bsz, compress_len)
                kv_cat = _Nvfp4KvCache.cat_seq((window_kv, compress_kv)) if compress_len > 0 else window_kv
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
            else:
                kv_cat = window_kv

            # 4. NVFP4 Sparse Attention (INT8 Q + Q1.14 inv RoPE -> INT8 O) -> grouped wo_a -> wo_b (i8->i8)!
            tmp_f32, tmp_amax, tmp_done = ks.attn_workspace.ensure(m_tok, cfg.n_heads * cfg.head_dim)
            o_i8, o_sc = run_sm120_nvfp4_sparse_attn_i8(
                q_rope_i8,
                q_rope_sc,
                kv_cat.fp4,
                kv_cat.sf,
                kv_cat.gscale,
                lw.attn_sink,
                topk_idxs,
                cos_i16=cos_i16,
                sin_i16=sin_i16,
                rope_dim=rd,
                softmax_scale=cfg.head_dim ** -0.5,
                prng_seed=self._wire_seed(),
                tmp_f32=tmp_f32,
                tmp_amax_u32=tmp_amax,
                tmp_done=tmp_done,
                compiled=ks.nvfp4_sparse_attn_i8,
            )
            oa_i8, oa_sc = run_sm120_mxfp8_gemm(
                ks.mxfp8_wo_a_i8_to_blk64 if (is_b64 and ks.mxfp8_wo_a_i8_to_blk64 is not None) else ks.mxfp8_wo_a_i8_to_i8,
                act_mode="i8",
                out_mode=wm,
                a=o_i8.view(m_tok, cfg.o_groups, -1),
                a_scale=o_sc,
                w_fp8=lw.wo_a_w,
                w_scale=lw.wo_a_s,
                groups=cfg.o_groups,
                prng_seed=self._wire_seed(),
                workspace=ks.workspace,
            )
            if (
                ks.fused_wo_b_hc_post is not None
                and h_q is not None
                and h_s is not None
                and attn_post is not None
                and attn_comb is not None
            ):
                run_sm120_mxfp8_gemm(
                    ks.fused_wo_b_hc_post,
                    act_mode=wm,
                    out_mode=wm,
                    a=oa_i8,
                    a_scale=oa_sc,
                    w_fp8=lw.wo_b_w,
                    w_scale=lw.wo_b_s,
                    epilogue="hc_post_blk64",
                    h_q=h_q,
                    h_s=h_s,
                    post=attn_post,
                    comb=attn_comb,
                    inplace=True,
                    prng_seed=self._wire_seed(),
                    workspace=ks.workspace,
                )
                return None, None
            y_i8, y_sc = self._mxfp8_i8_to_i8(dev, oa_i8, oa_sc, lw.wo_b_w, lw.wo_b_s)
            return y_i8.view(bsz, seqlen, cfg.dim), (y_sc.view(bsz, seqlen, cfg.dim // 64) if is_b64 else y_sc.view(bsz, seqlen))

    # ------------------------------------------------------------------
    # Boundary #3 & #4: Zero-BF16 Router + Fused Shared + 2-Launch Grouped MoE
    # ------------------------------------------------------------------

    def _run_shared_expert_fused_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8_2d: torch.Tensor,
        x_sc_2d: torch.Tensor,
        *,
        workspace: Sm120WireGemmWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = lw.device
        ks = self._kernels[dev]
        ws = ks.workspace if workspace is None else workspace
        w13_extra: dict[str, Any] = {}
        if self.use_blk64_wires:
            if "act_mode" in _RUN_FUSED_W13_PARAMS:
                w13_extra["act_mode"] = "blk64_i8"
            if "out_mode" in _RUN_FUSED_W13_PARAMS:
                w13_extra["out_mode"] = "blk64_i8"
        mid_i8, mid_sc = run_sm120_moe_fused_w13_swiglu(
            ks.shared_w13_swiglu,
            a_i8=x_i8_2d,
            a_row_scale=x_sc_2d,
            w1_data=lw.shared_w1_w,
            w1_scale=lw.shared_w1_s,
            w3_data=lw.shared_w3_w,
            w3_scale=lw.shared_w3_s,
            prng_seed=self._wire_seed(),
            workspace=ws,
            **w13_extra,
        )
        return self._mxfp8_i8_to_i8(dev, mid_i8, mid_sc, lw.shared_w2_w, lw.shared_w2_s, workspace=ws)

    def _run_moe_grouped_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,  # [B, S, 5120] int8
        x_sc: torch.Tensor,  # [B, S] f32 or [B, S, 80] uint8
        *,
        h_q: torch.Tensor | None = None,
        h_s: torch.Tensor | None = None,
        ffn_post: torch.Tensor | None = None,
        ffn_comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """100% zero-BF16 MoE: Router + Fused Shared + 2-launch Grouped MoE (+ optional fused hc_post_blk64)."""
        cfg = self.cfg
        bsz, seqlen = int(x_i8.size(0)), int(x_i8.size(1))
        m_tok = bsz * seqlen
        dev = lw.device
        ks = self._kernels[dev]
        is_b64 = x_sc.dtype == torch.uint8
        wm: Literal["i8", "blk64_i8"] = "blk64_i8" if is_b64 else "i8"
        x_i8_2d = x_i8.view(m_tok, cfg.dim)
        x_sc_2d = x_sc.view(m_tok, cfg.dim // 64) if is_b64 else x_sc.view(m_tok)
        moe_cache = self.moe_caches[dev]
        compute_stream = torch.cuda.current_stream(dev)
        can_fuse_hc = (h_q is not None and h_s is not None and ffn_post is not None and ffn_comb is not None)
        gw13_extra: dict[str, Any] = {}
        gw2_extra: dict[str, Any] = {}
        if is_b64:
            if "act_mode" in _RUN_GROUPED_W13_PARAMS:
                gw13_extra["act_mode"] = "blk64_i8"
            if "out_mode" in _RUN_GROUPED_W13_PARAMS:
                gw13_extra["out_mode"] = "blk64_i8"
            if "act_mode" in _RUN_GROUPED_W2_PARAMS:
                gw2_extra["act_mode"] = "blk64_i8"
            if "shared_mode" in _RUN_GROUPED_W2_PARAMS:
                gw2_extra["shared_mode"] = "blk64_i8"

        with torch.cuda.device(dev):
            # 1. Compiled INT8/blk64 MoE Router (reuses x_i8 directly, 0 duplicate ffn_norm!).
            with self._profiler.phase("router", dev):
                topk_indices, topk_weights = run_sm120_moe_router_i8(
                    x_i8_2d,
                    x_sc_2d,
                    lw.gate_w_i8,
                    lw.gate_w_sc,
                    bias=lw.gate_bias_f32,
                    topk=cfg.n_activated_experts,
                    score_func=cfg.score_func,  # type: ignore[arg-type]
                    norm_topk_prob=cfg.norm_topk_prob,
                    route_scale=cfg.route_scale,
                    act_mode="blk64_i8" if is_b64 else "i8",
                    compiled=ks.moe_router_blk64 if (is_b64 and ks.moe_router_blk64 is not None) else ks.moe_router_i8,
                )

            # 2. Fused shared expert (w1+w3+SwiGLU MXFP8 -> w2 MXFP8).
            with self._profiler.phase("moe_shared", dev):
                sh_i8, sh_sc = self._run_shared_expert_fused_i8(lw, x_i8_2d, x_sc_2d)

            # 3. Ensure active experts in VRAM + 2-launch Grouped Indirect MoE (with fused shared_i8 + optional hc_post_blk64!).
            all_res = moe_cache.is_layer_all_vram_resident(lw.layer_id)
            layer_vram_slots = (
                moe_cache._protected_cache.num_vram_slots
                if (moe_cache._protected_cache is not None and lw.layer_id in moe_cache._protected_layer_set)
                else moe_cache.num_vram_slots
            )
            max_chunk_tok = (
                m_tok
                if (all_res or layer_vram_slots >= cfg.n_routed_experts)
                else max(1, layer_vram_slots // max(1, cfg.n_activated_experts))
            )

            if max_chunk_tok >= m_tok:
                t_m0 = time.perf_counter()
                routing = moe_cache.ensure_experts_for_gpu_routing(
                    lw.layer_id,
                    topk_indices,
                    compute_stream=compute_stream,
                    allow_sync=True,
                )
                if not routing.all_hit_vram:
                    self._profiler.add_host_ms("moe_miss", (time.perf_counter() - t_m0) * 1000.0)
                if routing.staged_expert_ids:
                    self._last_active_eids[lw.layer_id] = list(routing.staged_expert_ids)

                k_gw13, k_gw2, did_fuse_hc = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=can_fuse_hc)
                with self._profiler.phase("moe_routed", dev):
                    mid_i8, mid_sc = run_sm120_moe_grouped_w13_swiglu(
                        k_gw13,
                        a_i8=x_i8_2d,
                        a_row_scale=x_sc_2d,
                        topk_indices=topk_indices,
                        slab=routing.slab,
                        n_dim=cfg.moe_inter_dim,
                        k_dim=cfg.dim,
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                        **gw13_extra,
                    )
                    if did_fuse_hc:
                        run_sm120_moe_grouped_w2_reduce(
                            k_gw2,
                            mid_i8=mid_i8,
                            mid_scale=mid_sc,
                            topk_indices=topk_indices,
                            topk_weights=topk_weights,
                            slab=routing.slab,
                            n_dim=cfg.dim,
                            k_dim=cfg.moe_inter_dim,
                            out_mode=wm,
                            shared_i8=sh_i8,
                            shared_scale=sh_sc,
                            epilogue="hc_post_blk64",
                            h_q=h_q,
                            h_s=h_s,
                            post=ffn_post,
                            comb=ffn_comb,
                            inplace=True,
                            prng_seed=self._wire_seed(),
                            workspace=ks.workspace,
                            **gw2_extra,
                        )
                    else:
                        y_i8, y_sc = run_sm120_moe_grouped_w2_reduce(
                            k_gw2,
                            mid_i8=mid_i8,
                            mid_scale=mid_sc,
                            topk_indices=topk_indices,
                            topk_weights=topk_weights,
                            slab=routing.slab,
                            n_dim=cfg.dim,
                            k_dim=cfg.moe_inter_dim,
                            out_mode=wm,
                            shared_i8=sh_i8,
                            shared_scale=sh_sc,
                            prng_seed=self._wire_seed(),
                            workspace=ks.workspace,
                            **gw2_extra,
                        )
                moe_cache.mark_compute_submitted(compute_stream)
                nxt_l = self._next_layer_on_dev.get(lw.layer_id)
                if nxt_l is not None and not moe_cache.is_layer_all_vram_resident(nxt_l):
                    likely = self._last_active_eids.get(nxt_l)
                    if likely:
                        moe_cache.prefetch_layer_async(nxt_l, likely, allow_ssd=False)
                if did_fuse_hc:
                    return None, None
                return y_i8.view(bsz, seqlen, cfg.dim), (y_sc.view(bsz, seqlen, cfg.dim // 64) if is_b64 else y_sc.view(bsz, seqlen))
            else:
                y_i8 = torch.empty((m_tok, cfg.dim), dtype=torch.int8, device=dev)
                y_sc = (
                    torch.empty((m_tok, cfg.dim // 64), dtype=torch.uint8, device=dev)
                    if is_b64
                    else torch.empty((m_tok,), dtype=torch.float32, device=dev)
                )
                for m0 in range(0, m_tok, max_chunk_tok):
                    m1 = min(m_tok, m0 + max_chunk_tok)
                    t_m0 = time.perf_counter()
                    routing = moe_cache.ensure_experts_for_gpu_routing(
                        lw.layer_id,
                        topk_indices[m0:m1],
                        compute_stream=compute_stream,
                        allow_sync=True,
                    )
                    if not routing.all_hit_vram:
                        self._profiler.add_host_ms("moe_miss", (time.perf_counter() - t_m0) * 1000.0)
                    k_gw13, k_gw2, _ = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=False)
                    with self._profiler.phase("moe_routed", dev):
                        mid_i8, mid_sc = run_sm120_moe_grouped_w13_swiglu(
                            k_gw13,
                            a_i8=x_i8_2d[m0:m1],
                            a_row_scale=x_sc_2d[m0:m1],
                            topk_indices=topk_indices[m0:m1],
                            slab=routing.slab,
                            n_dim=cfg.moe_inter_dim,
                            k_dim=cfg.dim,
                            prng_seed=self._wire_seed(),
                            workspace=ks.workspace,
                            **gw13_extra,
                        )
                        run_sm120_moe_grouped_w2_reduce(
                            k_gw2,
                            mid_i8=mid_i8,
                            mid_scale=mid_sc,
                            topk_indices=topk_indices[m0:m1],
                            topk_weights=topk_weights[m0:m1],
                            slab=routing.slab,
                            n_dim=cfg.dim,
                            k_dim=cfg.moe_inter_dim,
                            out_mode=wm,
                            shared_i8=sh_i8[m0:m1],
                            shared_scale=sh_sc[m0:m1],
                            prng_seed=self._wire_seed(),
                            workspace=ks.workspace,
                            out=y_i8[m0:m1],
                            out_scale=y_sc[m0:m1],
                            **gw2_extra,
                        )
                    moe_cache.mark_compute_submitted(compute_stream)

            # 4. Non-blocking next-layer DDR5->VRAM async prefetch behind current compute!
            nxt_l = self._next_layer_on_dev.get(lw.layer_id)
            if nxt_l is not None and not moe_cache.is_layer_all_vram_resident(nxt_l):
                likely = self._last_active_eids.get(nxt_l)
                if likely:
                    moe_cache.prefetch_layer_async(nxt_l, likely, allow_ssd=False)

            return y_i8.view(bsz, seqlen, cfg.dim), (y_sc.view(bsz, seqlen, cfg.dim // 64) if is_b64 else y_sc.view(bsz, seqlen))

    # ------------------------------------------------------------------
    # Speedup #3: Steady-state M=1 CUDA Graph capture & replay
    # ------------------------------------------------------------------

    def _get_cg_workspace(self, dev: torch.device) -> tuple[Sm120WireGemmWorkspace, _Nvfp4AttnWorkspace]:
        """Return a dedicated immutable CUDA-Graph workspace (never resized by M>1 prefill/verify!)."""
        ws = self._cg_workspaces.get(dev)
        aws = self._cg_attn_workspaces.get(dev)
        if ws is not None and aws is not None:
            return ws, aws
        cfg = self.cfg
        ws = Sm120WireGemmWorkspace(dev)
        aws = _Nvfp4AttnWorkspace(dev)
        max_n = max(cfg.vocab_size, cfg.n_heads * cfg.head_dim, cfg.dim, cfg.moe_inter_dim)
        max_m = max(1, cfg.n_activated_experts)
        with torch.cuda.device(dev):
            ws.ensure_splitk(
                max_m, max_n, max_m, (max_n + 63) // 64, max(1, cfg.o_groups), 16,
                need_wire=True, split_planes=32, split_done_tiles=max_m * max(1, cfg.o_groups) * ((max_n + 63) // 64),
            )
            aws.ensure(1, cfg.n_heads * cfg.head_dim)
        self._cg_workspaces[dev] = ws
        self._cg_attn_workspaces[dev] = aws
        return ws, aws

    def _ensure_layer_cuda_graph(self, lw: _LayerWeightsAndCache) -> _LayerCudaGraphEntry | None:
        """Capture steady-state ``M=1`` CUDA Graph for a ``compress_ratio=0``, non-Engram layer."""
        if not self.cuda_graph_enabled or lw.compress_ratio != 0 or lw.engram is not None:
            return None
        existing = self._layer_graphs.get(lw.layer_id)
        if existing is not None:
            return existing

        cfg = self.cfg
        dev = lw.device
        ks = self._kernels[dev]
        cg_ws, cg_aws = self._get_cg_workspace(dev)
        moe_cache = self.moe_caches[dev]
        full_layer = moe_cache.is_layer_all_vram_resident(lw.layer_id)
        rd = cfg.rope_head_dim
        win = cfg.window_size

        with torch.cuda.device(dev):
            h_q_in = torch.zeros((1, 1, cfg.hc_mult, cfg.dim), dtype=torch.int8, device=dev)
            h_s_in = torch.full((1, 1, cfg.hc_mult, cfg.dim // 64), 127, dtype=torch.uint8, device=dev)
            pre_in = torch.zeros((1, 1, cfg.hc_mult), dtype=torch.float32, device=dev)
            pre_in[:, :, 0] = 1.0
            cos_in = lw.rope_cos_i16[0:1].clone()
            sin_in = lw.rope_sin_i16[0:1].clone()
            slot_in = torch.zeros((1,), dtype=torch.int32, device=dev)
            topk_idxs_in = torch.full((1, 1, win), -1, dtype=torch.int32, device=dev)
            topk_idxs_in[0, 0, 0] = 0

            # Save slot 0 before warmup/capture so we never corrupt live KV cache!
            saved_fp4 = lw.window_kv_cache.fp4[0, 0].clone()
            saved_sf = lw.window_kv_cache.sf[0, 0].clone()
            saved_gs = lw.window_kv_cache.gscale[0, 0].clone()

            is_b64 = self.use_blk64_wires
            wm: Literal["i8", "blk64_i8"] = self.wire_mode
            sh_w13_extra: dict[str, Any] = {}
            gw13_extra: dict[str, Any] = {}
            gw2_extra: dict[str, Any] = {}
            if is_b64:
                if "act_mode" in _RUN_FUSED_W13_PARAMS:
                    sh_w13_extra["act_mode"] = "blk64_i8"
                if "out_mode" in _RUN_FUSED_W13_PARAMS:
                    sh_w13_extra["out_mode"] = "blk64_i8"
                if "act_mode" in _RUN_GROUPED_W13_PARAMS:
                    gw13_extra["act_mode"] = "blk64_i8"
                if "out_mode" in _RUN_GROUPED_W13_PARAMS:
                    gw13_extra["out_mode"] = "blk64_i8"
                if "act_mode" in _RUN_GROUPED_W2_PARAMS:
                    gw2_extra["act_mode"] = "blk64_i8"
                if "shared_mode" in _RUN_GROUPED_W2_PARAMS:
                    gw2_extra["shared_mode"] = "blk64_i8"

            def _body() -> tuple[Any, ...]:
                x_i8, x_sc, attn_pre, attn_post, attn_comb = run_sm120_hc_mix_pre_norm(
                    h_q_in, h_s_in, lw.hc_attn_fn_q, lw.hc_attn_fn_sc, lw.hc_attn_scale, lw.hc_attn_base,
                    lw.attn_norm_w, pre_in=pre_in, sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, out_mode=wm, prng_seed=0,
                    compiled=ks.hc_mix_pre_norm_blk64 if (is_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm,
                )
                x2 = x_i8.view(1, cfg.dim)
                xs = x_sc.view(1, cfg.dim // 64) if is_b64 else x_sc.view(1)
                kv_done = False
                if ks.fused_wq_a_wkv is not None:
                    if ks.fused_wq_a_wkv_ep2 == "kv_norm_rope_nvfp4":
                        (qr_p_i8, qr_p_sc), _ = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                            ks.fused_wq_a_wkv, act_mode=wm, out_mode1=wm, out_mode2=wm,
                            a=x2, a_scale=xs, w1_fp8=lw.wq_a_w, w1_scale=lw.wq_a_s,
                            w2_fp8=lw.wkv_w, w2_scale=lw.wkv_s, epilogue1="none", epilogue2="kv_norm_rope_nvfp4",
                            prng_seed=0, workspace=cg_ws, cos_i16=cos_in, sin_i16=sin_in, rope_dim=rd,
                            kv_norm_w=lw.kv_norm_w, dst_slots=slot_in,
                            out2_fp4=lw.window_kv_cache.fp4[0], out2_sf=lw.window_kv_cache.sf[0],
                            out2_gscale=lw.window_kv_cache.gscale[0],
                        )
                        kv_done = True
                    else:
                        (qr_p_i8, qr_p_sc), (kvp_i8, kvp_sc) = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                            ks.fused_wq_a_wkv, act_mode=wm, out_mode1=wm, out_mode2=wm,
                            a=x2, a_scale=xs, w1_fp8=lw.wq_a_w, w1_scale=lw.wq_a_s,
                            w2_fp8=lw.wkv_w, w2_scale=lw.wkv_s, epilogue1="none", epilogue2="none",
                            prng_seed=0, workspace=cg_ws,
                        )
                else:
                    qr_p_i8, qr_p_sc = self._mxfp8_i8_to_i8(dev, x2, xs, lw.wq_a_w, lw.wq_a_s, workspace=cg_ws)
                    if ks.fused_wkv_kvnorm is not None:
                        run_sm120_mxfp8_gemm(
                            ks.fused_wkv_kvnorm, act_mode=wm, out_mode=wm, a=x2, a_scale=xs,
                            w_fp8=lw.wkv_w, w_scale=lw.wkv_s, epilogue="kv_norm_rope_nvfp4",
                            head_dim=cfg.head_dim, cos_i16=cos_in, sin_i16=sin_in, rope_dim=rd,
                            kv_norm_w=lw.kv_norm_w, dst_slots=slot_in,
                            out_fp4=lw.window_kv_cache.fp4[0], out_sf=lw.window_kv_cache.sf[0],
                            out_gscale=lw.window_kv_cache.gscale[0], prng_seed=0, workspace=cg_ws,
                        )
                        kv_done = True
                    else:
                        kvp_i8, kvp_sc = self._mxfp8_i8_to_i8(dev, x2, xs, lw.wkv_w, lw.wkv_s, workspace=cg_ws)

                if is_b64 and ks.swar_rmsnorm_blk64_q is not None:
                    qr_i8, qr_sc = run_sm120_swar_rmsnorm_blk64(
                        qr_p_i8, qr_p_sc, lw.q_norm_w, eps=cfg.norm_eps,
                        act_mode="blk64_i8", out_mode="blk64_i8", prng_seed=0, compiled=ks.swar_rmsnorm_blk64_q,
                    )
                else:
                    qr_i8, qr_sc = self._swar_rmsnorm_i8(dev, ks.swar_rmsnorm_i8_q, qr_p_i8, qr_p_sc, lw.q_norm_w, cfg.q_lora_rank)

                if ks.fused_wq_b_qrope is not None:
                    q_r_i8, q_r_sc = run_sm120_mxfp8_gemm(
                        ks.fused_wq_b_qrope, act_mode=wm, out_mode="i8", a=qr_i8, a_scale=qr_sc,
                        w_fp8=lw.wq_b_w, w_scale=lw.wq_b_s, epilogue="q14_rope", head_dim=cfg.head_dim,
                        cos_i16=cos_in, sin_i16=sin_in, rope_dim=rd, prng_seed=0, workspace=cg_ws,
                    )
                    q_r_i8 = q_r_i8.view(1, 1, cfg.n_heads, cfg.head_dim)
                    q_r_sc = q_r_sc.view(1, 1, cfg.n_heads)
                else:
                    qp_i8, qp_sc = self._mxfp8_i8_to_i8(dev, qr_i8, qr_sc, lw.wq_b_w, lw.wq_b_s, workspace=cg_ws)
                    q_r_i8, q_r_sc = run_sm120_q_rope_i8(
                        qp_i8.view(1, 1, cfg.n_heads, cfg.head_dim),
                        qp_sc.view(1, 1, cfg.n_heads, cfg.head_dim // 64) if is_b64 else qp_sc.view(1, 1),
                        cos_in, sin_in, rope_dim=rd, inverse=False, act_mode=wm, prng_seed=0,
                        compiled=ks.q_rope_blk64_attn if (is_b64 and ks.q_rope_blk64_attn is not None) else ks.q_rope_i8_attn,
                    )
                if not kv_done:
                    run_sm120_kv_norm_rope_nvfp4(
                        kvp_i8.view(1, 1, cfg.head_dim),
                        kvp_sc.view(1, 1, cfg.head_dim // 64) if is_b64 else kvp_sc.view(1, 1),
                        lw.kv_norm_w, cos_in, sin_in, eps=cfg.norm_eps, act_mode=wm, rope_dim=rd, dst_slots=slot_in,
                        out_fp4=lw.window_kv_cache.fp4[0], out_sf=lw.window_kv_cache.sf[0],
                        out_gscale=lw.window_kv_cache.gscale[0],
                        compiled=ks.kv_norm_rope_nvfp4_blk64 if (is_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4,
                    )
                tmp_f32, tmp_amax, tmp_done = cg_aws.ensure(1, cfg.n_heads * cfg.head_dim)
                o_i8, o_sc = run_sm120_nvfp4_sparse_attn_i8(
                    q_r_i8, q_r_sc, lw.window_kv_cache.fp4[:1], lw.window_kv_cache.sf[:1], lw.window_kv_cache.gscale[:1],
                    lw.attn_sink, topk_idxs_in, cos_i16=cos_in, sin_i16=sin_in, rope_dim=rd,
                    softmax_scale=cfg.head_dim ** -0.5, prng_seed=0,
                    tmp_f32=tmp_f32, tmp_amax_u32=tmp_amax, tmp_done=tmp_done, compiled=ks.nvfp4_sparse_attn_i8,
                )
                oa_i8, oa_sc = run_sm120_mxfp8_gemm(
                    ks.mxfp8_wo_a_i8_to_blk64 if (is_b64 and ks.mxfp8_wo_a_i8_to_blk64 is not None) else ks.mxfp8_wo_a_i8_to_i8,
                    act_mode="i8", out_mode=wm, a=o_i8.view(1, cfg.o_groups, -1), a_scale=o_sc,
                    w_fp8=lw.wo_a_w, w_scale=lw.wo_a_s, groups=cfg.o_groups, prng_seed=0, workspace=cg_ws,
                )
                if ks.fused_wo_b_hc_post is not None:
                    run_sm120_mxfp8_gemm(
                        ks.fused_wo_b_hc_post, act_mode=wm, out_mode=wm, a=oa_i8, a_scale=oa_sc,
                        w_fp8=lw.wo_b_w, w_scale=lw.wo_b_s, epilogue="hc_post_blk64",
                        h_q=h_q_in, h_s=h_s_in, post=attn_post, comb=attn_comb, inplace=True,
                        prng_seed=0, workspace=cg_ws,
                    )
                else:
                    ya_i8, ya_sc = self._mxfp8_i8_to_i8(dev, oa_i8, oa_sc, lw.wo_b_w, lw.wo_b_s, workspace=cg_ws)
                    run_sm120_hc_post_blk64_i8(
                        ya_i8.view(1, 1, cfg.dim), ya_sc.view(1, 1, cfg.dim // 64) if is_b64 else ya_sc.view(1, 1),
                        h_q_in, h_s_in, attn_post, attn_comb, act_mode=wm, inplace=True, prng_seed=0,
                        compiled=ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8,
                    )
                xf_i8, xf_sc, ffn_pre, ffn_post, ffn_comb = run_sm120_hc_mix_pre_norm(
                    h_q_in, h_s_in, lw.hc_ffn_fn_q, lw.hc_ffn_fn_sc, lw.hc_ffn_scale, lw.hc_ffn_base,
                    lw.ffn_norm_w, pre_in=attn_pre, sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, out_mode=wm, prng_seed=0,
                    compiled=ks.hc_mix_pre_norm_blk64 if (is_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm,
                )
                xf2 = xf_i8.view(1, cfg.dim)
                xfs = xf_sc.view(1, cfg.dim // 64) if is_b64 else xf_sc.view(1)
                r_idx, r_wt = run_sm120_moe_router_i8(
                    xf2, xfs, lw.gate_w_i8, lw.gate_w_sc, bias=lw.gate_bias_f32,
                    topk=cfg.n_activated_experts, score_func=cfg.score_func,  # type: ignore[arg-type]
                    norm_topk_prob=cfg.norm_topk_prob, route_scale=cfg.route_scale, act_mode=wm,
                    compiled=ks.moe_router_blk64 if (is_b64 and ks.moe_router_blk64 is not None) else ks.moe_router_i8,
                )
                sh_mid_i8, sh_mid_sc = run_sm120_moe_fused_w13_swiglu(
                    ks.shared_w13_swiglu, a_i8=xf2, a_row_scale=xfs,
                    w1_data=lw.shared_w1_w, w1_scale=lw.shared_w1_s, w3_data=lw.shared_w3_w, w3_scale=lw.shared_w3_s,
                    prng_seed=0, workspace=cg_ws, **sh_w13_extra,
                )
                sh_i8, sh_sc = self._mxfp8_i8_to_i8(dev, sh_mid_i8, sh_mid_sc, lw.shared_w2_w, lw.shared_w2_s, workspace=cg_ws)
                if full_layer:
                    routing = moe_cache.ensure_experts_for_gpu_routing(
                        lw.layer_id, r_idx, allow_sync=False
                    )
                    k_gw13, k_gw2, did_fuse_hc = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=True)
                    m_i8, m_sc = run_sm120_moe_grouped_w13_swiglu(
                        k_gw13, a_i8=xf2, a_row_scale=xfs, topk_indices=r_idx, slab=routing.slab,
                        n_dim=cfg.moe_inter_dim, k_dim=cfg.dim, prng_seed=0, workspace=cg_ws, **gw13_extra,
                    )
                    if did_fuse_hc:
                        run_sm120_moe_grouped_w2_reduce(
                            k_gw2, mid_i8=m_i8, mid_scale=m_sc, topk_indices=r_idx, topk_weights=r_wt, slab=routing.slab,
                            n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm, shared_i8=sh_i8, shared_scale=sh_sc,
                            epilogue="hc_post_blk64", h_q=h_q_in, h_s=h_s_in, post=ffn_post, comb=ffn_comb, inplace=True,
                            prng_seed=0, workspace=cg_ws, **gw2_extra,
                        )
                    else:
                        ym_i8, ym_sc = run_sm120_moe_grouped_w2_reduce(
                            k_gw2, mid_i8=m_i8, mid_scale=m_sc, topk_indices=r_idx, topk_weights=r_wt, slab=routing.slab,
                            n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm, shared_i8=sh_i8, shared_scale=sh_sc,
                            prng_seed=0, workspace=cg_ws, **gw2_extra,
                        )
                        run_sm120_hc_post_blk64_i8(
                            ym_i8.view(1, 1, cfg.dim), ym_sc.view(1, 1, cfg.dim // 64) if is_b64 else ym_sc.view(1, 1),
                            h_q_in, h_s_in, ffn_post, ffn_comb, act_mode=wm, inplace=True, prng_seed=0,
                            compiled=ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8,
                        )
                    return (ffn_pre,)
                return (ffn_pre, ffn_post, ffn_comb, xf2, xfs, r_idx, r_wt, sh_i8, sh_sc)

            # Warmup on a side stream before capture.
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                _body()
            torch.cuda.current_stream(dev).wait_stream(s_cap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                outs = _body()

            # Restore live KV slot 0 cleanly!
            lw.window_kv_cache.fp4[0, 0].copy_(saved_fp4)
            lw.window_kv_cache.sf[0, 0].copy_(saved_sf)
            lw.window_kv_cache.gscale[0, 0].copy_(saved_gs)

        if full_layer:
            entry = _LayerCudaGraphEntry(
                layer_id=lw.layer_id,
                full_layer=True,
                graph=g,
                h_q_in=h_q_in,
                h_s_in=h_s_in,
                pre_in=pre_in,
                cos_in=cos_in,
                sin_in=sin_in,
                slot_in=slot_in,
                topk_idxs_in=topk_idxs_in,
                ffn_pre_out=outs[0],
            )
        else:
            entry = _LayerCudaGraphEntry(
                layer_id=lw.layer_id,
                full_layer=False,
                graph=g,
                h_q_in=h_q_in,
                h_s_in=h_s_in,
                pre_in=pre_in,
                cos_in=cos_in,
                sin_in=sin_in,
                slot_in=slot_in,
                topk_idxs_in=topk_idxs_in,
                ffn_pre_out=outs[0],
                ffn_post_out=outs[1],
                ffn_comb_out=outs[2],
                x_ffn_i8_out=outs[3],
                x_ffn_sc_out=outs[4],
                router_idx_out=outs[5],
                router_wt_out=outs[6],
                shared_i8_out=outs[7],
                shared_sc_out=outs[8],
            )
        self._layer_graphs[lw.layer_id] = entry
        return entry

    def _ensure_ffn_cuda_graph(self, lw: _LayerWeightsAndCache) -> _FfnCudaGraphEntry | None:
        """Capture steady-state ``M=1`` FFN sub-block CUDA Graph for layers 1..39."""
        if not self.cuda_graph_enabled:
            return None
        existing = self._ffn_graphs.get(lw.layer_id)
        if existing is not None:
            return existing

        cfg = self.cfg
        dev = lw.device
        ks = self._kernels[dev]
        cg_ws, _ = self._get_cg_workspace(dev)
        moe_cache = self.moe_caches[dev]
        full_ffn = moe_cache.is_layer_all_vram_resident(lw.layer_id)

        with torch.cuda.device(dev):
            h_q_in = torch.zeros((1, 1, cfg.hc_mult, cfg.dim), dtype=torch.int8, device=dev)
            h_s_in = torch.full((1, 1, cfg.hc_mult, cfg.dim // 64), 127, dtype=torch.uint8, device=dev)
            pre_in = torch.zeros((1, 1, cfg.hc_mult), dtype=torch.float32, device=dev)
            pre_in[:, :, 0] = 1.0

            is_b64 = self.use_blk64_wires
            wm: Literal["i8", "blk64_i8"] = self.wire_mode
            sh_w13_extra: dict[str, Any] = {}
            gw13_extra: dict[str, Any] = {}
            gw2_extra: dict[str, Any] = {}
            if is_b64:
                if "act_mode" in _RUN_FUSED_W13_PARAMS:
                    sh_w13_extra["act_mode"] = "blk64_i8"
                if "out_mode" in _RUN_FUSED_W13_PARAMS:
                    sh_w13_extra["out_mode"] = "blk64_i8"
                if "act_mode" in _RUN_GROUPED_W13_PARAMS:
                    gw13_extra["act_mode"] = "blk64_i8"
                if "out_mode" in _RUN_GROUPED_W13_PARAMS:
                    gw13_extra["out_mode"] = "blk64_i8"
                if "act_mode" in _RUN_GROUPED_W2_PARAMS:
                    gw2_extra["act_mode"] = "blk64_i8"
                if "shared_mode" in _RUN_GROUPED_W2_PARAMS:
                    gw2_extra["shared_mode"] = "blk64_i8"

            def _ffn_body() -> tuple[Any, ...]:
                xf_i8, xf_sc, ffn_pre, ffn_post, ffn_comb = run_sm120_hc_mix_pre_norm(
                    h_q_in, h_s_in, lw.hc_ffn_fn_q, lw.hc_ffn_fn_sc, lw.hc_ffn_scale, lw.hc_ffn_base,
                    lw.ffn_norm_w, pre_in=pre_in, sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, out_mode=wm, prng_seed=0,
                    compiled=ks.hc_mix_pre_norm_blk64 if (is_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm,
                )
                xf2 = xf_i8.view(1, cfg.dim)
                xfs = xf_sc.view(1, cfg.dim // 64) if is_b64 else xf_sc.view(1)
                r_idx, r_wt = run_sm120_moe_router_i8(
                    xf2, xfs, lw.gate_w_i8, lw.gate_w_sc, bias=lw.gate_bias_f32,
                    topk=cfg.n_activated_experts, score_func=cfg.score_func,  # type: ignore[arg-type]
                    norm_topk_prob=cfg.norm_topk_prob, route_scale=cfg.route_scale, act_mode=wm,
                    compiled=ks.moe_router_blk64 if (is_b64 and ks.moe_router_blk64 is not None) else ks.moe_router_i8,
                )
                sh_mid_i8, sh_mid_sc = run_sm120_moe_fused_w13_swiglu(
                    ks.shared_w13_swiglu, a_i8=xf2, a_row_scale=xfs,
                    w1_data=lw.shared_w1_w, w1_scale=lw.shared_w1_s, w3_data=lw.shared_w3_w, w3_scale=lw.shared_w3_s,
                    prng_seed=0, workspace=cg_ws, **sh_w13_extra,
                )
                sh_i8, sh_sc = self._mxfp8_i8_to_i8(dev, sh_mid_i8, sh_mid_sc, lw.shared_w2_w, lw.shared_w2_s, workspace=cg_ws)
                if full_ffn:
                    routing = moe_cache.ensure_experts_for_gpu_routing(lw.layer_id, r_idx, allow_sync=False)
                    k_gw13, k_gw2, did_fuse_hc = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=True)
                    m_i8, m_sc = run_sm120_moe_grouped_w13_swiglu(
                        k_gw13, a_i8=xf2, a_row_scale=xfs, topk_indices=r_idx, slab=routing.slab,
                        n_dim=cfg.moe_inter_dim, k_dim=cfg.dim, prng_seed=0, workspace=cg_ws, **gw13_extra,
                    )
                    if did_fuse_hc:
                        run_sm120_moe_grouped_w2_reduce(
                            k_gw2, mid_i8=m_i8, mid_scale=m_sc, topk_indices=r_idx, topk_weights=r_wt, slab=routing.slab,
                            n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm, shared_i8=sh_i8, shared_scale=sh_sc,
                            epilogue="hc_post_blk64", h_q=h_q_in, h_s=h_s_in, post=ffn_post, comb=ffn_comb, inplace=True,
                            prng_seed=0, workspace=cg_ws, **gw2_extra,
                        )
                    else:
                        ym_i8, ym_sc = run_sm120_moe_grouped_w2_reduce(
                            k_gw2, mid_i8=m_i8, mid_scale=m_sc, topk_indices=r_idx, topk_weights=r_wt, slab=routing.slab,
                            n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm, shared_i8=sh_i8, shared_scale=sh_sc,
                            prng_seed=0, workspace=cg_ws, **gw2_extra,
                        )
                        run_sm120_hc_post_blk64_i8(
                            ym_i8.view(1, 1, cfg.dim), ym_sc.view(1, 1, cfg.dim // 64) if is_b64 else ym_sc.view(1, 1),
                            h_q_in, h_s_in, ffn_post, ffn_comb, act_mode=wm, inplace=True, prng_seed=0,
                            compiled=ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8,
                        )
                    return (ffn_pre,)
                return (ffn_pre, ffn_post, ffn_comb, xf2, xfs, r_idx, r_wt, sh_i8, sh_sc)

            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                _ffn_body()
            torch.cuda.current_stream(dev).wait_stream(s_cap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                outs = _ffn_body()

        if full_ffn:
            entry = _FfnCudaGraphEntry(
                layer_id=lw.layer_id, full_ffn=True, graph=g,
                h_q_in=h_q_in, h_s_in=h_s_in, pre_in=pre_in, ffn_pre_out=outs[0],
            )
        else:
            entry = _FfnCudaGraphEntry(
                layer_id=lw.layer_id, full_ffn=False, graph=g,
                h_q_in=h_q_in, h_s_in=h_s_in, pre_in=pre_in,
                ffn_pre_out=outs[0], ffn_post_out=outs[1], ffn_comb_out=outs[2],
                x_ffn_i8_out=outs[3], x_ffn_sc_out=outs[4],
                router_idx_out=outs[5], router_wt_out=outs[6],
                shared_i8_out=outs[7], shared_sc_out=outs[8],
            )
        self._ffn_graphs[lw.layer_id] = entry
        return entry

    def _ensure_head_cuda_graph(self) -> _HeadCudaGraphEntry | None:
        if not self.cuda_graph_enabled or not self.load_embed_head:
            return None
        if self._head_graph is not None:
            return self._head_graph
        assert self.final_norm_weight is not None and self.head_w_i8 is not None and self.head_w_sc is not None
        cfg = self.cfg
        last_dev = self.devices[-1]
        ks = self._kernels[last_dev]
        cg_ws, _ = self._get_cg_workspace(last_dev)
        last_lw = self.layers[self.active_layers[-1]]
        with torch.cuda.device(last_dev):
            h_q_in = torch.zeros((1, 1, cfg.hc_mult, cfg.dim), dtype=torch.int8, device=last_dev)
            h_s_in = torch.full((1, 1, cfg.hc_mult, cfg.dim // 64), 127, dtype=torch.uint8, device=last_dev)
            pre_in = torch.zeros((1, 1, cfg.hc_mult), dtype=torch.float32, device=last_dev)
            pre_in[:, :, 0] = 1.0

            def _head_body() -> torch.Tensor:
                xn_i8, xn_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                    h_q_in, h_s_in, last_lw.hc_ffn_fn_q, last_lw.hc_ffn_fn_sc, last_lw.hc_ffn_scale, last_lw.hc_ffn_base,
                    self.final_norm_weight, pre_in=pre_in, sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, prng_seed=0, compiled=ks.hc_mix_pre_norm,
                )
                return run_sm120_i8_perchannel_gemm(
                    ks.i8_pc_i32, out_mode="i32", a_i8=xn_i8.view(1, cfg.dim), w_i8=self.head_w_i8,
                    a_row_scale=xn_sc.view(1), w_col_scale=self.head_w_sc, workspace=cg_ws,
                )

            s_cap = torch.cuda.Stream(device=last_dev)
            s_cap.wait_stream(torch.cuda.current_stream(last_dev))
            with torch.cuda.stream(s_cap):
                _head_body()
            torch.cuda.current_stream(last_dev).wait_stream(s_cap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                logits_out = _head_body()

        self._head_graph = _HeadCudaGraphEntry(
            graph=g, h_q_in=h_q_in, h_s_in=h_s_in, pre_in=pre_in, logits_i32_out=logits_out
        )
        return self._head_graph

    # ------------------------------------------------------------------
    # Single-layer & full-model 40-layer forward pass (100% zero-BF16!)
    # ------------------------------------------------------------------

    def run_layer_blk64(
        self,
        layer_id: int,
        h_q: torch.Tensor,
        h_s: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        engram_handle: EngramSafetensors1214PrefetchHandle | None = None,
        spec_snapshot: _SpecVerifySnapshot | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one DeepSeek-V4.1-Flash-1214 block on block-64 INT8 residual ``(h_q, h_s)``."""
        lw = self.layers[layer_id]
        cfg = self.cfg
        dev = lw.device
        ks = self._kernels[dev]
        bsz, seqlen = int(h_q.size(0)), int(h_q.size(1))

        with allow_compiler_frontend("deepseek_v41_flash_run_layer"):
            if h_q.device != dev:
                h_q = h_q.to(device=dev, non_blocking=True)
                h_s = h_s.to(device=dev, non_blocking=True)
            if pre_mix.device != dev:
                pre_mix = pre_mix.to(device=dev, non_blocking=True)

            with torch.cuda.device(dev):
                # CUDA Graph fast path for steady-state M=1 decode on compress_ratio=0 non-Engram layers.
                if (
                    self.cuda_graph_enabled
                    and bsz == 1
                    and seqlen == 1
                    and start_pos > 0
                    and spec_snapshot is None
                    and lw.compress_ratio == 0
                    and lw.engram is None
                ):
                    cg = self._ensure_layer_cuda_graph(lw)
                    if cg is not None:
                        cg.h_q_in.copy_(h_q)
                        cg.h_s_in.copy_(h_s)
                        cg.pre_in.copy_(pre_mix)
                        cg.cos_in.copy_(lw.rope_cos_i16[start_pos : start_pos + 1])
                        cg.sin_in.copy_(lw.rope_sin_i16[start_pos : start_pos + 1])
                        cg.slot_in.fill_(start_pos % cfg.window_size)
                        cg.topk_idxs_in.copy_(_get_window_topk_idxs(cfg.window_size, 1, 1, start_pos, dev))
                        if cg.full_layer:
                            with self._profiler.phase("attn", dev):
                                cg.graph.replay()
                            self._cuda_graph_replays += 1
                            return cg.h_q_in, cg.h_s_in, cg.ffn_pre_out
                        with self._profiler.phase("attn", dev):
                            cg.graph.replay()
                        self._cuda_graph_replays += 1
                        assert (
                            cg.x_ffn_i8_out is not None
                            and cg.x_ffn_sc_out is not None
                            and cg.router_idx_out is not None
                            and cg.router_wt_out is not None
                            and cg.shared_i8_out is not None
                            and cg.shared_sc_out is not None
                            and cg.ffn_post_out is not None
                            and cg.ffn_comb_out is not None
                        )
                        moe_cache = self.moe_caches[dev]
                        compute_stream = torch.cuda.current_stream(dev)
                        t_m0 = time.perf_counter()
                        routing = moe_cache.ensure_experts_for_gpu_routing(
                            lw.layer_id, cg.router_idx_out, compute_stream=compute_stream, allow_sync=True
                        )
                        if not routing.all_hit_vram:
                            self._profiler.add_host_ms("moe_miss", (time.perf_counter() - t_m0) * 1000.0)
                        if routing.staged_expert_ids:
                            self._last_active_eids[lw.layer_id] = list(routing.staged_expert_ids)
                        is_b64 = self.use_blk64_wires
                        wm = self.wire_mode
                        gw13_extra: dict[str, Any] = {}
                        gw2_extra: dict[str, Any] = {}
                        if is_b64:
                            if "act_mode" in _RUN_GROUPED_W13_PARAMS:
                                gw13_extra["act_mode"] = "blk64_i8"
                            if "out_mode" in _RUN_GROUPED_W13_PARAMS:
                                gw13_extra["out_mode"] = "blk64_i8"
                            if "act_mode" in _RUN_GROUPED_W2_PARAMS:
                                gw2_extra["act_mode"] = "blk64_i8"
                            if "shared_mode" in _RUN_GROUPED_W2_PARAMS:
                                gw2_extra["shared_mode"] = "blk64_i8"
                        k_gw13, k_gw2, did_fuse_hc = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=True)
                        with self._profiler.phase("moe_routed", dev):
                            mid_i8, mid_sc = run_sm120_moe_grouped_w13_swiglu(
                                k_gw13, a_i8=cg.x_ffn_i8_out, a_row_scale=cg.x_ffn_sc_out,
                                topk_indices=cg.router_idx_out, slab=routing.slab,
                                n_dim=cfg.moe_inter_dim, k_dim=cfg.dim, prng_seed=self._wire_seed(),
                                workspace=ks.workspace, **gw13_extra,
                            )
                            if did_fuse_hc:
                                run_sm120_moe_grouped_w2_reduce(
                                    k_gw2, mid_i8=mid_i8, mid_scale=mid_sc,
                                    topk_indices=cg.router_idx_out, topk_weights=cg.router_wt_out, slab=routing.slab,
                                    n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm,
                                    shared_i8=cg.shared_i8_out, shared_scale=cg.shared_sc_out,
                                    epilogue="hc_post_blk64", h_q=cg.h_q_in, h_s=cg.h_s_in,
                                    post=cg.ffn_post_out, comb=cg.ffn_comb_out, inplace=True,
                                    prng_seed=self._wire_seed(), workspace=ks.workspace, **gw2_extra,
                                )
                                ym_i8, ym_sc = None, None
                            else:
                                ym_i8, ym_sc = run_sm120_moe_grouped_w2_reduce(
                                    k_gw2, mid_i8=mid_i8, mid_scale=mid_sc,
                                    topk_indices=cg.router_idx_out, topk_weights=cg.router_wt_out, slab=routing.slab,
                                    n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm,
                                    shared_i8=cg.shared_i8_out, shared_scale=cg.shared_sc_out,
                                    prng_seed=self._wire_seed(), workspace=ks.workspace, **gw2_extra,
                                )
                        moe_cache.mark_compute_submitted(compute_stream)
                        nxt_l = self._next_layer_on_dev.get(lw.layer_id)
                        if nxt_l is not None and not moe_cache.is_layer_all_vram_resident(nxt_l):
                            likely = self._last_active_eids.get(nxt_l)
                            if likely:
                                moe_cache.prefetch_layer_async(nxt_l, likely, allow_ssd=False)
                        if ym_i8 is not None and ym_sc is not None:
                            with self._profiler.phase("hc_norm", dev):
                                h_q_out, h_s_out = run_sm120_hc_post_blk64_i8(
                                    ym_i8.view(1, 1, cfg.dim),
                                    ym_sc.view(1, 1, cfg.dim // 64) if is_b64 else ym_sc.view(1, 1),
                                    cg.h_q_in, cg.h_s_in, cg.ffn_post_out, cg.ffn_comb_out,
                                    act_mode=wm, inplace=True, prng_seed=self._wire_seed(),
                                    compiled=ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8,
                                )
                        else:
                            h_q_out, h_s_out = cg.h_q_in, cg.h_s_in
                        return h_q_out, h_s_out, cg.ffn_pre_out

                # Engram (layers 1 & 14): mxfp8_raw SSD -> INT8 wire -> QK-gate directly on (h_q, h_s)!
                if lw.engram is not None:
                    if engram_handle is None:
                        raise RuntimeError(f"Layer {layer_id} requires engram_handle for Engram lookup")
                    with self._profiler.phase("engram", dev):
                        engram_dev = engram_handle.device
                        lookup_raw = engram_handle.materialize_layer(
                            layer_id, compute_stream=torch.cuda.current_stream(engram_dev)
                        )
                        if not (isinstance(lookup_raw, tuple) and len(lookup_raw) == 2):
                            raise RuntimeError(
                                f"Expected Engram output_mode='mxfp8_raw' (weight_u8, scale_u8) tuple, "
                                f"got {type(lookup_raw).__name__}"
                            )
                        h_q, h_s = self._run_engram_blk64(lw, h_q, h_s, lookup_raw[0], lookup_raw[1])

                is_b64 = self.use_blk64_wires
                wm = self.wire_mode
                hc_pre_k = ks.hc_mix_pre_norm_blk64 if (is_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm
                hc_post_k = ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8

                # Attention sub-block: fused hc_mix_pre_norm -> zero-BF16 attention (+ optional fused hc_post)!
                with self._profiler.phase("hc_norm", dev):
                    x_i8, x_sc, attn_pre, attn_post, attn_comb = run_sm120_hc_mix_pre_norm(
                        h_q,
                        h_s,
                        lw.hc_attn_fn_q,
                        lw.hc_attn_fn_sc,
                        lw.hc_attn_scale,
                        lw.hc_attn_base,
                        lw.attn_norm_w,
                        pre_in=pre_mix,
                        out_mode=wm,
                        sinkhorn_iters=cfg.hc_sinkhorn_iters,
                        norm_eps=cfg.norm_eps,
                        hc_eps=cfg.hc_eps,
                        prng_seed=self._wire_seed(),
                        compiled=hc_pre_k,
                    )
                with self._profiler.phase("attn", dev):
                    y_attn_i8, y_attn_sc = self._run_attention_i8(
                        lw,
                        x_i8,
                        x_sc,
                        start_pos,
                        spec_snapshot=spec_snapshot,
                        h_q=h_q,
                        h_s=h_s,
                        attn_post=attn_post,
                        attn_comb=attn_comb,
                    )
                if y_attn_i8 is not None and y_attn_sc is not None:
                    with self._profiler.phase("hc_norm", dev):
                        h_q, h_s = run_sm120_hc_post_blk64_i8(
                            y_attn_i8,
                            y_attn_sc,
                            h_q,
                            h_s,
                            attn_post,
                            attn_comb,
                            act_mode=wm,
                            inplace=True,
                            prng_seed=self._wire_seed(),
                            compiled=hc_post_k,
                        )

                # FFN (MoE) sub-block: CUDA Graph fast path on M=1 decode, or eager zero-BF16 path!
                if self.cuda_graph_enabled and bsz == 1 and seqlen == 1 and start_pos > 0 and spec_snapshot is None:
                    fg = self._ensure_ffn_cuda_graph(lw)
                    if fg is not None:
                        fg.h_q_in.copy_(h_q)
                        fg.h_s_in.copy_(h_s)
                        fg.pre_in.copy_(attn_pre)
                        with self._profiler.phase("moe_shared", dev):
                            fg.graph.replay()
                        self._cuda_graph_replays += 1
                        if fg.full_ffn:
                            return fg.h_q_in, fg.h_s_in, fg.ffn_pre_out
                        assert (
                            fg.x_ffn_i8_out is not None
                            and fg.x_ffn_sc_out is not None
                            and fg.router_idx_out is not None
                            and fg.router_wt_out is not None
                            and fg.shared_i8_out is not None
                            and fg.shared_sc_out is not None
                            and fg.ffn_post_out is not None
                            and fg.ffn_comb_out is not None
                        )
                        moe_cache = self.moe_caches[dev]
                        compute_stream = torch.cuda.current_stream(dev)
                        t_m0 = time.perf_counter()
                        routing = moe_cache.ensure_experts_for_gpu_routing(
                            lw.layer_id, fg.router_idx_out, compute_stream=compute_stream, allow_sync=True
                        )
                        if not routing.all_hit_vram:
                            self._profiler.add_host_ms("moe_miss", (time.perf_counter() - t_m0) * 1000.0)
                        if routing.staged_expert_ids:
                            self._last_active_eids[lw.layer_id] = list(routing.staged_expert_ids)
                        gw13_extra: dict[str, Any] = {}
                        gw2_extra: dict[str, Any] = {}
                        if is_b64:
                            if "act_mode" in _RUN_GROUPED_W13_PARAMS:
                                gw13_extra["act_mode"] = "blk64_i8"
                            if "out_mode" in _RUN_GROUPED_W13_PARAMS:
                                gw13_extra["out_mode"] = "blk64_i8"
                            if "act_mode" in _RUN_GROUPED_W2_PARAMS:
                                gw2_extra["act_mode"] = "blk64_i8"
                            if "shared_mode" in _RUN_GROUPED_W2_PARAMS:
                                gw2_extra["shared_mode"] = "blk64_i8"
                        k_gw13, k_gw2, did_fuse_hc = self._select_grouped_moe_kernels(ks, routing.slab, fuse_hc_post=True)
                        with self._profiler.phase("moe_routed", dev):
                            mid_i8, mid_sc = run_sm120_moe_grouped_w13_swiglu(
                                k_gw13, a_i8=fg.x_ffn_i8_out, a_row_scale=fg.x_ffn_sc_out,
                                topk_indices=fg.router_idx_out, slab=routing.slab,
                                n_dim=cfg.moe_inter_dim, k_dim=cfg.dim, prng_seed=self._wire_seed(),
                                workspace=ks.workspace, **gw13_extra,
                            )
                            if did_fuse_hc:
                                run_sm120_moe_grouped_w2_reduce(
                                    k_gw2, mid_i8=mid_i8, mid_scale=mid_sc,
                                    topk_indices=fg.router_idx_out, topk_weights=fg.router_wt_out, slab=routing.slab,
                                    n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm,
                                    shared_i8=fg.shared_i8_out, shared_scale=fg.shared_sc_out,
                                    epilogue="hc_post_blk64", h_q=fg.h_q_in, h_s=fg.h_s_in,
                                    post=fg.ffn_post_out, comb=fg.ffn_comb_out, inplace=True,
                                    prng_seed=self._wire_seed(), workspace=ks.workspace, **gw2_extra,
                                )
                                ym_i8, ym_sc = None, None
                            else:
                                ym_i8, ym_sc = run_sm120_moe_grouped_w2_reduce(
                                    k_gw2, mid_i8=mid_i8, mid_scale=mid_sc,
                                    topk_indices=fg.router_idx_out, topk_weights=fg.router_wt_out, slab=routing.slab,
                                    n_dim=cfg.dim, k_dim=cfg.moe_inter_dim, out_mode=wm,
                                    shared_i8=fg.shared_i8_out, shared_scale=fg.shared_sc_out,
                                    prng_seed=self._wire_seed(), workspace=ks.workspace, **gw2_extra,
                                )
                        moe_cache.mark_compute_submitted(compute_stream)
                        nxt_l = self._next_layer_on_dev.get(lw.layer_id)
                        if nxt_l is not None and not moe_cache.is_layer_all_vram_resident(nxt_l):
                            likely = self._last_active_eids.get(nxt_l)
                            if likely:
                                moe_cache.prefetch_layer_async(nxt_l, likely, allow_ssd=False)
                        if ym_i8 is not None and ym_sc is not None:
                            with self._profiler.phase("hc_norm", dev):
                                h_q_out, h_s_out = run_sm120_hc_post_blk64_i8(
                                    ym_i8.view(1, 1, cfg.dim),
                                    ym_sc.view(1, 1, cfg.dim // 64) if is_b64 else ym_sc.view(1, 1),
                                    fg.h_q_in, fg.h_s_in, fg.ffn_post_out, fg.ffn_comb_out,
                                    act_mode=wm, inplace=True, prng_seed=self._wire_seed(), compiled=hc_post_k,
                                )
                        else:
                            h_q_out, h_s_out = fg.h_q_in, fg.h_s_in
                        return h_q_out, h_s_out, fg.ffn_pre_out

                with self._profiler.phase("hc_norm", dev):
                    x_i8, x_sc, ffn_pre, ffn_post, ffn_comb = run_sm120_hc_mix_pre_norm(
                        h_q,
                        h_s,
                        lw.hc_ffn_fn_q,
                        lw.hc_ffn_fn_sc,
                        lw.hc_ffn_scale,
                        lw.hc_ffn_base,
                        lw.ffn_norm_w,
                        pre_in=attn_pre,
                        out_mode=wm,
                        sinkhorn_iters=cfg.hc_sinkhorn_iters,
                        norm_eps=cfg.norm_eps,
                        hc_eps=cfg.hc_eps,
                        prng_seed=self._wire_seed(),
                        compiled=hc_pre_k,
                    )
                y_moe_i8, y_moe_sc = self._run_moe_grouped_i8(
                    lw,
                    x_i8,
                    x_sc,
                    h_q=h_q,
                    h_s=h_s,
                    ffn_post=ffn_post,
                    ffn_comb=ffn_comb,
                )
                if y_moe_i8 is not None and y_moe_sc is not None:
                    with self._profiler.phase("hc_norm", dev):
                        h_q, h_s = run_sm120_hc_post_blk64_i8(
                            y_moe_i8,
                            y_moe_sc,
                            h_q,
                            h_s,
                            ffn_post,
                            ffn_comb,
                            act_mode=wm,
                            inplace=True,
                            prng_seed=self._wire_seed(),
                            compiled=hc_post_k,
                        )
                return h_q, h_s, ffn_pre

    def _sample_next_token_i32(self, logits_i32: torch.Tensor, temperature: float) -> torch.Tensor:
        """Compiled SM 120 int32-logits argmax / mantissa-form FFMA Gumbel-Max sampler."""
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        dev = logits_i32.device
        ks = self._kernels[dev]
        rows = int(math.prod(logits_i32.shape[:-1]))
        sc = None if temperature == 0.0 else ks.q16_scale_buf[:rows]
        return run_sm120_gumbel_max_i32(
            logits_i32,
            logit_scale=sc,
            temperature=temperature,
            prng_seed=self._next_seed(),
            compiled=ks.gumbel_max_i32,
        ).to(torch.long)

    @torch.inference_mode()
    def _forward_step_full(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        return_all_logits: bool = False,
        capture_dspark_hidden: bool = False,
        spec_snapshot: _SpecVerifySnapshot | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run all active layers on ``input_ids: [B, L]`` -> ``(logits_i32, dspark_h_blk64)`` (ZERO BF16!)."""
        if not self.load_embed_head or self.embed_q is None or self.embed_s is None or self.final_norm_weight is None:
            raise RuntimeError("forward_step requires load_embed_head=True")
        assert self.head_w_i8 is not None and self.head_w_sc is not None
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        bsz, seqlen = int(input_ids.size(0)), int(input_ids.size(1))
        if start_pos + seqlen > self.max_seq_len:
            raise ValueError(f"Sequence length {start_pos + seqlen} exceeds max_seq_len={self.max_seq_len}")

        target_set = set(self.cfg.dspark_target_layer_ids) if capture_dspark_hidden else set()
        captured_q: dict[int, torch.Tensor] = {}
        captured_s: dict[int, torch.Tensor] = {}
        first_dev = self.devices[0]
        last_dev = self.devices[-1]
        cfg = self.cfg

        with allow_compiler_frontend("deepseek_v41_flash_run_step"):
            engram_handle: EngramSafetensors1214PrefetchHandle | None = None
            if self.engram_prefetcher is not None:
                engram_handle = self.engram_prefetcher.prefetch_step(input_ids, start_pos=start_pos)

            ids_gpu = input_ids.to(device=first_dev, dtype=torch.long)
            with torch.cuda.device(first_dev):
                emb_q = self.embed_q[ids_gpu]
                emb_s = self.embed_s[ids_gpu]
                h_q = emb_q.unsqueeze(2).expand(bsz, seqlen, cfg.hc_mult, cfg.dim).contiguous()
                h_s = emb_s.unsqueeze(2).expand(bsz, seqlen, cfg.hc_mult, cfg.dim // 64).contiguous()
                pre_mix = torch.zeros((bsz, seqlen, cfg.hc_mult), dtype=torch.float32, device=first_dev)
                pre_mix[:, :, 0] = 1.0

            for layer_id in self.active_layers:
                if layer_id in target_set:
                    hq_cap = h_q.clone() if h_q.device == last_dev else h_q.to(device=last_dev, non_blocking=True)
                    hs_cap = h_s.clone() if h_s.device == last_dev else h_s.to(device=last_dev, non_blocking=True)
                    captured_q[layer_id] = hq_cap
                    captured_s[layer_id] = hs_cap
                h_q, h_s, pre_mix = self.run_layer_blk64(
                    layer_id,
                    h_q,
                    h_s,
                    start_pos,
                    pre_mix,
                    engram_handle=engram_handle,
                    spec_snapshot=spec_snapshot,
                )

            if h_q.device != last_dev:
                h_q = h_q.to(device=last_dev, non_blocking=True)
                h_s = h_s.to(device=last_dev, non_blocking=True)
            if pre_mix.device != last_dev:
                pre_mix = pre_mix.to(device=last_dev, non_blocking=True)

            ks_last = self._kernels[last_dev]
            last_lw = self.layers[self.active_layers[-1]]
            with torch.cuda.device(last_dev), self._profiler.phase("lm_head", last_dev):
                if not return_all_logits and bsz == 1 and seqlen == 1 and self.cuda_graph_enabled:
                    hg = self._ensure_head_cuda_graph()
                    if hg is not None:
                        hg.h_q_in.copy_(h_q)
                        hg.h_s_in.copy_(h_s)
                        hg.pre_in.copy_(pre_mix)
                        hg.graph.replay()
                        self._cuda_graph_replays += 1
                        logits_i32 = hg.logits_i32_out
                    else:
                        xn_i8, xn_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                            h_q, h_s, last_lw.hc_ffn_fn_q, last_lw.hc_ffn_fn_sc, last_lw.hc_ffn_scale,
                            last_lw.hc_ffn_base, self.final_norm_weight, pre_in=pre_mix,
                            sinkhorn_iters=cfg.hc_sinkhorn_iters, norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps,
                            prng_seed=self._wire_seed(), compiled=ks_last.hc_mix_pre_norm,
                        )
                        logits_i32 = run_sm120_i8_perchannel_gemm(
                            ks_last.i8_pc_i32, out_mode="i32", a_i8=xn_i8.view(1, cfg.dim), w_i8=self.head_w_i8,
                            a_row_scale=xn_sc.view(1), w_col_scale=self.head_w_sc, workspace=ks_last.workspace,
                        )
                elif return_all_logits:
                    xn_i8, xn_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                        h_q, h_s, last_lw.hc_ffn_fn_q, last_lw.hc_ffn_fn_sc, last_lw.hc_ffn_scale,
                        last_lw.hc_ffn_base, self.final_norm_weight, pre_in=pre_mix,
                        sinkhorn_iters=cfg.hc_sinkhorn_iters, norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps,
                        prng_seed=self._wire_seed(), compiled=ks_last.hc_mix_pre_norm,
                    )
                    logits_i32 = run_sm120_i8_perchannel_gemm(
                        ks_last.i8_pc_i32, out_mode="i32", a_i8=xn_i8.view(bsz * seqlen, cfg.dim), w_i8=self.head_w_i8,
                        a_row_scale=xn_sc.view(bsz * seqlen), w_col_scale=self.head_w_sc, workspace=ks_last.workspace,
                    ).view(bsz, seqlen, cfg.vocab_size)
                else:
                    xn_i8, xn_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                        h_q[:, -1:].contiguous(), h_s[:, -1:].contiguous(),
                        last_lw.hc_ffn_fn_q, last_lw.hc_ffn_fn_sc, last_lw.hc_ffn_scale, last_lw.hc_ffn_base,
                        self.final_norm_weight, pre_in=pre_mix[:, -1:].contiguous(),
                        sinkhorn_iters=cfg.hc_sinkhorn_iters, norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps,
                        prng_seed=self._wire_seed(), compiled=ks_last.hc_mix_pre_norm,
                    )
                    logits_i32 = run_sm120_i8_perchannel_gemm(
                        ks_last.i8_pc_i32, out_mode="i32", a_i8=xn_i8.view(bsz, cfg.dim), w_i8=self.head_w_i8,
                        a_row_scale=xn_sc.view(bsz), w_col_scale=self.head_w_sc, workspace=ks_last.workspace,
                    )

                dspark_h_blk64: tuple[torch.Tensor, torch.Tensor] | None = None
                if capture_dspark_hidden:
                    stacked_q = torch.stack([captured_q[lid] for lid in cfg.dspark_target_layer_ids], dim=2).contiguous()
                    stacked_s = torch.stack([captured_s[lid] for lid in cfg.dspark_target_layer_ids], dim=2).contiguous()
                    dspark_h_blk64 = (stacked_q, stacked_s)
                return logits_i32, dspark_h_blk64

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        *,
        return_i32_logits: bool = False,
    ) -> torch.Tensor:
        """Run all active layers on ``input_ids: [B, L]`` and return last-token logits ``[B, vocab]``."""
        logits_i32, _ = self._forward_step_full(input_ids, start_pos=start_pos)
        if return_i32_logits:
            return logits_i32
        return logits_i32.to(torch.float32) * Q15_16_INV_SCALE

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
        extra_dspark_room = self.cfg.dspark_block_size if self.use_dspark else 0
        if len(prompt_ids) + max_new_tokens + extra_dspark_room > self.max_seq_len:
            raise ValueError(
                f"prompt_len ({len(prompt_ids)}) + max_new_tokens ({max_new_tokens}) "
                f"+ extra ({extra_dspark_room}) exceeds max_seq_len ({self.max_seq_len})"
            )

        self.reset_caches()
        self._profiler.reset()
        self._cuda_graph_replays = 0
        for dev in self.devices:
            torch.cuda.synchronize(dev)

        with allow_compiler_frontend("deepseek_v41_flash_generate"):
            t_pre0 = time.perf_counter()
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
            logits_i32, dspark_blk64_pre = self._forward_step_full(
                prompt_tensor,
                start_pos=0,
                return_all_logits=False,
                capture_dspark_hidden=self.use_dspark,
            )
            next_tok = int(self._sample_next_token_i32(logits_i32, temperature).item())
            if self.use_dspark:
                assert self.dspark is not None and dspark_blk64_pre is not None
                if int(dspark_blk64_pre[0].size(1)) > 1:
                    self.dspark.seed_prefill(
                        h_blk64=(dspark_blk64_pre[0][:, :-1].contiguous(), dspark_blk64_pre[1][:, :-1].contiguous())
                    )
            for dev in self.devices:
                torch.cuda.synchronize(dev)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            generated_ids: list[int] = []
            stopped_on_eos = False
            decode_ms_list: list[float] = []
            decode_tokens_emitted = 0
            cur_pos = len(prompt_ids)
            last_blk64_step: tuple[torch.Tensor, torch.Tensor] | None = (
                (dspark_blk64_pre[0][:, -1:].contiguous(), dspark_blk64_pre[1][:, -1:].contiguous())
                if dspark_blk64_pre is not None
                else None
            )

            self._profiler.set_active(True)
            try:
                if max_new_tokens > 0:
                    if next_tok == self.cfg.eos_token_id:
                        stopped_on_eos = True
                    else:
                        generated_ids.append(next_tok)
                        if stream_callback is not None:
                            stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))

                    if self.use_dspark:
                        assert self.dspark is not None
                        while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                            assert last_blk64_step is not None
                            t_dec0 = time.perf_counter()
                            with self._profiler.phase("dspark_draft", self.devices[-1]):
                                draft = self.dspark.draft_step(
                                    last_token_id=generated_ids[-1],
                                    start_pos=cur_pos - 1,
                                    h_blk64=last_blk64_step,
                                    temperature=temperature,
                                    confidence_threshold=self.dspark_confidence_threshold,
                                )
                            snap = _SpecVerifySnapshot(window_slots={}, compressor_states={})
                            ver_logits_i32, dspark_blk64_ver = self._forward_step_full(
                                draft.draft_token_ids,
                                start_pos=cur_pos,
                                return_all_logits=True,
                                capture_dspark_hidden=True,
                                spec_snapshot=snap,
                            )
                            assert dspark_blk64_ver is not None
                            with self._profiler.phase("dspark_verify", self.devices[-1]):
                                ver = self.dspark.verify_draft_and_select(
                                    draft.draft_token_ids,
                                    ver_logits_i32,
                                    draft_logits=draft.draft_logits,
                                    temperature=temperature,
                                )
                                n_acc = int(ver.accepted_draft_count)
                                n_verify_in = int(draft.draft_token_ids.size(1))
                                self._rollback_spec_snapshot(
                                    snap,
                                    start_pos=cur_pos,
                                    seqlen=n_verify_in,
                                    accepted_len=n_acc + 1,
                                    bsz=1,
                                )
                                if n_acc > 0:
                                    self.dspark.advance_kv_cache(
                                        start_pos=cur_pos,
                                        h_blk64=(
                                            dspark_blk64_ver[0][:, :n_acc].contiguous(),
                                            dspark_blk64_ver[1][:, :n_acc].contiguous(),
                                        ),
                                    )
                            last_blk64_step = (
                                dspark_blk64_ver[0][:, n_acc : n_acc + 1].contiguous(),
                                dspark_blk64_ver[1][:, n_acc : n_acc + 1].contiguous(),
                            )
                            cur_pos += int(ver.num_emitted)
                            for dev in self.devices:
                                torch.cuda.synchronize(dev)
                            decode_ms_list.append((time.perf_counter() - t_dec0) * 1000.0)

                            emitted_row = ver.emitted_token_ids[0].tolist()
                            for tok_i in emitted_row:
                                tok = int(tok_i)
                                if tok == self.cfg.eos_token_id:
                                    stopped_on_eos = True
                                    break
                                generated_ids.append(tok)
                                decode_tokens_emitted += 1
                                if stream_callback is not None:
                                    stream_callback(self.tokenizer.decode([tok], skip_special_tokens=False))
                                if len(generated_ids) >= max_new_tokens:
                                    break
                    else:
                        while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                            t_dec0 = time.perf_counter()
                            step_ids = torch.tensor([[generated_ids[-1]]], dtype=torch.long)
                            logits_step_i32, _ = self._forward_step_full(step_ids, start_pos=cur_pos)
                            next_tok = int(self._sample_next_token_i32(logits_step_i32, temperature).item())
                            for dev in self.devices:
                                torch.cuda.synchronize(dev)
                            decode_ms_list.append((time.perf_counter() - t_dec0) * 1000.0)
                            cur_pos += 1
                            if next_tok == self.cfg.eos_token_id:
                                stopped_on_eos = True
                                break
                            generated_ids.append(next_tok)
                            decode_tokens_emitted += 1
                            if stream_callback is not None:
                                stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))
            finally:
                self._profiler.set_active(False)

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        prefill_tok_s = (len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else 0.0
        decode_total_ms = sum(decode_ms_list)
        decode_tok_count = decode_tokens_emitted if decode_tokens_emitted > 0 else len(decode_ms_list)
        decode_ms_per_tok = (decode_total_ms / decode_tok_count) if decode_tok_count > 0 else 0.0
        decode_tok_s = (decode_tok_count / (decode_total_ms / 1000.0)) if decode_total_ms > 0.0 else 0.0

        engram_stats = self.engram_prefetcher.stats(sync_h2d=True) if self.engram_prefetcher is not None else None
        moe_stats_per_gpu = {str(dev): cache.stats() for dev, cache in self.moe_caches.items()}
        moe_agg = _aggregate_moe_stats(moe_stats_per_gpu)

        dspark_stats_dict: dict[str, Any] | None = None
        if self.dspark is not None:
            st_attr = getattr(self.dspark, "stats", None)
            st_obj = st_attr() if callable(st_attr) else st_attr
            if st_obj is not None:
                dspark_stats_dict = st_obj.to_dict() if hasattr(st_obj, "to_dict") else dict(st_obj)

        audit_summary = {
            **self.zero_float_dequant_audit,
            "pytorch_hot_path_bf16_ops": self.pytorch_hot_path_bf16_ops,
            "tilelang_imported": any(mod == "tilelang" or mod.startswith("tilelang.") for mod in sys.modules),
        }

        cuda_graph_stats = {
            "enabled": self.cuda_graph_enabled,
            "captured_full_layers": sum(1 for e in self._layer_graphs.values() if e.full_layer),
            "captured_attn_router_layers": sum(1 for e in self._layer_graphs.values() if not e.full_layer),
            "captured_ffn_layers": len(self._ffn_graphs),
            "captured_head": self._head_graph is not None,
            "replays": self._cuda_graph_replays,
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
            "sub4_codec": self.resolved_sub4_codec,
            "use_fwht64": self.use_fwht64,
            "sub4_copacked": self.sub4_copacked if self.weight_mode == "sm120_sub4" else False,
            "sub4_layout": self.sub4_layout_id if self.weight_mode == "sm120_sub4" else None,
            "layer0_mode": self.layer0_mode,
            "kv_cache_mode": self.kv_cache_mode,
            "dspark_enabled": self.use_dspark,
            "dspark_weight_mode": self.dspark_weight_mode if self.use_dspark else None,
            "devices": [str(d) for d in self.devices],
            "load_seconds": round(self.load_seconds, 3),
            "non_expert_gb": round(self.non_expert_bytes_loaded / 1e9, 3),
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "decode_steps": len(decode_ms_list),
            "decode_tokens_emitted": decode_tokens_emitted,
            "decode_total_ms": round(decode_total_ms, 2),
            "decode_ms_per_tok": round(decode_ms_per_tok, 2),
            "decode_tok_s": round(decode_tok_s, 3),
            "zero_float_dequant_audit": audit_summary,
            "cuda_graph_stats": cuda_graph_stats,
            "profile_breakdown": self._profiler.report(decode_tok_count) if self.profile_breakdown_enabled else None,
            "preload_summary": self.preload_summary,
            "dspark_stats": dspark_stats_dict,
            "engram_stats": _engram_stats_to_dict(engram_stats),
            "moe_stats_total": moe_agg,
            "moe_stats_per_gpu": {k: v.to_dict() for k, v in moe_stats_per_gpu.items()},
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._layer_graphs.clear()
        self._ffn_graphs.clear()
        self._cg_workspaces.clear()
        self._cg_attn_workspaces.clear()
        self._head_graph = None
        if self.dspark is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None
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
        "sub4_quant_s": round(sub4_quant_ms / 1000.0, 4),
    }


def _print_report(result: dict[str, Any], *, label: str = "") -> None:
    hdr = f" [{label}]" if label else ""
    print("\n" + "=" * 78)
    print(f"DeepSeek-V4.1-Flash-1214 SM 120 Zero-Float-Dequant Run Summary{hdr}")
    print("=" * 78)
    mode_str = (
        f"{result['weight_mode']} (codec={result['sub4_codec']}, layout={result.get('sub4_layout')}, "
        f"fwht64={result['use_fwht64']}, layer0={result['layer0_mode']})"
        if result["weight_mode"] == "sm120_sub4"
        else result["weight_mode"]
    )
    print(f"Weight Mode   : {mode_str}")
    print(
        f"KV / DSpark   : kv_cache_mode={result['kv_cache_mode']}, "
        f"dspark={result['dspark_enabled']} (mtp_mode={result.get('dspark_weight_mode')})"
    )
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
        f"({result['decode_tok_s']:.3f} tok/s over {result['decode_steps']} steps / "
        f"{result['decode_tokens_emitted']} tokens)"
    )
    pb = result.get("profile_breakdown")
    if isinstance(pb, dict):
        ms_map = pb.get("ms_per_tok", {})
        parts = [f"{k}={ms_map.get(k, 0.0):.2f}ms" for k in _PROFILE_PHASES if ms_map.get(k, 0.0) > 0.0]
        print(f"Breakdown/tok : {', '.join(parts)} (sum={pb.get('sum_ms_per_tok', 0.0):.2f}ms)")
    cg = result.get("cuda_graph_stats")
    if isinstance(cg, dict) and cg.get("enabled"):
        print(
            f"CUDA Graph    : full_layers={cg['captured_full_layers']}, "
            f"attn_router_layers={cg['captured_attn_router_layers']}, "
            f"ffn_layers={cg.get('captured_ffn_layers', 0)}, "
            f"head={cg['captured_head']}, replays={cg['replays']}"
        )
    za = result.get("zero_float_dequant_audit")
    if za is not None:
        print(
            "Zero-Dequant  : "
            f"tilelang_imported={str(za['tilelang_imported']).lower()}, "
            f"zero_bf16_hot_path={str(za.get('zero_bf16_hot_path', True)).lower()}, "
            f"kernels_audited={za['kernels_audited']}, "
            f"total_i2f_ptx={za['total_i2f_ptx']}, "
            f"total_f2i_ptx={za['total_f2i_ptx']}, "
            f"total_f32_to_bf16_on_i8_wire={za['total_f32_to_bf16_on_i8_wire']}, "
            f"pytorch_hot_path_bf16_ops={za.get('pytorch_hot_path_bf16_ops', 0)}"
        )
    ds = result.get("dspark_stats")
    if ds is not None:
        steps = max(1, int(ds.get("total_draft_steps", 0)))
        avg_draft_ms = float(ds.get("draft_ms_total", 0.0)) / steps
        print(
            f"DSpark MTP    : steps={ds.get('total_draft_steps', 0)}, "
            f"accepted={ds.get('total_accepted_draft_tokens', 0)}/{ds.get('total_drafted_tokens', 0)} "
            f"(accept_rate={float(ds.get('acceptance_rate', 0.0)):.3f}, "
            f"tok/verify={float(ds.get('avg_tokens_per_verify_step', 1.0)):.2f}), "
            f"draft_ms={avg_draft_ms:.2f}/step (total={float(ds.get('draft_ms_total', 0.0)):.1f}), "
            f"verify_ms={float(ds.get('verify_ms_total', 0.0)):.1f}"
        )
    eg = result["engram_stats"]
    if eg is not None:
        print(
            f"Engram ({eg['io_backend']}, {eg['output_mode']}): dram_hit_rate={eg['dram_hit_rate']:.4f} "
            f"(hits={eg['dram_hits']}, misses={eg['dram_misses']}), "
            f"ssd_read={eg['ssd_read_bytes'] / 1e6:.3f} MB ({eg['ssd_read_ms']:.2f} ms), "
            f"h2d={eg['pcie_h2d_bytes'] / 1e6:.3f} MB ({eg['h2d_ms']:.2f} ms)"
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
            f"sub4_quant_s={mt['sub4_quant_s']:.4f} s"
        )
    print("=" * 78)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run end-to-end 40-layer DeepSeek-V4.1-Flash-1214 100% zero-float-dequant generation on CUDA SM 120."
    )
    p.add_argument("--checkpoint-dir", type=str, default="/mnt/data/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--prompt", type=str, default="The capital of France is")
    p.add_argument("--chat", action="store_true", help="Wrap --prompt with DeepSeek-V4.1 chat template.")
    p.add_argument("--thinking-mode", type=str, choices=("chat", "thinking"), default="chat")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--warm-repeat", action="store_true", help="Run a second warm pass to measure steady-state tok/s.")
    p.add_argument("--weight-mode", type=str, choices=("mxfp4_native", "sm120_sub4"), default="mxfp4_native")
    p.add_argument("--sub4-bits", type=int, choices=(2, 3), default=2)
    p.add_argument("--sub4-codec", type=str, choices=_ALL_SUB4_CODECS, default=None)
    p.add_argument("--fwht64", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--fwht64-basis", type=str, choices=_VALID_FWHT64_BASES, default="rad")
    p.add_argument("--layer0-mode", type=str, choices=("mxfp4_native", "lut3b", "same"), default="mxfp4_native")
    p.add_argument("--sub4-sparse-k", type=int, default=2)
    p.add_argument("--salience-path", type=str, default=None)
    p.add_argument("--salience-power", type=float, default=DEFAULT_SALIENCE_POWER)
    p.add_argument(
        "--salience-clamp",
        type=str,
        default=f"{DEFAULT_SALIENCE_CLAMP[0]:g},{DEFAULT_SALIENCE_CLAMP[1]:g}",
    )
    p.add_argument(
        "--salience-w2-mode",
        type=str,
        choices=_VALID_SALIENCE_W2_MODES,
        default=DEFAULT_SALIENCE_W2_MODE,
    )
    p.add_argument("--salience-w2-prior-tokens", type=float, default=DEFAULT_SALIENCE_W2_PRIOR_TOKENS)
    p.add_argument(
        "--sub4-copacked",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use copacked_64x64_v1 layout for Sub-4 experts (default: auto-enabled when N,K %% 64 == 0).",
    )
    p.add_argument(
        "--blk64-wires",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass #1: Use block-64 INT8+UE8M0 wires across N %% 64 == 0 GEMM boundaries (default: auto when supported).",
    )
    p.add_argument(
        "--fusion-pass",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass #3: Run compiler horizontal dual-GEMM & epilogue fusion pass (default: auto when supported).",
    )
    p.add_argument(
        "--tma-ws",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass #4: Enable SM 120 TMA + warp-specialized GEMM kernels (default: auto when supported).",
    )
    p.add_argument("--kv-cache-mode", type=str, choices=("nvfp4", "bf16"), default="nvfp4")
    p.add_argument("--dspark", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--dspark-weight-mode", type=str, choices=("mxfp4_native", "sm120_sub4"), default="sm120_sub4")
    p.add_argument("--dspark-sub4-codec", type=str, choices=_ALL_SUB4_CODECS, default="trit5_sparse_outlier")
    p.add_argument("--dspark-sub4-sparse-k", type=int, default=2)
    p.add_argument("--dspark-fwht64", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--dspark-copacked",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use copacked_64x64_v1 layout for DSpark MTP Sub-4 experts (default: inherits --sub4-copacked / auto).",
    )
    p.add_argument("--dspark-confidence-threshold", type=float, default=None)
    p.add_argument("--dspark-ram-offload", action="store_true")
    p.add_argument("--devices", type=str, default="0,1")
    p.add_argument("--vram-expert-gb", type=float, default=18.0)
    p.add_argument("--ram-expert-gb", type=float, default=16.0)
    p.add_argument("--engram-io-backend", type=str, choices=("io_uring", "pread", "mmap"), default="io_uring")
    p.add_argument("--moe-io-backend", type=str, choices=("io_uring", "pread"), default="io_uring")
    p.add_argument("--engram-dram-cache-mb", type=int, default=256)
    p.add_argument("--aot-cache-dir", type=str, default=None)
    p.add_argument("--preload-experts", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--profile-breakdown", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--json-out", type=str, default=None)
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
        sub4_codec=args.sub4_codec,
        use_fwht64=args.fwht64,
        fwht64_basis=args.fwht64_basis,
        layer0_mode=args.layer0_mode,
        sub4_sparse_k=args.sub4_sparse_k,
        sub4_copacked=args.sub4_copacked,
        salience_path=args.salience_path,
        salience_power=args.salience_power,
        salience_clamp=parse_salience_clamp(args.salience_clamp),
        salience_w2_mode=args.salience_w2_mode,
        salience_w2_prior_tokens=args.salience_w2_prior_tokens,
        use_blk64_wires=args.blk64_wires,
        use_fusion_pass=args.fusion_pass,
        use_tma_ws=args.tma_ws,
        kv_cache_mode=args.kv_cache_mode,
        use_dspark=bool(args.dspark),
        dspark_weight_mode=args.dspark_weight_mode,
        dspark_sub4_codec=args.dspark_sub4_codec,
        dspark_sub4_sparse_k=args.dspark_sub4_sparse_k,
        dspark_fwht64=bool(args.dspark_fwht64),
        dspark_copacked=args.dspark_copacked,
        dspark_confidence_threshold=args.dspark_confidence_threshold,
        dspark_ram_offload=bool(args.dspark_ram_offload),
        vram_expert_gb=args.vram_expert_gb,
        ram_expert_gb=args.ram_expert_gb,
        engram_io_backend=args.engram_io_backend,
        moe_io_backend=args.moe_io_backend,
        engram_dram_cache_mb=args.engram_dram_cache_mb,
        aot_cache_dir=args.aot_cache_dir,
        preload_experts=bool(args.preload_experts),
        cuda_graph=bool(args.cuda_graph),
        profile_breakdown=bool(args.profile_breakdown),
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

        _print_report(result, label="COLD" if args.warm_repeat else "")
        final_out: dict[str, Any] = result

        if args.warm_repeat:
            if not args.no_stream:
                print(f"[stream-warm] {args.prompt}", end="", flush=True)
            warm_res = runner.generate(
                args.prompt,
                chat=bool(args.chat),
                thinking_mode=args.thinking_mode,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                stream_callback=stream_cb,
            )
            if not args.no_stream:
                print("", flush=True)
            _print_report(warm_res, label="WARM")
            final_out = {"cold": result, "warm": warm_res}

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
