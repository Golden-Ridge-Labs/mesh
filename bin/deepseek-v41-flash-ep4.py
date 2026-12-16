#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2-Node 4x RTX 5090 (SM 120) EP=4 + TP=2 Dense/Attn Zero-Float-Dequant runner for DeepSeek-V4.1-Flash-1214.

Executes all 40 layers of DeepSeek-V4.1-Flash-1214 across 4x RTX 5090 (ws-2 GPU 0+1 &
ws-1 GPU 0+1; 128 GiB VRAM + 118 GiB DDR5 = 246 GiB total) on 100% compiler-emitted SM 120
zero-float-dequant CUDA kernels (ZERO TileLang, ZERO PyTorch F.linear / _rms_norm /
view_as_complex / einsum / BF16 activations in the 40-layer decode loop, ZERO I2F/F2I):
- Boundary #1: Q1.14 fixed-point RoPE + NVFP4 KV + INT8-Q sparse attention -> INT8 grouped wo_a -> wo_b.
- Boundary #2: Block-64 INT8 + UE8M0 residual stream h + pre-quantized embed + single-launch
  fused hc_mix_pre_norm + in-place hc_post_blk64_i8.
- Boundary #3: Split-K decode GEMV + dyadic 4xi8 epilogue + fused shared w1+w3+SwiGLU +
  2-launch zero-sync CUDA-Graph-capturable grouped indirect MoE across all 4 EP ranks.
- Boundary #4: Compiled INT8 MoE Router, Engram QK-gate, KV Compressor, Sparse Indexer, and
  INT8 per-channel IMMA lm_head -> int32 Gumbel-Max sampler.
- Speedups #1-#3: Flat AOT sub-4 remote dual-rail streaming (sub4_quant_s == 0), exclusive
  VRAM+DDR5 preload, async layer prefetch, zero-sync CUDA Events, TP=2 dense/attention on ws-2,
  per-layer CUDA Graph decode capture, and --profile-breakdown.

This CLI lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
import queue
import shlex
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Literal, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))

import torch
from tokenizers import Tokenizer

from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.engram_ssd_offload import (
    EngramIoBackendKind,
    EngramOffloadStats,
    EngramSafetensors1214PrefetchHandle,
    EngramSafetensors1214Prefetcher,
    EngramSafetensors1214Store,
)
from mesh_compiler.sm120_ep_transport import (
    DEFAULT_EP_PORT,
    DEFAULT_EP_RAIL2_PORT,
    DEFAULT_WEIGHT_PORT,
    DEFAULT_WEIGHT_RAIL2_PORT,
    DEFAULT_WS1_PRIMARY_IP,
    DEFAULT_WS2_PRIMARY_IP,
    DEFAULT_WS2_SECONDARY_IP,
    Ep4Topology,
    Ep4WorkerDispatchPacket,
    RemoteSafetensorsMoECache,
    RemoteSafetensorsWeightServer,
    SM120Ep4NodeTransport,
    enable_sm120_peer_access,
)
from mesh_compiler.sm120_compiler_passes import (
    FusedEpilogueGemm,
    FusedHorizontalGemm,
    FusionPassResult,
    execute_dual_microbatch_plan,
    run_sm120_fusion_pass,
)
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    emit_sm120_compressor_i8_cuda,
    emit_sm120_engram_qk_gate_blk64_i8_cuda,
    emit_sm120_gumbel_max_i32_cuda,
    emit_sm120_hc_mix_pre_norm_cuda,
    emit_sm120_hc_post_blk64_i8_cuda,
    emit_sm120_indexer_i8_cuda,
    emit_sm120_kv_norm_rope_nvfp4_cuda,
    emit_sm120_moe_router_i8_cuda,
    emit_sm120_nvfp4_sparse_attn_cuda,
    emit_sm120_q_rope_i8_cuda,
    emit_sm120_quant_blk64_i8_cuda,
    emit_sm120_swar_i8_residual_add_wire_cuda,
    emit_sm120_swar_i8_rmsnorm_wire_cuda,
    emit_sm120_swar_rmsnorm_blk64_cuda,
    emit_sm120_swar_weighted_sum_k_blk64_i8_cuda,
    emit_sm120_swar_weighted_sum_k_i8_cuda,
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
    run_sm120_swar_weighted_sum_k_blk64_i8,
    run_sm120_swar_weighted_sum_k_i8,
)
from mesh_compiler.sm120_moe_offload import (
    DEFAULT_SALIENCE_CLAMP,
    DEFAULT_SALIENCE_POWER,
    DEFAULT_SALIENCE_W2_MODE,
    DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
    Fwht64BasisKind,
    MoEIoBackendKind,
    MoEWeightMode,
    Safetensors1214MoECache,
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
    emit_sm120_mxfp8_gemm_cuda,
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
    plan_microbatch_comm_overlap,
)

DEFAULT_WS1_SSH_HOST = "user@10.77.12.1"
DEFAULT_WS1_PYTHON = "/home/user/vllm/.venv/bin/python3"

_PTX_I2F_TOKENS: tuple[bytes, ...] = (b"cvt.rn.f32.s", b"cvt.rn.f32.u")
_PTX_F2I_TOKENS: tuple[bytes, ...] = (
    b"cvt.rni.s",
    b"cvt.rni.u",
    b"cvt.rzi.s",
    b"cvt.rzi.u",
    b"cvt.rmi.s",
    b"cvt.rmi.u",
    b"cvt.rpi.s",
    b"cvt.rpi.u",
)
_PTX_BF16_CVT_TOKEN: bytes = b"cvt.rn.bf16.f32"


def _audit_compiled_ptx(
    compiled: Sm120CompiledKernel,
    *,
    label: str,
    allow_bf16_out: bool = False,
) -> dict[str, int]:
    """Fail-closed PTX audit enforcing 0 I2F/F2I (and 0 f32_to_bf16_rn on i8 wires)."""
    audit_sm120_ptx_zero_dequant(compiled, allow_bf16_out=allow_bf16_out)
    code_lines = [ln.split(b"//", 1)[0] for ln in compiled.ptx.splitlines()]
    ptx = b"\n".join(code_lines)
    i2f = sum(ptx.count(tok) for tok in _PTX_I2F_TOKENS)
    f2i = sum(ptx.count(tok) for tok in _PTX_F2I_TOKENS)
    bf16_cvt = 0 if allow_bf16_out else ptx.count(_PTX_BF16_CVT_TOKEN)
    if i2f != 0 or f2i != 0 or bf16_cvt != 0:
        raise RuntimeError(
            f"SM 120 zero-float-dequant audit FAILED for {label!r}: "
            f"i2f={i2f}, f2i={f2i}, f32_to_bf16_on_i8_wire={bf16_cvt}"
        )
    return {"i2f": i2f, "f2i": f2i, "f32_to_bf16_on_i8_wire": bf16_cvt}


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


def format_chat_prompt(prompt: str, *, thinking_mode: Literal["chat", "thinking"] = "chat") -> str:
    if thinking_mode == "chat":
        return f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"
    if thinking_mode == "thinking":
        return (
            "<｜begin▁of▁sentence｜><｜System｜>"
            "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            f"<｜User｜>{prompt}<｜Assistant｜><think>"
        )
    raise ValueError(f"Unsupported thinking_mode={thinking_mode!r}")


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
    """Read selected tensors via direct seek/read (zero mmap — handles 101 GB Engram shards)."""
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing safetensors shard {shard_path}")
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated safetensors shard {shard_path}")
    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    with shard_path.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
        data_start = 8 + hdr_len
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        ordered: list[tuple[int, int, str, str, list[int]]] = []
        for k in keys:
            meta = header[k]
            s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            ordered.append((s_off, e_off, k, str(meta["dtype"]), list(meta["shape"])))
        ordered.sort(key=lambda item: item[0])
        for s_off, e_off, k, st_dtype, shape in ordered:
            torch_dtype, elem_bytes = _SAFETENSORS_DTYPE_MAP[st_dtype]
            nbytes = e_off - s_off
            if nbytes != (math.prod(shape) * elem_bytes if shape else elem_bytes):
                raise ValueError(f"Byte size mismatch for {k!r} in {shard_path}")
            fh.seek(data_start + s_off)
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            done = 0
            while done < nbytes:
                n = fh.readinto(mv[done:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading {k!r} from {shard_path}")
                done += n
            out[k] = torch.frombuffer(buf, dtype=torch.uint8).view(torch_dtype).reshape(shape)
            total_bytes += nbytes
    return out, total_bytes


def _get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    if start_pos == 0:
        end = torch.arange(seqlen, device=device, dtype=torch.int32).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device, dtype=torch.int32)
        idxs = torch.where(idxs > end, -1, idxs)
    elif seqlen == 1:
        oldest = start_pos % window_size + 1
        idxs = torch.cat(
            [
                torch.arange(oldest, window_size, device=device, dtype=torch.int32),
                torch.arange(oldest, device=device, dtype=torch.int32),
            ]
        )
        idxs = torch.where(idxs > start_pos, -1, idxs).unsqueeze(0)
    else:
        pos = torch.arange(start_pos, start_pos + seqlen, device=device, dtype=torch.int32).unsqueeze(1)
        lo = (pos - (window_size - 1)).clamp(min=0)
        p = lo + torch.arange(window_size, device=device, dtype=torch.int32).unsqueeze(0)
        in_ring = torch.remainder(p, window_size)
        in_new = window_size + (p - start_pos)
        idxs = torch.where(p > pos, -1, torch.where(p < start_pos, in_ring, in_new))
    return idxs.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1).contiguous()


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
_PHASE3_ROTATED_CODECS: tuple[str, ...] = (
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

_EMIT_GROUPED_W13_HAS_COPACKED: bool = "copacked" in _EMIT_GROUPED_W13_PARAMS
_EMIT_GROUPED_W2_HAS_COPACKED: bool = "copacked" in _EMIT_GROUPED_W2_PARAMS
_TC_MXFP8_HAS_BLK64: bool = (
    "blk64_i8" in str(_EMIT_MXFP8_PARAMS.get("out_mode", ""))
    and "blk64_i8" in str(_EMIT_MXFP8_PARAMS.get("act_mode", ""))
)
_TC_MOE_HAS_BLK64: bool = (
    "blk64_i8" in str(_EMIT_GROUPED_W13_PARAMS.get("out_mode", ""))
    and "blk64_i8" in str(_EMIT_GROUPED_W2_PARAMS.get("act_mode", ""))
)
_TC_FUSED_W13_HAS_BLK64: bool = "blk64_i8" in str(_EMIT_FUSED_W13_PARAMS.get("out_mode", ""))
_TC_MXFP8_HAS_EPILOGUE: bool = "epilogue" in _EMIT_MXFP8_PARAMS and "epilogue" in _RUN_MXFP8_PARAMS
_TC_MXFP8_HAS_TMA_WS: bool = "use_tma_ws" in _EMIT_MXFP8_PARAMS
_TC_SUB4_HAS_TMA_WS: bool = (
    "use_tma_ws" in _EMIT_GROUPED_W13_PARAMS and "use_tma_ws" in _EMIT_GROUPED_W2_PARAMS
)
_TC_FUSED_W13_HAS_TMA_WS: bool = "use_tma_ws" in _EMIT_FUSED_W13_PARAMS
_TC_HAS_FUSED_DUAL_GEMM: bool = (
    hasattr(_sm120_tc_jit_mod, "emit_sm120_mxfp8_fused_dual_gemm_cuda")
    and hasattr(_sm120_tc_jit_mod, "run_sm120_mxfp8_fused_dual_gemm")
)
_DEC_SCRATCH_MAX_M: int = 16


def _build_ep4_attn_fusion_plan(
    *,
    dim: int,
    q_lora_rank: int,
    n_heads: int,
    head_dim: int,
    o_groups: int,
    o_lora_rank: int,
    tp2_attn: bool,
    enable_blk64: bool,
    enable_horizontal: bool = True,
    enable_epilogue: bool = True,
) -> FusionPassResult:
    """Build the layer attention ``WireOpNode`` DAG and run compiler Pass #1 + Pass #3."""
    n_h = n_heads // 2 if tp2_attn else n_heads
    o_g = o_groups // 2 if tp2_attn else o_groups
    wf_init = WireFormat.BLK64_I8_UE8M0 if enable_blk64 else WireFormat.ROW_I8_F32
    nodes = [
        WireOpNode(
            op_id="wq_a",
            kind=WireOpKind.GEMM,
            inputs=("x_attn",),
            outputs=("qr_raw",),
            m=1,
            n=q_lora_rank,
            k=dim,
            input_wire_format=wf_init,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wq_a",
        ),
        WireOpNode(
            op_id="q_norm",
            kind=WireOpKind.NORM,
            inputs=("qr_raw",),
            outputs=("qr_norm",),
            m=1,
            n=q_lora_rank,
            k=q_lora_rank,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.ROW_I8_F32,
        ),
        WireOpNode(
            op_id="wkv",
            kind=WireOpKind.GEMM,
            inputs=("x_attn",),
            outputs=("kv_raw",),
            m=1,
            n=head_dim,
            k=dim,
            input_wire_format=wf_init,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wkv",
        ),
        WireOpNode(
            op_id="kv_norm_rope",
            kind=WireOpKind.KV_NORM_ROPE_PACK,
            inputs=("kv_raw",),
            outputs=("kv_nvfp4",),
            m=1,
            n=head_dim,
            k=head_dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.BLK16_NVFP4,
            can_fuse_epilogue=bool(enable_epilogue),
            attrs=(("head_dim", head_dim),),
        ),
        WireOpNode(
            op_id="wq_b",
            kind=WireOpKind.GEMM,
            inputs=("qr_norm",),
            outputs=("q_raw",),
            m=1,
            n=n_h * head_dim,
            k=q_lora_rank,
            h_q=n_h,
            input_wire_format=wf_init,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wq_b",
        ),
        WireOpNode(
            op_id="q_rope",
            kind=WireOpKind.ROPE,
            inputs=("q_raw",),
            outputs=("q_rope",),
            m=1,
            n=n_h * head_dim,
            k=n_h * head_dim,
            h_q=n_h,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.ROW_I8_F32,
            can_fuse_epilogue=bool(enable_epilogue),
            attrs=(("head_dim", head_dim), ("q_sc_per_head", True)),
        ),
        WireOpNode(
            op_id="wo_a",
            kind=WireOpKind.GEMM,
            inputs=("attn_o",),
            outputs=("o_mid",),
            m=1,
            n=o_g * o_lora_rank,
            k=n_h * head_dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wo_a",
        ),
        WireOpNode(
            op_id="wo_b",
            kind=WireOpKind.GEMM,
            inputs=("o_mid",),
            outputs=("y_attn",),
            m=1,
            n=dim,
            k=o_g * o_lora_rank,
            input_wire_format=wf_init,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wo_b",
        ),
        WireOpNode(
            op_id="hc_post_attn",
            kind=WireOpKind.HC_POST,
            inputs=("y_attn", "h_stream"),
            outputs=("h_stream_post_attn",),
            m=1,
            n=dim,
            k=dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.BLK64_I8_UE8M0,
            can_fuse_epilogue=bool(enable_epilogue and not tp2_attn),
        ),
    ]
    return run_sm120_fusion_pass(nodes, promote_block64=enable_blk64)


def _cache_slab_has_copack(cache: Any, *, protected: bool = False) -> bool:
    """Safely inspect whether a MoE cache's VRAM slabs expose the ``copacked_64x64_v1`` ``'copack'`` stream."""
    layers = getattr(cache, "layers", ())
    for li in layers:
        is_prot = bool(cache.is_layer_protected(li)) if hasattr(cache, "is_layer_protected") else False
        if is_prot != bool(protected):
            continue
        try:
            slab = cache.get_gpu_slab_info(li)
        except Exception:
            continue
        if getattr(slab, "weight_mode", "") != "sm120_sub4":
            return False
        w1_ptrs = getattr(slab, "w1_stream_ptrs", None)
        if isinstance(w1_ptrs, dict) and "copack" in w1_ptrs:
            return True
        return False
    return False


# ---------------------------------------------------------------------------
# Lightweight Persistent Worker Thread (Zero ThreadPoolExecutor Per-Layer Overhead)
# ---------------------------------------------------------------------------


class _PersistentWorker:
    """Single pre-warmed worker thread using a 1-slot queue to avoid per-layer ThreadPoolExecutor overhead."""

    def __init__(self, name: str) -> None:
        self._q: queue.Queue[Any] = queue.Queue(maxsize=2)
        self._done = threading.Event()
        self._res: Any = None
        self._err: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        with torch.inference_mode():
            while True:
                item = self._q.get()
                if item is None:
                    return
                fn, args = item
                try:
                    self._res = fn(*args)
                    self._err = None
                except BaseException as exc:
                    self._res = None
                    self._err = exc
                finally:
                    self._done.set()

    def submit(self, fn: Any, *args: Any) -> None:
        self._done.clear()
        self._q.put((fn, args))

    def wait(self) -> Any:
        self._done.wait()
        if self._err is not None:
            raise self._err
        return self._res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Profile Breakdown Collector (--profile-breakdown)
# ---------------------------------------------------------------------------


_PROFILE_KEYS: tuple[str, ...] = (
    "engram",
    "hc_norm",
    "attn",
    "router",
    "moe_local",
    "moe_miss",
    "ep4_wait",
    "moe_combine",
    "lm_head",
    "dspark_draft",
)


class _DecodeProfiler:
    """Non-intrusive CUDA-Event + host-timer breakdown collector for ``--profile-breakdown``."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.totals_ms: dict[str, float] = {k: 0.0 for k in _PROFILE_KEYS}
        self._gpu_pending: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._free_events: dict[int, list[torch.cuda.Event]] = {}
        self.tokens_measured: int = 0

    def reset(self) -> None:
        self._gpu_pending.clear()
        for k in self.totals_ms:
            self.totals_ms[k] = 0.0
        self.tokens_measured = 0

    def _get_ev(self, dev: torch.device) -> torch.cuda.Event:
        idx = 0 if dev.index is None else int(dev.index)
        pool = self._free_events.get(idx)
        if pool:
            return pool.pop()
        with torch.cuda.device(dev):
            return torch.cuda.Event(enable_timing=True)

    def start_gpu(self, dev: torch.device, stream: torch.cuda.Stream | None = None) -> torch.cuda.Event | None:
        if not self.enabled:
            return None
        ev = self._get_ev(dev)
        st = stream if stream is not None else torch.cuda.current_stream(dev)
        ev.record(st)
        return ev

    def stop_gpu(
        self,
        key: str,
        start_ev: torch.cuda.Event | None,
        dev: torch.device,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if not self.enabled or start_ev is None:
            return
        end_ev = self._get_ev(dev)
        st = stream if stream is not None else torch.cuda.current_stream(dev)
        end_ev.record(st)
        self._gpu_pending.append((key, start_ev, end_ev))

    def add_host_ms(self, key: str, ms: float) -> None:
        if self.enabled:
            self.totals_ms[key] += float(ms)

    def flush_gpu(self) -> None:
        if not self.enabled or not self._gpu_pending:
            return
        for key, ev_s, ev_e in self._gpu_pending:
            ev_e.synchronize()
            self.totals_ms[key] += float(ev_s.elapsed_time(ev_e))
            dev_idx = 0 if ev_s.device is None else int(ev_s.device.index or 0)
            self._free_events.setdefault(dev_idx, []).append(ev_s)
            self._free_events[dev_idx].append(ev_e)
        self._gpu_pending.clear()

    def per_token_dict(self) -> dict[str, float]:
        self.flush_gpu()
        denom = max(1, self.tokens_measured)
        return {k: round(self.totals_ms[k] / denom, 3) for k in _PROFILE_KEYS}


# ---------------------------------------------------------------------------
# Per-GPU 100% Zero-Float-Dequant SM 120 Kernel Suite (Shared by ws-2 and ws-1)
# ---------------------------------------------------------------------------


class _Sm120DeviceKernelSuite:
    """JIT-compiled & PTX-audited SM 120 zero-float-dequant kernel suite on one GPU."""

    def __init__(
        self,
        device: torch.device,
        *,
        weight_mode: MoEWeightMode,
        sub4_codec_expr: Any | None,
        protected_codec_expr: Any | None = None,
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        fwht64_act: bool = False,
        sub4_copacked: bool = False,
        protected_copacked: bool = False,
        dim: int = 5120,
        swiglu_limit: float = 10.0,
        norm_eps: float = 1e-6,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        head_dim: int = 512,
        q_lora_rank: int = 1280,
        n_routed_experts: int = 384,
        n_activated_experts: int = 6,
        score_func: str = "sqrtsoftplus",
        norm_topk_prob: bool = True,
        route_scale: float = 1.5,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        compress_ratios: Sequence[int] = (2,),
        dense_tp2: bool = False,
        use_blk64_wires: bool = False,
        use_tma_ws: bool | None = None,
        fusion_plan: FusionPassResult | None = None,
        include_coordinator_kernels: bool = True,
    ) -> None:
        self.device = require_sm120_cuda(device)
        self.weight_mode = weight_mode
        self.dim = int(dim)
        self.head_dim = int(head_dim)
        self.norm_eps = float(norm_eps)
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        self.n_activated_experts = int(n_activated_experts)
        self.score_func = str(score_func)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.route_scale = float(route_scale)
        self.use_blk64_wires: bool = bool(use_blk64_wires and _TC_MXFP8_HAS_BLK64)
        self.moe_mid_blk64: bool = bool(use_blk64_wires and _TC_MOE_HAS_BLK64)
        self.shared_mid_blk64: bool = bool(use_blk64_wires and _TC_FUSED_W13_HAS_BLK64 and _TC_MXFP8_HAS_BLK64)
        self.use_tma_ws: bool | None = use_tma_ws
        self.attn_wire_mode: Literal["i8", "blk64_i8"] = "blk64_i8" if self.use_blk64_wires else "i8"
        self.fusion_plan: FusionPassResult | None = fusion_plan

        with allow_compiler_frontend("deepseek_ep4.kernel_suite_init"):
            self.workspace = Sm120WireGemmWorkspace(self.device)
            self.workspace_mb_b = Sm120WireGemmWorkspace(self.device)
            self.cg_workspace = Sm120WireGemmWorkspace(self.device)
        self.audit_records: dict[str, dict[str, int]] = {}
        self._base_prng_seed: int = 0x51A9C301 + int(self.device.index or 0) * 0x9E3779B9
        self._prng_seed: int = self._base_prng_seed

        # Pre-allocated NVFP4 sparse attention scratchpad (zero allocation during decode / CUDA Graphs).
        self._sa_ws_rows: int = 0
        self._sa_ws_cols: int = 0
        self._sa_tmp_f32: torch.Tensor | None = None
        self._sa_tmp_amax: torch.Tensor | None = None
        self._sa_tmp_done: torch.Tensor | None = None

        # Pre-allocated Q15.16 logit_scale buffer for run_sm120_gumbel_max_i32.
        with allow_compiler_frontend("deepseek_ep4.logit_scale_buf"), torch.cuda.device(self.device):
            self._lm_scale_buf = torch.full((64,), 1.0 / 65536.0, dtype=torch.float32, device=self.device)

        jit = get_default_sm120_jit_cache()
        dev_i = 0 if self.device.index is None else int(self.device.index)

        def _compile_and_audit(tag: str, src: Any) -> Sm120CompiledKernel:
            with torch.cuda.device(self.device):
                comp = jit.get_or_compile(src, device=dev_i)
            self.audit_records[f"cuda:{dev_i}/{tag}"] = _audit_compiled_ptx(
                comp, label=f"cuda:{dev_i}/{tag}", allow_bf16_out=False
            )
            return comp

        mxfp8_tma_kw: dict[str, Any] = {}
        sub4_tma_kw: dict[str, Any] = {"use_tma_ws": use_tma_ws} if _TC_SUB4_HAS_TMA_WS else {}
        gw13_blk_kw: dict[str, Any] = {"out_mode": "blk64_i8"} if self.moe_mid_blk64 else {}
        gw2_blk_kw: dict[str, Any] = {"act_mode": "blk64_i8"} if self.moe_mid_blk64 else {}
        mid_tag = "_mblk64" if self.moe_mid_blk64 else ""

        # Tier-2 4xi8 SWAR reduction kernels (required on ALL 4 GPUs: ws-2 + ws-1).
        self.swar_residual_add = _compile_and_audit(
            "swar_i8_residual_add",
            emit_sm120_swar_i8_residual_add_wire_cuda(),
        )
        self.swar_weighted_sum_i8 = _compile_and_audit(
            "swar_weighted_sum_k_i8",
            emit_sm120_swar_weighted_sum_k_i8_cuda(max_k=8),
        )
        self.swar_weighted_sum_blk64: Sm120CompiledKernel | None = (
            _compile_and_audit(
                "swar_weighted_sum_k_blk64",
                emit_sm120_swar_weighted_sum_k_blk64_i8_cuda(max_k=8, act_mode="blk64_i8", out_mode="blk64_i8"),
            )
            if self.use_blk64_wires
            else None
        )

        # Tier-1 2-Launch Zero-Sync Grouped Indirect MoE GEMM kernels (ALL 4 GPUs).
        self.grouped_w13_mxfp4: Sm120CompiledKernel | None = None
        self.grouped_w2_mxfp4: Sm120CompiledKernel | None = None
        self.grouped_w13_sub4: Sm120CompiledKernel | None = None
        self.grouped_w2_sub4: Sm120CompiledKernel | None = None
        self.grouped_w13_prot: Sm120CompiledKernel | None = None
        self.grouped_w2_prot: Sm120CompiledKernel | None = None

        if weight_mode == "mxfp4_native" or (weight_mode == "sm120_sub4" and layer0_mode == "mxfp4_native"):
            self.grouped_w13_mxfp4 = _compile_and_audit(
                f"grouped_w13_swiglu_mxfp4{mid_tag}",
                emit_sm120_moe_grouped_w13_swiglu_cuda(
                    weight_kind="mxfp4", swiglu_limit=swiglu_limit, **gw13_blk_kw
                ),
            )
            self.grouped_w2_mxfp4 = _compile_and_audit(
                f"grouped_w2_reduce_mxfp4_i8{mid_tag}",
                emit_sm120_moe_grouped_w2_reduce_cuda(
                    weight_kind="mxfp4", out_mode="i8", **gw2_blk_kw
                ),
            )
        self.sub4_copacked: bool = bool(
            sub4_copacked and _EMIT_GROUPED_W13_HAS_COPACKED and _EMIT_GROUPED_W2_HAS_COPACKED
        )
        self.protected_copacked: bool = bool(
            protected_copacked and _EMIT_GROUPED_W13_HAS_COPACKED and _EMIT_GROUPED_W2_HAS_COPACKED
        )
        if weight_mode == "sm120_sub4":
            if sub4_codec_expr is None:
                raise ValueError("sub4_codec_expr is required when weight_mode='sm120_sub4'")
            sub4_cp_kw: dict[str, Any] = {"copacked": True} if self.sub4_copacked else {}
            sub4_eff_tma_kw: dict[str, Any] = sub4_tma_kw if self.sub4_copacked else {}
            cp_tag = "_copack" if self.sub4_copacked else ""
            sub4_rad_mask = extract_codec_fwht64_mask(sub4_codec_expr) if fwht64_act else None
            self.grouped_w13_sub4 = _compile_and_audit(
                f"grouped_w13_swiglu_sub4{cp_tag}{mid_tag}",
                emit_sm120_moe_grouped_w13_swiglu_cuda(
                    weight_kind="sub4",
                    weight_codec=sub4_codec_expr,
                    swiglu_limit=swiglu_limit,
                    fwht64_act=bool(fwht64_act),
                    fwht64_rad_mask=sub4_rad_mask,
                    **sub4_cp_kw,
                    **gw13_blk_kw,
                    **sub4_eff_tma_kw,
                ),
            )
            self.grouped_w2_sub4 = _compile_and_audit(
                f"grouped_w2_reduce_sub4_i8{cp_tag}{mid_tag}",
                emit_sm120_moe_grouped_w2_reduce_cuda(
                    weight_kind="sub4",
                    weight_codec=sub4_codec_expr,
                    out_mode="i8",
                    fwht64_act=bool(fwht64_act),
                    fwht64_rad_mask=sub4_rad_mask,
                    **sub4_cp_kw,
                    **gw2_blk_kw,
                    **sub4_eff_tma_kw,
                ),
            )
            if protected_codec_expr is not None:
                prot_cp_kw: dict[str, Any] = {"copacked": True} if self.protected_copacked else {}
                prot_eff_tma_kw: dict[str, Any] = sub4_tma_kw if self.protected_copacked else {}
                pcp_tag = "_copack" if self.protected_copacked else ""
                prot_rad_mask = extract_codec_fwht64_mask(protected_codec_expr) if fwht64_act else None
                self.grouped_w13_prot = _compile_and_audit(
                    f"grouped_w13_swiglu_prot{pcp_tag}{mid_tag}",
                    emit_sm120_moe_grouped_w13_swiglu_cuda(
                        weight_kind="sub4",
                        weight_codec=protected_codec_expr,
                        swiglu_limit=swiglu_limit,
                        fwht64_act=bool(fwht64_act),
                        fwht64_rad_mask=prot_rad_mask,
                        **prot_cp_kw,
                        **gw13_blk_kw,
                        **prot_eff_tma_kw,
                    ),
                )
                self.grouped_w2_prot = _compile_and_audit(
                    f"grouped_w2_reduce_prot_i8{pcp_tag}{mid_tag}",
                    emit_sm120_moe_grouped_w2_reduce_cuda(
                        weight_kind="sub4",
                        weight_codec=protected_codec_expr,
                        out_mode="i8",
                        fwht64_act=bool(fwht64_act),
                        fwht64_rad_mask=prot_rad_mask,
                        **prot_cp_kw,
                        **gw2_blk_kw,
                        **prot_eff_tma_kw,
                    ),
                )

        # Coordinator-only Boundary #1, #2, #3, #4 + Pass #1/#3/#4 kernels (ZERO BF16 out anywhere!).
        self.mxfp8_i8_i8: Sm120CompiledKernel | None = None
        self.mxfp8_blk64_blk64: Sm120CompiledKernel | None = None
        self.mxfp8_blk64_i8: Sm120CompiledKernel | None = None
        self.mxfp8_raw_i8: Sm120CompiledKernel | None = None
        self.mxfp8_raw_blk64: Sm120CompiledKernel | None = None
        self.mxfp8_i8_i8_g8: Sm120CompiledKernel | None = None
        self.mxfp8_i8_i8_g4: Sm120CompiledKernel | None = None
        self.mxfp8_i8_blk64_g8: Sm120CompiledKernel | None = None
        self.mxfp8_i8_blk64_g4: Sm120CompiledKernel | None = None
        self.fused_w13_mxfp8: Sm120CompiledKernel | None = None
        self.fused_wq_a_wkv: Sm120CompiledKernel | None = None
        self.fused_wq_a_wkv_ep2: str = "none"
        self.fused_wkv_kvnorm: Sm120CompiledKernel | None = None
        self.fused_wq_b_qrope: Sm120CompiledKernel | None = None
        self.fused_wo_b_hc_post: Sm120CompiledKernel | None = None
        self.i8_pc_i8: Sm120CompiledKernel | None = None
        self.i8_pc_i32: Sm120CompiledKernel | None = None
        self.quant_blk64_bf16: Sm120CompiledKernel | None = None
        self.hc_mix_pre_norm: Sm120CompiledKernel | None = None
        self.hc_mix_pre_norm_blk64: Sm120CompiledKernel | None = None
        self.hc_post_blk64: Sm120CompiledKernel | None = None
        self.hc_post_blk64_from_blk64: Sm120CompiledKernel | None = None
        self.swar_rmsnorm_q_i8: Sm120CompiledKernel | None = None
        self.swar_rmsnorm_q_blk64: Sm120CompiledKernel | None = None
        self.swar_rmsnorm_idxk_i8: Sm120CompiledKernel | None = None
        self.q_rope_512: Sm120CompiledKernel | None = None
        self.q_rope_512_blk64: Sm120CompiledKernel | None = None
        self.q_rope_idx: Sm120CompiledKernel | None = None
        self.q_rope_idx_blk64: Sm120CompiledKernel | None = None
        self.kv_norm_rope_nvfp4: Sm120CompiledKernel | None = None
        self.kv_norm_rope_nvfp4_blk64: Sm120CompiledKernel | None = None
        self.nvfp4_sparse_attn_i8: Sm120CompiledKernel | None = None
        self.moe_router_i8: Sm120CompiledKernel | None = None
        self.engram_qk_gate: Sm120CompiledKernel | None = None
        self.engram_qk_gate_blk64: Sm120CompiledKernel | None = None
        self.compressor_kernels: dict[int, Sm120CompiledKernel] = {}
        self.compressor_kernels_blk64: dict[int, Sm120CompiledKernel] = {}
        self.indexer_i8: Sm120CompiledKernel | None = None
        self.indexer_i8_blk64: Sm120CompiledKernel | None = None
        self.gumbel_max_i32: Sm120CompiledKernel | None = None

        if include_coordinator_kernels:
            # Boundary #3 TC Split-K decode GEMMs (bm=16, 0 BF16 out!)
            self.mxfp8_i8_i8 = _compile_and_audit(
                "mxfp8_i8_to_i8_bm16",
                emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", bm=16, **mxfp8_tma_kw),
            )
            if self.use_blk64_wires:
                self.mxfp8_blk64_blk64 = _compile_and_audit(
                    "mxfp8_blk64_to_blk64_bm16",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="blk64_i8", out_mode="blk64_i8", bm=16, **mxfp8_tma_kw),
                )
            if self.shared_mid_blk64:
                self.mxfp8_blk64_i8 = _compile_and_audit(
                    "mxfp8_blk64_to_i8_bm16",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="blk64_i8", out_mode="i8", bm=16, **mxfp8_tma_kw),
                )
            self.mxfp8_raw_i8 = _compile_and_audit(
                "mxfp8_raw_to_i8_bm16",
                emit_sm120_mxfp8_gemm_cuda(act_mode="mxfp8_raw", out_mode="i8", bm=16, **mxfp8_tma_kw),
            )
            if self.use_blk64_wires:
                self.mxfp8_raw_blk64 = _compile_and_audit(
                    "mxfp8_raw_to_blk64_bm16",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="mxfp8_raw", out_mode="blk64_i8", bm=16, **mxfp8_tma_kw),
                )
            if dense_tp2:
                self.mxfp8_i8_i8_g4 = _compile_and_audit(
                    "mxfp8_i8_to_i8_g4_bm16",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=4, bm=16, **mxfp8_tma_kw),
                )
                if self.use_blk64_wires:
                    self.mxfp8_i8_blk64_g4 = _compile_and_audit(
                        "mxfp8_i8_to_blk64_g4_bm16",
                        emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="blk64_i8", groups=4, bm=16, **mxfp8_tma_kw),
                    )
            else:
                self.mxfp8_i8_i8_g8 = _compile_and_audit(
                    "mxfp8_i8_to_i8_g8_bm16",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=8, bm=16, **mxfp8_tma_kw),
                )
                if self.use_blk64_wires:
                    self.mxfp8_i8_blk64_g8 = _compile_and_audit(
                        "mxfp8_i8_to_blk64_g8_bm16",
                        emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="blk64_i8", groups=8, bm=16, **mxfp8_tma_kw),
                    )
            sh_w13_blk_kw: dict[str, Any] = {"out_mode": "blk64_i8"} if self.shared_mid_blk64 else {}
            self.fused_w13_mxfp8 = _compile_and_audit(
                f"fused_w13_swiglu_mxfp8{'_blk64' if self.shared_mid_blk64 else ''}",
                emit_sm120_moe_fused_w13_swiglu_cuda(
                    weight_kind="mxfp8",
                    swiglu_limit=swiglu_limit,
                    w_scale_row_block=32,
                    bm=16,
                    **sh_w13_blk_kw,
                ),
            )
            self.i8_pc_i8 = _compile_and_audit(
                "i8_perchannel_to_i8",
                emit_sm120_i8_perchannel_gemm_cuda(out_mode="i8", bm=16),
            )
            self.i8_pc_i32 = _compile_and_audit(
                "i8_perchannel_to_i32",
                emit_sm120_i8_perchannel_gemm_cuda(out_mode="i32", bm=16, i32_frac_bits=16),
            )

            # Pass #3 Compiler-Driven Horizontal & Epilogue Fusion kernels (selected from fusion_plan!).
            if fusion_plan is not None:
                awm = self.attn_wire_mode
                for step in fusion_plan.plan:
                    if step.kind == "horizontal_gemm" and isinstance(step.node, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                        b_ids = tuple(m.op_id for m in step.node.members)
                        if b_ids == ("wq_a", "wkv"):
                            ep2 = (
                                "kv_norm_rope_nvfp4"
                                if (
                                    len(step.node.branch_epilogues) >= 2
                                    and step.node.branch_epilogues[1] is not None
                                    and step.node.branch_epilogues[1].epilogue_kind == WireOpKind.KV_NORM_ROPE_PACK
                                    and _TC_MXFP8_HAS_EPILOGUE
                                )
                                else "none"
                            )
                            self.fused_wq_a_wkv_ep2 = ep2
                            self.fused_wq_a_wkv = _compile_and_audit(
                                f"mxfp8_dual_wq_a_wkv_{awm}_{ep2}",
                                _sm120_tc_jit_mod.emit_sm120_mxfp8_fused_dual_gemm_cuda(
                                    act_mode=awm,
                                    out_mode1=awm,
                                    out_mode2=awm,
                                    epilogue1="none",
                                    epilogue2=ep2,
                                    head_dim2=head_dim,
                                    norm_eps=norm_eps,
                                    kv_norm_weight_mode="bf16",
                                    bm=16,
                                    **mxfp8_tma_kw,
                                ),
                            )
                    elif step.kind == "epilogue_gemm" and isinstance(step.node, FusedEpilogueGemm):
                        prod = step.node.producer
                        ep_kind = step.node.epilogue_spec.epilogue_kind
                        if isinstance(prod, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                            b_ids = tuple(m.op_id for m in prod.members)
                            if b_ids == ("wq_a", "wkv"):
                                ep2 = (
                                    "kv_norm_rope_nvfp4"
                                    if (ep_kind == WireOpKind.KV_NORM_ROPE_PACK and _TC_MXFP8_HAS_EPILOGUE)
                                    else "none"
                                )
                                self.fused_wq_a_wkv_ep2 = ep2
                                self.fused_wq_a_wkv = _compile_and_audit(
                                    f"mxfp8_dual_wq_a_wkv_{awm}_{ep2}",
                                    _sm120_tc_jit_mod.emit_sm120_mxfp8_fused_dual_gemm_cuda(
                                        act_mode=awm,
                                        out_mode1=awm,
                                        out_mode2=awm,
                                        epilogue1="none",
                                        epilogue2=ep2,
                                        head_dim2=head_dim,
                                        norm_eps=norm_eps,
                                        kv_norm_weight_mode="bf16",
                                        bm=16,
                                        **mxfp8_tma_kw,
                                    ),
                                )
                        elif isinstance(prod, WireOpNode) and _TC_MXFP8_HAS_EPILOGUE:
                            base_id = prod.op_id
                            if base_id == "wkv" and ep_kind == WireOpKind.KV_NORM_ROPE_PACK:
                                self.fused_wkv_kvnorm = _compile_and_audit(
                                    f"mxfp8_wkv_kvnorm_rope_{awm}",
                                    emit_sm120_mxfp8_gemm_cuda(
                                        act_mode=awm,
                                        out_mode=awm,
                                        epilogue="kv_norm_rope_nvfp4",
                                        head_dim=head_dim,
                                        norm_eps=norm_eps,
                                        kv_norm_weight_mode="bf16",
                                        bm=16,
                                        **mxfp8_tma_kw,
                                    ),
                                )
                            elif base_id == "wq_b" and ep_kind == WireOpKind.ROPE:
                                self.fused_wq_b_qrope = _compile_and_audit(
                                    f"mxfp8_wq_b_q14_rope_{awm}",
                                    emit_sm120_mxfp8_gemm_cuda(
                                        act_mode=awm,
                                        out_mode="i8",
                                        epilogue="q14_rope",
                                        head_dim=head_dim,
                                        q_sc_per_head=True,
                                        rope_inverse=False,
                                        bm=16,
                                        **mxfp8_tma_kw,
                                    ),
                                )
                            elif base_id == "wo_b" and ep_kind == WireOpKind.HC_POST:
                                self.fused_wo_b_hc_post = _compile_and_audit(
                                    f"mxfp8_wo_b_hc_post_{awm}",
                                    emit_sm120_mxfp8_gemm_cuda(
                                        act_mode=awm,
                                        out_mode=awm,
                                        epilogue="hc_post_blk64",
                                        hc_mult=hc_mult,
                                        bm=16,
                                        **mxfp8_tma_kw,
                                    ),
                                )

            # Boundary #2: Block-64 INT8 + UE8M0 residual stream + fused HC
            self.quant_blk64_bf16 = _compile_and_audit(
                "quant_blk64_bf16",
                emit_sm120_quant_blk64_i8_cuda(in_dtype="bf16"),
            )
            self.hc_mix_pre_norm = _compile_and_audit(
                "hc_mix_pre_norm",
                emit_sm120_hc_mix_pre_norm_cuda(
                    dim=dim,
                    hc_mult=hc_mult,
                    sinkhorn_iters=hc_sinkhorn_iters,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                    weight_mode="bf16",
                    out_mode="i8",
                ),
            )
            if self.use_blk64_wires:
                self.hc_mix_pre_norm_blk64 = _compile_and_audit(
                    "hc_mix_pre_norm_blk64",
                    emit_sm120_hc_mix_pre_norm_cuda(
                        dim=dim,
                        hc_mult=hc_mult,
                        sinkhorn_iters=hc_sinkhorn_iters,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        weight_mode="bf16",
                        out_mode="blk64_i8",
                    ),
                )
            self.hc_post_blk64 = _compile_and_audit(
                "hc_post_blk64_i8",
                emit_sm120_hc_post_blk64_i8_cuda(hc_mult=hc_mult, act_mode="i8"),
            )
            if self.use_blk64_wires:
                self.hc_post_blk64_from_blk64 = _compile_and_audit(
                    "hc_post_blk64_from_blk64",
                    emit_sm120_hc_post_blk64_i8_cuda(hc_mult=hc_mult, act_mode="blk64_i8"),
                )

            # Boundary #1: Q1.14 RoPE + NVFP4 KV + INT8-Q Attention
            self.swar_rmsnorm_q_i8 = _compile_and_audit(
                f"swar_rmsnorm_{q_lora_rank}_i8",
                emit_sm120_swar_i8_rmsnorm_wire_cuda(q_lora_rank, norm_eps, in_mode="i8", weight_mode="bf16"),
            )
            if self.use_blk64_wires:
                self.swar_rmsnorm_q_blk64 = _compile_and_audit(
                    f"swar_rmsnorm_{q_lora_rank}_blk64",
                    emit_sm120_swar_rmsnorm_blk64_cuda(
                        q_lora_rank, norm_eps, act_mode="blk64_i8", out_mode="blk64_i8", weight_mode="bf16"
                    ),
                )
            self.swar_rmsnorm_idxk_i8 = _compile_and_audit(
                f"swar_rmsnorm_{index_head_dim}_i8",
                emit_sm120_swar_i8_rmsnorm_wire_cuda(index_head_dim, norm_eps, in_mode="i8", weight_mode="bf16"),
            )
            self.q_rope_512 = _compile_and_audit(
                f"q_rope_i8_d{head_dim}",
                emit_sm120_q_rope_i8_cuda(head_dim=head_dim, inverse=False, act_mode="i8"),
            )
            if self.use_blk64_wires:
                self.q_rope_512_blk64 = _compile_and_audit(
                    f"q_rope_blk64_d{head_dim}",
                    emit_sm120_q_rope_i8_cuda(head_dim=head_dim, inverse=False, act_mode="blk64_i8"),
                )
            self.q_rope_idx = _compile_and_audit(
                f"q_rope_i8_d{index_head_dim}",
                emit_sm120_q_rope_i8_cuda(head_dim=index_head_dim, inverse=False, act_mode="i8"),
            )
            if self.use_blk64_wires:
                self.q_rope_idx_blk64 = _compile_and_audit(
                    f"q_rope_blk64_d{index_head_dim}",
                    emit_sm120_q_rope_i8_cuda(head_dim=index_head_dim, inverse=False, act_mode="blk64_i8"),
                )
            self.kv_norm_rope_nvfp4 = _compile_and_audit(
                "kv_norm_rope_nvfp4",
                emit_sm120_kv_norm_rope_nvfp4_cuda(head_dim=head_dim, eps=norm_eps, weight_mode="bf16", act_mode="i8"),
            )
            if self.use_blk64_wires:
                self.kv_norm_rope_nvfp4_blk64 = _compile_and_audit(
                    "kv_norm_rope_nvfp4_blk64",
                    emit_sm120_kv_norm_rope_nvfp4_cuda(
                        head_dim=head_dim, eps=norm_eps, weight_mode="bf16", act_mode="blk64_i8"
                    ),
                )
            self.nvfp4_sparse_attn_i8 = _compile_and_audit(
                "nvfp4_sparse_attn_q_i8_q14",
                emit_sm120_nvfp4_sparse_attn_cuda(
                    head_dim=head_dim, out_mode="i8", q_is_i8=True, q_sc_per_head=True, rope_is_q14=True
                ),
            )

            # Boundary #4: Compiled sensitivity-floor ops
            self.moe_router_i8 = _compile_and_audit(
                "moe_router_i8",
                emit_sm120_moe_router_i8_cuda(
                    dim=dim,
                    n_experts=n_routed_experts,
                    topk=n_activated_experts,
                    score_func=score_func,  # type: ignore[arg-type]
                    norm_topk_prob=norm_topk_prob,
                    route_scale=route_scale,
                ),
            )
            self.engram_qk_gate = _compile_and_audit(
                "engram_qk_gate_blk64_i8",
                emit_sm120_engram_qk_gate_blk64_i8_cuda(
                    dim=dim, hc_mult=hc_mult, eps=norm_eps, qk_weight_mode="f32", kv_mode="i8"
                ),
            )
            if self.use_blk64_wires:
                self.engram_qk_gate_blk64 = _compile_and_audit(
                    "engram_qk_gate_blk64_kvblk64",
                    emit_sm120_engram_qk_gate_blk64_i8_cuda(
                        dim=dim, hc_mult=hc_mult, eps=norm_eps, qk_weight_mode="f32", kv_mode="blk64_i8"
                    ),
                )
            for r in sorted({int(v) for v in compress_ratios if int(v) > 0}):
                self.compressor_kernels[r] = _compile_and_audit(
                    f"compressor_i8_r{r}",
                    emit_sm120_compressor_i8_cuda(
                        dim=dim, head_dim=head_dim, compress_ratio=r, eps=norm_eps, weight_mode="bf16", act_mode="i8"
                    ),
                )
                if self.use_blk64_wires:
                    self.compressor_kernels_blk64[r] = _compile_and_audit(
                        f"compressor_blk64_r{r}",
                        emit_sm120_compressor_i8_cuda(
                            dim=dim,
                            head_dim=head_dim,
                            compress_ratio=r,
                            eps=norm_eps,
                            weight_mode="bf16",
                            act_mode="blk64_i8",
                        ),
                    )
            self.indexer_i8 = _compile_and_audit(
                "indexer_i8_fwp",
                emit_sm120_indexer_i8_cuda(
                    n_heads=index_n_heads, head_dim=index_head_dim, fuse_weights_proj=True, x_dim=dim, x_act_mode="i8"
                ),
            )
            if self.use_blk64_wires:
                self.indexer_i8_blk64 = _compile_and_audit(
                    "indexer_blk64_fwp",
                    emit_sm120_indexer_i8_cuda(
                        n_heads=index_n_heads,
                        head_dim=index_head_dim,
                        fuse_weights_proj=True,
                        x_dim=dim,
                        x_act_mode="blk64_i8",
                    ),
                )
            self.gumbel_max_i32 = _compile_and_audit(
                "gumbel_max_i32",
                emit_sm120_gumbel_max_i32_cuda(),
            )

    def reset_prng(self) -> None:
        self._prng_seed = self._base_prng_seed

    def _next_seed(self) -> int:
        self._prng_seed = (self._prng_seed + 0x9E3779B9) & 0xFFFFFFFF
        return self._prng_seed

    def ensure_sa_workspace(self, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            rows > self._sa_ws_rows
            or cols > self._sa_ws_cols
            or self._sa_tmp_f32 is None
            or self._sa_tmp_amax is None
            or self._sa_tmp_done is None
        ):
            cap_r = max(rows, 32, self._sa_ws_rows)
            cap_c = max(cols, self._sa_ws_cols)
            with torch.cuda.device(self.device):
                self._sa_tmp_f32 = torch.empty((cap_r, cap_c), dtype=torch.float32, device=self.device)
                self._sa_tmp_amax = torch.zeros((cap_r,), dtype=torch.int32, device=self.device)
                self._sa_tmp_done = torch.zeros((cap_r,), dtype=torch.int32, device=self.device)
            self._sa_ws_rows = cap_r
            self._sa_ws_cols = cap_c
        assert self._sa_tmp_f32 is not None and self._sa_tmp_amax is not None and self._sa_tmp_done is not None
        return self._sa_tmp_f32, self._sa_tmp_amax, self._sa_tmp_done

    def rmsnorm_i8(
        self,
        kern: Sm120CompiledKernel,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        w_bf16: torch.Tensor,
        dim: int,
        *,
        out_q: torch.Tensor | None = None,
        out_sc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = x_i8.contiguous().view(-1, dim)
        rows = int(x_2d.size(0))
        oq = torch.empty((rows, dim), dtype=torch.int8, device=self.device) if out_q is None else out_q
        osc = torch.empty((rows,), dtype=torch.float32, device=self.device) if out_sc is None else out_sc
        with torch.cuda.device(self.device):
            st = torch.cuda.current_stream(self.device).cuda_stream
            kern.launch(
                (rows, 1, 1),
                [x_2d.data_ptr(), x_sc.contiguous().data_ptr(), w_bf16.data_ptr(), oq.data_ptr(), osc.data_ptr(), rows, self._next_seed()],
                stream=st,
            )
        return oq, osc

    def residual_add_i8(
        self,
        acc_q: torch.Tensor,
        acc_sc: torch.Tensor,
        src_q: torch.Tensor,
        src_sc: torch.Tensor,
        *,
        row_weights: torch.Tensor | None = None,
        alpha: float = 1.0,
        inplace: bool = True,
        prng_seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(acc_q.size(0)), int(acc_q.size(1))
        out_q = acc_q if inplace else torch.empty_like(acc_q)
        out_sc = acc_sc if inplace else torch.empty_like(acc_sc)
        rw_ptr = 0 if row_weights is None else int(row_weights.contiguous().data_ptr())
        seed = self._next_seed() if prng_seed is None else (int(prng_seed) & 0xFFFFFFFF)
        with torch.cuda.device(self.device):
            st = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_residual_add.launch(
                (rows, 1, 1),
                [
                    acc_q.contiguous().data_ptr(),
                    acc_sc.contiguous().data_ptr(),
                    src_q.contiguous().data_ptr(),
                    src_sc.contiguous().data_ptr(),
                    rw_ptr,
                    out_q.data_ptr(),
                    out_sc.data_ptr(),
                    rows,
                    dim,
                    float(alpha),
                    seed,
                ],
                stream=st,
            )
        return out_q, out_sc

    def weighted_sum_k_i8(
        self,
        partials: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        out_q: torch.Tensor | None = None,
        out_sc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce ``k <= 8`` ``(i8, row_scale)`` partial sums directly into ``(out_q, out_sc)`` (ZERO BF16)."""
        k_active = len(partials)
        if k_active == 0:
            raise ValueError("weighted_sum_k_i8 requires at least 1 partial")
        if k_active == 1 and out_q is None and out_sc is None:
            return partials[0]
        x_q = torch.stack([p[0].contiguous() for p in partials], dim=1).contiguous()
        x_sc = torch.stack([p[1].contiguous() for p in partials], dim=1).contiguous()
        return run_sm120_swar_weighted_sum_k_i8(
            x_q,
            x_sc,
            prng_seed=self._next_seed(),
            max_k=8,
            out_q=out_q,
            out_sc=out_sc,
            compiled=self.swar_weighted_sum_i8,
        )

    def mxfp8_i8_to_i8(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        w_fp8: torch.Tensor,
        w_sc: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        prng_seed: int | None = None,
        workspace: Sm120WireGemmWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mxfp8_i8_i8 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_i8_i8,
            act_mode="i8",
            out_mode="i8",
            a=x_i8,
            a_scale=x_sc,
            w_fp8=w_fp8,
            w_scale=w_sc,
            prng_seed=self._next_seed() if prng_seed is None else prng_seed,
            workspace=self.workspace if workspace is None else workspace,
            out=out,
            out_scale=out_scale,
        )

    def mxfp8_attn_gemm(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        w_fp8: torch.Tensor,
        w_sc: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        prng_seed: int | None = None,
        workspace: Sm120WireGemmWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_blk64_wires:
            assert self.mxfp8_blk64_blk64 is not None
            return run_sm120_mxfp8_gemm(
                self.mxfp8_blk64_blk64,
                act_mode="blk64_i8",
                out_mode="blk64_i8",
                a=x_i8,
                a_scale=x_sc,
                w_fp8=w_fp8,
                w_scale=w_sc,
                prng_seed=self._next_seed() if prng_seed is None else prng_seed,
                workspace=self.workspace if workspace is None else workspace,
                out=out,
                out_scale=out_scale,
            )
        return self.mxfp8_i8_to_i8(
            x_i8, x_sc, w_fp8, w_sc, out=out, out_scale=out_scale, prng_seed=prng_seed, workspace=workspace
        )

    def mxfp8_raw_to_i8(
        self,
        a_u8: torch.Tensor,
        a_sc_u8: torch.Tensor,
        w_fp8: torch.Tensor,
        w_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mxfp8_raw_i8 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_raw_i8,
            act_mode="mxfp8_raw",
            out_mode="i8",
            a=a_u8,
            a_scale=a_sc_u8,
            w_fp8=w_fp8,
            w_scale=w_sc,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )

    def mxfp8_raw_to_blk64(
        self,
        a_u8: torch.Tensor,
        a_sc_u8: torch.Tensor,
        w_fp8: torch.Tensor,
        w_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mxfp8_raw_blk64 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_raw_blk64,
            act_mode="mxfp8_raw",
            out_mode="blk64_i8",
            a=a_u8,
            a_scale=a_sc_u8,
            w_fp8=w_fp8,
            w_scale=w_sc,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )

    def mxfp8_wo_a_grouped_i8(
        self,
        o_i8_2d: torch.Tensor,
        o_sc: torch.Tensor,
        w_fp8: torch.Tensor,
        w_sc: torch.Tensor,
        *,
        groups: int,
        out: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_blk64_wires:
            kern = self.mxfp8_i8_blk64_g4 if groups == 4 else self.mxfp8_i8_blk64_g8
            out_m: Literal["i8", "blk64_i8"] = "blk64_i8"
        else:
            kern = self.mxfp8_i8_i8_g4 if groups == 4 else self.mxfp8_i8_i8_g8
            out_m = "i8"
        assert kern is not None
        return run_sm120_mxfp8_gemm(
            kern,
            act_mode="i8",
            out_mode=out_m,
            a=o_i8_2d,
            a_scale=o_sc,
            w_fp8=w_fp8,
            w_scale=w_sc,
            groups=groups,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
            out=out,
            out_scale=out_scale,
        )

    def shared_expert_i8(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        w1_w: torch.Tensor,
        w1_s: torch.Tensor,
        w3_w: torch.Tensor,
        w3_s: torch.Tensor,
        w2_w: torch.Tensor,
        w2_s: torch.Tensor,
        *,
        mid_i8: torch.Tensor | None = None,
        mid_sc: torch.Tensor | None = None,
        out_i8: torch.Tensor | None = None,
        out_sc: torch.Tensor | None = None,
        prng_seed: int | None = None,
        workspace: Sm120WireGemmWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.fused_w13_mxfp8 is not None
        ws = self.workspace if workspace is None else workspace
        s1 = self._next_seed() if prng_seed is None else (prng_seed & 0xFFFFFFFF)
        s2 = self._next_seed() if prng_seed is None else ((prng_seed ^ 0x9E3779B9) & 0xFFFFFFFF)
        w13_extra: dict[str, Any] = (
            {"out_mode": "blk64_i8"} if (self.shared_mid_blk64 and "out_mode" in _RUN_FUSED_W13_PARAMS) else {}
        )
        m_q, m_sc = run_sm120_moe_fused_w13_swiglu(
            self.fused_w13_mxfp8,
            a_i8=x_i8,
            a_row_scale=x_sc,
            w1_data=w1_w,
            w1_scale=w1_s,
            w3_data=w3_w,
            w3_scale=w3_s,
            prng_seed=s1,
            workspace=ws,
            out=mid_i8,
            out_scale=mid_sc,
            **w13_extra,
        )
        if self.shared_mid_blk64 and self.mxfp8_blk64_i8 is not None:
            return run_sm120_mxfp8_gemm(
                self.mxfp8_blk64_i8,
                act_mode="blk64_i8",
                out_mode="i8",
                a=m_q,
                a_scale=m_sc,
                w_fp8=w2_w,
                w_scale=w2_s,
                prng_seed=s2,
                workspace=ws,
                out=out_i8,
                out_scale=out_sc,
            )
        return self.mxfp8_i8_to_i8(m_q, m_sc, w2_w, w2_s, out=out_i8, out_scale=out_sc, prng_seed=s2, workspace=ws)

    def grouped_moe_kernels_for_slab(self, slab: Any) -> tuple[Sm120CompiledKernel, Sm120CompiledKernel]:
        if slab.weight_mode == "mxfp4_native":
            assert self.grouped_w13_mxfp4 is not None and self.grouped_w2_mxfp4 is not None
            return self.grouped_w13_mxfp4, self.grouped_w2_mxfp4
        if bool(getattr(slab, "is_protected", False)) and self.grouped_w13_prot is not None and self.grouped_w2_prot is not None:
            return self.grouped_w13_prot, self.grouped_w2_prot
        assert self.grouped_w13_sub4 is not None and self.grouped_w2_sub4 is not None
        return self.grouped_w13_sub4, self.grouped_w2_sub4

    def gumbel_max_i32_sample(
        self,
        logits_i32: torch.Tensor,
        temperature: float,
        *,
        out_token_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.gumbel_max_i32 is not None
        rows = int(math.prod(logits_i32.shape[:-1]))
        if rows > int(self._lm_scale_buf.numel()):
            with torch.cuda.device(self.device):
                self._lm_scale_buf = torch.full((rows,), 1.0 / 65536.0, dtype=torch.float32, device=self.device)
        return run_sm120_gumbel_max_i32(
            logits_i32,
            logit_scale=self._lm_scale_buf[:rows],
            temperature=float(temperature),
            prng_seed=self._next_seed(),
            out_token_id=out_token_id,
            compiled=self.gumbel_max_i32,
        )


# ---------------------------------------------------------------------------
# Per-Rank 2-Launch Zero-Sync Grouped Indirect MoE Executor (Ranks 0, 1, 2, 3)
# ---------------------------------------------------------------------------


class _RankMoEExecutor:
    """Executes one EP rank's 96 routed experts via 2-launch grouped indirect MoE (0 CPU sync when resident)."""

    def __init__(
        self,
        *,
        rank: int,
        device: torch.device,
        expert_range: tuple[int, int],
        cache: Safetensors1214MoECache | RemoteSafetensorsMoECache,
        kernels: _Sm120DeviceKernelSuite,
        hidden_dim: int = 5120,
        moe_inter_dim: int = 2304,
        topk: int = 6,
    ) -> None:
        self.rank = int(rank)
        self.device = require_sm120_cuda(device)
        self.expert_lo, self.expert_hi = int(expert_range[0]), int(expert_range[1])
        self.cache = cache
        self.kernels = kernels
        self.hidden_dim = int(hidden_dim)
        self.moe_inter_dim = int(moe_inter_dim)
        self.topk = int(topk)
        self.experts_executed: int = 0
        self.expert_invocations: int = 0
        self.tokens_routed: int = 0
        self.layers_active: int = 0
        self.zero_sync_layers: int = 0
        self.last_active_by_layer: dict[int, tuple[int, ...]] = {}

        # Pre-allocated M<=16 decode scratch buffers (zero alloc in M=1 decode, M=6 DSpark verify & CUDA Graphs).
        with allow_compiler_frontend("deepseek_ep4.rank_scratch"), torch.cuda.device(self.device):
            self._dec_mid_i8 = torch.empty((_DEC_SCRATCH_MAX_M, self.topk, self.moe_inter_dim), dtype=torch.int8, device=self.device)
            if self.kernels.moe_mid_blk64:
                self._dec_mid_sc = torch.empty(
                    (_DEC_SCRATCH_MAX_M, self.topk, self.moe_inter_dim // 64), dtype=torch.uint8, device=self.device
                )
            else:
                self._dec_mid_sc = torch.empty((_DEC_SCRATCH_MAX_M, self.topk), dtype=torch.float32, device=self.device)
            self._dec_out_i8 = torch.empty((_DEC_SCRATCH_MAX_M, self.hidden_dim), dtype=torch.int8, device=self.device)
            self._dec_out_sc = torch.empty((_DEC_SCRATCH_MAX_M,), dtype=torch.float32, device=self.device)

    def reset_counters(self) -> None:
        self.experts_executed = 0
        self.expert_invocations = 0
        self.tokens_routed = 0
        self.layers_active = 0
        self.zero_sync_layers = 0

    def is_layer_vram_resident(self, layer: int) -> bool:
        return self.cache.is_layer_all_vram_resident(
            layer, rank_expert_start=self.expert_lo, rank_expert_end=self.expert_hi
        )

    def run_grouped_i8(
        self,
        layer: int,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        shared_i8: torch.Tensor | None = None,
        shared_scale: torch.Tensor | None = None,
        active_expert_ids_cpu: Sequence[int] | None = None,
        allow_sync: bool = True,
        compute_stream: torch.cuda.Stream | None = None,
        out_i8: torch.Tensor | None = None,
        out_sc: torch.Tensor | None = None,
        prng_seed: int | None = None,
        workspace: Sm120WireGemmWorkspace | None = None,
        row_slice_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, float]:
        """2-launch grouped indirect MoE -> ``(y_i8, y_sc, all_hit_vram, miss_ms)``.

        Outputs exact zero (or ``shared_i8`` if provided) when 0 routed experts hit this rank.
        100% zero-sync and CUDA-Graph capturable when ``is_layer_vram_resident(layer)`` is True.
        """
        with torch.cuda.device(self.device):
            st = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            t_miss0 = time.perf_counter()
            routing = self.cache.ensure_experts_for_gpu_routing(
                layer,
                topk_indices,
                rank_expert_start=self.expert_lo,
                rank_expert_end=self.expert_hi,
                active_expert_ids_cpu=active_expert_ids_cpu,
                compute_stream=st,
                allow_sync=allow_sync,
            )
            miss_ms = 0.0 if routing.all_hit_vram else (time.perf_counter() - t_miss0) * 1000.0
            if routing.staged_expert_ids:
                self.last_active_by_layer[layer] = tuple(routing.staged_expert_ids)
            elif active_expert_ids_cpu is not None:
                in_r = tuple(dict.fromkeys(int(e) for e in active_expert_ids_cpu if self.expert_lo <= int(e) < self.expert_hi))
                if in_r:
                    self.last_active_by_layer[layer] = in_r

            slab = routing.slab
            k_w13, k_w2 = self.kernels.grouped_moe_kernels_for_slab(slab)
            m_tok = int(x_i8.size(0))
            lo_r = int(row_slice_offset)
            hi_r = lo_r + m_tok
            use_dec_mid = (hi_r <= _DEC_SCRATCH_MAX_M and int(topk_indices.size(1)) == self.topk)
            use_dec_out = (use_dec_mid and out_i8 is None and out_sc is None)

            ws = self.kernels.workspace if workspace is None else workspace
            s1 = (0x51A9C301 ^ ((layer * 0x9E3779B9) & 0xFFFFFFFF) ^ (self.rank * 0x85EBCA6B)) & 0xFFFFFFFF if prng_seed is None else (prng_seed & 0xFFFFFFFF)
            s2 = (s1 ^ 0xA5A5A5A5) & 0xFFFFFFFF

            w13_extra: dict[str, Any] = (
                {"out_mode": "blk64_i8"}
                if (self.kernels.moe_mid_blk64 and "out_mode" in _RUN_GROUPED_W13_PARAMS)
                else {}
            )
            w2_extra: dict[str, Any] = (
                {"act_mode": "blk64_i8"}
                if (self.kernels.moe_mid_blk64 and "act_mode" in _RUN_GROUPED_W2_PARAMS)
                else {}
            )

            mid_q, mid_sc = run_sm120_moe_grouped_w13_swiglu(
                k_w13,
                a_i8=x_i8,
                a_row_scale=x_sc,
                topk_indices=topk_indices,
                slab=slab,
                n_dim=self.moe_inter_dim,
                k_dim=self.hidden_dim,
                rank_expert_start=self.expert_lo,
                rank_expert_end=self.expert_hi,
                prng_seed=s1,
                workspace=ws,
                out=self._dec_mid_i8[lo_r:hi_r] if use_dec_mid else None,
                out_scale=self._dec_mid_sc[lo_r:hi_r] if use_dec_mid else None,
                **w13_extra,
            )
            y_i8, y_sc = run_sm120_moe_grouped_w2_reduce(
                k_w2,
                mid_i8=mid_q,
                mid_scale=mid_sc,
                topk_indices=topk_indices,
                topk_weights=topk_weights,
                out_mode="i8",
                slab=slab,
                n_dim=self.hidden_dim,
                k_dim=self.moe_inter_dim,
                rank_expert_start=self.expert_lo,
                rank_expert_end=self.expert_hi,
                shared_i8=shared_i8,
                shared_scale=shared_scale,
                prng_seed=s2,
                workspace=ws,
                out=self._dec_out_i8[lo_r:hi_r] if use_dec_out else out_i8,
                out_scale=self._dec_out_sc[lo_r:hi_r] if use_dec_out else out_sc,
                **w2_extra,
            )
            if not routing.all_range_resident and not torch.cuda.is_current_stream_capturing():
                self.cache.mark_compute_submitted(st)
            if not torch.cuda.is_current_stream_capturing():
                self.layers_active += 1
                self.tokens_routed += m_tok
                self.expert_invocations += 1
                if not routing.had_cpu_sync:
                    self.zero_sync_layers += 1
                if routing.staged_expert_ids:
                    self.experts_executed += len(routing.staged_expert_ids)
                elif active_expert_ids_cpu is not None:
                    self.experts_executed += sum(1 for e in dict.fromkeys(active_expert_ids_cpu) if self.expert_lo <= e < self.expert_hi)
            return y_i8, y_sc, routing.all_hit_vram, miss_ms


# ---------------------------------------------------------------------------
# Worker Node Engine on ws-1 (Ranks 2 & 3 across 2x RTX 5090 + 59 GiB DDR5)
# ---------------------------------------------------------------------------


class DeepSeekV41FlashEp4Worker:
    """EP=4 remote worker on ``ws-1`` holding experts 192..287 (cuda:0) & 288..383 (cuda:1)."""

    def __init__(
        self,
        *,
        coordinator_primary_ip: str = DEFAULT_WS2_PRIMARY_IP,
        ep_port: int = DEFAULT_EP_PORT,
        weight_port: int = DEFAULT_WEIGHT_PORT,
        coordinator_secondary_ip: str | None = None,
        ep_rail2_port: int = DEFAULT_EP_RAIL2_PORT,
        weight_rail2_port: int = DEFAULT_WEIGHT_RAIL2_PORT,
        devices: Sequence[int] = (0, 1),
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 3,
        sub4_codec: str | None = None,
        use_fwht64: bool = False,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        sub4_sparse_k: int = 2,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        vram_expert_gb: float = 24.0,
        ram_expert_gb: float = 22.0,
        aot_cache_dir: str | Path | None = None,
        preload_experts: bool = False,
        use_blk64_wires: bool | None = None,
        use_tma_ws: bool | None = None,
        n_routed_experts: int = 384,
        swiglu_limit: float = 10.0,
        connect_timeout_s: float = 120.0,
        transport_only: bool = False,
    ) -> None:
        if len(devices) != 2:
            raise ValueError(f"EP=4 worker expects exactly 2 RTX 5090 GPUs on ws-1, got {devices!r}")
        if use_blk64_wires is True and not _TC_MOE_HAS_BLK64:
            raise NotImplementedError("--blk64-wires explicitly requested, but sm120_tc_jit grouped MoE does not support blk64_i8 yet.")
        if use_tma_ws is True and not _TC_SUB4_HAS_TMA_WS:
            raise NotImplementedError("--tma-ws explicitly requested, but sm120_tc_jit grouped MoE does not support use_tma_ws yet.")
        self.use_blk64_wires = _TC_MOE_HAS_BLK64 if use_blk64_wires is None else bool(use_blk64_wires)
        self.use_tma_ws = use_tma_ws
        self.dev2 = require_sm120_cuda(devices[0])
        self.dev3 = require_sm120_cuda(devices[1])
        self.p2p_enabled = enable_sm120_peer_access(self.dev2, self.dev3)
        self.topology = Ep4Topology.default_1214(n_routed_experts=n_routed_experts)
        self.weight_mode = weight_mode
        self.sub4_bits = int(sub4_bits)
        self.sub4_codec = sub4_codec
        self.use_fwht64 = bool(use_fwht64)
        self.fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(fwht64_basis)
        self.salience_path: Path | None = None if salience_path is None else Path(salience_path)
        self.salience_power: float = float(salience_power)
        self.salience_clamp: tuple[float, float] = parse_salience_clamp(salience_clamp)
        self.salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(salience_w2_mode)
        self.salience_w2_prior_tokens: float = float(salience_w2_prior_tokens)
        self.layer0_mode = layer0_mode
        self.sub4_sparse_k = int(sub4_sparse_k)
        self.preload_experts_flag = bool(preload_experts)
        self.transport_only = bool(transport_only)
        self._closed = False

        ep_sec = (coordinator_secondary_ip, ep_rail2_port) if coordinator_secondary_ip else None
        self.transport = SM120Ep4NodeTransport.connect_worker(
            connect_primary=(coordinator_primary_ip, ep_port),
            connect_secondary=ep_sec,
            device=self.dev2,
            topology=self.topology,
            connect_timeout_s=connect_timeout_s,
        )

        self.caches: dict[int, RemoteSafetensorsMoECache] = {}
        self.kernels: dict[int, _Sm120DeviceKernelSuite] = {}
        self.executors: dict[int, _RankMoEExecutor] = {}
        self._rank3_worker = _PersistentWorker("ws1-ep-rank3")
        self._rx_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._rx_cap: int = 0
        self._p2p_y3_on_2: tuple[torch.Tensor, torch.Tensor] | None = None
        self._preload_summary: dict[str, Any] = {}

        with torch.cuda.device(self.dev2):
            self._st2 = torch.cuda.Stream(device=self.dev2)
            self._ev_done2 = torch.cuda.Event(enable_timing=False)
        with torch.cuda.device(self.dev3):
            self._st3 = torch.cuda.Stream(device=self.dev3)
            self._ev_done3 = torch.cuda.Event(enable_timing=False)

        if not self.transport_only:
            vram_bytes = int(round(float(vram_expert_gb) * (1024 ** 3)))
            ram_bytes = int(round(float(ram_expert_gb) * (1024 ** 3)))
            try:
                for rank, dev in ((2, self.dev2), (3, self.dev3)):
                    erange = self.topology.range_for_rank(rank)
                    cache = RemoteSafetensorsMoECache(
                        coordinator_primary_ip,
                        weight_port,
                        secondary_host=coordinator_secondary_ip,
                        secondary_port=weight_rail2_port,
                        expert_range=erange,
                        device=dev,
                        vram_budget_bytes=vram_bytes,
                        ram_budget_bytes=ram_bytes,
                        weight_mode=weight_mode,
                        sub4_bits=sub4_bits,
                        sub4_codec=sub4_codec,  # type: ignore[arg-type]
                        use_fwht64=use_fwht64,
                        fwht64_basis=self.fwht64_basis,
                        layer0_mode=layer0_mode,
                        protected_layers=(0,),
                        sub4_sparse_k=sub4_sparse_k,
                        salience_path=self.salience_path,
                        salience_power=self.salience_power,
                        salience_clamp=self.salience_clamp,
                        salience_w2_mode=self.salience_w2_mode,
                        salience_w2_prior_tokens=self.salience_w2_prior_tokens,
                        aot_cache_dir=aot_cache_dir,
                        min_vram_slots=6,
                        connect_timeout_s=connect_timeout_s,
                    )
                    self.caches[rank] = cache
                    ks = _Sm120DeviceKernelSuite(
                        dev,
                        weight_mode=weight_mode,
                        sub4_codec_expr=cache.sub4_codec_expr,
                        protected_codec_expr=cache.protected_codec_expr,
                        layer0_mode=layer0_mode,
                        fwht64_act=cache.uses_fwht64,
                        sub4_copacked=_cache_slab_has_copack(cache, protected=False),
                        protected_copacked=_cache_slab_has_copack(cache, protected=True),
                        dim=self.transport.hidden_dim,
                        swiglu_limit=swiglu_limit,
                        n_activated_experts=self.transport.topk,
                        use_blk64_wires=self.use_blk64_wires,
                        use_tma_ws=self.use_tma_ws,
                        include_coordinator_kernels=False,
                    )
                    self.kernels[rank] = ks
                    self.executors[rank] = _RankMoEExecutor(
                        rank=rank,
                        device=dev,
                        expert_range=erange,
                        cache=cache,
                        kernels=ks,
                        hidden_dim=self.transport.hidden_dim,
                        moe_inter_dim=int(cache.w1_shape[0]),
                        topk=self.transport.topk,
                    )
                self._ensure_rx_bufs(max(64, self.transport._max_tokens))

                if self.preload_experts_flag:
                    def _preload_w(rank_i: int) -> dict[str, Any]:
                        with allow_compiler_frontend("deepseek_ep4.worker_preload"):
                            return self.caches[rank_i].preload_experts(None)
                    self._rank3_worker.submit(_preload_w, 3)
                    p2 = _preload_w(2)
                    p3 = self._rank3_worker.wait()
                    self._preload_summary = {"rank2": p2, "rank3": p3}
            except Exception:
                self.close()
                raise

    def _ensure_rx_bufs(self, m_tokens: int) -> None:
        if m_tokens <= self._rx_cap:
            return
        cap = max(m_tokens, 64)
        d = self.transport.hidden_dim
        k = self.transport.topk
        with allow_compiler_frontend("deepseek_ep4.worker_rx_bufs"):
            for rank, dev in ((2, self.dev2), (3, self.dev3)):
                with torch.cuda.device(dev):
                    self._rx_bufs[rank] = (
                        torch.empty((cap, d), dtype=torch.int8, device=dev),
                        torch.empty((cap,), dtype=torch.float32, device=dev),
                        torch.empty((cap, k), dtype=torch.int32, device=dev),
                        torch.empty((cap, k), dtype=torch.float32, device=dev),
                    )
            with torch.cuda.device(self.dev2):
                self._p2p_y3_on_2 = (
                    torch.empty((cap, d), dtype=torch.int8, device=self.dev2),
                    torch.empty((cap,), dtype=torch.float32, device=self.dev2),
                )
        self._rx_cap = cap

    @torch.inference_mode()
    def _handle_dispatch(
        self, pkt: Ep4WorkerDispatchPacket
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float, torch.cuda.Event | None, torch.cuda.Stream | None]:
        if self.transport_only:
            return None, None, 0.0, None, None
        t0 = time.perf_counter()
        m = pkt.m_tokens
        if m > self._rx_cap:
            self._ensure_rx_bufs(m)

        # Use C-prescanned rank expert IDs directly when available (zero Python unpacking on hot path).
        if pkt.rank2_eids is not None and pkt.rank3_eids is not None:
            eids2: Sequence[int] = pkt.rank2_eids
            eids3: Sequence[int] = pkt.rank3_eids
        else:
            raw_ids = pkt.topk_indices_pin.reshape(-1).tolist()
            lo2, hi2 = self.topology.range_for_rank(2)
            lo3, hi3 = self.topology.range_for_rank(3)
            eids2 = [e for e in raw_ids if lo2 <= e < hi2]
            eids3 = [e for e in raw_ids if lo3 <= e < hi3]

        if not eids2 and not eids3:
            return None, None, (time.perf_counter() - t0) * 1000.0, None, None

        def _launch_rank(rank: int, st: torch.cuda.Stream, ev: torch.cuda.Event, active_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
            ex = self.executors[rank]
            bx, bsc, bidx, bw = self._rx_bufs[rank]
            with allow_compiler_frontend("deepseek_ep4.worker_rank"), torch.cuda.device(ex.device), torch.cuda.stream(st):
                xg = bx[:m]
                scg = bsc[:m]
                idxg = bidx[:m]
                wg = bw[:m]
                xg.copy_(pkt.x_i8_pin, non_blocking=True)
                scg.copy_(pkt.x_sc_pin, non_blocking=True)
                idxg.copy_(pkt.topk_indices_pin, non_blocking=True)
                wg.copy_(pkt.topk_weights_pin, non_blocking=True)
                y_i8, y_sc, _hit, _miss_ms = ex.run_grouped_i8(
                    pkt.layer,
                    xg,
                    scg,
                    idxg,
                    wg,
                    active_expert_ids_cpu=active_ids,
                    allow_sync=False,
                    compute_stream=st,
                )
                ev.record(st)
                # Async lookahead prefetch for next layer from DDR5 behind compute.
                nxt = pkt.layer + 1
                if nxt in ex.cache.layers and not ex.is_layer_vram_resident(nxt):
                    likely = ex.last_active_by_layer.get(nxt)
                    if likely:
                        ex.cache.prefetch_layer_async(nxt, likely, allow_net=False)
                return y_i8, y_sc

        y2_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        y3_pair: tuple[torch.Tensor, torch.Tensor] | None = None

        if eids2 and eids3:
            ex2, ex3 = self.executors[2], self.executors[3]
            both_vram = (
                (ex2.is_layer_vram_resident(pkt.layer) and ex3.is_layer_vram_resident(pkt.layer))
                or (
                    all(ex2.cache.is_expert_in_vram(pkt.layer, e) for e in eids2)
                    and all(ex3.cache.is_expert_in_vram(pkt.layer, e) for e in eids3)
                )
            )
            if both_vram:
                # Zero-sync dual-GPU launch directly from main thread (no thread wakeup latency!).
                y3_pair = _launch_rank(3, self._st3, self._ev_done3, eids3)
                y2_pair = _launch_rank(2, self._st2, self._ev_done2, eids2)
            else:
                self._rank3_worker.submit(_launch_rank, 3, self._st3, self._ev_done3, eids3)
                y2_pair = _launch_rank(2, self._st2, self._ev_done2, eids2)
                y3_pair = self._rank3_worker.wait()
        elif eids2:
            y2_pair = _launch_rank(2, self._st2, self._ev_done2, eids2)
        else:
            y3_pair = _launch_rank(3, self._st3, self._ev_done3, eids3)

        if y2_pair is not None and y3_pair is None:
            return y2_pair[0], y2_pair[1], (time.perf_counter() - t0) * 1000.0, self._ev_done2, self._st2
        if y3_pair is not None and y2_pair is None:
            return y3_pair[0], y3_pair[1], (time.perf_counter() - t0) * 1000.0, self._ev_done3, self._st3

        assert y2_pair is not None and y3_pair is not None and self._p2p_y3_on_2 is not None
        y2_i8, y2_sc = y2_pair
        y3_i8, y3_sc = y3_pair
        p2p_i8, p2p_sc = self._p2p_y3_on_2
        comb_seed = (0x51A9C301 ^ ((pkt.layer * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
        with allow_compiler_frontend("deepseek_ep4.worker_p2p_combine"), torch.cuda.device(self.dev2), torch.cuda.stream(self._st2):
            self._st2.wait_event(self._ev_done3)
            y3_on_2_i8 = p2p_i8[:m]
            y3_on_2_sc = p2p_sc[:m]
            y3_on_2_i8.copy_(y3_i8, non_blocking=True)
            y3_on_2_sc.copy_(y3_sc, non_blocking=True)
            self.kernels[2].residual_add_i8(y2_i8, y2_sc, y3_on_2_i8, y3_on_2_sc, inplace=True, prng_seed=comb_seed)
            self._ev_done2.record(self._st2)
        return y2_i8, y2_sc, (time.perf_counter() - t0) * 1000.0, self._ev_done2, self._st2

    def _stats_snapshot(self) -> dict[str, Any]:
        audit_all: dict[str, dict[str, int]] = {}
        for ks in self.kernels.values():
            audit_all.update(ks.audit_records)
        return {
            "node": "ws-1",
            "p2p_enabled": self.p2p_enabled,
            "tilelang_imported": "tilelang" in sys.modules,
            "kernels_audited": len(audit_all),
            "total_i2f_ptx": sum(v["i2f"] for v in audit_all.values()),
            "total_f2i_ptx": sum(v["f2i"] for v in audit_all.values()),
            "total_f32_to_bf16_on_i8_wire": sum(v["f32_to_bf16_on_i8_wire"] for v in audit_all.values()),
            "preload_summary": self._preload_summary,
            "ranks": {
                str(r): {
                    "device": str(self.executors[r].device),
                    "expert_range": list(self.topology.range_for_rank(r)),
                    "experts_executed": self.executors[r].experts_executed,
                    "expert_invocations": self.executors[r].expert_invocations,
                    "tokens_routed": self.executors[r].tokens_routed,
                    "layers_active": self.executors[r].layers_active,
                    "zero_sync_layers": self.executors[r].zero_sync_layers,
                    "moe_cache": self.caches[r].stats().to_dict(),
                }
                for r in sorted(self.executors)
            },
        }

    def _reset_stats(self) -> None:
        for ks in self.kernels.values():
            ks.reset_prng()
        for c in self.caches.values():
            c.reset_stats()
        for ex in self.executors.values():
            ex.reset_counters()

    def serve(self) -> None:
        self.transport.serve_worker_loop(
            self._handle_dispatch,
            stats_provider=self._stats_snapshot,
            reset_stats_cb=self._reset_stats,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._rank3_worker.close()
        for c in self.caches.values():
            try:
                c.close()
            except Exception:
                pass
        self.caches.clear()
        try:
            self.transport.close()
        except Exception:
            pass

    def __enter__(self) -> DeepSeekV41FlashEp4Worker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Coordinator Node Engine on ws-2 (Ranks 0 & 1 + TP=2 Dense/Attn + Weight Server)
# ---------------------------------------------------------------------------


@dataclass
class _Nvfp4KvTriple:
    fp4: torch.Tensor  # [B, L, D//2] uint8
    sf: torch.Tensor   # [B, L, D//16] uint8
    gs: torch.Tensor   # [B, L] float32

    def zero_(self) -> None:
        self.fp4.zero_()
        self.sf.zero_()
        self.gs.zero_()

    def to_device(self, dev: torch.device) -> _Nvfp4KvTriple:
        if self.fp4.device == dev:
            return self
        return _Nvfp4KvTriple(
            fp4=self.fp4.to(device=dev, non_blocking=True),
            sf=self.sf.to(device=dev, non_blocking=True),
            gs=self.gs.to(device=dev, non_blocking=True),
        )


@dataclass
class _SharedAttentionState:
    compress_kv_nvfp4: _Nvfp4KvTriple | None = None
    compress_kv_nvfp4_by_dev: dict[torch.device, _Nvfp4KvTriple] = field(default_factory=dict)
    index_k_i8: torch.Tensor | None = None
    index_k_sc: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates_u8: torch.Tensor | None = None

    def reset(self) -> None:
        self.compress_kv_nvfp4 = None
        self.compress_kv_nvfp4_by_dev.clear()
        self.index_k_i8 = None
        self.index_k_sc = None
        self.topk_idxs = None
        self.candidates_u8 = None


@dataclass
class _EngramLayerWeights:
    layer_id: int
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    qk_weight_f32: torch.Tensor


@dataclass
class _CompressorState:
    compress_ratio: int
    norm_w: torch.Tensor
    wkv_i8: torch.Tensor
    wkv_sc: torch.Tensor
    wgate_i8: torch.Tensor | None
    wgate_sc: torch.Tensor | None
    x_buf_i8: torch.Tensor | None
    x_buf_sc: torch.Tensor | None
    step_snapshots: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def reset_cache(self) -> None:
        if self.x_buf_i8 is not None:
            self.x_buf_i8.zero_()
        if self.x_buf_sc is not None:
            self.x_buf_sc.zero_()
        self.step_snapshots = None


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
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wp_i8: torch.Tensor
    wp_sc: torch.Tensor
    wk_i8: torch.Tensor | None
    wk_sc: torch.Tensor | None
    k_norm_w: torch.Tensor | None
    k_cache_i8: torch.Tensor | None
    k_cache_sc: torch.Tensor | None
    scores_ws: torch.Tensor | None = None

    def reset_cache(self) -> None:
        if self.k_cache_i8 is not None:
            self.k_cache_i8.zero_()
        if self.k_cache_sc is not None:
            self.k_cache_sc.zero_()


@dataclass
class _Tp2PeerLayerWeights:
    """Peer-GPU shard of a layer's TP=2 dense/attention projections on ws-2."""

    device: torch.device
    wq_b_w: torch.Tensor | None
    wq_b_s: torch.Tensor | None
    attn_sink: torch.Tensor | None
    wo_a_w: torch.Tensor | None
    wo_a_s: torch.Tensor | None
    wo_b_w: torch.Tensor | None
    wo_b_s: torch.Tensor | None
    shared_w1_w: torch.Tensor
    shared_w1_s: torch.Tensor
    shared_w2_w: torch.Tensor
    shared_w2_s: torch.Tensor
    shared_w3_w: torch.Tensor
    shared_w3_s: torch.Tensor
    window_kv_nvfp4: _Nvfp4KvTriple | None
    compress_kv_nvfp4: _Nvfp4KvTriple | None
    cos_i16: torch.Tensor | None
    sin_i16: torch.Tensor | None

    def reset_cache(self) -> None:
        if self.window_kv_nvfp4 is not None:
            self.window_kv_nvfp4.zero_()
        if self.compress_kv_nvfp4 is not None:
            self.compress_kv_nvfp4.zero_()


@dataclass
class _LayerWeightsAndCache:
    layer_id: int
    device: torch.device
    compress_ratio: int
    is_kv_source: bool
    is_index_source: bool
    attn_norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    kv_norm_w: torch.Tensor
    hc_attn_fn_q: torch.Tensor
    hc_attn_fn_sc: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn_q: torch.Tensor
    hc_ffn_fn_sc: torch.Tensor
    hc_ffn_base: torch.Tensor
    hc_ffn_scale: torch.Tensor
    attn_sink: torch.Tensor
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    wo_a_w: torch.Tensor
    wo_a_s: torch.Tensor
    wo_b_w: torch.Tensor
    wo_b_s: torch.Tensor
    gate_w_i8: torch.Tensor
    gate_w_sc: torch.Tensor
    gate_bias_f32: torch.Tensor
    shared_w1_w: torch.Tensor
    shared_w1_s: torch.Tensor
    shared_w2_w: torch.Tensor
    shared_w2_s: torch.Tensor
    shared_w3_w: torch.Tensor
    shared_w3_s: torch.Tensor
    engram: _EngramLayerWeights | None
    compressor: _CompressorState | None
    indexer: _IndexerState | None
    window_kv_nvfp4: _Nvfp4KvTriple
    compress_kv_nvfp4: _Nvfp4KvTriple | None
    cos_i16: torch.Tensor
    sin_i16: torch.Tensor
    comp_cos_i16: torch.Tensor | None
    comp_sin_i16: torch.Tensor | None
    tp2_peer: _Tp2PeerLayerWeights | None = None

    def reset_cache(self) -> None:
        self.window_kv_nvfp4.zero_()
        if self.compress_kv_nvfp4 is not None:
            self.compress_kv_nvfp4.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.indexer is not None:
            self.indexer.reset_cache()
        if self.tp2_peer is not None:
            self.tp2_peer.reset_cache()


class _SshWs1Launcher:
    """Cleanly launches and shuts down the ``ws-1`` EP worker over SSH when ``--launch-ws1`` is set."""

    def __init__(
        self,
        *,
        ssh_host: str,
        remote_python: str,
        remote_script: str,
        worker_args: Sequence[str],
    ) -> None:
        remote_cmd = " ".join(shlex.quote(x) for x in [remote_python, remote_script, *worker_args])
        self._cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            ssh_host,
            remote_cmd,
        ]
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_thread: threading.Thread | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        def _pump(stream: Any, prefix: str) -> None:
            for line in stream:
                sys.stderr.write(f"{prefix}{line}")
                sys.stderr.flush()

        assert self._proc.stderr is not None and self._proc.stdout is not None
        threading.Thread(target=_pump, args=(self._proc.stdout, "[ws-1] "), daemon=True).start()
        self._stderr_thread = threading.Thread(target=_pump, args=(self._proc.stderr, "[ws-1 err] "), daemon=True)
        self._stderr_thread.start()

    def stop(self, timeout_s: float = 10.0) -> None:
        if self._proc is None:
            return
        try:
            self._proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


@dataclass
class _LayerMoeCudaGraph:
    """Captured per-layer M=1 local-MoE CUDA Graph for one GPU rank."""

    graph: torch.cuda.CUDAGraph
    x_i8: torch.Tensor
    x_sc: torch.Tensor
    topk_indices: torch.Tensor
    topk_weights: torch.Tensor
    y_i8: torch.Tensor
    y_sc: torch.Tensor


class DeepSeekV41FlashEp4Coordinator:
    """2-node 4x RTX 5090 EP=4 + TP=2 dense/attention zero-BF16 coordinator on ``ws-2``."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        devices: Sequence[int] = (0, 1),
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 3,
        sub4_codec: str | None = None,
        use_fwht64: bool = False,
        fwht64_basis: Fwht64BasisKind = "rad",
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        sub4_sparse_k: int = 2,
        salience_path: str | Path | None = None,
        salience_power: float = DEFAULT_SALIENCE_POWER,
        salience_clamp: tuple[float, float] = DEFAULT_SALIENCE_CLAMP,
        salience_w2_mode: SalienceW2ModeKind = DEFAULT_SALIENCE_W2_MODE,
        salience_w2_prior_tokens: float = DEFAULT_SALIENCE_W2_PRIOR_TOKENS,
        kv_cache_mode: Literal["nvfp4", "bf16"] = "nvfp4",
        dense_tp2: bool = True,
        tp2_attn: bool = False,
        preload_experts: bool = False,
        use_cuda_graph: bool = False,
        profile_breakdown: bool = False,
        use_dspark: bool = False,
        dspark_ram_offload: bool = False,
        dspark_weight_mode: Literal["sm120_sub4", "mxfp4_native"] = "sm120_sub4",
        dspark_sub4_codec: str | None = None,
        dspark_confidence_threshold: float | None = None,
        use_blk64_wires: bool | None = None,
        use_fusion_pass: bool | None = None,
        use_tma_ws: bool | None = None,
        microbatch_overlap: bool = True,
        vram_expert_gb: float = 20.0,
        ram_expert_gb: float = 18.0,
        engram_io_backend: EngramIoBackendKind = "io_uring",
        moe_io_backend: MoEIoBackendKind = "io_uring",
        engram_dram_cache_mb: int = 256,
        aot_cache_dir: str | Path | None = None,
        max_seq_len: int = 2048,
        bind_primary_ip: str = DEFAULT_WS2_PRIMARY_IP,
        ep_port: int = DEFAULT_EP_PORT,
        weight_port: int = DEFAULT_WEIGHT_PORT,
        bind_secondary_ip: str | None = None,
        ep_rail2_port: int = DEFAULT_EP_RAIL2_PORT,
        weight_rail2_port: int = DEFAULT_WEIGHT_RAIL2_PORT,
        accept_timeout_s: float = 120.0,
        ws1_launcher: _SshWs1Launcher | None = None,
    ) -> None:
        if len(devices) != 2:
            raise ValueError(f"EP=4 coordinator expects exactly 2 RTX 5090 GPUs on ws-2, got {devices!r}")
        if kv_cache_mode != "nvfp4":
            raise NotImplementedError(
                "TODO: Zero-BF16 Wave 2 SM 120 EP4 runner requires kv_cache_mode='nvfp4'; "
                f"got kv_cache_mode={kv_cache_mode!r}."
            )
        self.dev0 = require_sm120_cuda(devices[0])
        self.dev1 = require_sm120_cuda(devices[1])
        self.devices: tuple[torch.device, torch.device] = (self.dev0, self.dev1)
        self.p2p_enabled = enable_sm120_peer_access(self.dev0, self.dev1)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.cfg = DeepSeekV41Flash1214Config.from_checkpoint(self.checkpoint_dir)
        self.topology = Ep4Topology.default_1214(n_routed_experts=self.cfg.n_routed_experts)
        self.weight_mode = weight_mode
        self.sub4_bits = int(sub4_bits)
        self.sub4_codec = sub4_codec
        self.use_fwht64 = bool(use_fwht64)
        self.fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(fwht64_basis)
        self.salience_path: Path | None = None if salience_path is None else Path(salience_path)
        self.salience_power: float = float(salience_power)
        self.salience_clamp: tuple[float, float] = parse_salience_clamp(salience_clamp)
        self.salience_w2_mode: SalienceW2ModeKind = normalize_salience_w2_mode(salience_w2_mode)
        self.salience_w2_prior_tokens: float = float(salience_w2_prior_tokens)
        self.layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = layer0_mode
        self.sub4_sparse_k = int(sub4_sparse_k)
        self.kv_cache_mode: Literal["nvfp4", "bf16"] = kv_cache_mode
        self.dense_tp2: bool = bool(dense_tp2)
        self.tp2_attn: bool = bool(tp2_attn) and self.dense_tp2
        self.preload_experts_flag: bool = bool(preload_experts)
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self.profile_breakdown: bool = bool(profile_breakdown)
        self.use_dspark = bool(use_dspark)
        self.dspark_ram_offload = bool(dspark_ram_offload)
        self.dspark_weight_mode = dspark_weight_mode
        self.dspark_sub4_codec = dspark_sub4_codec
        self.dspark_confidence_threshold = dspark_confidence_threshold
        if use_blk64_wires is True and not _TC_MXFP8_HAS_BLK64:
            raise NotImplementedError(
                "--blk64-wires explicitly requested, but sm120_tc_jit does not support blk64_i8 wires yet."
            )
        self.use_blk64_wires: bool = _TC_MXFP8_HAS_BLK64 if use_blk64_wires is None else bool(use_blk64_wires)
        tc_can_fuse = _TC_MXFP8_HAS_EPILOGUE or _TC_HAS_FUSED_DUAL_GEMM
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
        self.microbatch_overlap: bool = bool(microbatch_overlap)
        self._mb_dual_steps: int = 0
        self._mb_single_steps: int = 0
        self._mb_overlap_hidden_ms: float = 0.0
        self.attn_fusion_plan: FusionPassResult = _build_ep4_attn_fusion_plan(
            dim=self.cfg.dim,
            q_lora_rank=self.cfg.q_lora_rank,
            n_heads=self.cfg.n_heads,
            head_dim=self.cfg.head_dim,
            o_groups=self.cfg.o_groups,
            o_lora_rank=self.cfg.o_lora_rank,
            tp2_attn=self.tp2_attn,
            enable_blk64=self.use_blk64_wires,
            enable_horizontal=(self.use_fusion_pass and _TC_HAS_FUSED_DUAL_GEMM),
            enable_epilogue=(self.use_fusion_pass and _TC_MXFP8_HAS_EPILOGUE),
        )
        self.aot_cache_dir = Path(aot_cache_dir).expanduser().resolve() if aot_cache_dir else None
        self.max_seq_len = int(max_seq_len)
        self._closed = False
        self._ws1_launcher = ws1_launcher

        tok_path = self.checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json at {tok_path}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        # Pipeline non-expert owner layers 0..19 on ws-2 cuda:0, 20..39 on ws-2 cuda:1.
        self.layer_to_device: dict[int, torch.device] = {
            l: (self.dev0 if l < 20 else self.dev1) for l in range(self.cfg.n_layers)
        }
        self.active_layers: tuple[int, ...] = tuple(range(self.cfg.n_layers))

        self.weight_server: RemoteSafetensorsWeightServer | None = None
        self.ep_transport: SM120Ep4NodeTransport | None = None
        self.engram_store: EngramSafetensors1214Store | None = None
        self.engram_prefetcher: EngramSafetensors1214Prefetcher | None = None
        self.local_caches: dict[int, Safetensors1214MoECache] = {}
        self.kernels: dict[torch.device, _Sm120DeviceKernelSuite] = {}
        self.local_executors: dict[int, _RankMoEExecutor] = {}
        self.layers: dict[int, _LayerWeightsAndCache] = {}

        # Boundary #2: Pre-quantized block-64 INT8+UE8M0 embed (~660 MB vs 1.32 GB!)
        self.embed_q: torch.Tensor | None = None
        self.embed_s: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        # Boundary #4: Per-channel INT8 lm_head (optionally vocab-sharded across dev0 & dev1 when dense_tp2=True)
        self.head_w_i8: torch.Tensor | None = None
        self.head_w_sc: torch.Tensor | None = None
        self.head_tp2_w0_i8: torch.Tensor | None = None
        self.head_tp2_w0_sc: torch.Tensor | None = None
        self.head_tp2_w1_i8: torch.Tensor | None = None
        self.head_tp2_w1_sc: torch.Tensor | None = None
        self._head_vocab_half: int = 0

        # Dummy HC tensors for final hc_pre + final_norm via run_sm120_hc_mix_pre_norm (ZERO BF16!)
        self._final_hc_fn_q: torch.Tensor | None = None
        self._final_hc_fn_sc: torch.Tensor | None = None
        self._final_hc_scale: torch.Tensor | None = None
        self._final_hc_base: torch.Tensor | None = None

        self.dspark_engine: Any = None
        self._dspark_accepts_blk64: bool = False
        self._dspark_accepts_i32_logits: bool = False
        self._shared_attn = _SharedAttentionState()
        self._peer_worker = _PersistentWorker("ws2-ep-peer")
        self._profiler = _DecodeProfiler(enabled=self.profile_breakdown)
        self._hot_path_bf16_ops: int = 0
        self._preload_summary: dict[str, Any] = {}
        self.non_expert_bytes_loaded: int = 0
        self.load_seconds: float = 0.0

        # Dedicated streams & CUDA Events for zero-sync cross-GPU coordination + Pass #6 dual-microbatch overlap on ws-2.
        self._peer_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._mb_stream_a: dict[torch.device, torch.cuda.Stream] = {}
        self._mb_stream_b: dict[torch.device, torch.cuda.Stream] = {}
        self._mb_peer_stream_a: dict[torch.device, torch.cuda.Stream] = {}
        self._mb_peer_stream_b: dict[torch.device, torch.cuda.Stream] = {}
        self._ev_in_ready: dict[torch.device, torch.cuda.Event] = {}
        self._ev_peer_done: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_router: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_in_a: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_in_b: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_peer_done_a: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_peer_done_b: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_done_a: dict[torch.device, torch.cuda.Event] = {}
        self._mb_ev_done_b: dict[torch.device, torch.cuda.Event] = {}
        self._ev_xfer: dict[torch.device, torch.cuda.Event] = {}
        self._ev_head_ready: torch.cuda.Event | None = None
        self._ev_head_done: torch.cuda.Event | None = None
        for dev in self.devices:
            with torch.cuda.device(dev):
                self._peer_streams[dev] = torch.cuda.Stream(device=dev)
                self._mb_stream_a[dev] = torch.cuda.Stream(device=dev)
                self._mb_stream_b[dev] = torch.cuda.Stream(device=dev)
                self._mb_peer_stream_a[dev] = torch.cuda.Stream(device=dev)
                self._mb_peer_stream_b[dev] = torch.cuda.Stream(device=dev)
                self._ev_in_ready[dev] = torch.cuda.Event(enable_timing=False)
                self._ev_peer_done[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_router[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_in_a[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_in_b[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_peer_done_a[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_peer_done_b[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_done_a[dev] = torch.cuda.Event(enable_timing=False)
                self._mb_ev_done_b[dev] = torch.cuda.Event(enable_timing=False)
                self._ev_xfer[dev] = torch.cuda.Event(enable_timing=False)
        with torch.cuda.device(self.dev1):
            self._ev_head_ready = torch.cuda.Event(enable_timing=False)
        with torch.cuda.device(self.dev0):
            self._ev_head_done = torch.cuda.Event(enable_timing=False)

        # Pre-allocated M<=16 static decode buffers & CUDA Graphs.
        self._m1_slot_buf: dict[torch.device, torch.Tensor] = {}
        self._m1_cslot_buf: dict[torch.device, torch.Tensor] = {}
        self._win_ring_buf: dict[torch.device, torch.Tensor] = {}
        self._m1_peer_p2p: dict[torch.device, dict[str, torch.Tensor]] = {}
        self._dec_bufs: dict[torch.device, dict[str, torch.Tensor]] = {}
        self._step_win_topk_by_dev: dict[torch.device, torch.Tensor] = {}
        self._m1_idx_pin: torch.Tensor | None = None
        self._moe_graphs: dict[tuple[int, int], _LayerMoeCudaGraph] = {}
        self._head_graph: tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._cuda_graphs_replays: int = 0

        t_start = time.perf_counter()
        try:
            # 1. Start direct-fd dual-rail Weight Server (with flat AOT archive if available!) BEFORE ws-1 connects.
            wt_sec = (bind_secondary_ip, weight_rail2_port) if bind_secondary_ip else None
            self.weight_server = RemoteSafetensorsWeightServer(
                self.checkpoint_dir,
                bind_primary=(bind_primary_ip, weight_port),
                bind_secondary=wt_sec,
                io_backend=moe_io_backend,
                aot_cache_dir=self.aot_cache_dir,
            )

            # 2. Spawn ws-1 worker now if --launch-ws1 is enabled while we bind EP listener.
            if self._ws1_launcher is not None:
                self._ws1_launcher.start()

            ep_sec = (bind_secondary_ip, ep_rail2_port) if bind_secondary_ip else None
            self.ep_transport = SM120Ep4NodeTransport.listen_coordinator(
                bind_primary=(bind_primary_ip, ep_port),
                bind_secondary=ep_sec,
                device=self.dev0,
                topology=self.topology,
                hidden_dim=self.cfg.dim,
                topk=self.cfg.n_activated_experts,
                max_tokens=max(256, min(self.max_seq_len, 512)),
                accept_timeout_s=accept_timeout_s,
            )

            with allow_compiler_frontend("deepseek_ep4_init"):
                # 3. Open local 3-tier MoE expert caches & compile PTX-audited SM 120 kernels on BOTH GPUs.
                vram_bytes = int(round(float(vram_expert_gb) * (1024 ** 3)))
                ram_bytes = int(round(float(ram_expert_gb) * (1024 ** 3)))
                open_params = inspect.signature(Safetensors1214MoECache.open).parameters
                extra_cache_kw: dict[str, Any] = {}
                for k_name, k_val in (
                    ("sub4_codec", self.sub4_codec),
                    ("use_fwht64", self.use_fwht64),
                    ("fwht64_basis", self.fwht64_basis),
                    ("layer0_mode", self.layer0_mode),
                    ("protected_layers", (0,)),
                    ("sub4_sparse_k", self.sub4_sparse_k),
                    *(
                        (
                            ("salience_path", self.salience_path),
                            ("salience_power", self.salience_power),
                            ("salience_clamp", self.salience_clamp),
                            ("salience_w2_mode", self.salience_w2_mode),
                            ("salience_w2_prior_tokens", self.salience_w2_prior_tokens),
                        )
                        if self.salience_path is not None
                        else ()
                    ),
                ):
                    if k_name in open_params:
                        extra_cache_kw[k_name] = k_val

                eff_dspark_codec = str(self.dspark_sub4_codec or self.sub4_codec or "trit5_sparse_outlier")
                dspark_extra_reserve_bytes = 0
                if self.use_dspark and not self.dspark_ram_offload:
                    if self.dspark_weight_mode == "mxfp4_native":
                        dspark_extra_reserve_bytes = int(4.5 * (1024 ** 3))
                    elif eff_dspark_codec in ("bitplane_ternary_sparse_outlier", "lut2b_sparse_outlier", "lut3b"):
                        dspark_extra_reserve_bytes = int(3.5 * (1024 ** 3))
                    elif eff_dspark_codec in ("trit5_sparse_outlier", "tq1_0_sparse_outlier", "tq1_0", "trit5_mr2x2", "bitplane_ternary", "swar_tans_mr2x2", "lut2b"):
                        dspark_extra_reserve_bytes = int(2.5 * (1024 ** 3))
                    else:
                        dspark_extra_reserve_bytes = int(2.5 * (1024 ** 3))

                for rank, dev in ((0, self.dev0), (1, self.dev1)):
                    rank_vram_bytes = (
                        max(int(1.0 * (1024 ** 3)), vram_bytes - dspark_extra_reserve_bytes)
                        if rank == 1
                        else vram_bytes
                    )
                    cache = Safetensors1214MoECache.open(
                        self.checkpoint_dir,
                        layers=self.active_layers,
                        device=dev,
                        vram_budget_bytes=rank_vram_bytes,
                        ram_budget_bytes=ram_bytes,
                        weight_mode=self.weight_mode,
                        sub4_bits=self.sub4_bits,
                        io_backend=moe_io_backend,
                        aot_cache_dir=self.aot_cache_dir,
                        min_vram_slots=self.cfg.n_activated_experts,
                        mxfp4_weight_dtype="uint8",
                        **extra_cache_kw,
                    )
                    self.local_caches[rank] = cache
                    ks = _Sm120DeviceKernelSuite(
                        dev,
                        weight_mode=self.weight_mode,
                        sub4_codec_expr=cache.sub4_codec_expr,
                        protected_codec_expr=getattr(cache, "protected_codec_expr", None),
                        layer0_mode=self.layer0_mode,
                        fwht64_act=bool(getattr(cache, "uses_fwht64", self.use_fwht64)),
                        sub4_copacked=_cache_slab_has_copack(cache, protected=False),
                        protected_copacked=_cache_slab_has_copack(cache, protected=True),
                        dim=self.cfg.dim,
                        swiglu_limit=self.cfg.swiglu_limit,
                        norm_eps=self.cfg.norm_eps,
                        hc_mult=self.cfg.hc_mult,
                        hc_sinkhorn_iters=self.cfg.hc_sinkhorn_iters,
                        hc_eps=self.cfg.hc_eps,
                        head_dim=self.cfg.head_dim,
                        q_lora_rank=self.cfg.q_lora_rank,
                        n_routed_experts=self.cfg.n_routed_experts,
                        n_activated_experts=self.cfg.n_activated_experts,
                        score_func=self.cfg.score_func,
                        norm_topk_prob=self.cfg.norm_topk_prob,
                        route_scale=self.cfg.route_scale,
                        index_n_heads=self.cfg.index_n_heads,
                        index_head_dim=self.cfg.index_head_dim,
                        compress_ratios=self.cfg.compress_ratios,
                        dense_tp2=self.tp2_attn,
                        use_blk64_wires=self.use_blk64_wires,
                        use_tma_ws=self.use_tma_ws,
                        fusion_plan=self.attn_fusion_plan if self.use_fusion_pass else None,
                        include_coordinator_kernels=True,
                    )
                    self.kernels[dev] = ks
                    self.local_executors[rank] = _RankMoEExecutor(
                        rank=rank,
                        device=dev,
                        expert_range=self.topology.range_for_rank(rank),
                        cache=cache,
                        kernels=ks,
                        hidden_dim=self.cfg.dim,
                        moe_inter_dim=self.cfg.moe_inter_dim,
                        topk=self.cfg.n_activated_experts,
                    )

                # 4. Load non-expert weights & quantize embed -> blk64 INT8, hc_fn/gate/compressor/indexer/head -> per-channel INT8!
                embed_bf16_tmp, head_bf16_tmp = self._load_non_expert_weights(keep_bf16_for_dspark=False)

                # 5. Open Engram NVMe SSD prefetcher in ZERO-FLOAT-DECODE output_mode="mxfp8_raw"!
                engram_dev = self.layer_to_device[self.cfg.engram_layer_ids[0]]
                self.engram_store = EngramSafetensors1214Store.open(
                    self.checkpoint_dir,
                    layers=self.cfg.engram_layer_ids,
                )
                self.engram_prefetcher = EngramSafetensors1214Prefetcher(
                    self.engram_store,
                    io_backend=engram_io_backend,
                    output_mode="mxfp8_raw",
                    dram_cache_bytes=int(engram_dram_cache_mb) * 1024 * 1024,
                    max_tokens=max(256, self.max_seq_len),
                    max_batch_size=1,
                    max_seq_len=self.max_seq_len,
                    device=engram_dev,
                    owns_store=False,
                )

                # 6. Pre-allocate static M=1 decode scratch buffers on both GPUs.
                self._alloc_m1_buffers()

                # 7. Optional DSpark speculative draft/verify engine (adapts via inspect.signature to Wave 2 & legacy).
                if self.use_dspark:
                    self._init_dspark(embed_bf16_tmp, head_bf16_tmp)
                del embed_bf16_tmp, head_bf16_tmp

                # 8. Optional VRAM + DDR5 bulk preload on ws-2 ranks 0 & 1 (in parallel!).
                if self.preload_experts_flag:
                    r0_lo, r0_hi = self.topology.range_for_rank(0)
                    r1_lo, r1_hi = self.topology.range_for_rank(1)
                    map0 = {l: list(range(r0_lo, r0_hi)) for l in self.active_layers}
                    map1 = {l: list(range(r1_lo, r1_hi)) for l in self.active_layers}
                    def _preload_c(rank_i: int, emap: dict[int, list[int]]) -> dict[str, Any]:
                        with allow_compiler_frontend("deepseek_ep4.coord_preload"):
                            return self.local_caches[rank_i].preload_experts(emap)
                    self._peer_worker.submit(_preload_c, 1, map1)
                    p0 = _preload_c(0, map0)
                    p1 = self._peer_worker.wait()
                    self._preload_summary = {"rank0": p0, "rank1": p1}
        except Exception:
            self.close()
            raise

        self.load_seconds = time.perf_counter() - t_start

    def _init_dspark(
        self, embed_bf16_tmp: torch.Tensor | None, head_bf16_tmp: torch.Tensor | None
    ) -> None:
        bin_dir = str(Path(__file__).resolve().parent)
        if bin_dir not in sys.path:
            sys.path.insert(0, bin_dir)
        from deepseek_v41_dspark import DSparkSpeculativeEngine

        assert self.embed_q is not None and self.embed_s is not None
        fc_params = inspect.signature(DSparkSpeculativeEngine.from_checkpoint).parameters
        kwargs: dict[str, Any] = {
            "device": self.dev1,
            "kv_cache_mode": self.kv_cache_mode,
            "ram_offload_mtp_experts": self.dspark_ram_offload,
            "max_seq_len": self.max_seq_len,
            "max_batch_size": 1,
        }
        if "embed_blk64" in fc_params and "head_i8" in fc_params:
            kwargs["embed_blk64"] = (self.embed_q.to(device=self.dev1), self.embed_s.to(device=self.dev1))
            if self.head_w_i8 is not None and self.head_w_sc is not None:
                kwargs["head_i8"] = (self.head_w_i8, self.head_w_sc)
            elif self.head_tp2_w0_i8 is not None and self.head_tp2_w1_i8 is not None:
                assert self.head_tp2_w0_sc is not None and self.head_tp2_w1_sc is not None
                kwargs["head_i8"] = (
                    torch.cat([self.head_tp2_w0_i8.to(device=self.dev1), self.head_tp2_w1_i8], dim=0).contiguous(),
                    torch.cat([self.head_tp2_w0_sc.to(device=self.dev1), self.head_tp2_w1_sc], dim=0).contiguous(),
                )
        else:
            assert embed_bf16_tmp is not None and head_bf16_tmp is not None
            kwargs["embed_weight"] = embed_bf16_tmp
            kwargs["head_weight"] = head_bf16_tmp
        if "mtp_weight_mode" in fc_params:
            kwargs["mtp_weight_mode"] = self.dspark_weight_mode
        if "mtp_sub4_codec" in fc_params:
            kwargs["mtp_sub4_codec"] = self.dspark_sub4_codec or self.sub4_codec or "trit5_sparse_outlier"
        if "mtp_sub4_sparse_k" in fc_params:
            kwargs["mtp_sub4_sparse_k"] = self.sub4_sparse_k
        if "mtp_fwht64" in fc_params:
            kwargs["mtp_fwht64"] = self.use_fwht64
        if "mtp_fwht64_basis" in fc_params:
            kwargs["mtp_fwht64_basis"] = self.fwht64_basis
        if "use_blk64_wires" in fc_params:
            kwargs["use_blk64_wires"] = self.use_blk64_wires
        if "use_fusion_pass" in fc_params:
            kwargs["use_fusion_pass"] = self.use_fusion_pass
        if "use_tma_ws" in fc_params:
            kwargs["use_tma_ws"] = self.use_tma_ws
        if "aot_cache_dir" in fc_params:
            kwargs["aot_cache_dir"] = self.aot_cache_dir
        if "zero_bf16_wire" in fc_params:
            kwargs["zero_bf16_wire"] = True

        self.dspark_engine = DSparkSpeculativeEngine.from_checkpoint(self.checkpoint_dir, **kwargs)
        self._dspark_accepts_blk64 = "h_blk64" in inspect.signature(self.dspark_engine.draft_step).parameters
        self._dspark_accepts_i32_logits = "embed_blk64" in fc_params

    def _alloc_m1_buffers(self) -> None:
        cfg = self.cfg
        mmax = _DEC_SCRATCH_MAX_M
        n_h_loc = (cfg.n_heads // 2) if self.tp2_attn else cfg.n_heads
        o_g_loc = (cfg.o_groups // 2) if self.tp2_attn else cfg.o_groups
        sh_inter_loc = (cfg.moe_inter_dim // 2) if self.dense_tp2 else cfg.moe_inter_dim
        kv_cat_cap = cfg.window_size + self.max_seq_len + mmax
        topk_cat_cap = cfg.window_size + cfg.index_topk + mmax
        self._m1_idx_pin = torch.empty((mmax, cfg.n_activated_experts), dtype=torch.int32, pin_memory=True)
        for dev in self.devices:
            with torch.cuda.device(dev):
                self._m1_slot_buf[dev] = torch.zeros((1,), dtype=torch.int32, device=dev)
                self._m1_cslot_buf[dev] = torch.zeros((1,), dtype=torch.int32, device=dev)
                r0 = torch.arange(cfg.window_size, dtype=torch.int32, device=dev)
                self._win_ring_buf[dev] = torch.cat([r0, r0], dim=0).view(1, 1, 2 * cfg.window_size).contiguous()
                ks_dev = self.kernels[dev]
                attn_b64 = ks_dev.use_blk64_wires
                sh_mid_b64 = ks_dev.shared_mid_blk64
                self._m1_peer_p2p[dev] = {
                    "x_i8": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "x_sc": torch.empty((mmax,), dtype=torch.float32, device=dev),
                    "idx": torch.empty((mmax, cfg.n_activated_experts), dtype=torch.int32, device=dev),
                    "w": torch.empty((mmax, cfg.n_activated_experts), dtype=torch.float32, device=dev),
                    "qr_i8": torch.empty((mmax, cfg.q_lora_rank), dtype=torch.int8, device=dev),
                    "qr_sc": (
                        torch.empty((mmax, cfg.q_lora_rank // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "y_i8": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "y_sc": torch.empty((mmax,), dtype=torch.float32, device=dev),
                    "y_attn_i8": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "y_attn_sc": (
                        torch.empty((mmax, cfg.dim // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "topk": torch.empty((1, mmax, topk_cat_cap), dtype=torch.int32, device=dev),
                    "n_fp4": torch.empty((1, mmax, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                    "n_sf": torch.empty((1, mmax, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                    "n_gs": torch.empty((1, mmax), dtype=torch.float32, device=dev),
                }
                self._dec_bufs[dev] = {
                    "hc_x_i8": torch.empty((1, mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "hc_x_sc": torch.empty((1, mmax), dtype=torch.float32, device=dev),
                    "hc_x_attn_sc": (
                        torch.empty((1, mmax, cfg.dim // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((1, mmax), dtype=torch.float32, device=dev)
                    ),
                    "hc_pre_a": torch.empty((1, mmax, cfg.hc_mult), dtype=torch.float32, device=dev),
                    "hc_pre_b": torch.empty((1, mmax, cfg.hc_mult), dtype=torch.float32, device=dev),
                    "hc_post": torch.empty((1, mmax, cfg.hc_mult), dtype=torch.float32, device=dev),
                    "hc_comb": torch.empty((1, mmax, cfg.hc_mult, cfg.hc_mult), dtype=torch.float32, device=dev),
                    "qr_i8": torch.empty((mmax, cfg.q_lora_rank), dtype=torch.int8, device=dev),
                    "qr_sc": (
                        torch.empty((mmax, cfg.q_lora_rank // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "qr_norm_i8": torch.empty((mmax, cfg.q_lora_rank), dtype=torch.int8, device=dev),
                    "qr_norm_sc": (
                        torch.empty((mmax, cfg.q_lora_rank // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "kv_raw_i8": torch.empty((mmax, cfg.head_dim), dtype=torch.int8, device=dev),
                    "kv_raw_sc": (
                        torch.empty((mmax, cfg.head_dim // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "q_i8": torch.empty((mmax, n_h_loc * cfg.head_dim), dtype=torch.int8, device=dev),
                    "q_sc": (
                        torch.empty((mmax, (n_h_loc * cfg.head_dim) // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "q_rope_i8": torch.empty((1, mmax, n_h_loc, cfg.head_dim), dtype=torch.int8, device=dev),
                    "q_rope_sc": torch.empty((1, mmax, n_h_loc), dtype=torch.float32, device=dev),
                    "attn_o_i8": torch.empty((1, mmax, n_h_loc, cfg.head_dim), dtype=torch.int8, device=dev),
                    "attn_o_sc": torch.empty((1, mmax), dtype=torch.float32, device=dev),
                    "wo_a_i8": torch.empty((mmax, o_g_loc * cfg.o_lora_rank), dtype=torch.int8, device=dev),
                    "wo_a_sc": (
                        torch.empty((mmax, (o_g_loc * cfg.o_lora_rank) // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "wo_b_i8": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "wo_b_sc": (
                        torch.empty((mmax, cfg.dim // 64), dtype=torch.uint8, device=dev)
                        if attn_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "kv_cat_fp4": torch.empty((1, kv_cat_cap, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                    "kv_cat_sf": torch.empty((1, kv_cat_cap, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                    "kv_cat_gs": torch.empty((1, kv_cat_cap), dtype=torch.float32, device=dev),
                    "topk_cat": torch.empty((1, mmax, topk_cat_cap), dtype=torch.int32, device=dev),
                    "router_idx": torch.empty((mmax, cfg.n_activated_experts), dtype=torch.int32, device=dev),
                    "router_w": torch.empty((mmax, cfg.n_activated_experts), dtype=torch.float32, device=dev),
                    "sh_mid_i8": torch.empty((mmax, sh_inter_loc), dtype=torch.int8, device=dev),
                    "sh_mid_sc": (
                        torch.empty((mmax, sh_inter_loc // 64), dtype=torch.uint8, device=dev)
                        if sh_mid_b64
                        else torch.empty((mmax,), dtype=torch.float32, device=dev)
                    ),
                    "sh_out_i8": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "sh_out_sc": torch.empty((mmax,), dtype=torch.float32, device=dev),
                    "comb_xq": torch.empty((mmax, 3, cfg.dim), dtype=torch.int8, device=dev),
                    "comb_xsc": torch.empty((mmax, 3), dtype=torch.float32, device=dev),
                    "comb_out_q": torch.empty((mmax, cfg.dim), dtype=torch.int8, device=dev),
                    "comb_out_sc": torch.empty((mmax,), dtype=torch.float32, device=dev),
                }

    def _required_non_expert_keys(self) -> list[str]:
        keys = ["embed.weight", "norm.weight", "head.weight"]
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
                keys.extend([f"{p}.attn.compressor.norm.weight", f"{p}.attn.compressor.wkv.weight"])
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
                    keys.extend([f"{p}.attn.indexer.wk.weight", f"{p}.attn.indexer.k_norm.weight"])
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

    def _load_non_expert_weights(
        self, *, keep_bf16_for_dspark: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        req_keys = self._required_non_expert_keys()
        by_shard: dict[str, list[str]] = {}
        for k in req_keys:
            by_shard.setdefault(weight_map[k], []).append(k)

        def _target_dev(key: str) -> torch.device:
            if key == "embed.weight":
                return self.dev0
            if key in ("norm.weight", "head.weight"):
                return self.dev1
            return self.layer_to_device[int(key.split(".", 2)[1])]

        gpu_tensors: dict[str, torch.Tensor] = {}
        total_bytes = 0
        for shard_name in sorted(by_shard):
            shard_cpu, sbytes = _read_safetensors_subset_seek(self.checkpoint_dir / shard_name, by_shard[shard_name])
            total_bytes += sbytes
            for k, t_cpu in shard_cpu.items():
                gpu_tensors[k] = t_cpu.to(device=_target_dev(k)).contiguous()
            del shard_cpu
        self.non_expert_bytes_loaded = total_bytes

        # Boundary #2: Pre-quantize embed.weight -> block-64 INT8 + UE8M0 (~660 MB vs 1.32 GB!).
        embed_bf16 = gpu_tensors.pop("embed.weight").to(torch.bfloat16).contiguous()
        with torch.cuda.device(self.dev0):
            ks0 = self.kernels[self.dev0]
            self.embed_q, self.embed_s = run_sm120_quant_blk64_i8(
                embed_bf16, prng_seed=0, compiled=ks0.quant_blk64_bf16
            )
        embed_ret = embed_bf16 if keep_bf16_for_dspark else None
        if not keep_bf16_for_dspark:
            del embed_bf16

        self.final_norm_weight = gpu_tensors.pop("norm.weight").to(torch.bfloat16).contiguous()

        # Boundary #4: Pre-quantize lm_head -> per-channel INT8 in 16k-row chunks (avoids 5 GiB fp32 spike!).
        head_bf16 = gpu_tensors.pop("head.weight").to(torch.bfloat16).contiguous()
        head_ret = head_bf16 if keep_bf16_for_dspark else None
        with torch.cuda.device(self.dev1):
            v_tot, h_dim = int(head_bf16.size(0)), int(head_bf16.size(1))
            hw_i8 = torch.empty((v_tot, h_dim), dtype=torch.int8, device=self.dev1)
            hw_sc = torch.empty((v_tot,), dtype=torch.float32, device=self.dev1)
            for v0 in range(0, v_tot, 16384):
                v1 = min(v_tot, v0 + 16384)
                ci8, csc = quantize_per_channel_i8(head_bf16[v0:v1])
                hw_i8[v0:v1].copy_(ci8)
                hw_sc[v0:v1].copy_(csc)
                del ci8, csc
        if not keep_bf16_for_dspark:
            del head_bf16
            torch.cuda.empty_cache()
        if self.dense_tp2 and (v_tot % 128) == 0:
            half_v = v_tot // 2
            self._head_vocab_half = half_v
            self.head_tp2_w0_i8 = hw_i8[:half_v].to(device=self.dev0).contiguous()
            self.head_tp2_w0_sc = hw_sc[:half_v].to(device=self.dev0).contiguous()
            self.head_tp2_w1_i8 = hw_i8[half_v:].contiguous()
            self.head_tp2_w1_sc = hw_sc[half_v:].contiguous()
            del hw_i8, hw_sc
            torch.cuda.empty_cache()
        else:
            self.head_w_i8 = hw_i8
            self.head_w_sc = hw_sc

        # Dummy HC parameters on dev1 for final hc_pre + final_norm via run_sm120_hc_mix_pre_norm.
        cfg = self.cfg
        mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult
        with torch.cuda.device(self.dev1):
            self._final_hc_fn_q = torch.zeros((mix_hc, cfg.hc_mult * cfg.dim), dtype=torch.int8, device=self.dev1)
            self._final_hc_fn_sc = torch.zeros((mix_hc,), dtype=torch.float32, device=self.dev1)
            self._final_hc_scale = torch.zeros((3,), dtype=torch.float32, device=self.dev1)
            self._final_hc_base = torch.zeros((mix_hc,), dtype=torch.float32, device=self.dev1)

        # Boundary #1: Precompute Q1.14 fixed-point int16 RoPE tables (ZERO view_as_complex!).
        rope_q14_cache: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}

        def _get_rope_q14(dev: torch.device, is_comp: bool) -> tuple[torch.Tensor, torch.Tensor]:
            key = (dev, is_comp)
            if key not in rope_q14_cache:
                orig_len, theta = (cfg.original_seq_len, cfg.compress_rope_theta) if is_comp else (0, cfg.rope_theta)
                c16, s16 = precompute_rope_q14_tables(
                    cfg.rope_head_dim,
                    self.max_seq_len,
                    original_seq_len=orig_len,
                    base=theta,
                    factor=cfg.rope_factor,
                    beta_fast=cfg.beta_fast,
                    beta_slow=cfg.beta_slow,
                    device=dev,
                )
                rope_q14_cache[key] = (c16.contiguous(), s16.contiguous())
            return rope_q14_cache[key]

        def _pop(key: str, dev: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = gpu_tensors.pop(key)
            if t.device != dev:
                t = t.to(device=dev)
            if dtype is not None and t.dtype != dtype:
                return t.to(dtype=dtype).contiguous()
            return t.contiguous()

        for l in self.active_layers:
            dev = self.layer_to_device[l]
            peer_dev = self.dev1 if dev == self.dev0 else self.dev0
            p = f"layers.{l}"
            ratio = cfg.compress_ratios[l]
            is_kv_src = l in cfg.kv_source_layers
            is_idx_src = l in cfg.index_source_layers

            cos_i16, sin_i16 = _get_rope_q14(dev, ratio > 0)
            comp_cos = cos_i16[::ratio].contiguous() if ratio > 0 else None
            comp_sin = sin_i16[::ratio].contiguous() if ratio > 0 else None

            # Native MXFP8 projections
            wq_a_w = _pop(f"{p}.attn.wq_a.weight", dev).view(torch.uint8)
            wq_a_s = _pop(f"{p}.attn.wq_a.scale", dev).view(torch.uint8)
            wq_b_w_full = _pop(f"{p}.attn.wq_b.weight", dev).view(torch.uint8)
            wq_b_s_full = _pop(f"{p}.attn.wq_b.scale", dev).view(torch.uint8)
            wkv_w = _pop(f"{p}.attn.wkv.weight", dev).view(torch.uint8)
            wkv_s = _pop(f"{p}.attn.wkv.scale", dev).view(torch.uint8)
            wo_a_w_full = _pop(f"{p}.attn.wo_a.weight", dev).view(torch.uint8).view(cfg.o_groups, cfg.o_lora_rank, -1).contiguous()
            wo_a_s_full = _pop(f"{p}.attn.wo_a.scale", dev).view(torch.uint8).view(cfg.o_groups, cfg.o_lora_rank // 32, -1).contiguous()
            wo_b_w_full = _pop(f"{p}.attn.wo_b.weight", dev).view(torch.uint8)
            wo_b_s_full = _pop(f"{p}.attn.wo_b.scale", dev).view(torch.uint8)
            attn_sink_full = _pop(f"{p}.attn.attn_sink", dev, torch.float32)

            sh_w1_w_full = _pop(f"{p}.ffn.shared_experts.w1.weight", dev).view(torch.uint8)
            sh_w1_s_full = _pop(f"{p}.ffn.shared_experts.w1.scale", dev).view(torch.uint8)
            sh_w2_w_full = _pop(f"{p}.ffn.shared_experts.w2.weight", dev).view(torch.uint8)
            sh_w2_s_full = _pop(f"{p}.ffn.shared_experts.w2.scale", dev).view(torch.uint8)
            sh_w3_w_full = _pop(f"{p}.ffn.shared_experts.w3.weight", dev).view(torch.uint8)
            sh_w3_s_full = _pop(f"{p}.ffn.shared_experts.w3.scale", dev).view(torch.uint8)

            # Optional TP=2 sharding of heavy dense projections across ws-2 cuda:0 & cuda:1!
            # Shards shared_experts (w1/w3/w2) + lm_head across both ws-2 GPUs via CUDA P2P (always a net win on PCIe
            # because peer GPU already runs in parallel during MoE!); attention stays zero-P2P on owner_dev unless --tp2-attn.
            tp2_peer: _Tp2PeerLayerWeights | None = None
            if self.dense_tp2:
                half_sh = int(sh_w1_w_full.size(0)) // 2
                half_shs = int(sh_w1_s_full.size(0)) // 2
                sh_w1_w = sh_w1_w_full[:half_sh].contiguous()
                sh_w1_s = sh_w1_s_full[:half_shs].contiguous()
                sh_w3_w = sh_w3_w_full[:half_sh].contiguous()
                sh_w3_s = sh_w3_s_full[:half_shs].contiguous()
                sh_w2_w = sh_w2_w_full[:, :half_sh].contiguous()
                sh_w2_s = sh_w2_s_full[:, :half_shs].contiguous()

                if self.tp2_attn:
                    half_q = int(wq_b_w_full.size(0)) // 2
                    half_qs = int(wq_b_s_full.size(0)) // 2
                    half_h = cfg.n_heads // 2
                    half_g = cfg.o_groups // 2
                    half_ob = int(wo_b_w_full.size(1)) // 2
                    half_obs = int(wo_b_s_full.size(1)) // 2
                    wq_b_w = wq_b_w_full[:half_q].contiguous()
                    wq_b_s = wq_b_s_full[:half_qs].contiguous()
                    attn_sink = attn_sink_full[:half_h].contiguous()
                    wo_a_w = wo_a_w_full[:half_g].contiguous()
                    wo_a_s = wo_a_s_full[:half_g].contiguous()
                    wo_b_w = wo_b_w_full[:, :half_ob].contiguous()
                    wo_b_s = wo_b_s_full[:, :half_obs].contiguous()
                    p_cos, p_sin = _get_rope_q14(peer_dev, ratio > 0)
                    with torch.cuda.device(peer_dev):
                        peer_win_kv = _Nvfp4KvTriple(
                            fp4=torch.zeros((1, cfg.window_size, cfg.head_dim // 2), dtype=torch.uint8, device=peer_dev),
                            sf=torch.zeros((1, cfg.window_size, cfg.head_dim // 16), dtype=torch.uint8, device=peer_dev),
                            gs=torch.zeros((1, cfg.window_size), dtype=torch.float32, device=peer_dev),
                        )
                        peer_comp_kv = (
                            _Nvfp4KvTriple(
                                fp4=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 2), dtype=torch.uint8, device=peer_dev),
                                sf=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 16), dtype=torch.uint8, device=peer_dev),
                                gs=torch.zeros((1, self.max_seq_len // ratio), dtype=torch.float32, device=peer_dev),
                            )
                            if is_kv_src
                            else None
                        )
                    tp2_peer = _Tp2PeerLayerWeights(
                        device=peer_dev,
                        wq_b_w=wq_b_w_full[half_q:].to(device=peer_dev).contiguous(),
                        wq_b_s=wq_b_s_full[half_qs:].to(device=peer_dev).contiguous(),
                        attn_sink=attn_sink_full[half_h:].to(device=peer_dev).contiguous(),
                        wo_a_w=wo_a_w_full[half_g:].to(device=peer_dev).contiguous(),
                        wo_a_s=wo_a_s_full[half_g:].to(device=peer_dev).contiguous(),
                        wo_b_w=wo_b_w_full[:, half_ob:].to(device=peer_dev).contiguous(),
                        wo_b_s=wo_b_s_full[:, half_obs:].to(device=peer_dev).contiguous(),
                        shared_w1_w=sh_w1_w_full[half_sh:].to(device=peer_dev).contiguous(),
                        shared_w1_s=sh_w1_s_full[half_shs:].to(device=peer_dev).contiguous(),
                        shared_w2_w=sh_w2_w_full[:, half_sh:].to(device=peer_dev).contiguous(),
                        shared_w2_s=sh_w2_s_full[:, half_shs:].to(device=peer_dev).contiguous(),
                        shared_w3_w=sh_w3_w_full[half_sh:].to(device=peer_dev).contiguous(),
                        shared_w3_s=sh_w3_s_full[half_shs:].to(device=peer_dev).contiguous(),
                        window_kv_nvfp4=peer_win_kv,
                        compress_kv_nvfp4=peer_comp_kv,
                        cos_i16=p_cos,
                        sin_i16=p_sin,
                    )
                    del wq_b_w_full, wq_b_s_full, attn_sink_full, wo_a_w_full, wo_a_s_full, wo_b_w_full, wo_b_s_full
                else:
                    wq_b_w, wq_b_s, attn_sink = wq_b_w_full, wq_b_s_full, attn_sink_full
                    wo_a_w, wo_a_s, wo_b_w, wo_b_s = wo_a_w_full, wo_a_s_full, wo_b_w_full, wo_b_s_full
                    tp2_peer = _Tp2PeerLayerWeights(
                        device=peer_dev,
                        wq_b_w=None,
                        wq_b_s=None,
                        attn_sink=None,
                        wo_a_w=None,
                        wo_a_s=None,
                        wo_b_w=None,
                        wo_b_s=None,
                        shared_w1_w=sh_w1_w_full[half_sh:].to(device=peer_dev).contiguous(),
                        shared_w1_s=sh_w1_s_full[half_shs:].to(device=peer_dev).contiguous(),
                        shared_w2_w=sh_w2_w_full[:, half_sh:].to(device=peer_dev).contiguous(),
                        shared_w2_s=sh_w2_s_full[:, half_shs:].to(device=peer_dev).contiguous(),
                        shared_w3_w=sh_w3_w_full[half_sh:].to(device=peer_dev).contiguous(),
                        shared_w3_s=sh_w3_s_full[half_shs:].to(device=peer_dev).contiguous(),
                        window_kv_nvfp4=None,
                        compress_kv_nvfp4=None,
                        cos_i16=None,
                        sin_i16=None,
                    )
                del sh_w1_w_full, sh_w1_s_full, sh_w2_w_full, sh_w2_s_full, sh_w3_w_full, sh_w3_s_full
            else:
                wq_b_w, wq_b_s, attn_sink = wq_b_w_full, wq_b_s_full, attn_sink_full
                wo_a_w, wo_a_s, wo_b_w, wo_b_s = wo_a_w_full, wo_a_s_full, wo_b_w_full, wo_b_s_full
                sh_w1_w, sh_w1_s = sh_w1_w_full, sh_w1_s_full
                sh_w2_w, sh_w2_s = sh_w2_w_full, sh_w2_s_full
                sh_w3_w, sh_w3_s = sh_w3_w_full, sh_w3_s_full

            # Boundary #2 & #4: Per-channel INT8 quantization of hc_fn, gate, compressor, indexer at load time!
            with torch.cuda.device(dev):
                hc_attn_fn_q, hc_attn_fn_sc = quantize_per_channel_i8(_pop(f"{p}.hc_attn_fn", dev, torch.float32))
                hc_ffn_fn_q, hc_ffn_fn_sc = quantize_per_channel_i8(_pop(f"{p}.hc_ffn_fn", dev, torch.float32))
                gate_w_i8, gate_w_sc = quantize_per_channel_i8(_pop(f"{p}.ffn.gate.weight", dev, torch.float32))

                engram_mod: _EngramLayerWeights | None = None
                if l in cfg.engram_layer_ids:
                    qw = _pop(f"{p}.engram.q_weight", dev, torch.float32)
                    kw = _pop(f"{p}.engram.k_weight", dev, torch.float32)
                    engram_mod = _EngramLayerWeights(
                        layer_id=l,
                        wkv_w=_pop(f"{p}.engram.wkv.weight", dev).view(torch.uint8),
                        wkv_s=_pop(f"{p}.engram.wkv.scale", dev).view(torch.uint8),
                        qk_weight_f32=(qw * kw).contiguous(),
                    )

                comp_mod: _CompressorState | None = None
                if is_kv_src:
                    cwkv_i8, cwkv_sc = quantize_per_channel_i8(_pop(f"{p}.attn.compressor.wkv.weight", dev, torch.float32))
                    if ratio > 1:
                        cwgate_i8, cwgate_sc = quantize_per_channel_i8(_pop(f"{p}.attn.compressor.wgate.weight", dev, torch.float32))
                    else:
                        cwgate_i8, cwgate_sc = None, None
                    comp_mod = _CompressorState(
                        compress_ratio=ratio,
                        norm_w=_pop(f"{p}.attn.compressor.norm.weight", dev, torch.bfloat16),
                        wkv_i8=cwkv_i8,
                        wkv_sc=cwkv_sc,
                        wgate_i8=cwgate_i8,
                        wgate_sc=cwgate_sc,
                        x_buf_i8=torch.zeros((1, ratio, cfg.dim), dtype=torch.int8, device=dev) if ratio > 1 else None,
                        x_buf_sc=(
                            (
                                torch.zeros((1, ratio, cfg.dim // 64), dtype=torch.uint8, device=dev)
                                if self.use_blk64_wires
                                else torch.zeros((1, ratio), dtype=torch.float32, device=dev)
                            )
                            if ratio > 1
                            else None
                        ),
                    )

                idx_mod: _IndexerState | None = None
                if is_idx_src:
                    owns_k = is_kv_src
                    wp_i8, wp_sc = quantize_per_channel_i8(_pop(f"{p}.attn.indexer.weights_proj.weight", dev, torch.float32))
                    if owns_k:
                        wk_i8, wk_sc = quantize_per_channel_i8(_pop(f"{p}.attn.indexer.wk.weight", dev, torch.float32))
                        k_norm_w = _pop(f"{p}.attn.indexer.k_norm.weight", dev, torch.bfloat16)
                        k_cache_i8 = torch.zeros((1, self.max_seq_len // ratio, cfg.index_head_dim), dtype=torch.int8, device=dev)
                        k_cache_sc = torch.zeros((1, self.max_seq_len // ratio), dtype=torch.float32, device=dev)
                    else:
                        wk_i8 = wk_sc = k_norm_w = k_cache_i8 = k_cache_sc = None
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
                        wq_b_w=_pop(f"{p}.attn.indexer.wq_b.weight", dev).view(torch.uint8),
                        wq_b_s=_pop(f"{p}.attn.indexer.wq_b.scale", dev).view(torch.uint8),
                        wp_i8=wp_i8,
                        wp_sc=wp_sc,
                        wk_i8=wk_i8,
                        wk_sc=wk_sc,
                        k_norm_w=k_norm_w,
                        k_cache_i8=k_cache_i8,
                        k_cache_sc=k_cache_sc,
                    )

                win_kv = _Nvfp4KvTriple(
                    fp4=torch.zeros((1, cfg.window_size, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                    sf=torch.zeros((1, cfg.window_size, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                    gs=torch.zeros((1, cfg.window_size), dtype=torch.float32, device=dev),
                )
                comp_kv = (
                    _Nvfp4KvTriple(
                        fp4=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                        sf=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                        gs=torch.zeros((1, self.max_seq_len // ratio), dtype=torch.float32, device=dev),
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
                attn_norm_w=_pop(f"{p}.attn_norm.weight", dev, torch.bfloat16),
                ffn_norm_w=_pop(f"{p}.ffn_norm.weight", dev, torch.bfloat16),
                q_norm_w=_pop(f"{p}.attn.q_norm.weight", dev, torch.bfloat16),
                kv_norm_w=_pop(f"{p}.attn.kv_norm.weight", dev, torch.bfloat16),
                hc_attn_fn_q=hc_attn_fn_q,
                hc_attn_fn_sc=hc_attn_fn_sc,
                hc_attn_base=_pop(f"{p}.hc_attn_base", dev, torch.float32),
                hc_attn_scale=_pop(f"{p}.hc_attn_scale", dev, torch.float32),
                hc_ffn_fn_q=hc_ffn_fn_q,
                hc_ffn_fn_sc=hc_ffn_fn_sc,
                hc_ffn_base=_pop(f"{p}.hc_ffn_base", dev, torch.float32),
                hc_ffn_scale=_pop(f"{p}.hc_ffn_scale", dev, torch.float32),
                attn_sink=attn_sink,
                wq_a_w=wq_a_w,
                wq_a_s=wq_a_s,
                wq_b_w=wq_b_w,
                wq_b_s=wq_b_s,
                wkv_w=wkv_w,
                wkv_s=wkv_s,
                wo_a_w=wo_a_w,
                wo_a_s=wo_a_s,
                wo_b_w=wo_b_w,
                wo_b_s=wo_b_s,
                gate_w_i8=gate_w_i8,
                gate_w_sc=gate_w_sc,
                gate_bias_f32=_pop(f"{p}.ffn.gate.bias", dev, torch.float32),
                shared_w1_w=sh_w1_w,
                shared_w1_s=sh_w1_s,
                shared_w2_w=sh_w2_w,
                shared_w2_s=sh_w2_s,
                shared_w3_w=sh_w3_w,
                shared_w3_s=sh_w3_s,
                engram=engram_mod,
                compressor=comp_mod,
                indexer=idx_mod,
                window_kv_nvfp4=win_kv,
                compress_kv_nvfp4=comp_kv,
                cos_i16=cos_i16,
                sin_i16=sin_i16,
                comp_cos_i16=comp_cos,
                comp_sin_i16=comp_sin,
                tp2_peer=tp2_peer,
            )
        return embed_ret, head_ret

    def reset_caches(self) -> None:
        with allow_compiler_frontend("deepseek_ep4.reset"):
            self._shared_attn.reset()
            for ks in self.kernels.values():
                ks.reset_prng()
            for lw in self.layers.values():
                lw.reset_cache()
            if self.engram_prefetcher is not None:
                self.engram_prefetcher.reset_hash_cache()
            if self.dspark_engine is not None:
                self.dspark_engine.reset_caches()
            if self.ep_transport is not None:
                self.ep_transport.reset_worker_stats()

    def reset_telemetry(self) -> None:
        self._profiler.reset()
        self._cuda_graphs_replays = 0
        self._mb_dual_steps = 0
        self._mb_single_steps = 0
        self._mb_overlap_hidden_ms = 0.0
        for c in self.local_caches.values():
            c.reset_stats()
        for ex in self.local_executors.values():
            ex.reset_counters()
        if self.weight_server is not None:
            self.weight_server.reset_stats()
        if self.ep_transport is not None:
            self.ep_transport.reset_stats()
            self.ep_transport.reset_worker_stats()
        if self.dspark_engine is not None:
            self.dspark_engine.reset_stats()

    def snapshot_decode_state(self, start_pos: int, max_draft_len: int) -> dict[str, Any]:
        """O(1) snapshot of window KV ring slots that a speculative verify step may overwrite."""
        win = self.cfg.window_size
        count = min(win, max_draft_len + 1)
        s0 = start_pos % win
        contiguous = (s0 + count <= win)
        if contiguous:
            slices: tuple[tuple[int, int], ...] = ((s0, s0 + count),)
        else:
            rem = (s0 + count) - win
            slices = ((s0, win), (0, rem))
        layer_snaps: dict[int, Any] = {}
        with allow_compiler_frontend("deepseek_ep4.snapshot"):
            for lid, lw in self.layers.items():
                own_parts = tuple(
                    (
                        a,
                        b,
                        lw.window_kv_nvfp4.fp4[:, a:b].clone(),
                        lw.window_kv_nvfp4.sf[:, a:b].clone(),
                        lw.window_kv_nvfp4.gs[:, a:b].clone(),
                    )
                    for a, b in slices
                )
                peer_parts = None
                if lw.tp2_peer is not None and lw.tp2_peer.window_kv_nvfp4 is not None:
                    peer_parts = tuple(
                        (
                            a,
                            b,
                            lw.tp2_peer.window_kv_nvfp4.fp4[:, a:b].clone(),
                            lw.tp2_peer.window_kv_nvfp4.sf[:, a:b].clone(),
                            lw.tp2_peer.window_kv_nvfp4.gs[:, a:b].clone(),
                        )
                        for a, b in slices
                    )
                layer_snaps[lid] = (own_parts, peer_parts)
        return {"layers": layer_snaps, "start_pos": int(start_pos), "s0": s0, "count": count}

    def rollback_verify_rejected(
        self,
        snap: dict[str, Any],
        *,
        start_pos: int,
        n_accepted_draft: int,
        verify_seqlen: int,
    ) -> None:
        """Restore exact pre-verify state for rejected draft tokens (contiguous slice copies)."""
        if n_accepted_draft + 1 >= verify_seqlen:
            for lw in self.layers.values():
                if lw.compressor is not None:
                    lw.compressor.step_snapshots = None
            return
        win = self.cfg.window_size
        rej_start_off = n_accepted_draft + 1
        rej_len = verify_seqlen - rej_start_off
        layer_snaps = snap["layers"]
        with allow_compiler_frontend("deepseek_ep4.rollback"):
            for lid, lw in self.layers.items():
                own_parts, peer_parts = layer_snaps[lid]
                # Map rejected token offsets [rej_start_off, verify_seqlen) onto snapshot slices.
                r_off = rej_start_off
                rem_rej = rej_len
                part_base = 0
                for idx_p, (a, b, fp4_s, sf_s, gs_s) in enumerate(own_parts):
                    plen = b - a
                    p_end = part_base + plen
                    lo = max(r_off, part_base)
                    hi = min(r_off + rem_rej, p_end)
                    if hi > lo:
                        rel_lo = lo - part_base
                        rel_hi = hi - part_base
                        dst_lo = a + rel_lo
                        dst_hi = a + rel_hi
                        lw.window_kv_nvfp4.fp4[:, dst_lo:dst_hi].copy_(fp4_s[:, rel_lo:rel_hi])
                        lw.window_kv_nvfp4.sf[:, dst_lo:dst_hi].copy_(sf_s[:, rel_lo:rel_hi])
                        lw.window_kv_nvfp4.gs[:, dst_lo:dst_hi].copy_(gs_s[:, rel_lo:rel_hi])
                        if peer_parts is not None and lw.tp2_peer is not None and lw.tp2_peer.window_kv_nvfp4 is not None:
                            _pa, _pb, p_fp4_s, p_sf_s, p_gs_s = peer_parts[idx_p]
                            lw.tp2_peer.window_kv_nvfp4.fp4[:, dst_lo:dst_hi].copy_(p_fp4_s[:, rel_lo:rel_hi])
                            lw.tp2_peer.window_kv_nvfp4.sf[:, dst_lo:dst_hi].copy_(p_sf_s[:, rel_lo:rel_hi])
                            lw.tp2_peer.window_kv_nvfp4.gs[:, dst_lo:dst_hi].copy_(p_gs_s[:, rel_lo:rel_hi])
                    part_base = p_end
                if lw.compressor is not None and lw.compressor.step_snapshots is not None:
                    xi8_s, xsc_s = lw.compressor.step_snapshots[n_accepted_draft]
                    assert lw.compressor.x_buf_i8 is not None and lw.compressor.x_buf_sc is not None
                    lw.compressor.x_buf_i8[:1].copy_(xi8_s)
                    lw.compressor.x_buf_sc[:1].copy_(xsc_s)
                    lw.compressor.step_snapshots = None
            if self.engram_prefetcher is not None:
                hasher = getattr(self.engram_prefetcher, "_hasher", None)
                if hasher is not None and hasattr(hasher, "cache"):
                    dead = int(getattr(hasher, "DEAD", -1))
                    hasher.cache[:, start_pos + n_accepted_draft + 1 : start_pos + verify_seqlen] = dead

    # -----------------------------------------------------------------------
    # Boundary #4: Compiled Engram QK-Gate (mxfp8_raw -> i8 -> blk64 INT8 h)
    # -----------------------------------------------------------------------

    def _sync_dev_to_dev(self, src_dev: torch.device, dst_dev: torch.device) -> None:
        """Zero-CPU-sync CUDA Event barrier so ``dst_dev``'s current stream waits for ``src_dev``'s current stream."""
        if src_dev == dst_dev:
            return
        ev = self._ev_xfer[src_dev]
        with torch.cuda.device(src_dev):
            ev.record(torch.cuda.current_stream(src_dev))
        with torch.cuda.device(dst_dev):
            torch.cuda.current_stream(dst_dev).wait_event(ev)

    def _run_engram_raw_blk64(
        self,
        lw: _LayerWeightsAndCache,
        h_q: torch.Tensor,
        h_s: torch.Tensor,
        engram_raw_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert lw.engram is not None
        ks = self.kernels[lw.device]
        w_u8, s_u8 = engram_raw_pair
        if w_u8.device != lw.device:
            self._sync_dev_to_dev(w_u8.device, lw.device)
            w_u8 = w_u8.to(device=lw.device, non_blocking=True)
            s_u8 = s_u8.to(device=lw.device, non_blocking=True)
        # Direct mxfp8_raw SSD -> GPU -> SM 120 MXFP8 TC GEMM -> blk64_i8/i8 wire -> blk64 INT8 QK-gate (ZERO BF16!)
        if ks.use_blk64_wires:
            assert ks.engram_qk_gate_blk64 is not None
            kv_i8, kv_sc = ks.mxfp8_raw_to_blk64(w_u8, s_u8, lw.engram.wkv_w, lw.engram.wkv_s)
            return run_sm120_engram_qk_gate_blk64_i8(
                kv_i8,
                kv_sc,
                h_q,
                h_s,
                lw.engram.qk_weight_f32,
                eps=self.cfg.norm_eps,
                kv_mode="blk64_i8",
                inplace=True,
                prng_seed=ks._next_seed(),
                compiled=ks.engram_qk_gate_blk64,
            )
        assert ks.engram_qk_gate is not None
        kv_i8, kv_sc = ks.mxfp8_raw_to_i8(w_u8, s_u8, lw.engram.wkv_w, lw.engram.wkv_s)
        return run_sm120_engram_qk_gate_blk64_i8(
            kv_i8,
            kv_sc,
            h_q,
            h_s,
            lw.engram.qk_weight_f32,
            eps=self.cfg.norm_eps,
            kv_mode="i8",
            inplace=True,
            prng_seed=ks._next_seed(),
            compiled=ks.engram_qk_gate,
        )

    # -----------------------------------------------------------------------
    # Boundary #4: Compiled INT8 Compressor & Sparse Indexer (ZERO BF16!)
    # -----------------------------------------------------------------------

    def _run_compressor_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,  # [B, S, D] int8
        x_sc: torch.Tensor,  # [B, S] float32
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
        """Run compiled INT8 compressor -> writes NVFP4 compress_kv_nvfp4 & returns ``(lat_i8, lat_sc, first_blk, n_new)``."""
        comp = lw.compressor
        assert comp is not None and lw.compress_kv_nvfp4 is not None
        assert lw.comp_cos_i16 is not None and lw.comp_sin_i16 is not None
        ks = self.kernels[lw.device]
        is_blk64 = x_sc.dtype == torch.uint8
        kern = (
            ks.compressor_kernels_blk64[comp.compress_ratio]
            if (is_blk64 and comp.compress_ratio in ks.compressor_kernels_blk64)
            else ks.compressor_kernels[comp.compress_ratio]
        )
        bsz, seqlen, dim = int(x_i8.size(0)), int(x_i8.size(1)), int(x_i8.size(2))
        ratio = comp.compress_ratio
        rd = self.cfg.rope_head_dim
        end_pos = start_pos + seqlen
        compress_len = end_pos // ratio

        if ratio == 1:
            n_new = seqlen
            first_blk = start_pos
            c_cos = lw.comp_cos_i16[first_blk : first_blk + n_new]
            c_sin = lw.comp_sin_i16[first_blk : first_blk + n_new]
            c_fp4, c_sf, c_gs, lat_i8, lat_sc = run_sm120_compressor_i8(
                x_i8,
                x_sc,
                comp.wkv_i8,
                comp.wkv_sc,
                comp.norm_w,
                act_mode="blk64_i8" if is_blk64 else "i8",
                cos_i16=c_cos,
                sin_i16=c_sin,
                rope_dim=rd,
                eps=self.cfg.norm_eps,
                prng_seed=ks._next_seed(),
                return_latent=True,
                compiled=kern,
            )
        else:
            assert comp.wgate_i8 is not None and comp.wgate_sc is not None
            assert comp.x_buf_i8 is not None and comp.x_buf_sc is not None
            if start_pos == 0:
                remainder = seqlen % ratio
                cutoff = seqlen - remainder
                if remainder:
                    comp.x_buf_i8[:bsz, :remainder].copy_(x_i8[:, cutoff:])
                    comp.x_buf_sc[:bsz, :remainder].copy_(x_sc[:, cutoff:])
                if cutoff == 0:
                    return None
                n_new = cutoff // ratio
                first_blk = 0
                x_blk_i8 = x_i8[:, :cutoff].reshape(bsz, n_new, ratio, dim)
                x_blk_sc = (
                    x_sc[:, :cutoff].reshape(bsz, n_new, ratio, -1)
                    if is_blk64
                    else x_sc[:, :cutoff].reshape(bsz, n_new, ratio)
                )
            elif seqlen == 1:
                slot = start_pos % ratio
                comp.x_buf_i8[:bsz, slot].copy_(x_i8[:, 0])
                comp.x_buf_sc[:bsz, slot].copy_(x_sc[:, 0])
                if (start_pos + 1) % ratio != 0:
                    return None
                n_new = 1
                first_blk = compress_len - 1
                x_blk_i8 = comp.x_buf_i8[:bsz].unsqueeze(1)
                x_blk_sc = comp.x_buf_sc[:bsz].unsqueeze(1)
            else:
                blks_i8: list[torch.Tensor] = []
                blks_sc: list[torch.Tensor] = []
                snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
                for t in range(seqlen):
                    pos = start_pos + t
                    slot = pos % ratio
                    comp.x_buf_i8[:bsz, slot].copy_(x_i8[:, t])
                    comp.x_buf_sc[:bsz, slot].copy_(x_sc[:, t])
                    snaps.append((comp.x_buf_i8[:bsz].clone(), comp.x_buf_sc[:bsz].clone()))
                    if (pos + 1) % ratio == 0:
                        blks_i8.append(comp.x_buf_i8[:bsz].clone())
                        blks_sc.append(comp.x_buf_sc[:bsz].clone())
                comp.step_snapshots = snaps
                if not blks_i8:
                    return None
                n_new = len(blks_i8)
                first_blk = compress_len - n_new
                x_blk_i8 = torch.stack(blks_i8, dim=1)
                x_blk_sc = torch.stack(blks_sc, dim=1)

            c_cos = lw.comp_cos_i16[first_blk : first_blk + n_new]
            c_sin = lw.comp_sin_i16[first_blk : first_blk + n_new]
            c_fp4, c_sf, c_gs, lat_i8, lat_sc = run_sm120_compressor_i8(
                x_blk_i8,
                x_blk_sc,
                comp.wkv_i8,
                comp.wkv_sc,
                comp.norm_w,
                wgate_i8=comp.wgate_i8,
                wgate_sc=comp.wgate_sc,
                act_mode="blk64_i8" if is_blk64 else "i8",
                cos_i16=c_cos,
                sin_i16=c_sin,
                rope_dim=rd,
                eps=self.cfg.norm_eps,
                prng_seed=ks._next_seed(),
                return_latent=True,
                compiled=kern,
            )

        lw.compress_kv_nvfp4.fp4[:bsz, first_blk : first_blk + n_new].copy_(c_fp4)
        lw.compress_kv_nvfp4.sf[:bsz, first_blk : first_blk + n_new].copy_(c_sf)
        lw.compress_kv_nvfp4.gs[:bsz, first_blk : first_blk + n_new].copy_(c_gs)
        if lw.tp2_peer is not None and lw.tp2_peer.compress_kv_nvfp4 is not None:
            lw.tp2_peer.compress_kv_nvfp4.fp4[:bsz, first_blk : first_blk + n_new].copy_(c_fp4, non_blocking=True)
            lw.tp2_peer.compress_kv_nvfp4.sf[:bsz, first_blk : first_blk + n_new].copy_(c_sf, non_blocking=True)
            lw.tp2_peer.compress_kv_nvfp4.gs[:bsz, first_blk : first_blk + n_new].copy_(c_gs, non_blocking=True)
        return lat_i8, lat_sc, first_blk, n_new

    def _run_indexer_i8(
        self,
        lw: _LayerWeightsAndCache,
        idx_mod: _IndexerState,
        x_i8: torch.Tensor,    # [B, S, D] int8
        x_sc: torch.Tensor,    # [B, S] float32
        qr_i8: torch.Tensor,   # [B*S, 1280] int8
        qr_sc: torch.Tensor,   # [B*S] float32
        latent_info: tuple[torch.Tensor, torch.Tensor, int, int] | None,
        start_pos: int,
        offset: int,
    ) -> torch.Tensor:
        bsz, seqlen = int(x_i8.size(0)), int(x_i8.size(1))
        ratio = idx_mod.compress_ratio
        rd = idx_mod.rope_head_dim
        end_pos = start_pos + seqlen
        compress_len = end_pos // ratio
        ks = self.kernels[lw.device]
        assert ks.i8_pc_i8 is not None and ks.swar_rmsnorm_idxk_i8 is not None
        assert ks.q_rope_idx is not None and ks.indexer_i8 is not None

        with torch.cuda.device(lw.device):
            if idx_mod.owns_k and latent_info is not None:
                assert (
                    idx_mod.wk_i8 is not None
                    and idx_mod.wk_sc is not None
                    and idx_mod.k_norm_w is not None
                    and idx_mod.k_cache_i8 is not None
                    and idx_mod.k_cache_sc is not None
                    and lw.comp_cos_i16 is not None
                    and lw.comp_sin_i16 is not None
                )
                lat_i8, lat_sc, first_blk, n_new = latent_info
                k_raw_i8, k_raw_sc = run_sm120_i8_perchannel_gemm(
                    ks.i8_pc_i8,
                    out_mode="i8",
                    a_i8=lat_i8.reshape(bsz * n_new, self.cfg.head_dim),
                    w_i8=idx_mod.wk_i8,
                    a_row_scale=lat_sc.reshape(bsz * n_new),
                    w_col_scale=idx_mod.wk_sc,
                    prng_seed=ks._next_seed(),
                    workspace=ks.workspace,
                )
                k_norm_i8, k_norm_sc = ks.rmsnorm_i8(
                    ks.swar_rmsnorm_idxk_i8, k_raw_i8, k_raw_sc, idx_mod.k_norm_w, idx_mod.index_head_dim
                )
                c_cos = lw.comp_cos_i16[first_blk : first_blk + n_new]
                c_sin = lw.comp_sin_i16[first_blk : first_blk + n_new]
                k_r_i8, k_r_sc = run_sm120_q_rope_i8(
                    k_norm_i8.view(bsz, n_new, 1, idx_mod.index_head_dim),
                    k_norm_sc.view(bsz, n_new),
                    c_cos,
                    c_sin,
                    rope_dim=rd,
                    prng_seed=ks._next_seed(),
                    compiled=ks.q_rope_idx,
                )
                idx_mod.k_cache_i8[:bsz, first_blk : first_blk + n_new].copy_(k_r_i8.squeeze(2))
                idx_mod.k_cache_sc[:bsz, first_blk : first_blk + n_new].copy_(k_r_sc.squeeze(2))
            if idx_mod.owns_k:
                self._shared_attn.index_k_i8 = idx_mod.k_cache_i8
                self._shared_attn.index_k_sc = idx_mod.k_cache_sc

            q_idx_i8, q_idx_sc = ks.mxfp8_attn_gemm(qr_i8, qr_sc, idx_mod.wq_b_w, idx_mod.wq_b_s)
            cos_s = lw.cos_i16[start_pos:end_pos]
            sin_s = lw.sin_i16[start_pos:end_pos]
            q_idx_is_blk64 = q_idx_sc.dtype == torch.uint8
            q_idx_i8, q_idx_sc = run_sm120_q_rope_i8(
                q_idx_i8.view(bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim),
                q_idx_sc.view(bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim // 64) if q_idx_is_blk64 else q_idx_sc.view(bsz, seqlen),
                cos_s,
                sin_s,
                rope_dim=rd,
                act_mode="blk64_i8" if q_idx_is_blk64 else "i8",
                prng_seed=ks._next_seed(),
                compiled=ks.q_rope_idx_blk64 if (q_idx_is_blk64 and ks.q_rope_idx_blk64 is not None) else ks.q_rope_idx,
            )

            assert self._shared_attn.index_k_i8 is not None and self._shared_attn.index_k_sc is not None
            k_full_i8 = self._shared_attn.index_k_i8
            k_full_sc = self._shared_attn.index_k_sc
            k_slice_i8 = k_full_i8[:bsz, :compress_len]
            k_slice_sc = k_full_sc[:bsz, :compress_len]
            if k_slice_i8.device != lw.device:
                self._sync_dev_to_dev(k_slice_i8.device, lw.device)
                k_slice_i8 = k_slice_i8.to(device=lw.device, non_blocking=True)
                k_slice_sc = k_slice_sc.to(device=lw.device, non_blocking=True)

            if start_pos == 0 or seqlen > 1:
                comp_lens_t: torch.Tensor | None = (
                    (torch.arange(start_pos + 1, end_pos + 1, device=lw.device, dtype=torch.int32) // ratio)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                    .contiguous()
                )
            else:
                comp_lens_t = None

            cand_mask: torch.Tensor | None = None
            if idx_mod.uses_candidates:
                assert self._shared_attn.candidates_u8 is not None
                cand_mask = self._shared_attn.candidates_u8
                if cand_mask.device != lw.device:
                    self._sync_dev_to_dev(cand_mask.device, lw.device)
                    cand_mask = cand_mask.to(device=lw.device, non_blocking=True)
                    self._shared_attn.candidates_u8 = cand_mask

            topk_eff = min(idx_mod.index_topk, compress_len)
            w_scale = idx_mod.softmax_scale * (idx_mod.n_heads ** -0.5)
            x_is_blk64 = x_sc.dtype == torch.uint8
            out = run_sm120_indexer_i8(
                q_idx_i8,
                q_idx_sc,
                k_slice_i8,
                k_slice_sc,
                x_i8=x_i8,
                x_sc=x_sc,
                x_act_mode="blk64_i8" if x_is_blk64 else "i8",
                wp_i8=idx_mod.wp_i8,
                wp_sc=idx_mod.wp_sc,
                weight_scale=w_scale,
                cand_mask=cand_mask,
                compress_lens=comp_lens_t,
                topk=topk_eff,
                idx_offset=offset,
                cand_topk_blocks=idx_mod.candidate_topk_blocks if idx_mod.is_candidate_source else 0,
                cand_block_size=idx_mod.candidate_block_size if idx_mod.is_candidate_source else 0,
                return_cand=idx_mod.is_candidate_source,
                compiled=ks.indexer_i8_blk64 if (x_is_blk64 and ks.indexer_i8_blk64 is not None) else ks.indexer_i8,
            )
            if idx_mod.is_candidate_source:
                topk_idxs, cand_out = out
                self._shared_attn.candidates_u8 = cand_out
                return topk_idxs
            return out

    # -----------------------------------------------------------------------
    # Boundary #1: Zero-BF16 Attention (with optional TP=2 across ws-2 GPUs!)
    # -----------------------------------------------------------------------

    def _run_attention_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,  # [B, S, D] int8 (directly from hc_mix_pre_norm!)
        x_sc: torch.Tensor,  # [B, S] float32 or [B, S, D//64] uint8 (blk64_i8)
        start_pos: int,
        *,
        h_q: torch.Tensor | None = None,
        h_s: torch.Tensor | None = None,
        attn_post: torch.Tensor | None = None,
        attn_comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        cfg = self.cfg
        bsz, seqlen = int(x_i8.size(0)), int(x_i8.size(1))
        rows = bsz * seqlen
        rd = cfg.rope_head_dim
        win = cfg.window_size
        end_pos = start_pos + seqlen
        cos_s = lw.cos_i16[start_pos:end_pos]
        sin_s = lw.sin_i16[start_pos:end_pos]
        ks = self.kernels[lw.device]
        assert ks.swar_rmsnorm_q_i8 is not None and ks.q_rope_512 is not None
        assert ks.kv_norm_rope_nvfp4 is not None and ks.nvfp4_sparse_attn_i8 is not None

        use_dec = (bsz == 1 and rows <= _DEC_SCRATCH_MAX_M)
        db = self._dec_bufs[lw.device] if use_dec else None
        attn_b64 = ks.use_blk64_wires
        x_2d = x_i8.reshape(rows, cfg.dim)
        x_sc_2d = x_sc.reshape(rows, cfg.dim // 64) if attn_b64 else x_sc.reshape(rows)
        is_m1_ring_inplace = (start_pos > 0 and seqlen == 1 and bsz == 1)
        slot_m1 = (start_pos % win) if is_m1_ring_inplace else 0
        slot_t = self._m1_slot_buf[lw.device] if is_m1_ring_inplace else None
        if slot_t is not None:
            slot_t.fill_(slot_m1)

        with torch.cuda.device(lw.device):
            # 1. Pass #3 Horizontal dual-GEMM (wq_a + wkv [+ kv_norm_rope_nvfp4]) OR unfused Pass #1 blk64_i8 / i8!
            kv_already_packed = False
            n_fp4_fused: torch.Tensor | None = None
            n_sf_fused: torch.Tensor | None = None
            n_gs_fused: torch.Tensor | None = None
            kv_raw_i8: torch.Tensor | None = None
            kv_raw_sc: torch.Tensor | None = None

            if ks.fused_wq_a_wkv is not None:
                awm = ks.attn_wire_mode
                if ks.fused_wq_a_wkv_ep2 == "kv_norm_rope_nvfp4":
                    res1, res2 = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=awm,
                        out_mode1=awm,
                        out_mode2=awm,
                        a=x_2d,
                        a_scale=x_sc_2d,
                        w1_fp8=lw.wq_a_w,
                        w1_scale=lw.wq_a_s,
                        w2_fp8=lw.wkv_w,
                        w2_scale=lw.wkv_s,
                        epilogue1="none",
                        epilogue2="kv_norm_rope_nvfp4",
                        prng_seed=ks._next_seed(),
                        workspace=ks.workspace,
                        out1=db["qr_i8"][:rows] if db is not None else None,
                        out1_scale=db["qr_sc"][:rows] if db is not None else None,
                        cos_i16=cos_s,
                        sin_i16=sin_s,
                        rope_dim=rd,
                        kv_norm_w=lw.kv_norm_w,
                        dst_slots=slot_t,
                        out2_fp4=lw.window_kv_nvfp4.fp4 if is_m1_ring_inplace else None,
                        out2_sf=lw.window_kv_nvfp4.sf if is_m1_ring_inplace else None,
                        out2_gscale=lw.window_kv_nvfp4.gs if is_m1_ring_inplace else None,
                    )
                    qr_i8, qr_sc = res1
                    if not is_m1_ring_inplace:
                        n_fp4_fused = res2[0].view(bsz, seqlen, cfg.head_dim // 2)
                        n_sf_fused = res2[1].view(bsz, seqlen, cfg.head_dim // 16)
                        n_gs_fused = res2[2].view(bsz, seqlen)
                    kv_already_packed = True
                else:
                    res1, res2 = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=awm,
                        out_mode1=awm,
                        out_mode2=awm,
                        a=x_2d,
                        a_scale=x_sc_2d,
                        w1_fp8=lw.wq_a_w,
                        w1_scale=lw.wq_a_s,
                        w2_fp8=lw.wkv_w,
                        w2_scale=lw.wkv_s,
                        epilogue1="none",
                        epilogue2="none",
                        prng_seed=ks._next_seed(),
                        workspace=ks.workspace,
                        out1=db["qr_i8"][:rows] if db is not None else None,
                        out1_scale=db["qr_sc"][:rows] if db is not None else None,
                        out2=db["kv_raw_i8"][:rows] if db is not None else None,
                        out2_scale=db["kv_raw_sc"][:rows] if db is not None else None,
                    )
                    qr_i8, qr_sc = res1
                    kv_raw_i8, kv_raw_sc = res2
            else:
                qr_i8, qr_sc = ks.mxfp8_attn_gemm(
                    x_2d,
                    x_sc_2d,
                    lw.wq_a_w,
                    lw.wq_a_s,
                    out=db["qr_i8"][:rows] if db is not None else None,
                    out_scale=db["qr_sc"][:rows] if db is not None else None,
                )
                if ks.fused_wkv_kvnorm is not None:
                    res_kv = run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=ks.attn_wire_mode,
                        out_mode=ks.attn_wire_mode,
                        a=x_2d,
                        a_scale=x_sc_2d,
                        w_fp8=lw.wkv_w,
                        w_scale=lw.wkv_s,
                        epilogue="kv_norm_rope_nvfp4",
                        head_dim=cfg.head_dim,
                        cos_i16=cos_s,
                        sin_i16=sin_s,
                        rope_dim=rd,
                        kv_norm_w=lw.kv_norm_w,
                        dst_slots=slot_t,
                        out_fp4=lw.window_kv_nvfp4.fp4 if is_m1_ring_inplace else None,
                        out_sf=lw.window_kv_nvfp4.sf if is_m1_ring_inplace else None,
                        out_gscale=lw.window_kv_nvfp4.gs if is_m1_ring_inplace else None,
                        prng_seed=ks._next_seed(),
                        workspace=ks.workspace,
                    )
                    if not is_m1_ring_inplace:
                        n_fp4_fused = res_kv[0].view(bsz, seqlen, cfg.head_dim // 2)
                        n_sf_fused = res_kv[1].view(bsz, seqlen, cfg.head_dim // 16)
                        n_gs_fused = res_kv[2].view(bsz, seqlen)
                    kv_already_packed = True
                else:
                    kv_raw_i8, kv_raw_sc = ks.mxfp8_attn_gemm(
                        x_2d,
                        x_sc_2d,
                        lw.wkv_w,
                        lw.wkv_s,
                        out=db["kv_raw_i8"][:rows] if db is not None else None,
                        out_scale=db["kv_raw_sc"][:rows] if db is not None else None,
                    )

            if attn_b64 and ks.swar_rmsnorm_q_blk64 is not None:
                qr_i8, qr_sc = run_sm120_swar_rmsnorm_blk64(
                    qr_i8,
                    qr_sc,
                    lw.q_norm_w,
                    eps=cfg.norm_eps,
                    act_mode="blk64_i8",
                    out_mode="blk64_i8",
                    prng_seed=ks._next_seed(),
                    out_i8=db["qr_norm_i8"][:rows] if db is not None else None,
                    out_sc=db["qr_norm_sc"][:rows] if db is not None else None,
                    compiled=ks.swar_rmsnorm_q_blk64,
                )
            else:
                qr_i8, qr_sc = ks.rmsnorm_i8(
                    ks.swar_rmsnorm_q_i8,
                    qr_i8,
                    qr_sc,
                    lw.q_norm_w,
                    cfg.q_lora_rank,
                    out_q=db["qr_norm_i8"][:rows] if db is not None else None,
                    out_sc=db["qr_norm_sc"][:rows] if db is not None else None,
                )

            topk_idxs = self._step_win_topk_by_dev.get(lw.device)
            if topk_idxs is None:
                if is_m1_ring_inplace:
                    if start_pos < win:
                        topk_idxs = self._win_ring_buf[lw.device][:, :, : start_pos + 1]
                    else:
                        oldest = (start_pos % win) + 1
                        topk_idxs = self._win_ring_buf[lw.device][:, :, oldest : oldest + win]
                else:
                    topk_idxs = _get_window_topk_idxs(win, bsz, seqlen, start_pos, lw.device)
                self._step_win_topk_by_dev[lw.device] = topk_idxs

            n_fp4_new: torch.Tensor | None = None
            n_sf_new: torch.Tensor | None = None
            n_gs_new: torch.Tensor | None = None
            win_in_kv_cat = False
            win_len = win
            if is_m1_ring_inplace:
                if not kv_already_packed:
                    assert kv_raw_i8 is not None and kv_raw_sc is not None and slot_t is not None
                    run_sm120_kv_norm_rope_nvfp4(
                        kv_raw_i8.view(1, 1, cfg.head_dim),
                        kv_raw_sc.view(1, 1, cfg.head_dim // 64) if attn_b64 else kv_raw_sc.view(1, 1),
                        lw.kv_norm_w,
                        cos_s,
                        sin_s,
                        eps=cfg.norm_eps,
                        act_mode="blk64_i8" if attn_b64 else "i8",
                        rope_dim=rd,
                        dst_slots=slot_t,
                        out_fp4=lw.window_kv_nvfp4.fp4,
                        out_sf=lw.window_kv_nvfp4.sf,
                        out_gscale=lw.window_kv_nvfp4.gs,
                        compiled=ks.kv_norm_rope_nvfp4_blk64 if (attn_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4,
                    )
                win_fp4 = lw.window_kv_nvfp4.fp4[:1]
                win_sf = lw.window_kv_nvfp4.sf[:1]
                win_gs = lw.window_kv_nvfp4.gs[:1]
                win_len = win
                if lw.tp2_peer is not None and lw.tp2_peer.window_kv_nvfp4 is not None:
                    lw.tp2_peer.window_kv_nvfp4.fp4[:1, slot_m1].copy_(lw.window_kv_nvfp4.fp4[:1, slot_m1], non_blocking=True)
                    lw.tp2_peer.window_kv_nvfp4.sf[:1, slot_m1].copy_(lw.window_kv_nvfp4.sf[:1, slot_m1], non_blocking=True)
                    lw.tp2_peer.window_kv_nvfp4.gs[:1, slot_m1].copy_(lw.window_kv_nvfp4.gs[:1, slot_m1], non_blocking=True)
            else:
                if kv_already_packed:
                    assert n_fp4_fused is not None and n_sf_fused is not None and n_gs_fused is not None
                    n_fp4, n_sf, n_gs = n_fp4_fused, n_sf_fused, n_gs_fused
                else:
                    assert kv_raw_i8 is not None and kv_raw_sc is not None
                    n_fp4, n_sf, n_gs = run_sm120_kv_norm_rope_nvfp4(
                        kv_raw_i8.view(bsz, seqlen, cfg.head_dim),
                        kv_raw_sc.view(bsz, seqlen, cfg.head_dim // 64) if attn_b64 else kv_raw_sc.view(bsz, seqlen),
                        lw.kv_norm_w,
                        cos_s,
                        sin_s,
                        eps=cfg.norm_eps,
                        act_mode="blk64_i8" if attn_b64 else "i8",
                        rope_dim=rd,
                        compiled=ks.kv_norm_rope_nvfp4_blk64 if (attn_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4,
                    )
                if start_pos == 0:
                    if seqlen <= win:
                        lw.window_kv_nvfp4.fp4[:bsz, :seqlen].copy_(n_fp4)
                        lw.window_kv_nvfp4.sf[:bsz, :seqlen].copy_(n_sf)
                        lw.window_kv_nvfp4.gs[:bsz, :seqlen].copy_(n_gs)
                        if lw.tp2_peer is not None and lw.tp2_peer.window_kv_nvfp4 is not None:
                            lw.tp2_peer.window_kv_nvfp4.fp4[:bsz, :seqlen].copy_(n_fp4, non_blocking=True)
                            lw.tp2_peer.window_kv_nvfp4.sf[:bsz, :seqlen].copy_(n_sf, non_blocking=True)
                            lw.tp2_peer.window_kv_nvfp4.gs[:bsz, :seqlen].copy_(n_gs, non_blocking=True)
                    else:
                        cutoff = seqlen % win
                        for dst_kv in (lw.window_kv_nvfp4, lw.tp2_peer.window_kv_nvfp4 if lw.tp2_peer else None):
                            if dst_kv is None:
                                continue
                            nb = dst_kv.fp4.device != lw.device
                            a_fp4, b_fp4 = n_fp4[:, -win:].split([win - cutoff, cutoff], dim=1)
                            a_sf, b_sf = n_sf[:, -win:].split([win - cutoff, cutoff], dim=1)
                            a_gs, b_gs = n_gs[:, -win:].split([win - cutoff, cutoff], dim=1)
                            dst_kv.fp4[:bsz, cutoff:win].copy_(a_fp4, non_blocking=nb)
                            dst_kv.fp4[:bsz, :cutoff].copy_(b_fp4, non_blocking=nb)
                            dst_kv.sf[:bsz, cutoff:win].copy_(a_sf, non_blocking=nb)
                            dst_kv.sf[:bsz, :cutoff].copy_(b_sf, non_blocking=nb)
                            dst_kv.gs[:bsz, cutoff:win].copy_(a_gs, non_blocking=nb)
                            dst_kv.gs[:bsz, :cutoff].copy_(b_gs, non_blocking=nb)
                    win_fp4, win_sf, win_gs = n_fp4, n_sf, n_gs
                    win_len = seqlen
                else:
                    # Decode verify (M > 1): build [old_ring, n_fp4] into pre-allocated kv_cat (0 alloc) + vectorized slice update!
                    win_len = win + seqlen
                    n_fp4_new, n_sf_new, n_gs_new = n_fp4, n_sf, n_gs
                    if db is not None and win_len <= int(db["kv_cat_fp4"].size(1)):
                        db["kv_cat_fp4"][:1, :win].copy_(lw.window_kv_nvfp4.fp4[:1])
                        db["kv_cat_fp4"][:1, win:win_len].copy_(n_fp4)
                        db["kv_cat_sf"][:1, :win].copy_(lw.window_kv_nvfp4.sf[:1])
                        db["kv_cat_sf"][:1, win:win_len].copy_(n_sf)
                        db["kv_cat_gs"][:1, :win].copy_(lw.window_kv_nvfp4.gs[:1])
                        db["kv_cat_gs"][:1, win:win_len].copy_(n_gs)
                        win_fp4 = db["kv_cat_fp4"][:1, :win_len]
                        win_sf = db["kv_cat_sf"][:1, :win_len]
                        win_gs = db["kv_cat_gs"][:1, :win_len]
                        win_in_kv_cat = True
                    else:
                        win_fp4 = torch.cat([lw.window_kv_nvfp4.fp4[:bsz], n_fp4], dim=1)
                        win_sf = torch.cat([lw.window_kv_nvfp4.sf[:bsz], n_sf], dim=1)
                        win_gs = torch.cat([lw.window_kv_nvfp4.gs[:bsz], n_gs], dim=1)
                    s0 = start_pos % win
                    if s0 + seqlen <= win:
                        lw.window_kv_nvfp4.fp4[:bsz, s0 : s0 + seqlen].copy_(n_fp4)
                        lw.window_kv_nvfp4.sf[:bsz, s0 : s0 + seqlen].copy_(n_sf)
                        lw.window_kv_nvfp4.gs[:bsz, s0 : s0 + seqlen].copy_(n_gs)
                    else:
                        n1 = win - s0
                        n2 = seqlen - n1
                        lw.window_kv_nvfp4.fp4[:bsz, s0:win].copy_(n_fp4[:, :n1])
                        lw.window_kv_nvfp4.fp4[:bsz, :n2].copy_(n_fp4[:, n1:])
                        lw.window_kv_nvfp4.sf[:bsz, s0:win].copy_(n_sf[:, :n1])
                        lw.window_kv_nvfp4.sf[:bsz, :n2].copy_(n_sf[:, n1:])
                        lw.window_kv_nvfp4.gs[:bsz, s0:win].copy_(n_gs[:, :n1])
                        lw.window_kv_nvfp4.gs[:bsz, :n2].copy_(n_gs[:, n1:])

            # 2. Optional compressed KV & sparse indexer (100% compiled INT8, ZERO BF16!)
            compress_len = 0
            if lw.compress_ratio > 0:
                ratio = lw.compress_ratio
                compress_len = end_pos // ratio
                offset = win_len
                latent_info: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
                if lw.is_kv_source:
                    latent_info = self._run_compressor_i8(lw, x_i8, x_sc, start_pos)
                    assert lw.compress_kv_nvfp4 is not None
                    self._shared_attn.compress_kv_nvfp4 = lw.compress_kv_nvfp4
                    self._shared_attn.compress_kv_nvfp4_by_dev.clear()
                    self._shared_attn.compress_kv_nvfp4_by_dev[lw.device] = lw.compress_kv_nvfp4
                    if lw.tp2_peer is not None and lw.tp2_peer.compress_kv_nvfp4 is not None:
                        self._shared_attn.compress_kv_nvfp4_by_dev[lw.tp2_peer.device] = lw.tp2_peer.compress_kv_nvfp4

                if lw.is_index_source:
                    if compress_len == 0:
                        compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=lw.device)
                        if lw.indexer is not None and lw.indexer.is_candidate_source:
                            self._shared_attn.candidates_u8 = None
                    else:
                        assert lw.indexer is not None
                        compress_idxs = self._run_indexer_i8(lw, lw.indexer, x_i8, x_sc, qr_i8, qr_sc, latent_info, start_pos, offset)
                    self._shared_attn.topk_idxs = compress_idxs
                else:
                    assert self._shared_attn.topk_idxs is not None
                    compress_idxs = self._shared_attn.topk_idxs
                    if compress_idxs.device != lw.device:
                        self._sync_dev_to_dev(compress_idxs.device, lw.device)
                        compress_idxs = compress_idxs.to(device=lw.device, non_blocking=True)
                        self._shared_attn.topk_idxs = compress_idxs

                if compress_len == 0:
                    kv_fp4_cat, kv_sf_cat, kv_gs_cat = win_fp4, win_sf, win_gs
                else:
                    comp_nv = self._shared_attn.compress_kv_nvfp4_by_dev.get(lw.device)
                    if comp_nv is None:
                        assert self._shared_attn.compress_kv_nvfp4 is not None
                        src_nv = self._shared_attn.compress_kv_nvfp4
                        self._sync_dev_to_dev(src_nv.fp4.device, lw.device)
                        comp_nv = src_nv.to_device(lw.device)
                        self._shared_attn.compress_kv_nvfp4_by_dev[lw.device] = comp_nv
                    c_fp4_s = comp_nv.fp4[:bsz, :compress_len]
                    c_sf_s = comp_nv.sf[:bsz, :compress_len]
                    c_gs_s = comp_nv.gs[:bsz, :compress_len]
                    tot_kv = win_len + compress_len
                    n_wtk = int(topk_idxs.size(-1))
                    n_ctk = int(compress_idxs.size(-1))
                    tot_tk = n_wtk + n_ctk
                    if db is not None and tot_kv <= int(db["kv_cat_fp4"].size(1)) and tot_tk <= int(db["topk_cat"].size(-1)):
                        if not win_in_kv_cat:
                            db["kv_cat_fp4"][:1, :win_len].copy_(win_fp4)
                            db["kv_cat_sf"][:1, :win_len].copy_(win_sf)
                            db["kv_cat_gs"][:1, :win_len].copy_(win_gs)
                        db["kv_cat_fp4"][:1, win_len:tot_kv].copy_(c_fp4_s)
                        db["kv_cat_sf"][:1, win_len:tot_kv].copy_(c_sf_s)
                        db["kv_cat_gs"][:1, win_len:tot_kv].copy_(c_gs_s)
                        kv_fp4_cat = db["kv_cat_fp4"][:1, :tot_kv]
                        kv_sf_cat = db["kv_cat_sf"][:1, :tot_kv]
                        kv_gs_cat = db["kv_cat_gs"][:1, :tot_kv]
                        db["topk_cat"][:1, :seqlen, :n_wtk].copy_(topk_idxs)
                        db["topk_cat"][:1, :seqlen, n_wtk:tot_tk].copy_(compress_idxs)
                        topk_idxs = db["topk_cat"][:1, :seqlen, :tot_tk]
                    else:
                        kv_fp4_cat = torch.cat([win_fp4, c_fp4_s], dim=1)
                        kv_sf_cat = torch.cat([win_sf, c_sf_s], dim=1)
                        kv_gs_cat = torch.cat([win_gs, c_gs_s], dim=1)
                        topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
            else:
                kv_fp4_cat, kv_sf_cat, kv_gs_cat = win_fp4, win_sf, win_gs

            # 3. Optional TP=2 parallel attention across ws-2 cuda:0 & cuda:1 (enabled via --tp2-attn).
            if lw.tp2_peer is not None and lw.tp2_peer.wq_b_w is not None:
                peer = lw.tp2_peer
                assert (
                    peer.wq_b_s is not None
                    and peer.attn_sink is not None
                    and peer.wo_a_w is not None
                    and peer.wo_a_s is not None
                    and peer.wo_b_w is not None
                    and peer.wo_b_s is not None
                    and peer.window_kv_nvfp4 is not None
                    and peer.cos_i16 is not None
                    and peer.sin_i16 is not None
                )
                peer_dev = peer.device
                ks_peer = self.kernels[peer_dev]
                assert ks_peer.q_rope_512 is not None and ks_peer.nvfp4_sparse_attn_i8 is not None
                own_stream = torch.cuda.current_stream(lw.device)
                peer_stream = self._peer_streams[peer_dev]
                ev_in = self._ev_in_ready[lw.device]
                ev_done = self._ev_peer_done[peer_dev]
                ev_in.record(own_stream)

                half_h = cfg.n_heads // 2
                half_g = cfg.o_groups // 2
                pdb = self._dec_bufs[peer_dev] if use_dec else None
                pp2p = self._m1_peer_p2p[peer_dev]

                # Launch peer GPU half asynchronously (zero stream.synchronize(), zero full-KV P2P copy!)
                with torch.cuda.device(peer_dev), torch.cuda.stream(peer_stream):
                    peer_stream.wait_event(ev_in)
                    if use_dec:
                        p_qr_i8 = pp2p["qr_i8"][:rows]
                        p_qr_sc = pp2p["qr_sc"][:rows]
                        p_qr_i8.copy_(qr_i8, non_blocking=True)
                        p_qr_sc.copy_(qr_sc, non_blocking=True)
                    else:
                        p_qr_i8 = qr_i8.to(device=peer_dev, non_blocking=True)
                        p_qr_sc = qr_sc.to(device=peer_dev, non_blocking=True)

                    if lw.compress_ratio == 0 and start_pos > 0 and seqlen == 1 and bsz == 1:
                        if start_pos < win:
                            p_topk = self._win_ring_buf[peer_dev][:, :, : start_pos + 1]
                        else:
                            oldest = (start_pos % win) + 1
                            p_topk = self._win_ring_buf[peer_dev][:, :, oldest : oldest + win]
                    elif use_dec and int(topk_idxs.size(-1)) <= int(pp2p["topk"].size(-1)):
                        p_topk = pp2p["topk"][:1, :seqlen, : int(topk_idxs.size(-1))]
                        p_topk.copy_(topk_idxs, non_blocking=True)
                    else:
                        p_topk = topk_idxs.to(device=peer_dev, non_blocking=True)

                    if start_pos > 0 and bsz == 1 and pdb is not None:
                        if seqlen == 1:
                            p_win_fp4 = peer.window_kv_nvfp4.fp4[:1]
                            p_win_sf = peer.window_kv_nvfp4.sf[:1]
                            p_win_gs = peer.window_kv_nvfp4.gs[:1]
                            p_wlen = win
                            p_in_cat = False
                        else:
                            # Copy ONLY tiny new n_fp4/n_sf/n_gs (1.5 KB for M=6!) over PCIe, then update peer ring!
                            assert n_fp4_new is not None and n_sf_new is not None and n_gs_new is not None
                            pn_fp4 = pp2p["n_fp4"][:1, :seqlen]
                            pn_sf = pp2p["n_sf"][:1, :seqlen]
                            pn_gs = pp2p["n_gs"][:1, :seqlen]
                            pn_fp4.copy_(n_fp4_new, non_blocking=True)
                            pn_sf.copy_(n_sf_new, non_blocking=True)
                            pn_gs.copy_(n_gs_new, non_blocking=True)
                            p_wlen = win + seqlen
                            pdb["kv_cat_fp4"][:1, :win].copy_(peer.window_kv_nvfp4.fp4[:1])
                            pdb["kv_cat_fp4"][:1, win:p_wlen].copy_(pn_fp4)
                            pdb["kv_cat_sf"][:1, :win].copy_(peer.window_kv_nvfp4.sf[:1])
                            pdb["kv_cat_sf"][:1, win:p_wlen].copy_(pn_sf)
                            pdb["kv_cat_gs"][:1, :win].copy_(peer.window_kv_nvfp4.gs[:1])
                            pdb["kv_cat_gs"][:1, win:p_wlen].copy_(pn_gs)
                            s0 = start_pos % win
                            if s0 + seqlen <= win:
                                peer.window_kv_nvfp4.fp4[:1, s0 : s0 + seqlen].copy_(pn_fp4)
                                peer.window_kv_nvfp4.sf[:1, s0 : s0 + seqlen].copy_(pn_sf)
                                peer.window_kv_nvfp4.gs[:1, s0 : s0 + seqlen].copy_(pn_gs)
                            else:
                                n1 = win - s0
                                n2 = seqlen - n1
                                peer.window_kv_nvfp4.fp4[:1, s0:win].copy_(pn_fp4[:, :n1])
                                peer.window_kv_nvfp4.fp4[:1, :n2].copy_(pn_fp4[:, n1:])
                                peer.window_kv_nvfp4.sf[:1, s0:win].copy_(pn_sf[:, :n1])
                                peer.window_kv_nvfp4.sf[:1, :n2].copy_(pn_sf[:, n1:])
                                peer.window_kv_nvfp4.gs[:1, s0:win].copy_(pn_gs[:, :n1])
                                peer.window_kv_nvfp4.gs[:1, :n2].copy_(pn_gs[:, n1:])
                            p_win_fp4 = pdb["kv_cat_fp4"][:1, :p_wlen]
                            p_win_sf = pdb["kv_cat_sf"][:1, :p_wlen]
                            p_win_gs = pdb["kv_cat_gs"][:1, :p_wlen]
                            p_in_cat = True
                        if compress_len > 0:
                            comp_p = self._shared_attn.compress_kv_nvfp4_by_dev.get(peer_dev)
                            if comp_p is None:
                                assert self._shared_attn.compress_kv_nvfp4 is not None
                                comp_p = self._shared_attn.compress_kv_nvfp4.to_device(peer_dev)
                                self._shared_attn.compress_kv_nvfp4_by_dev[peer_dev] = comp_p
                            p_tot = p_wlen + compress_len
                            if not p_in_cat:
                                pdb["kv_cat_fp4"][:1, :p_wlen].copy_(p_win_fp4)
                                pdb["kv_cat_sf"][:1, :p_wlen].copy_(p_win_sf)
                                pdb["kv_cat_gs"][:1, :p_wlen].copy_(p_win_gs)
                            pdb["kv_cat_fp4"][:1, p_wlen:p_tot].copy_(comp_p.fp4[:1, :compress_len])
                            pdb["kv_cat_sf"][:1, p_wlen:p_tot].copy_(comp_p.sf[:1, :compress_len])
                            pdb["kv_cat_gs"][:1, p_wlen:p_tot].copy_(comp_p.gs[:1, :compress_len])
                            p_kv_fp4 = pdb["kv_cat_fp4"][:1, :p_tot]
                            p_kv_sf = pdb["kv_cat_sf"][:1, :p_tot]
                            p_kv_gs = pdb["kv_cat_gs"][:1, :p_tot]
                        else:
                            p_kv_fp4, p_kv_sf, p_kv_gs = p_win_fp4, p_win_sf, p_win_gs
                    else:
                        if start_pos > 0 and n_fp4_new is not None and n_sf_new is not None and n_gs_new is not None:
                            s0 = start_pos % win
                            if s0 + seqlen <= win:
                                peer.window_kv_nvfp4.fp4[:bsz, s0 : s0 + seqlen].copy_(n_fp4_new, non_blocking=True)
                                peer.window_kv_nvfp4.sf[:bsz, s0 : s0 + seqlen].copy_(n_sf_new, non_blocking=True)
                                peer.window_kv_nvfp4.gs[:bsz, s0 : s0 + seqlen].copy_(n_gs_new, non_blocking=True)
                            else:
                                n1 = win - s0
                                n2 = seqlen - n1
                                peer.window_kv_nvfp4.fp4[:bsz, s0:win].copy_(n_fp4_new[:, :n1], non_blocking=True)
                                peer.window_kv_nvfp4.fp4[:bsz, :n2].copy_(n_fp4_new[:, n1:], non_blocking=True)
                                peer.window_kv_nvfp4.sf[:bsz, s0:win].copy_(n_sf_new[:, :n1], non_blocking=True)
                                peer.window_kv_nvfp4.sf[:bsz, :n2].copy_(n_sf_new[:, n1:], non_blocking=True)
                                peer.window_kv_nvfp4.gs[:bsz, s0:win].copy_(n_gs_new[:, :n1], non_blocking=True)
                                peer.window_kv_nvfp4.gs[:bsz, :n2].copy_(n_gs_new[:, n1:], non_blocking=True)
                        p_kv_fp4 = kv_fp4_cat.to(device=peer_dev, non_blocking=True)
                        p_kv_sf = kv_sf_cat.to(device=peer_dev, non_blocking=True)
                        p_kv_gs = kv_gs_cat.to(device=peer_dev, non_blocking=True)

                    p_cos_s = peer.cos_i16[start_pos:end_pos]
                    p_sin_s = peer.sin_i16[start_pos:end_pos]
                    if ks_peer.fused_wq_b_qrope is not None:
                        pq_i8, pq_sc = run_sm120_mxfp8_gemm(
                            ks_peer.fused_wq_b_qrope,
                            act_mode=ks_peer.attn_wire_mode,
                            out_mode="i8",
                            a=p_qr_i8,
                            a_scale=p_qr_sc,
                            w_fp8=peer.wq_b_w,
                            w_scale=peer.wq_b_s,
                            epilogue="q14_rope",
                            head_dim=cfg.head_dim,
                            cos_i16=p_cos_s,
                            sin_i16=p_sin_s,
                            rope_dim=rd,
                            prng_seed=ks_peer._next_seed(),
                            workspace=ks_peer.workspace,
                            out=pdb["q_rope_i8"][:1, :seqlen].view(rows, half_h * cfg.head_dim) if pdb is not None else None,
                            out_scale=pdb["q_rope_sc"][:1, :seqlen].view(rows, half_h) if pdb is not None else None,
                        )
                        pq_i8 = pq_i8.view(bsz, seqlen, half_h, cfg.head_dim)
                        pq_sc = pq_sc.view(bsz, seqlen, half_h)
                    else:
                        pq_i8, pq_sc = ks_peer.mxfp8_attn_gemm(
                            p_qr_i8,
                            p_qr_sc,
                            peer.wq_b_w,
                            peer.wq_b_s,
                            out=pdb["q_i8"][:rows] if pdb is not None else None,
                            out_scale=pdb["q_sc"][:rows] if pdb is not None else None,
                        )
                        pq_i8, pq_sc = run_sm120_q_rope_i8(
                            pq_i8.view(bsz, seqlen, half_h, cfg.head_dim),
                            pq_sc.view(bsz, seqlen, half_h, cfg.head_dim // 64) if attn_b64 else pq_sc.view(bsz, seqlen),
                            p_cos_s,
                            p_sin_s,
                            rope_dim=rd,
                            act_mode="blk64_i8" if attn_b64 else "i8",
                            prng_seed=ks_peer._next_seed(),
                            out_i8=pdb["q_rope_i8"][:1, :seqlen] if pdb is not None else None,
                            out_sc=pdb["q_rope_sc"][:1, :seqlen] if pdb is not None else None,
                            compiled=ks_peer.q_rope_512_blk64 if (attn_b64 and ks_peer.q_rope_512_blk64 is not None) else ks_peer.q_rope_512,
                        )
                    ptmp_f32, ptmp_amax, ptmp_done = ks_peer.ensure_sa_workspace(rows, half_h * cfg.head_dim)
                    po_attn_i8, po_attn_sc = run_sm120_nvfp4_sparse_attn_i8(
                        pq_i8,
                        pq_sc,
                        p_kv_fp4,
                        p_kv_sf,
                        p_kv_gs,
                        peer.attn_sink,
                        p_topk,
                        cos_i16=p_cos_s,
                        sin_i16=p_sin_s,
                        rope_dim=rd,
                        softmax_scale=cfg.head_dim ** -0.5,
                        prng_seed=ks_peer._next_seed(),
                        out_i8=pdb["attn_o_i8"][:1, :seqlen] if pdb is not None else None,
                        out_sc=pdb["attn_o_sc"][:1, :seqlen] if pdb is not None else None,
                        tmp_f32=ptmp_f32,
                        tmp_amax_u32=ptmp_amax,
                        tmp_done=ptmp_done,
                        compiled=ks_peer.nvfp4_sparse_attn_i8,
                    )
                    po_i8, po_sc = ks_peer.mxfp8_wo_a_grouped_i8(
                        po_attn_i8,
                        po_attn_sc,
                        peer.wo_a_w,
                        peer.wo_a_s,
                        groups=half_g,
                        out=pdb["wo_a_i8"][:rows] if pdb is not None else None,
                        out_scale=pdb["wo_a_sc"][:rows] if pdb is not None else None,
                    )
                    py_i8, py_sc = ks_peer.mxfp8_attn_gemm(
                        po_i8,
                        po_sc,
                        peer.wo_b_w,
                        peer.wo_b_s,
                        out=pdb["wo_b_i8"][:rows] if pdb is not None else None,
                        out_scale=pdb["wo_b_sc"][:rows] if pdb is not None else None,
                    )
                    ev_done.record(peer_stream)

                # Owner GPU half runs simultaneously on own_stream!
                if ks.fused_wq_b_qrope is not None:
                    q_i8, q_sc = run_sm120_mxfp8_gemm(
                        ks.fused_wq_b_qrope,
                        act_mode=ks.attn_wire_mode,
                        out_mode="i8",
                        a=qr_i8,
                        a_scale=qr_sc,
                        w_fp8=lw.wq_b_w,
                        w_scale=lw.wq_b_s,
                        epilogue="q14_rope",
                        head_dim=cfg.head_dim,
                        cos_i16=cos_s,
                        sin_i16=sin_s,
                        rope_dim=rd,
                        prng_seed=ks._next_seed(),
                        workspace=ks.workspace,
                        out=db["q_rope_i8"][:1, :seqlen].view(rows, half_h * cfg.head_dim) if db is not None else None,
                        out_scale=db["q_rope_sc"][:1, :seqlen].view(rows, half_h) if db is not None else None,
                    )
                    q_i8 = q_i8.view(bsz, seqlen, half_h, cfg.head_dim)
                    q_sc = q_sc.view(bsz, seqlen, half_h)
                else:
                    q_i8, q_sc = ks.mxfp8_attn_gemm(
                        qr_i8,
                        qr_sc,
                        lw.wq_b_w,
                        lw.wq_b_s,
                        out=db["q_i8"][:rows] if db is not None else None,
                        out_scale=db["q_sc"][:rows] if db is not None else None,
                    )
                    q_i8, q_sc = run_sm120_q_rope_i8(
                        q_i8.view(bsz, seqlen, half_h, cfg.head_dim),
                        q_sc.view(bsz, seqlen, half_h, cfg.head_dim // 64) if attn_b64 else q_sc.view(bsz, seqlen),
                        cos_s,
                        sin_s,
                        rope_dim=rd,
                        act_mode="blk64_i8" if attn_b64 else "i8",
                        prng_seed=ks._next_seed(),
                        out_i8=db["q_rope_i8"][:1, :seqlen] if db is not None else None,
                        out_sc=db["q_rope_sc"][:1, :seqlen] if db is not None else None,
                        compiled=ks.q_rope_512_blk64 if (attn_b64 and ks.q_rope_512_blk64 is not None) else ks.q_rope_512,
                    )
                tmp_f32, tmp_amax, tmp_done = ks.ensure_sa_workspace(rows, half_h * cfg.head_dim)
                attn_o_i8, attn_o_sc = run_sm120_nvfp4_sparse_attn_i8(
                    q_i8,
                    q_sc,
                    kv_fp4_cat,
                    kv_sf_cat,
                    kv_gs_cat,
                    lw.attn_sink,
                    topk_idxs,
                    cos_i16=cos_s,
                    sin_i16=sin_s,
                    rope_dim=rd,
                    softmax_scale=cfg.head_dim ** -0.5,
                    prng_seed=ks._next_seed(),
                    out_i8=db["attn_o_i8"][:1, :seqlen] if db is not None else None,
                    out_sc=db["attn_o_sc"][:1, :seqlen] if db is not None else None,
                    tmp_f32=tmp_f32,
                    tmp_amax_u32=tmp_amax,
                    tmp_done=tmp_done,
                    compiled=ks.nvfp4_sparse_attn_i8,
                )
                o_i8, o_sc = ks.mxfp8_wo_a_grouped_i8(
                    attn_o_i8,
                    attn_o_sc,
                    lw.wo_a_w,
                    lw.wo_a_s,
                    groups=half_g,
                    out=db["wo_a_i8"][:rows] if db is not None else None,
                    out_scale=db["wo_a_sc"][:rows] if db is not None else None,
                )
                own_y_i8, own_y_sc = ks.mxfp8_attn_gemm(
                    o_i8,
                    o_sc,
                    lw.wo_b_w,
                    lw.wo_b_s,
                    out=db["wo_b_i8"][:rows] if db is not None else None,
                    out_scale=db["wo_b_sc"][:rows] if db is not None else None,
                )

                # Event-sync peer partial + P2P copy + SWAR add (ZERO stream.synchronize()!)
                own_stream.wait_event(ev_done)
                if use_dec:
                    py_on_own_i8 = self._m1_peer_p2p[lw.device]["y_attn_i8"][:rows]
                    py_on_own_sc = self._m1_peer_p2p[lw.device]["y_attn_sc"][:rows]
                    py_on_own_i8.copy_(py_i8, non_blocking=True)
                    py_on_own_sc.copy_(py_sc, non_blocking=True)
                else:
                    py_on_own_i8 = py_i8.to(device=lw.device, non_blocking=True)
                    py_on_own_sc = py_sc.to(device=lw.device, non_blocking=True)
                if attn_b64 and ks.swar_weighted_sum_blk64 is not None:
                    own_y_i8, own_y_sc = run_sm120_swar_weighted_sum_k_blk64_i8(
                        torch.stack([own_y_i8, py_on_own_i8], dim=1),
                        torch.stack([own_y_sc, py_on_own_sc], dim=1),
                        act_mode="blk64_i8",
                        out_mode="blk64_i8",
                        prng_seed=ks._next_seed(),
                        max_k=8,
                        compiled=ks.swar_weighted_sum_blk64,
                    )
                else:
                    ks.residual_add_i8(own_y_i8, own_y_sc, py_on_own_i8, py_on_own_sc, inplace=True)
                return own_y_i8, own_y_sc

            # Non-TP2 single-GPU attention path (Pass #1 blk64_i8 + Pass #3 fused wq_b+q14_rope & wo_b+hc_post_blk64!)
            if ks.fused_wq_b_qrope is not None:
                q_i8, q_sc = run_sm120_mxfp8_gemm(
                    ks.fused_wq_b_qrope,
                    act_mode=ks.attn_wire_mode,
                    out_mode="i8",
                    a=qr_i8,
                    a_scale=qr_sc,
                    w_fp8=lw.wq_b_w,
                    w_scale=lw.wq_b_s,
                    epilogue="q14_rope",
                    head_dim=cfg.head_dim,
                    cos_i16=cos_s,
                    sin_i16=sin_s,
                    rope_dim=rd,
                    prng_seed=ks._next_seed(),
                    workspace=ks.workspace,
                    out=db["q_rope_i8"][:1, :seqlen].view(rows, cfg.n_heads * cfg.head_dim) if db is not None else None,
                    out_scale=db["q_rope_sc"][:1, :seqlen].view(rows, cfg.n_heads) if db is not None else None,
                )
                q_i8 = q_i8.view(bsz, seqlen, cfg.n_heads, cfg.head_dim)
                q_sc = q_sc.view(bsz, seqlen, cfg.n_heads)
            else:
                q_i8, q_sc = ks.mxfp8_attn_gemm(
                    qr_i8,
                    qr_sc,
                    lw.wq_b_w,
                    lw.wq_b_s,
                    out=db["q_i8"][:rows] if db is not None else None,
                    out_scale=db["q_sc"][:rows] if db is not None else None,
                )
                q_i8, q_sc = run_sm120_q_rope_i8(
                    q_i8.view(bsz, seqlen, cfg.n_heads, cfg.head_dim),
                    q_sc.view(bsz, seqlen, cfg.n_heads, cfg.head_dim // 64) if attn_b64 else q_sc.view(bsz, seqlen),
                    cos_s,
                    sin_s,
                    rope_dim=rd,
                    act_mode="blk64_i8" if attn_b64 else "i8",
                    prng_seed=ks._next_seed(),
                    out_i8=db["q_rope_i8"][:1, :seqlen] if db is not None else None,
                    out_sc=db["q_rope_sc"][:1, :seqlen] if db is not None else None,
                    compiled=ks.q_rope_512_blk64 if (attn_b64 and ks.q_rope_512_blk64 is not None) else ks.q_rope_512,
                )
            tmp_f32, tmp_amax, tmp_done = ks.ensure_sa_workspace(rows, cfg.n_heads * cfg.head_dim)
            attn_o_i8, attn_o_sc = run_sm120_nvfp4_sparse_attn_i8(
                q_i8,
                q_sc,
                kv_fp4_cat,
                kv_sf_cat,
                kv_gs_cat,
                lw.attn_sink,
                topk_idxs,
                cos_i16=cos_s,
                sin_i16=sin_s,
                rope_dim=rd,
                softmax_scale=cfg.head_dim ** -0.5,
                prng_seed=ks._next_seed(),
                out_i8=db["attn_o_i8"][:1, :seqlen] if db is not None else None,
                out_sc=db["attn_o_sc"][:1, :seqlen] if db is not None else None,
                tmp_f32=tmp_f32,
                tmp_amax_u32=tmp_amax,
                tmp_done=tmp_done,
                compiled=ks.nvfp4_sparse_attn_i8,
            )
            o_i8, o_sc = ks.mxfp8_wo_a_grouped_i8(
                attn_o_i8,
                attn_o_sc,
                lw.wo_a_w,
                lw.wo_a_s,
                groups=cfg.o_groups,
                out=db["wo_a_i8"][:rows] if db is not None else None,
                out_scale=db["wo_a_sc"][:rows] if db is not None else None,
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
                    act_mode=ks.attn_wire_mode,
                    out_mode=ks.attn_wire_mode,
                    a=o_i8,
                    a_scale=o_sc,
                    w_fp8=lw.wo_b_w,
                    w_scale=lw.wo_b_s,
                    epilogue="hc_post_blk64",
                    h_q=h_q,
                    h_s=h_s,
                    post=attn_post,
                    comb=attn_comb,
                    inplace=True,
                    prng_seed=ks._next_seed(),
                    workspace=ks.workspace,
                )
                return None, None
            return ks.mxfp8_attn_gemm(
                o_i8,
                o_sc,
                lw.wo_b_w,
                lw.wo_b_s,
                out=db["wo_b_i8"][:rows] if db is not None else None,
                out_scale=db["wo_b_sc"][:rows] if db is not None else None,
            )

    # -----------------------------------------------------------------------
    # Boundary #3 & #4: Overlapped EP=4 Grouped Indirect MoE (ZERO BF16, ZERO SYNC!)
    # -----------------------------------------------------------------------

    def _run_rank_moe_maybe_graph(
        self,
        lw: _LayerWeightsAndCache,
        rank: int,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        *,
        with_shared: bool,
        shared_from_peer: bool,
        compute_stream: torch.cuda.Stream,
        active_expert_ids_cpu: Sequence[int] | None = None,
        allow_cuda_graph: bool = True,
        workspace: Sm120WireGemmWorkspace | None = None,
        row_slice_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        ex = self.local_executors[rank]
        ks = self.kernels[ex.device]
        m_tok = int(x_i8.size(0))

        # Deterministic per-(layer, rank) shared/MoE seed guarantees 100% bit-exact parity between CG and non-CG!
        sh_seed = (0x3C6EF372 ^ ((lw.layer_id * 0x9E3779B9) & 0xFFFFFFFF) ^ (rank * 0x85EBCA6B)) & 0xFFFFFFFF

        # Per-layer M=1 CUDA Graph fast path when rank's 96 experts for this layer are 100% VRAM-resident!
        gkey = (lw.layer_id, rank)
        if allow_cuda_graph and self.use_cuda_graph and m_tok == 1 and row_slice_offset == 0 and ex.is_layer_vram_resident(lw.layer_id):
            rec = self._moe_graphs.get(gkey)
            if rec is None:
                with torch.cuda.device(ex.device):
                    cap_stream = torch.cuda.Stream(device=ex.device)
                    cap_stream.wait_stream(compute_stream)
                    with torch.cuda.stream(cap_stream):
                        sx = torch.empty_like(x_i8)
                        ssc = torch.empty_like(x_sc)
                        sidx = torch.empty_like(indices)
                        sw = torch.empty_like(weights)
                        sx.copy_(x_i8, non_blocking=True)
                        ssc.copy_(x_sc, non_blocking=True)
                        sidx.copy_(indices, non_blocking=True)
                        sw.copy_(weights, non_blocking=True)
                        # Warmup once on immutable cg_workspace before capture so pointers never resize!
                        if with_shared:
                            if shared_from_peer:
                                assert lw.tp2_peer is not None
                                sh_i8, sh_sc = ks.shared_expert_i8(
                                    sx, ssc, lw.tp2_peer.shared_w1_w, lw.tp2_peer.shared_w1_s,
                                    lw.tp2_peer.shared_w3_w, lw.tp2_peer.shared_w3_s,
                                    lw.tp2_peer.shared_w2_w, lw.tp2_peer.shared_w2_s,
                                    prng_seed=sh_seed, workspace=ks.cg_workspace,
                                )
                            else:
                                sh_i8, sh_sc = ks.shared_expert_i8(
                                    sx, ssc, lw.shared_w1_w, lw.shared_w1_s,
                                    lw.shared_w3_w, lw.shared_w3_s,
                                    lw.shared_w2_w, lw.shared_w2_s,
                                    prng_seed=sh_seed, workspace=ks.cg_workspace,
                                )
                        else:
                            sh_i8 = sh_sc = None
                        ex.run_grouped_i8(
                            lw.layer_id, sx, ssc, sidx, sw,
                            shared_i8=sh_i8, shared_scale=sh_sc,
                            allow_sync=False, compute_stream=cap_stream,
                            workspace=ks.cg_workspace,
                        )
                    cap_stream.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cap_stream):
                        if with_shared:
                            if shared_from_peer:
                                assert lw.tp2_peer is not None
                                sh_i8, sh_sc = ks.shared_expert_i8(
                                    sx, ssc, lw.tp2_peer.shared_w1_w, lw.tp2_peer.shared_w1_s,
                                    lw.tp2_peer.shared_w3_w, lw.tp2_peer.shared_w3_s,
                                    lw.tp2_peer.shared_w2_w, lw.tp2_peer.shared_w2_s,
                                    prng_seed=sh_seed, workspace=ks.cg_workspace,
                                )
                            else:
                                sh_i8, sh_sc = ks.shared_expert_i8(
                                    sx, ssc, lw.shared_w1_w, lw.shared_w1_s,
                                    lw.shared_w3_w, lw.shared_w3_s,
                                    lw.shared_w2_w, lw.shared_w2_s,
                                    prng_seed=sh_seed, workspace=ks.cg_workspace,
                                )
                        else:
                            sh_i8 = sh_sc = None
                        gy_i8, gy_sc, _hit, _mm = ex.run_grouped_i8(
                            lw.layer_id, sx, ssc, sidx, sw,
                            shared_i8=sh_i8, shared_scale=sh_sc,
                            allow_sync=False, compute_stream=cap_stream,
                            workspace=ks.cg_workspace,
                        )
                    compute_stream.wait_stream(cap_stream)
                    rec = _LayerMoeCudaGraph(
                        graph=g, x_i8=sx, x_sc=ssc, topk_indices=sidx, topk_weights=sw, y_i8=gy_i8, y_sc=gy_sc
                    )
                    self._moe_graphs[gkey] = rec

            with torch.cuda.device(ex.device), torch.cuda.stream(compute_stream):
                rec.x_i8.copy_(x_i8, non_blocking=True)
                rec.x_sc.copy_(x_sc, non_blocking=True)
                rec.topk_indices.copy_(indices, non_blocking=True)
                rec.topk_weights.copy_(weights, non_blocking=True)
                rec.graph.replay()
            self._cuda_graphs_replays += 1
            ex.layers_active += 1
            ex.tokens_routed += 1
            ex.expert_invocations += 1
            ex.zero_sync_layers += 1
            return rec.y_i8, rec.y_sc, 0.0

        with torch.cuda.device(ex.device), torch.cuda.stream(compute_stream):
            lo_r = int(row_slice_offset)
            hi_r = lo_r + m_tok
            db_r = self._dec_bufs.get(ex.device) if hi_r <= _DEC_SCRATCH_MAX_M else None
            ws_use = ks.workspace if workspace is None else workspace
            if with_shared:
                sh_mid_o = db_r["sh_mid_i8"][lo_r:hi_r] if db_r is not None else None
                sh_mid_s = db_r["sh_mid_sc"][lo_r:hi_r] if db_r is not None else None
                sh_out_o = db_r["sh_out_i8"][lo_r:hi_r] if db_r is not None else None
                sh_out_s = db_r["sh_out_sc"][lo_r:hi_r] if db_r is not None else None
                if shared_from_peer:
                    assert lw.tp2_peer is not None
                    sh_i8, sh_sc = ks.shared_expert_i8(
                        x_i8, x_sc, lw.tp2_peer.shared_w1_w, lw.tp2_peer.shared_w1_s,
                        lw.tp2_peer.shared_w3_w, lw.tp2_peer.shared_w3_s,
                        lw.tp2_peer.shared_w2_w, lw.tp2_peer.shared_w2_s,
                        mid_i8=sh_mid_o, mid_sc=sh_mid_s, out_i8=sh_out_o, out_sc=sh_out_s,
                        prng_seed=sh_seed, workspace=ws_use,
                    )
                else:
                    sh_i8, sh_sc = ks.shared_expert_i8(
                        x_i8, x_sc, lw.shared_w1_w, lw.shared_w1_s,
                        lw.shared_w3_w, lw.shared_w3_s,
                        lw.shared_w2_w, lw.shared_w2_s,
                        mid_i8=sh_mid_o, mid_sc=sh_mid_s, out_i8=sh_out_o, out_sc=sh_out_s,
                        prng_seed=sh_seed, workspace=ws_use,
                    )
            else:
                sh_i8 = sh_sc = None
            y_i8, y_sc, _hit, miss_ms = ex.run_grouped_i8(
                lw.layer_id,
                x_i8,
                x_sc,
                indices,
                weights,
                shared_i8=sh_i8,
                shared_scale=sh_sc,
                active_expert_ids_cpu=active_expert_ids_cpu,
                allow_sync=(active_expert_ids_cpu is None),
                compute_stream=compute_stream,
                workspace=ws_use,
                row_slice_offset=lo_r,
            )
            # Async DDR5->VRAM prefetch for next layer behind compute!
            nxt = lw.layer_id + 1
            if nxt < self.cfg.n_layers and not ex.is_layer_vram_resident(nxt):
                likely = ex.last_active_by_layer.get(nxt)
                if likely:
                    ex.cache.prefetch_layer_async(nxt, likely, allow_ssd=False)
            return y_i8, y_sc, miss_ms

    def _run_moe_ep4_i8(
        self,
        lw: _LayerWeightsAndCache,
        x_i8: torch.Tensor,  # [B, S, D] int8 (directly from hc_mix_pre_norm — zero duplicate ffn_norm!)
        x_sc: torch.Tensor,  # [B, S] float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.ep_transport is not None
        cfg = self.cfg
        rows = int(x_i8.size(0)) * int(x_i8.size(1))
        x_flat_i8 = x_i8.reshape(rows, cfg.dim)
        x_flat_sc = x_sc.reshape(rows)
        owner_dev = lw.device
        owner_rank = 0 if owner_dev == self.dev0 else 1
        peer_rank = 1 - owner_rank
        peer_dev = self.dev1 if owner_dev == self.dev0 else self.dev0
        ks_owner = self.kernels[owner_dev]
        assert ks_owner.moe_router_i8 is not None
        use_dec = rows <= _DEC_SCRATCH_MAX_M
        db_own = self._dec_bufs[owner_dev] if use_dec else None

        with torch.cuda.device(owner_dev):
            cur_stream = torch.cuda.current_stream(owner_dev)

            # 1. Compiled Boundary #4 INT8 MoE Router (0 I2F/F2I/BF16, zero alloc in decode!)
            ev_rt = self._profiler.start_gpu(owner_dev, cur_stream)
            indices, weights = run_sm120_moe_router_i8(
                x_flat_i8,
                x_flat_sc,
                lw.gate_w_i8,
                lw.gate_w_sc,
                bias=lw.gate_bias_f32,
                topk=cfg.n_activated_experts,
                score_func=cfg.score_func,  # type: ignore[arg-type]
                norm_topk_prob=cfg.norm_topk_prob,
                route_scale=cfg.route_scale,
                topk_indices=db_own["router_idx"][:rows] if db_own is not None else None,
                topk_weights=db_own["router_w"][:rows] if db_own is not None else None,
                compiled=ks_owner.moe_router_i8,
            )
            self._profiler.stop_gpu("router", ev_rt, owner_dev, cur_stream)

            # 2. Pass #6: Model-Agnostic Dual-Microbatch Comm-Overlap via plan_microbatch_comm_overlap + execute_dual_microbatch_plan!
            mb_plan = None
            if self.microbatch_overlap and rows >= 2:
                ep_st = self.ep_transport.stats()
                rtt_s = (ep_st.ep_rtt_min_ms * 1e-3) if ep_st.ep_rtt_min_ms > 0.0 else 200e-6
                link_bw_Bps = 2.5e9 if ep_st.dual_rail_enabled else 1.25e9
                payload_bpt = cfg.dim + 4 + cfg.n_activated_experts * 8
                mb_plan = plan_microbatch_comm_overlap(
                    rows,
                    rtt_s=rtt_s,
                    payload_bytes_per_tok=payload_bpt,
                    link_bw_Bps=link_bw_Bps,
                    t_remote_per_tok_s=15e-6,
                    t_local_base_s=180e-6,
                    t_local_per_tok_s=20e-6,
                )

            if mb_plan is not None and mb_plan.num_microbatches == 2:
                self._mb_dual_steps += 1
                self._mb_overlap_hidden_ms += float(mb_plan.overlap_hidden_ms)
                stream_a = self._mb_stream_a[owner_dev]
                stream_b = self._mb_stream_b[owner_dev]
                ev_rt_done = self._mb_ev_router[owner_dev]
                ev_rt_done.record(cur_stream)
                stream_a.wait_event(ev_rt_done)
                stream_b.wait_event(ev_rt_done)

                peer_has_shared = lw.tp2_peer is not None
                peer_all_vram = self.local_executors[peer_rank].is_layer_vram_resident(lw.layer_id)
                ks_peer = self.kernels[peer_dev]
                (lo_a, _hi_a) = mb_plan.slices[0]

                def _mb_dispatch_remote(lo: int, hi: int) -> Any:
                    st_now = torch.cuda.current_stream(owner_dev)
                    return self.ep_transport.dispatch_remote_async(  # type: ignore[union-attr]
                        lw.layer_id,
                        x_flat_i8[lo:hi].contiguous(),
                        x_flat_sc[lo:hi].contiguous(),
                        indices[lo:hi].contiguous(),
                        weights[lo:hi].contiguous(),
                        compute_stream=st_now,
                        target_device=owner_dev,
                    )

                def _mb_run_local(lo: int, hi: int) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.cuda.Event]:
                    is_a = (lo == lo_a)
                    st_now = torch.cuda.current_stream(owner_dev)
                    p_stream = self._mb_peer_stream_a[peer_dev] if is_a else self._mb_peer_stream_b[peer_dev]
                    ev_in = self._mb_ev_in_a[owner_dev] if is_a else self._mb_ev_in_b[owner_dev]
                    ev_pd = self._mb_ev_peer_done_a[peer_dev] if is_a else self._mb_ev_peer_done_b[peer_dev]
                    ws_own = ks_owner.workspace if is_a else ks_owner.workspace_mb_b
                    ws_peer = ks_peer.workspace if is_a else ks_peer.workspace_mb_b
                    ev_in.record(st_now)

                    x_sl = x_flat_i8[lo:hi]
                    xsc_sl = x_flat_sc[lo:hi]
                    idx_sl = indices[lo:hi]
                    w_sl = weights[lo:hi]

                    def _launch_peer_sl() -> tuple[torch.Tensor, torch.Tensor, float]:
                        with allow_compiler_frontend("deepseek_ep4.coord_peer_rank_mb"), torch.cuda.device(peer_dev), torch.cuda.stream(p_stream):
                            p_stream.wait_event(ev_in)
                            if use_dec:
                                pp = self._m1_peer_p2p[peer_dev]
                                px = pp["x_i8"][lo:hi]
                                psc = pp["x_sc"][lo:hi]
                                pidx = pp["idx"][lo:hi]
                                pw = pp["w"][lo:hi]
                                px.copy_(x_sl, non_blocking=True)
                                psc.copy_(xsc_sl, non_blocking=True)
                                pidx.copy_(idx_sl, non_blocking=True)
                                pw.copy_(w_sl, non_blocking=True)
                            else:
                                px = x_sl.to(device=peer_dev, non_blocking=True)
                                psc = xsc_sl.to(device=peer_dev, non_blocking=True)
                                pidx = idx_sl.to(device=peer_dev, non_blocking=True)
                                pw = w_sl.to(device=peer_dev, non_blocking=True)
                            py_i8, py_sc, p_miss = self._run_rank_moe_maybe_graph(
                                lw,
                                peer_rank,
                                px,
                                psc,
                                pidx,
                                pw,
                                with_shared=peer_has_shared,
                                shared_from_peer=True,
                                compute_stream=p_stream,
                                allow_cuda_graph=False,
                                workspace=ws_peer,
                                row_slice_offset=lo if use_dec else 0,
                            )
                            ev_pd.record(p_stream)
                            return py_i8, py_sc, p_miss

                    if peer_all_vram:
                        yp_i8, yp_sc, p_miss_ms = _launch_peer_sl()
                        yo_i8, yo_sc, o_miss_ms = self._run_rank_moe_maybe_graph(
                            lw,
                            owner_rank,
                            x_sl,
                            xsc_sl,
                            idx_sl,
                            w_sl,
                            with_shared=True,
                            shared_from_peer=False,
                            compute_stream=st_now,
                            allow_cuda_graph=False,
                            workspace=ws_own,
                            row_slice_offset=lo if use_dec else 0,
                        )
                    else:
                        self._peer_worker.submit(_launch_peer_sl)
                        yo_i8, yo_sc, o_miss_ms = self._run_rank_moe_maybe_graph(
                            lw,
                            owner_rank,
                            x_sl,
                            xsc_sl,
                            idx_sl,
                            w_sl,
                            with_shared=True,
                            shared_from_peer=False,
                            compute_stream=st_now,
                            allow_cuda_graph=False,
                            workspace=ws_own,
                            row_slice_offset=lo if use_dec else 0,
                        )
                        yp_i8, yp_sc, p_miss_ms = self._peer_worker.wait()
                    self._profiler.add_host_ms("moe_miss", o_miss_ms + p_miss_ms)
                    return lo, hi, yo_i8, yo_sc, yp_i8, yp_sc, ev_pd

                def _mb_wait_remote(req: Any) -> tuple[bool, torch.Tensor | None, torch.Tensor | None]:
                    st_now = torch.cuda.current_stream(owner_dev)
                    t_w0 = time.perf_counter()
                    yr_i8, yr_sc = req.wait(target_device=owner_dev, compute_stream=st_now)
                    self._profiler.add_host_ms("ep4_wait", (time.perf_counter() - t_w0) * 1000.0)
                    return bool(req.has_output), yr_i8, yr_sc

                def _mb_combine(
                    loc_t: tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.cuda.Event],
                    rem_t: tuple[bool, torch.Tensor | None, torch.Tensor | None],
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    lo, hi, yo_i8, yo_sc, yp_i8, yp_sc, ev_pd = loc_t
                    has_rem, yr_i8, yr_sc = rem_t
                    st_now = torch.cuda.current_stream(owner_dev)
                    is_a = (lo == lo_a)
                    ev_done = self._mb_ev_done_a[owner_dev] if is_a else self._mb_ev_done_b[owner_dev]
                    if db_own is not None:
                        cxq = db_own["comb_xq"][lo:hi]
                        cxsc = db_own["comb_xsc"][lo:hi]
                        cxq[:, 0].copy_(yo_i8, non_blocking=True)
                        cxsc[:, 0].copy_(yo_sc, non_blocking=True)
                        k_act = 1
                        if yp_i8 is not None and yp_sc is not None:
                            st_now.wait_event(ev_pd)
                            cxq[:, k_act].copy_(yp_i8, non_blocking=True)
                            cxsc[:, k_act].copy_(yp_sc, non_blocking=True)
                            k_act += 1
                        if has_rem and yr_i8 is not None and yr_sc is not None:
                            cxq[:, k_act].copy_(yr_i8, non_blocking=True)
                            cxsc[:, k_act].copy_(yr_sc, non_blocking=True)
                            k_act += 1
                        out_q_sl = db_own["comb_out_q"][lo:hi]
                        out_sc_sl = db_own["comb_out_sc"][lo:hi]
                        if k_act == 1:
                            out_q_sl.copy_(yo_i8, non_blocking=True)
                            out_sc_sl.copy_(yo_sc, non_blocking=True)
                            res_q, res_sc = out_q_sl, out_sc_sl
                        else:
                            res_q, res_sc = run_sm120_swar_weighted_sum_k_i8(
                                cxq[:, :k_act],
                                cxsc[:, :k_act],
                                prng_seed=ks_owner._next_seed(),
                                max_k=8,
                                out_q=out_q_sl,
                                out_sc=out_sc_sl,
                                compiled=ks_owner.swar_weighted_sum_i8,
                            )
                    else:
                        partials: list[tuple[torch.Tensor, torch.Tensor]] = [(yo_i8, yo_sc)]
                        if yp_i8 is not None and yp_sc is not None:
                            st_now.wait_event(ev_pd)
                            partials.append((yp_i8.to(device=owner_dev, non_blocking=True), yp_sc.to(device=owner_dev, non_blocking=True)))
                        if has_rem and yr_i8 is not None and yr_sc is not None:
                            partials.append((yr_i8, yr_sc))
                        res_q, res_sc = ks_owner.weighted_sum_k_i8(partials)
                    ev_done.record(st_now)
                    return res_q, res_sc

                def _mb_concat(parts: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> tuple[torch.Tensor, torch.Tensor]:
                    cur_stream.wait_event(self._mb_ev_done_a[owner_dev])
                    cur_stream.wait_event(self._mb_ev_done_b[owner_dev])
                    if db_own is not None:
                        return db_own["comb_out_q"][:rows], db_own["comb_out_sc"][:rows]
                    return (
                        torch.cat([p[0] for p in parts], dim=0).contiguous(),
                        torch.cat([p[1] for p in parts], dim=0).contiguous(),
                    )

                ev_mb = self._profiler.start_gpu(owner_dev, cur_stream)
                y_moe_i8, y_moe_sc = execute_dual_microbatch_plan(
                    mb_plan,
                    dispatch_remote_fn=_mb_dispatch_remote,
                    run_local_fn=_mb_run_local,
                    wait_remote_fn=_mb_wait_remote,
                    combine_fn=_mb_combine,
                    concat_fn=_mb_concat,
                    stream_a=stream_a,
                    stream_b=stream_b,
                )
                self._profiler.stop_gpu("moe_local", ev_mb, owner_dev, cur_stream)
                return y_moe_i8, y_moe_sc

            self._mb_single_steps += 1
            # 2. IMMEDIATELY dispatch compact INT8 wire (~5 KB/tok) via C busy-poll pthread BEFORE local compute!
            # For M=1, C H2D lands ws-1 combine output directly into combine slot 2 (zero extra GPU copy!).
            rem_dst_i8 = db_own["comb_xq"][:1, 2] if (rows == 1 and db_own is not None) else None
            rem_dst_sc = db_own["comb_xsc"][:1, 2] if (rows == 1 and db_own is not None) else None
            remote_req = self.ep_transport.dispatch_remote_async(
                lw.layer_id,
                x_flat_i8,
                x_flat_sc,
                indices,
                weights,
                compute_stream=cur_stream,
                target_device=owner_dev,
                out_i8=rem_dst_i8,
                out_sc=rem_dst_sc,
            )

            # 3. Zero-sync Event handoff to peer GPU on ws-2 (cuda:0 <-> cuda:1)!
            ev_ml = self._profiler.start_gpu(owner_dev, cur_stream)
            ev_ready = self._ev_in_ready[owner_dev]
            ev_peer_done = self._ev_peer_done[peer_dev]
            peer_stream = self._peer_streams[peer_dev]
            ev_ready.record(cur_stream)

            peer_has_shared = lw.tp2_peer is not None
            peer_all_vram = self.local_executors[peer_rank].is_layer_vram_resident(lw.layer_id)

            def _launch_peer() -> tuple[torch.Tensor, torch.Tensor, float]:
                with allow_compiler_frontend("deepseek_ep4.coord_peer_rank"), torch.cuda.device(peer_dev), torch.cuda.stream(peer_stream):
                    peer_stream.wait_event(ev_ready)
                    if use_dec:
                        pp = self._m1_peer_p2p[peer_dev]
                        px = pp["x_i8"][:rows]
                        psc = pp["x_sc"][:rows]
                        pidx = pp["idx"][:rows]
                        pw = pp["w"][:rows]
                        px.copy_(x_flat_i8, non_blocking=True)
                        psc.copy_(x_flat_sc, non_blocking=True)
                        pidx.copy_(indices, non_blocking=True)
                        pw.copy_(weights, non_blocking=True)
                    else:
                        px = x_flat_i8.to(device=peer_dev, non_blocking=True)
                        psc = x_flat_sc.to(device=peer_dev, non_blocking=True)
                        pidx = indices.to(device=peer_dev, non_blocking=True)
                        pw = weights.to(device=peer_dev, non_blocking=True)
                    py_i8, py_sc, p_miss = self._run_rank_moe_maybe_graph(
                        lw,
                        peer_rank,
                        px,
                        psc,
                        pidx,
                        pw,
                        with_shared=peer_has_shared,
                        shared_from_peer=True,
                        compute_stream=peer_stream,
                    )
                    ev_peer_done.record(peer_stream)
                    return py_i8, py_sc, p_miss

            if peer_all_vram:
                # Zero-sync dual-GPU launch directly from main thread (no thread wakeup overhead!).
                y_peer_i8, y_peer_sc, p_miss_ms = _launch_peer()
                y_own_i8, y_own_sc, o_miss_ms = self._run_rank_moe_maybe_graph(
                    lw,
                    owner_rank,
                    x_flat_i8,
                    x_flat_sc,
                    indices,
                    weights,
                    with_shared=True,
                    shared_from_peer=False,
                    compute_stream=cur_stream,
                )
            else:
                self._peer_worker.submit(_launch_peer)
                y_own_i8, y_own_sc, o_miss_ms = self._run_rank_moe_maybe_graph(
                    lw,
                    owner_rank,
                    x_flat_i8,
                    x_flat_sc,
                    indices,
                    weights,
                    with_shared=True,
                    shared_from_peer=False,
                    compute_stream=cur_stream,
                )
                y_peer_i8, y_peer_sc, p_miss_ms = self._peer_worker.wait()

            self._profiler.stop_gpu("moe_local", ev_ml, owner_dev, cur_stream)
            self._profiler.add_host_ms("moe_miss", o_miss_ms + p_miss_ms)

            # 4. Wait for overlapped ws-1 remote combine via C busy-poll (hidden behind local MoE compute!).
            t_w0 = time.perf_counter()
            y_rem_i8, y_rem_sc = remote_req.wait(target_device=owner_dev, compute_stream=cur_stream)
            self._profiler.add_host_ms("ep4_wait", (time.perf_counter() - t_w0) * 1000.0)

            # 5. Zero-sync Event wait on peer GPU -> zero-stack INT8 SWAR weighted_sum_k (ZERO BF16, ZERO alloc!)
            ev_cb = self._profiler.start_gpu(owner_dev, cur_stream)
            if db_own is not None:
                cxq = db_own["comb_xq"][:rows]
                cxsc = db_own["comb_xsc"][:rows]
                cxq[:, 0].copy_(y_own_i8, non_blocking=True)
                cxsc[:, 0].copy_(y_own_sc, non_blocking=True)
                k_act = 1
                if y_peer_i8 is not None and y_peer_sc is not None:
                    cur_stream.wait_event(ev_peer_done)
                    cxq[:, k_act].copy_(y_peer_i8, non_blocking=True)
                    cxsc[:, k_act].copy_(y_peer_sc, non_blocking=True)
                    k_act += 1
                if remote_req.has_output:
                    if not (rows == 1 and k_act == 2 and y_rem_i8.data_ptr() == cxq[:, 2].data_ptr()):
                        cxq[:, k_act].copy_(y_rem_i8, non_blocking=True)
                        cxsc[:, k_act].copy_(y_rem_sc, non_blocking=True)
                    k_act += 1
                if k_act == 1:
                    y_moe_i8, y_moe_sc = y_own_i8, y_own_sc
                else:
                    y_moe_i8, y_moe_sc = run_sm120_swar_weighted_sum_k_i8(
                        cxq[:, :k_act],
                        cxsc[:, :k_act],
                        prng_seed=ks_owner._next_seed(),
                        max_k=8,
                        out_q=db_own["comb_out_q"][:rows],
                        out_sc=db_own["comb_out_sc"][:rows],
                        compiled=ks_owner.swar_weighted_sum_i8,
                    )
            else:
                partials: list[tuple[torch.Tensor, torch.Tensor]] = [(y_own_i8, y_own_sc)]
                if y_peer_i8 is not None and y_peer_sc is not None:
                    cur_stream.wait_event(ev_peer_done)
                    py_on_own_i8 = y_peer_i8.to(device=owner_dev, non_blocking=True)
                    py_on_own_sc = y_peer_sc.to(device=owner_dev, non_blocking=True)
                    partials.append((py_on_own_i8, py_on_own_sc))
                if remote_req.has_output:
                    partials.append((y_rem_i8, y_rem_sc))
                y_moe_i8, y_moe_sc = ks_owner.weighted_sum_k_i8(partials)
            self._profiler.stop_gpu("moe_combine", ev_cb, owner_dev, cur_stream)
            return y_moe_i8, y_moe_sc

    # -----------------------------------------------------------------------
    # 40-Layer Zero-BF16 Forward Pass (Block-64 INT8+UE8M0 Residual Stream h)
    # -----------------------------------------------------------------------

    def run_layer(
        self,
        layer_id: int,
        h_q: torch.Tensor,
        h_s: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        engram_handle: EngramSafetensors1214PrefetchHandle | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lw = self.layers[layer_id]
        ks = self.kernels[lw.device]
        assert ks.hc_mix_pre_norm is not None and ks.hc_post_blk64 is not None

        with allow_compiler_frontend("deepseek_ep4.layer"):
            if h_q.device != lw.device:
                self._sync_dev_to_dev(h_q.device, lw.device)
                h_q = h_q.to(device=lw.device, non_blocking=True)
                h_s = h_s.to(device=lw.device, non_blocking=True)
            if pre_mix.device != lw.device:
                self._sync_dev_to_dev(pre_mix.device, lw.device)
                pre_mix = pre_mix.to(device=lw.device, non_blocking=True)

            bsz, seqlen = int(h_q.size(0)), int(h_q.size(1))
            db = self._dec_bufs[lw.device] if (bsz == 1 and seqlen <= _DEC_SCRATCH_MAX_M) else None

            with torch.cuda.device(lw.device):
                cur_stream = torch.cuda.current_stream(lw.device)

                # Engram (mxfp8_raw SSD -> INT8 -> blk64 INT8 h in-place!)
                if lw.engram is not None:
                    assert engram_handle is not None
                    ev_en = self._profiler.start_gpu(lw.device, cur_stream)
                    raw_pair = engram_handle.materialize_layer(
                        layer_id, compute_stream=torch.cuda.current_stream(engram_handle.device)
                    )
                    assert isinstance(raw_pair, tuple)
                    h_q, h_s = self._run_engram_raw_blk64(lw, h_q, h_s, raw_pair)
                    self._profiler.stop_gpu("engram", ev_en, lw.device, cur_stream)

                # Attention sub-block: single-launch fused hc_mix_pre_norm (blk64_i8 when enabled) -> Attn -> hc_post_blk64_i8 (or fused wo_b+hc_post)!
                ev_hc1 = self._profiler.start_gpu(lw.device, cur_stream)
                attn_b64 = ks.use_blk64_wires
                x_attn_i8, x_attn_sc, attn_pre, attn_post, attn_comb = run_sm120_hc_mix_pre_norm(
                    h_q,
                    h_s,
                    lw.hc_attn_fn_q,
                    lw.hc_attn_fn_sc,
                    lw.hc_attn_scale,
                    lw.hc_attn_base,
                    lw.attn_norm_w,
                    pre_in=pre_mix,
                    sinkhorn_iters=self.cfg.hc_sinkhorn_iters,
                    norm_eps=self.cfg.norm_eps,
                    hc_eps=self.cfg.hc_eps,
                    out_mode="blk64_i8" if attn_b64 else "i8",
                    prng_seed=ks._next_seed(),
                    x_i8=db["hc_x_i8"][:1, :seqlen] if db is not None else None,
                    x_sc=db["hc_x_attn_sc"][:1, :seqlen] if db is not None else None,
                    pre_out=db["hc_pre_a"][:1, :seqlen] if db is not None else None,
                    post_out=db["hc_post"][:1, :seqlen] if db is not None else None,
                    comb_out=db["hc_comb"][:1, :seqlen] if db is not None else None,
                    compiled=ks.hc_mix_pre_norm_blk64 if (attn_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm,
                )
                self._profiler.stop_gpu("hc_norm", ev_hc1, lw.device, cur_stream)

                ev_at = self._profiler.start_gpu(lw.device, cur_stream)
                y_attn_i8, y_attn_sc = self._run_attention_i8(
                    lw,
                    x_attn_i8,
                    x_attn_sc,
                    start_pos,
                    h_q=h_q,
                    h_s=h_s,
                    attn_post=attn_post,
                    attn_comb=attn_comb,
                )
                self._profiler.stop_gpu("attn", ev_at, lw.device, cur_stream)

                ev_hc2 = self._profiler.start_gpu(lw.device, cur_stream)
                if y_attn_i8 is not None and y_attn_sc is not None:
                    y_is_b64 = y_attn_sc.dtype == torch.uint8
                    h_q, h_s = run_sm120_hc_post_blk64_i8(
                        y_attn_i8,
                        y_attn_sc,
                        h_q,
                        h_s,
                        attn_post,
                        attn_comb,
                        act_mode="blk64_i8" if y_is_b64 else "i8",
                        inplace=True,
                        prng_seed=ks._next_seed(),
                        compiled=ks.hc_post_blk64_from_blk64 if (y_is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64,
                    )

                # EP=4 MoE sub-block: single-launch fused hc_mix_pre_norm -> Router + EP4 MoE -> in-place hc_post_blk64_i8!
                x_ffn_i8, x_ffn_sc, ffn_pre, ffn_post, ffn_comb = run_sm120_hc_mix_pre_norm(
                    h_q,
                    h_s,
                    lw.hc_ffn_fn_q,
                    lw.hc_ffn_fn_sc,
                    lw.hc_ffn_scale,
                    lw.hc_ffn_base,
                    lw.ffn_norm_w,
                    pre_in=attn_pre,
                    sinkhorn_iters=self.cfg.hc_sinkhorn_iters,
                    norm_eps=self.cfg.norm_eps,
                    hc_eps=self.cfg.hc_eps,
                    prng_seed=ks._next_seed(),
                    x_i8=db["hc_x_i8"][:1, :seqlen] if db is not None else None,
                    x_sc=db["hc_x_sc"][:1, :seqlen] if db is not None else None,
                    pre_out=db["hc_pre_b"][:1, :seqlen] if db is not None else None,
                    post_out=db["hc_post"][:1, :seqlen] if db is not None else None,
                    comb_out=db["hc_comb"][:1, :seqlen] if db is not None else None,
                    compiled=ks.hc_mix_pre_norm,
                )
                self._profiler.stop_gpu("hc_norm", ev_hc2, lw.device, cur_stream)

                y_moe_i8, y_moe_sc = self._run_moe_ep4_i8(lw, x_ffn_i8, x_ffn_sc)

                ev_hc3 = self._profiler.start_gpu(lw.device, cur_stream)
                h_q, h_s = run_sm120_hc_post_blk64_i8(
                    y_moe_i8,
                    y_moe_sc,
                    h_q,
                    h_s,
                    ffn_post,
                    ffn_comb,
                    inplace=True,
                    prng_seed=ks._next_seed(),
                    compiled=ks.hc_post_blk64,
                )
                self._profiler.stop_gpu("hc_norm", ev_hc3, lw.device, cur_stream)
                return h_q, h_s, ffn_pre

    def _compute_head_logits_i32(
        self,
        h_q: torch.Tensor,
        h_s: torch.Tensor,
        pre_mix: torch.Tensor,
        *,
        return_all_logits: bool,
    ) -> torch.Tensor:
        """Final hc_pre + final_norm + INT8 per-channel IMMA lm_head -> Q15.16 int32 logits (TP=2 when enabled!)."""
        assert (
            self.final_norm_weight is not None
            and self._final_hc_fn_q is not None
            and self._final_hc_fn_sc is not None
            and self._final_hc_scale is not None
            and self._final_hc_base is not None
        )
        ks1 = self.kernels[self.dev1]
        assert ks1.hc_mix_pre_norm is not None and ks1.i8_pc_i32 is not None
        with torch.cuda.device(self.dev1):
            cur_st1 = torch.cuda.current_stream(self.dev1)
            ev_hd = self._profiler.start_gpu(self.dev1, cur_st1)
            if return_all_logits:
                hq_in, hs_in, pm_in = h_q, h_s, pre_mix
            else:
                hq_in = h_q[:, -1:].contiguous()
                hs_in = h_s[:, -1:].contiguous()
                pm_in = pre_mix[:, -1:].contiguous()
            lead = hq_in.shape[:-2]
            rows = int(math.prod(lead))

            h_fin_i8, h_fin_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                hq_in,
                hs_in,
                self._final_hc_fn_q,
                self._final_hc_fn_sc,
                self._final_hc_scale,
                self._final_hc_base,
                self.final_norm_weight,
                pre_in=pm_in,
                sinkhorn_iters=1,
                norm_eps=self.cfg.norm_eps,
                hc_eps=self.cfg.hc_eps,
                prng_seed=ks1._next_seed(),
                compiled=ks1.hc_mix_pre_norm,
            )
            h_fin_2d = h_fin_i8.reshape(rows, self.cfg.dim)
            h_sc_1d = h_fin_sc.reshape(rows)

            if self.head_tp2_w0_i8 is not None and self.head_tp2_w1_i8 is not None:
                assert self.head_tp2_w0_sc is not None and self.head_tp2_w1_sc is not None
                assert self._ev_head_ready is not None and self._ev_head_done is not None
                ks0 = self.kernels[self.dev0]
                assert ks0.i8_pc_i32 is not None
                st0 = self._peer_streams[self.dev0]
                self._ev_head_ready.record(cur_st1)

                with torch.cuda.device(self.dev0), torch.cuda.stream(st0):
                    st0.wait_event(self._ev_head_ready)
                    h0_i8 = h_fin_2d.to(device=self.dev0, non_blocking=True)
                    h0_sc = h_sc_1d.to(device=self.dev0, non_blocking=True)
                    logits0 = run_sm120_i8_perchannel_gemm(
                        ks0.i8_pc_i32,
                        out_mode="i32",
                        a_i8=h0_i8,
                        w_i8=self.head_tp2_w0_i8,
                        a_row_scale=h0_sc,
                        w_col_scale=self.head_tp2_w0_sc,
                        workspace=ks0.workspace,
                    )
                    self._ev_head_done.record(st0)

                logits_full = torch.empty((rows, self.cfg.vocab_size), dtype=torch.int32, device=self.dev1)
                half_v = self._head_vocab_half
                if rows == 1:
                    run_sm120_i8_perchannel_gemm(
                        ks1.i8_pc_i32,
                        out_mode="i32",
                        a_i8=h_fin_2d,
                        w_i8=self.head_tp2_w1_i8,
                        a_row_scale=h_sc_1d,
                        w_col_scale=self.head_tp2_w1_sc,
                        workspace=ks1.workspace,
                        out=logits_full[:, half_v:],
                    )
                else:
                    logits1 = run_sm120_i8_perchannel_gemm(
                        ks1.i8_pc_i32,
                        out_mode="i32",
                        a_i8=h_fin_2d,
                        w_i8=self.head_tp2_w1_i8,
                        a_row_scale=h_sc_1d,
                        w_col_scale=self.head_tp2_w1_sc,
                        workspace=ks1.workspace,
                    )
                    logits_full[:, half_v:].copy_(logits1)
                cur_st1.wait_event(self._ev_head_done)
                logits_full[:, :half_v].copy_(logits0, non_blocking=True)
                self._profiler.stop_gpu("lm_head", ev_hd, self.dev1, cur_st1)
                return logits_full.view(*lead, self.cfg.vocab_size) if return_all_logits else logits_full

            assert self.head_w_i8 is not None and self.head_w_sc is not None
            logits_i32 = run_sm120_i8_perchannel_gemm(
                ks1.i8_pc_i32,
                out_mode="i32",
                a_i8=h_fin_2d,
                w_i8=self.head_w_i8,
                a_row_scale=h_sc_1d,
                w_col_scale=self.head_w_sc,
                workspace=ks1.workspace,
            )
            self._profiler.stop_gpu("lm_head", ev_hd, self.dev1, cur_st1)
            return logits_i32.view(*lead, self.cfg.vocab_size) if return_all_logits else logits_i32

    @torch.inference_mode()
    def forward_step_with_hidden(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        *,
        return_all_logits: bool = False,
        capture_dspark_hidden: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        assert self.embed_q is not None and self.embed_s is not None
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        self._step_win_topk_by_dev.clear()
        with allow_compiler_frontend("deepseek_ep4.step"):
            engram_handle = (
                self.engram_prefetcher.prefetch_step(input_ids, start_pos=start_pos)
                if self.engram_prefetcher is not None
                else None
            )
            ids_gpu = input_ids.to(device=self.dev0, dtype=torch.long)
            with torch.cuda.device(self.dev0):
                # Pure INT8 + UE8M0 embed lookup — ZERO BF16 tensors created!
                h_q = self.embed_q[ids_gpu].unsqueeze(2).expand(-1, -1, self.cfg.hc_mult, -1).contiguous()
                h_s = self.embed_s[ids_gpu].unsqueeze(2).expand(-1, -1, self.cfg.hc_mult, -1).contiguous()
                pre_mix = torch.zeros((int(h_q.size(0)), int(h_q.size(1)), self.cfg.hc_mult), dtype=torch.float32, device=self.dev0)
                pre_mix[:, :, 0] = 1.0

            dspark_taps_blk64: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer_id in self.active_layers:
                if capture_dspark_hidden and layer_id in (37, 38, 39):
                    hq_d = h_q if h_q.device == self.dev1 else h_q.to(device=self.dev1, non_blocking=True)
                    hs_d = h_s if h_s.device == self.dev1 else h_s.to(device=self.dev1, non_blocking=True)
                    dspark_taps_blk64.append((hq_d.clone(), hs_d.clone()))
                h_q, h_s, pre_mix = self.run_layer(layer_id, h_q, h_s, start_pos, pre_mix, engram_handle=engram_handle)

            if h_q.device != self.dev1:
                self._sync_dev_to_dev(h_q.device, self.dev1)
                h_q = h_q.to(device=self.dev1, non_blocking=True)
                h_s = h_s.to(device=self.dev1, non_blocking=True)
            if pre_mix.device != self.dev1:
                self._sync_dev_to_dev(pre_mix.device, self.dev1)
                pre_mix = pre_mix.to(device=self.dev1, non_blocking=True)

            # Audit invariant: residual stream stayed 100% block-64 INT8 + UE8M0 across all 40 layers!
            if h_q.dtype != torch.int8 or h_s.dtype != torch.uint8:
                self._hot_path_bf16_ops += 1
                raise RuntimeError(f"Zero-BF16 residual stream violation: h_q={h_q.dtype}, h_s={h_s.dtype}")

            logits_i32 = self._compute_head_logits_i32(h_q, h_s, pre_mix, return_all_logits=return_all_logits)
            if logits_i32.dtype != torch.int32:
                self._hot_path_bf16_ops += 1
                raise RuntimeError(f"Zero-BF16 lm_head violation: logits={logits_i32.dtype}")

            if not capture_dspark_hidden:
                return logits_i32, None
            if self._dspark_accepts_blk64:
                return logits_i32, tuple(dspark_taps_blk64)
            # Legacy DSpark adapter (only outside 40-layer loop when paired with pre-Wave-2 DSpark).
            with torch.cuda.device(self.dev1):
                legacy_taps: list[torch.Tensor] = []
                for hq_t, hs_t in dspark_taps_blk64:
                    sc_f = torch.pow(2.0, hs_t.to(torch.float32) - 127.0)
                    h_f = hq_t.to(torch.float32).unflatten(-1, (-1, 64)) * sc_f.unsqueeze(-1)
                    legacy_taps.append(h_f.flatten(-2).mean(dim=2).to(torch.bfloat16))
                return logits_i32, torch.cat(legacy_taps, dim=-1).contiguous()

    @torch.inference_mode()
    def forward_step(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        logits_i32, _ = self.forward_step_with_hidden(
            input_ids, start_pos=start_pos, return_all_logits=False, capture_dspark_hidden=False
        )
        return logits_i32

    def encode_prompt(self, prompt: str, *, chat: bool = False, thinking_mode: Literal["chat", "thinking"] = "chat") -> list[int]:
        if chat:
            return list(self.tokenizer.encode(format_chat_prompt(prompt, thinking_mode=thinking_mode), add_special_tokens=False).ids)
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        if not ids or ids[0] != self.cfg.bos_token_id:
            ids = [self.cfg.bos_token_id, *ids]
        return ids

    @staticmethod
    def _slice_dspark_hidden(main_hidden: Any, sl: slice, is_blk64: bool) -> Any:
        if is_blk64:
            return tuple((hq[:, sl].contiguous(), hs[:, sl].contiguous()) for hq, hs in main_hidden)
        return main_hidden[:, sl].contiguous()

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
        assert self.ep_transport is not None and self.weight_server is not None
        prompt_ids = self.encode_prompt(prompt, chat=chat, thinking_mode=thinking_mode)
        self.reset_caches()
        for dev in self.devices:
            torch.cuda.synchronize(dev)

        ks_head = self.kernels[self.dev1]
        use_dspark = self.dspark_engine is not None
        with allow_compiler_frontend("deepseek_ep4.generate"):
            # Temporarily disable decode profiler during prefill so breakdown reflects decode ms/tok cleanly!
            prof_was_enabled = self._profiler.enabled
            self._profiler.enabled = False
            t_pre0 = time.perf_counter()
            logits_i32, main_hidden = self.forward_step_with_hidden(
                torch.tensor([prompt_ids], dtype=torch.long),
                start_pos=0,
                return_all_logits=False,
                capture_dspark_hidden=use_dspark,
            )
            next_tok = int(ks_head.gumbel_max_i32_sample(logits_i32, temperature).item())
            if use_dspark and main_hidden is not None and len(prompt_ids) > 1:
                seed_h = self._slice_dspark_hidden(main_hidden, slice(None, -1), self._dspark_accepts_blk64)
                if self._dspark_accepts_blk64:
                    self.dspark_engine.seed_prefill(h_blk64=seed_h)
                else:
                    self.dspark_engine.seed_prefill(seed_h)
            for dev in self.devices:
                torch.cuda.synchronize(dev)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
            self._profiler.enabled = prof_was_enabled

            generated_ids: list[int] = []
            stopped_on_eos = False
            decode_ms_list: list[float] = []
            decode_tokens_emitted = 0
            cur_pos = len(prompt_ids)

            if max_new_tokens > 0:
                if next_tok == self.cfg.eos_token_id:
                    stopped_on_eos = True
                else:
                    generated_ids.append(next_tok)
                    if stream_callback is not None:
                        stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))

                if use_dspark and not stopped_on_eos:
                    assert main_hidden is not None
                    last_main_hidden = self._slice_dspark_hidden(main_hidden, slice(-1, None), self._dspark_accepts_blk64)
                    while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                        t_dec0 = time.perf_counter()
                        t_dr0 = time.perf_counter()
                        if self._dspark_accepts_blk64:
                            draft = self.dspark_engine.draft_step(
                                last_token_id=generated_ids[-1],
                                start_pos=cur_pos - 1,
                                h_blk64=last_main_hidden,
                                temperature=temperature,
                                confidence_threshold=self.dspark_confidence_threshold,
                            )
                        else:
                            draft = self.dspark_engine.draft_step(
                                last_main_hidden,
                                generated_ids[-1],
                                start_pos=cur_pos - 1,
                                temperature=temperature,
                                confidence_threshold=self.dspark_confidence_threshold,
                            )
                        self._profiler.add_host_ms("dspark_draft", (time.perf_counter() - t_dr0) * 1000.0)

                        snap = self.snapshot_decode_state(cur_pos, draft.k_draft)
                        ver_logits_i32, main_hidden_ver = self.forward_step_with_hidden(
                            draft.draft_token_ids,
                            start_pos=cur_pos,
                            return_all_logits=True,
                            capture_dspark_hidden=True,
                        )
                        assert main_hidden_ver is not None
                        ver_logits_arg = (
                            ver_logits_i32
                            if self._dspark_accepts_i32_logits
                            else (ver_logits_i32.to(torch.float32) * (1.0 / 65536.0))
                        )
                        ver = self.dspark_engine.verify_draft_and_select(
                            draft.draft_token_ids,
                            ver_logits_arg,
                            draft_logits=draft.draft_logits if temperature > 0.0 else None,
                            temperature=temperature,
                        )
                        self.rollback_verify_rejected(
                            snap,
                            start_pos=cur_pos,
                            n_accepted_draft=ver.accepted_draft_count,
                            verify_seqlen=int(draft.draft_token_ids.size(1)),
                        )
                        if ver.accepted_draft_count > 0:
                            acc_h = self._slice_dspark_hidden(
                                main_hidden_ver, slice(None, ver.accepted_draft_count), self._dspark_accepts_blk64
                            )
                            if self._dspark_accepts_blk64:
                                self.dspark_engine.advance_kv_cache(start_pos=cur_pos, h_blk64=acc_h)
                            else:
                                self.dspark_engine.advance_kv_cache(acc_h, start_pos=cur_pos)
                        last_main_hidden = self._slice_dspark_hidden(
                            main_hidden_ver,
                            slice(ver.accepted_draft_count, ver.accepted_draft_count + 1),
                            self._dspark_accepts_blk64,
                        )
                        for dev in self.devices:
                            torch.cuda.synchronize(dev)
                        self._profiler.flush_gpu()
                        self._profiler.tokens_measured += int(ver.num_emitted)
                        decode_ms_list.append((time.perf_counter() - t_dec0) * 1000.0)
                        cur_pos += ver.num_emitted

                        emitted_list = [int(t) for t in ver.emitted_token_ids[0].tolist()]
                        for tok in emitted_list:
                            if len(generated_ids) >= max_new_tokens:
                                break
                            if tok == self.cfg.eos_token_id:
                                stopped_on_eos = True
                                break
                            generated_ids.append(tok)
                            decode_tokens_emitted += 1
                            if stream_callback is not None:
                                stream_callback(self.tokenizer.decode([tok], skip_special_tokens=False))
                else:
                    tok_buf_cpu = torch.empty((1, 1), dtype=torch.long)
                    while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                        t_dec0 = time.perf_counter()
                        tok_buf_cpu[0, 0] = generated_ids[-1]
                        logits_i32 = self.forward_step(tok_buf_cpu, start_pos=cur_pos)
                        next_tok = int(ks_head.gumbel_max_i32_sample(logits_i32, temperature).item())
                        for dev in self.devices:
                            torch.cuda.synchronize(dev)
                        self._profiler.flush_gpu()
                        self._profiler.tokens_measured += 1
                        decode_ms_list.append((time.perf_counter() - t_dec0) * 1000.0)
                        cur_pos += 1
                        if next_tok == self.cfg.eos_token_id:
                            stopped_on_eos = True
                            break
                        generated_ids.append(next_tok)
                        decode_tokens_emitted += 1
                        if stream_callback is not None:
                            stream_callback(self.tokenizer.decode([next_tok], skip_special_tokens=False))

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        prefill_tok_s = (len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else 0.0
        decode_total_ms = sum(decode_ms_list)
        denom_toks = max(decode_tokens_emitted, len(decode_ms_list))
        decode_ms_per_tok = (decode_total_ms / denom_toks) if denom_toks > 0 else 0.0
        decode_tok_s = (denom_toks / (decode_total_ms / 1000.0)) if decode_total_ms > 0.0 else 0.0

        ws1_stats = self.ep_transport.query_worker_stats()
        engram_st = self.engram_prefetcher.stats(sync_h2d=True) if self.engram_prefetcher is not None else None
        dspark_st = self.dspark_engine.stats.to_dict() if self.dspark_engine is not None else None
        dspark_audit = self.dspark_engine.ptx_audit_report() if self.dspark_engine is not None else {}

        ws2_audit_all: dict[str, dict[str, int]] = {}
        for ks in self.kernels.values():
            ws2_audit_all.update(ks.audit_records)

        phase3_name = (
            (self.sub4_codec or (f"lut{self.sub4_bits}b"))
            if self.weight_mode == "sm120_sub4"
            else "mxfp4_native"
        )
        zero_dequant_audit = {
            "tilelang_imported": ("tilelang" in sys.modules) or bool(ws1_stats.get("tilelang_imported", False)),
            "engram_output_mode": "mxfp8_raw",
            "wo_a_mxfp8_native": True,
            "kv_cache_mode": self.kv_cache_mode,
            "residual_stream_mode": "blk64_i8_ue8m0",
            "rope_mode": "q14_fixed_point",
            "lm_head_mode": "i8_perchannel_i32_gumbel_max",
            "moe_exec_mode": "grouped_indirect_2launch",
            "dense_tp2": self.dense_tp2,
            "cuda_graph_enabled": self.use_cuda_graph,
            "cuda_graphs_captured": len(self._moe_graphs),
            "cuda_graphs_replays": self._cuda_graphs_replays,
            "phase3_codec": phase3_name,
            "sub4_copacked": any(ks.sub4_copacked for ks in self.kernels.values()),
            "c_transport_enabled": bool(self.ep_transport.stats().c_transport_enabled),
            "blk64_wires_enabled": self.use_blk64_wires,
            "fusion_pass_enabled": self.use_fusion_pass,
            "fusion_launches_saved_per_layer": int(self.attn_fusion_plan.launches_saved) if self.use_fusion_pass else 0,
            "fusion_barriers_eliminated_per_layer": int(self.attn_fusion_plan.barriers_eliminated),
            "use_tma_ws": self.use_tma_ws,
            "microbatch_overlap_enabled": self.microbatch_overlap,
            "dual_microbatch_steps": self._mb_dual_steps,
            "single_microbatch_steps": self._mb_single_steps,
            "microbatch_overlap_hidden_ms": round(self._mb_overlap_hidden_ms, 3),
            "use_fwht64": self.use_fwht64 if self.weight_mode == "sm120_sub4" else False,
            "layer0_mode": self.layer0_mode if self.weight_mode == "sm120_sub4" else "mxfp4_native",
            "dspark_enabled": use_dspark,
            "kernels_audited": (
                len(ws2_audit_all)
                + int(ws1_stats.get("kernels_audited", 0))
                + int(dspark_audit.get("kernels_audited", 0))
            ),
            "total_i2f_ptx": (
                sum(v["i2f"] for v in ws2_audit_all.values())
                + int(ws1_stats.get("total_i2f_ptx", 0))
                + int(dspark_audit.get("total_i2f_ptx", 0))
            ),
            "total_f2i_ptx": (
                sum(v["f2i"] for v in ws2_audit_all.values())
                + int(ws1_stats.get("total_f2i_ptx", 0))
                + int(dspark_audit.get("total_f2i_ptx", 0))
            ),
            "total_f32_to_bf16_on_i8_wire": (
                sum(v["f32_to_bf16_on_i8_wire"] for v in ws2_audit_all.values())
                + int(ws1_stats.get("total_f32_to_bf16_on_i8_wire", 0))
                + int(dspark_audit.get("total_f32_to_bf16_on_i8_wire", 0))
            ),
            "pytorch_hot_path_bf16_ops": (
                self._hot_path_bf16_ops + int(dspark_audit.get("pytorch_hot_path_bf16_ops", 0))
            ),
        }

        ws2_ranks = {
            str(r): {
                "device": str(self.local_executors[r].device),
                "expert_range": list(self.topology.range_for_rank(r)),
                "experts_executed": self.local_executors[r].experts_executed,
                "expert_invocations": self.local_executors[r].expert_invocations,
                "tokens_routed": self.local_executors[r].tokens_routed,
                "layers_active": self.local_executors[r].layers_active,
                "zero_sync_layers": self.local_executors[r].zero_sync_layers,
                "moe_cache": self.local_caches[r].stats().to_dict(),
            }
            for r in (0, 1)
        }

        return {
            "cluster": "ep4_2node_4x_rtx5090",
            "prompt": prompt,
            "chat": chat,
            "thinking_mode": thinking_mode if chat else "raw",
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated_ids),
            "generated_ids": generated_ids,
            "generated_text": generated_text,
            "stopped_on_eos": stopped_on_eos,
            "weight_mode": self.weight_mode,
            "sub4_bits": self.sub4_bits if self.weight_mode == "sm120_sub4" else None,
            "sub4_codec": phase3_name,
            "kv_cache_mode": self.kv_cache_mode,
            "dense_tp2": self.dense_tp2,
            "preload_experts": self.preload_experts_flag,
            "cuda_graph": self.use_cuda_graph,
            "load_seconds": round(self.load_seconds, 3),
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "decode_steps": len(decode_ms_list),
            "decode_tokens_emitted": decode_tokens_emitted,
            "decode_total_ms": round(decode_total_ms, 2),
            "decode_ms_per_tok": round(decode_ms_per_tok, 2),
            "decode_tok_s": round(decode_tok_s, 3),
            "profile_breakdown_ms_per_tok": self._profiler.per_token_dict() if self.profile_breakdown else None,
            "zero_float_dequant_audit": zero_dequant_audit,
            "dspark_stats": dspark_st,
            "ep_transport": self.ep_transport.stats().to_dict(),
            "weight_server": self.weight_server.stats().to_dict(),
            "engram_stats": _engram_stats_to_dict(engram_st),
            "preload_summary": self._preload_summary,
            "ws2": {"node": "ws-2", "p2p_enabled": self.p2p_enabled, "ranks": ws2_ranks},
            "ws1": ws1_stats,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._peer_worker.close()
        self._moe_graphs.clear()
        self._head_graph = None
        if self.dspark_engine is not None:
            try:
                self.dspark_engine.close()
            except Exception:
                pass
            self.dspark_engine = None
        if self.ep_transport is not None:
            try:
                self.ep_transport.send_shutdown()
            except Exception:
                pass
            try:
                self.ep_transport.close()
            except Exception:
                pass
            self.ep_transport = None
        if self._ws1_launcher is not None:
            self._ws1_launcher.stop()
            self._ws1_launcher = None
        if self.weight_server is not None:
            try:
                self.weight_server.close()
            except Exception:
                pass
            self.weight_server = None
        for c in self.local_caches.values():
            try:
                c.close()
            except Exception:
                pass
        self.local_caches.clear()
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

    def __enter__(self) -> DeepSeekV41FlashEp4Coordinator:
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
        "ssd_read_bytes": st.ssd_read_bytes,
        "pcie_h2d_bytes": st.pcie_h2d_bytes,
        "ssd_read_ms": round(float(st.ssd_read_ms), 3),
        "h2d_ms": round(float(st.h2d_ms), 3),
    }


def _print_ep4_report(res: dict[str, Any], *, label: str = "RUN") -> None:
    print("\n" + "=" * 86)
    print(f"DeepSeek-V4.1-Flash-1214 2-Node 4x RTX 5090 EP=4 Summary [{label}]")
    print("=" * 86)
    au = res["zero_float_dequant_audit"]
    if res["weight_mode"] == "sm120_sub4":
        mode_s = (
            f"{res['weight_mode']} (codec={au.get('phase3_codec', res.get('sub4_codec'))}, "
            f"fwht64={au.get('use_fwht64', False)}, layer0={au.get('layer0_mode', 'mxfp4_native')})"
        )
    else:
        mode_s = res["weight_mode"]
    print(
        f"Weight Mode : {mode_s} | KV={res.get('kv_cache_mode', 'nvfp4')} | "
        f"TP2={res.get('dense_tp2', False)} | CUDAGraph={res.get('cuda_graph', False)} "
        f"(cap={au.get('cuda_graphs_captured', 0)}, rep={au.get('cuda_graphs_replays', 0)}) | "
        f"DSpark={au.get('dspark_enabled', False)} | Load: {res['load_seconds']:.3f}s"
    )
    print(f"Prompt ({res['prompt_tokens']} tok, {res['thinking_mode']}): {res['prompt']!r}")
    print(f"Generated ({res['generated_tokens']} tok, eos={res['stopped_on_eos']}):")
    print(res["generated_text"])
    print("-" * 86)
    print(f"Prefill     : {res['prefill_ms']:.2f} ms ({res['prefill_tok_s']:.2f} tok/s)")
    print(
        f"Decode      : {res['decode_ms_per_tok']:.2f} ms/tok ({res['decode_tok_s']:.3f} tok/s "
        f"over {res['decode_steps']} steps, {res.get('decode_tokens_emitted', res['decode_steps'])} tok)"
    )
    pb = res.get("profile_breakdown_ms_per_tok")
    if isinstance(pb, dict):
        print(
            "Breakdown   : "
            + " | ".join(f"{k}={pb[k]:.2f}ms" for k in _PROFILE_KEYS if k in pb)
        )
    ds = res.get("dspark_stats")
    if isinstance(ds, dict):
        print(
            f"DSpark MTP  : steps={ds.get('total_draft_steps', 0)}, "
            f"accepted={ds.get('total_accepted_draft_tokens', 0)}/{ds.get('total_drafted_tokens', 0)} "
            f"({float(ds.get('acceptance_rate', 0.0)) * 100.0:.1f}%), "
            f"tok/verify={float(ds.get('avg_tokens_per_verify_step', 1.0)):.2f}, "
            f"draft_ms={float(ds.get('draft_ms_total', 0.0)):.2f}"
        )
    ep = res["ep_transport"]
    print(
        f"EP4 Wire    : dispatches={ep['ep_dispatches']}, skips={ep['ep_empty_skips']}, "
        f"tx={ep['ep_tx_bytes'] / 1e6:.3f} MB, rx={ep['ep_rx_bytes'] / 1e6:.3f} MB, "
        f"wait={ep['ep_net_wait_ms']:.2f} ms, overlap_saved={ep['ep_overlap_saved_ms']:.2f} ms, "
        f"rtt_min={ep['ep_rtt_min_ms']:.3f} ms, dual_rail={ep['dual_rail_enabled']}"
    )
    ws = res["weight_server"]
    print(
        f"Weight Srv  : experts={ws['experts_served']} (aot={ws.get('aot_experts_served', 0)}, "
        f"flat_aot={ws.get('has_flat_aot', False)}), sent={ws['bytes_sent'] / 1e9:.3f} GB "
        f"(rail0={ws['rail0_bytes'] / 1e9:.3f} GB, rail1={ws['rail1_bytes'] / 1e9:.3f} GB), "
        f"ssd={ws['ssd_read_ms']:.1f} ms, net={ws['net_send_ms']:.1f} ms"
    )
    for node_k in ("ws2", "ws1"):
        ninfo = res[node_k]
        print(f"Node {ninfo['node']} (P2P={ninfo['p2p_enabled']}):")
        for rk, rinfo in sorted(ninfo["ranks"].items()):
            mc = rinfo["moe_cache"]
            miss_k = "ssd_misses" if node_k == "ws2" else "net_misses"
            io_gb = (mc.get("ssd_read_bytes", 0) if node_k == "ws2" else mc.get("net_read_bytes", 0)) / 1e9
            q_s = float(mc.get("sub4_quant_s", float(mc.get("sub4_quant_ms", 0.0)) / 1000.0))
            print(
                f"  Rank {rk} ({rinfo['device']}, exp {rinfo['expert_range'][0]}..{rinfo['expert_range'][1] - 1}): "
                f"layers={rinfo['layers_active']} (0sync={rinfo.get('zero_sync_layers', 0)}), "
                f"vram_hit={mc['vram_hit_rate']:.4f} ({mc['vram_hits']}), ram_hit={mc['ram_hit_rate']:.4f} ({mc['ram_hits']}), "
                f"{miss_k}={mc[miss_k]}, io={io_gb:.3f} GB, sub4_quant_s={q_s:.3f}, "
                f"vram_res={mc['vram_resident_experts']}/{mc['num_vram_slots']}, "
                f"ram_res={mc['ram_resident_experts']}/{mc['num_ram_slots']}"
            )
    print(
        f"Audit       : tilelang={au['tilelang_imported']}, engram={au['engram_output_mode']}, "
        f"res={au.get('residual_stream_mode')}, rope={au.get('rope_mode')}, "
        f"lm_head={au.get('lm_head_mode')}, moe={au.get('moe_exec_mode')}, "
        f"kernels={au['kernels_audited']}, i2f={au['total_i2f_ptx']}, f2i={au['total_f2i_ptx']}, "
        f"bf16_on_i8={au['total_f32_to_bf16_on_i8_wire']}, pytorch_bf16_ops={au['pytorch_hot_path_bf16_ops']}"
    )
    print("=" * 86)


def _run_standalone_transport_test(args: argparse.Namespace) -> int:
    """Standalone GPU-to-GPU bit-exact INT8-wire round-trip & latency benchmark (ws-2 <-> ws-1)."""
    dev0 = require_sm120_cuda(0)
    launcher: _SshWs1Launcher | None = None
    bind_sec = (args.bind_secondary_ip, args.ep_rail2_port) if args.dual_rail else None

    if args.launch_ws1:
        w_args = [
            "--role",
            "ep-worker",
            "--transport-only",
            "--coordinator-ip",
            args.bind_primary_ip,
            "--ep-port",
            str(args.ep_port),
        ]
        if args.dual_rail:
            w_args.extend(["--dual-rail", "--coordinator-secondary-ip", args.bind_secondary_ip, "--ep-rail2-port", str(args.ep_rail2_port)])
        remote_script = args.ws1_script or str(Path(__file__).resolve())
        launcher = _SshWs1Launcher(
            ssh_host=args.ws1_ssh_host,
            remote_python=args.ws1_python,
            remote_script=remote_script,
            worker_args=w_args,
        )
        launcher.start()

    try:
        with SM120Ep4NodeTransport.listen_coordinator(
            bind_primary=(args.bind_primary_ip, args.ep_port),
            bind_secondary=bind_sec,
            device=dev0,
            hidden_dim=5120,
            topk=6,
            max_tokens=64,
            accept_timeout_s=args.connect_timeout,
        ) as transport:
            results: list[dict[str, Any]] = []
            with allow_compiler_frontend("deepseek_ep4.transport_test"):
                # Warm up NIC/PCIe path with 3 pings before timing.
                warm_i8 = torch.randint(-127, 128, (1, 5120), dtype=torch.int8, device=dev0)
                warm_sc = torch.linspace(0.01, 0.25, 1, dtype=torch.float32, device=dev0)
                for _ in range(3):
                    transport.ping_int8_wire(warm_i8, warm_sc)
                for m_tok in (1, 6, 16, 64):
                    x_i8 = torch.randint(-127, 128, (m_tok, 5120), dtype=torch.int8, device=dev0)
                    x_sc = torch.linspace(0.01, 0.25, m_tok, dtype=torch.float32, device=dev0)
                    rtts: list[float] = []
                    bit_exact = True
                    for _ in range(20):
                        y_i8, y_sc, rtt_ms = transport.ping_int8_wire(x_i8, x_sc)
                        if not (torch.equal(x_i8, y_i8) and torch.equal(x_sc, y_sc)):
                            bit_exact = False
                        rtts.append(rtt_ms)
                    results.append(
                        {
                            "m_tokens": m_tok,
                            "payload_bytes": m_tok * (5120 + 4),
                            "bit_exact": bit_exact,
                            "rtt_min_ms": round(min(rtts), 4),
                            "rtt_avg_ms": round(sum(rtts) / len(rtts), 4),
                            "rtt_max_ms": round(max(rtts), 4),
                        }
                    )
            transport.send_shutdown()
            out = {
                "test": "SM120Ep4NodeTransport_int8_wire_loopback",
                "c_transport_enabled": True,
                "c_transport_so": str(transport.c_transport_so_path),
                "dual_rail": bool(args.dual_rail),
                "results": results,
            }
            print(json.dumps(out, indent=2))
            if not all(r["bit_exact"] for r in results):
                return 1
            return 0
    finally:
        if launcher is not None:
            launcher.stop()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2-Node 4x RTX 5090 EP=4 + TP=2 DeepSeek-V4.1-Flash-1214 SM 120 runner.")
    p.add_argument("--role", choices=("coordinator", "ep-worker"), default="coordinator")
    p.add_argument("--test-transport", action="store_true", help="Run standalone INT8-wire GPU-to-GPU transport test.")
    p.add_argument("--transport-only", action="store_true", help="Worker-side flag for --test-transport.")
    p.add_argument("--checkpoint-dir", type=str, default="/mnt/data/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--prompt", type=str, default="The capital of France is")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--thinking-mode", choices=("chat", "thinking"), default="chat")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--warm-repeat", action="store_true", help="Run prompt twice to measure warmed 0-miss cache speed.")
    p.add_argument("--weight-mode", choices=("mxfp4_native", "sm120_sub4"), default="mxfp4_native")
    p.add_argument("--sub4-bits", type=int, choices=(2, 3), default=3)
    p.add_argument(
        "--sub4-codec",
        type=str,
        choices=_ALL_SUB4_CODECS,
        default=None,
        help="Phase-3 sub-4-bit codec for sm120_sub4 (default: derived from --sub4-bits).",
    )
    p.add_argument(
        "--blk64-wires",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Pass #1 block-64 INT8+UE8M0 activation wires (default: auto when supported by sm120_tc_jit).",
    )
    p.add_argument(
        "--fusion-pass",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Pass #3 compiler-driven horizontal & epilogue fusion (default: auto when supported).",
    )
    p.add_argument(
        "--tma-ws",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Pass #4 SM 120 TMA + warp-specialized weight pipeline (default: auto on copacked sub4).",
    )
    p.add_argument(
        "--microbatch-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Pass #6 model-agnostic dual-microbatch EP=4 comm-overlap on 2 CUDA streams.",
    )
    p.add_argument(
        "--fwht64",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable fused FWHT-64 activation/weight rotation (auto-enabled for Phase-3 <=2.25 bpw codecs).",
    )
    p.add_argument(
        "--fwht64-basis",
        type=str,
        choices=_VALID_FWHT64_BASES,
        default="rad",
        help="FWHT64 sign mask basis when --fwht64 is enabled: 'rad' (legacy) or 'bent' (flat Walsh spectrum) (default: rad).",
    )
    p.add_argument("--salience-path", type=str, default=None, help="Optional offline salience (imatrix) safetensors file.")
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
        "--layer0-mode",
        choices=("mxfp4_native", "lut3b", "same"),
        default="mxfp4_native",
        help="Sensitivity floor protection for Layer 0 routed experts in sm120_sub4 mode.",
    )
    p.add_argument("--sub4-sparse-k", type=int, default=2, help="Sparse outlier budget K per 64-group.")
    p.add_argument(
        "--kv-cache-mode",
        choices=("nvfp4", "bf16"),
        default="nvfp4",
        help="KV cache precision (nvfp4 zero-BF16 wire).",
    )
    p.add_argument(
        "--dense-tp2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shard heavy dense projections (shared_w1/w3/w2, lm_head) TP=2 across ws-2 GPUs via CUDA P2P.",
    )
    p.add_argument(
        "--tp2-attn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also shard attention (wq_b, attn, wo_a/b) TP=2 across ws-2 GPUs (best for long prefill/verify).",
    )
    p.add_argument(
        "--preload-experts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bulk-preload routed experts into VRAM + exclusive pinned DDR5 on ws-2 and ws-1 at startup.",
    )
    p.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable per-layer CUDA Graph capture/replay for VRAM-resident M=1 decode.",
    )
    p.add_argument(
        "--profile-breakdown",
        action="store_true",
        help="Print exact ms/tok breakdown (hc_norm, attn, router, moe_local, moe_miss, ep4_wait, lm_head, dspark_draft).",
    )
    p.add_argument(
        "--dspark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable lossless DSpark speculative decoding (mtp.0..2, block_size=5).",
    )
    p.add_argument(
        "--dspark-ram-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Offload DSpark MTP experts to pinned DDR5 instead of VRAM-resident sub-4.",
    )
    p.add_argument(
        "--dspark-weight-mode",
        choices=("sm120_sub4", "mxfp4_native"),
        default="sm120_sub4",
        help="Weight format for DSpark MTP experts (default: VRAM-resident sm120_sub4).",
    )
    p.add_argument(
        "--dspark-sub4-codec",
        type=str,
        choices=_ALL_SUB4_CODECS,
        default=None,
        help="Sub-4 codec for DSpark MTP experts (default: matches --sub4-codec or trit5_sparse_outlier).",
    )
    p.add_argument("--dspark-confidence-threshold", type=float, default=None)
    p.add_argument("--devices", type=str, default="0,1")
    p.add_argument("--vram-expert-gb", type=float, default=20.0, help="Per-GPU VRAM budget on ws-2 (GiB).")
    p.add_argument("--ram-expert-gb", type=float, default=14.0, help="Per-GPU pinned DDR5 budget on ws-2 (GiB).")
    p.add_argument("--ws1-vram-expert-gb", type=float, default=24.0, help="Per-GPU VRAM budget on ws-1 (GiB).")
    p.add_argument("--ws1-ram-expert-gb", type=float, default=16.0, help="Per-GPU pinned DDR5 budget on ws-1 (GiB).")
    p.add_argument("--engram-io-backend", choices=("io_uring", "pread", "mmap"), default="io_uring")
    p.add_argument("--moe-io-backend", choices=("io_uring", "pread"), default="io_uring")
    p.add_argument("--engram-dram-cache-mb", type=int, default=256)
    p.add_argument("--aot-cache-dir", type=str, default=None)
    p.add_argument("--ws1-aot-cache-dir", type=str, default=None)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--bind-primary-ip", type=str, default=DEFAULT_WS2_PRIMARY_IP)
    p.add_argument("--coordinator-ip", type=str, default=DEFAULT_WS2_PRIMARY_IP)
    p.add_argument("--ep-port", type=int, default=DEFAULT_EP_PORT)
    p.add_argument("--weight-port", type=int, default=DEFAULT_WEIGHT_PORT)
    p.add_argument("--dual-rail", action="store_true", help="Enable 10.77.20.0/30 Thunderbolt secondary rail striping.")
    p.add_argument("--bind-secondary-ip", type=str, default=DEFAULT_WS2_SECONDARY_IP)
    p.add_argument("--coordinator-secondary-ip", type=str, default=DEFAULT_WS2_SECONDARY_IP)
    p.add_argument("--ep-rail2-port", type=int, default=DEFAULT_EP_RAIL2_PORT)
    p.add_argument("--weight-rail2-port", type=int, default=DEFAULT_WEIGHT_RAIL2_PORT)
    p.add_argument("--connect-timeout", type=float, default=120.0)
    p.add_argument("--launch-ws1", action="store_true", help="Auto-launch & clean up ws-1 ep-worker over SSH.")
    p.add_argument("--ws1-ssh-host", type=str, default=DEFAULT_WS1_SSH_HOST)
    p.add_argument("--ws1-python", type=str, default=DEFAULT_WS1_PYTHON)
    p.add_argument("--ws1-script", type=str, default=None, help="Path to deepseek-v41-flash-ep4.py on ws-1.")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--json-out", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    devs = tuple(int(x.strip()) for x in args.devices.split(",") if x.strip())

    # Resolve Phase-3 FWHT64 default: auto-on for <=2.25 bpw Phase-3 codecs unless overridden.
    if args.fwht64 is None:
        use_fwht64 = bool(
            args.weight_mode == "sm120_sub4"
            and args.sub4_codec in _PHASE3_ROTATED_CODECS
        )
    else:
        use_fwht64 = bool(args.fwht64)

    if args.role == "ep-worker":
        with DeepSeekV41FlashEp4Worker(
            coordinator_primary_ip=args.coordinator_ip,
            ep_port=args.ep_port,
            weight_port=args.weight_port,
            coordinator_secondary_ip=args.coordinator_secondary_ip if args.dual_rail else None,
            ep_rail2_port=args.ep_rail2_port,
            weight_rail2_port=args.weight_rail2_port,
            devices=devs,
            weight_mode=args.weight_mode,
            sub4_bits=args.sub4_bits,
            sub4_codec=args.sub4_codec,
            use_fwht64=use_fwht64,
            fwht64_basis=args.fwht64_basis,
            layer0_mode=args.layer0_mode,
            sub4_sparse_k=args.sub4_sparse_k,
            salience_path=args.salience_path,
            salience_power=args.salience_power,
            salience_clamp=parse_salience_clamp(args.salience_clamp),
            salience_w2_mode=args.salience_w2_mode,
            salience_w2_prior_tokens=args.salience_w2_prior_tokens,
            vram_expert_gb=args.ws1_vram_expert_gb,
            ram_expert_gb=args.ws1_ram_expert_gb,
            aot_cache_dir=args.ws1_aot_cache_dir,
            preload_experts=bool(args.preload_experts),
            use_blk64_wires=args.blk64_wires,
            use_tma_ws=args.tma_ws,
            connect_timeout_s=args.connect_timeout,
            transport_only=bool(args.transport_only),
        ) as worker:
            worker.serve()
        return 0

    if args.test_transport:
        return _run_standalone_transport_test(args)

    launcher: _SshWs1Launcher | None = None
    if args.launch_ws1:
        w_args = [
            "--role",
            "ep-worker",
            "--coordinator-ip",
            args.bind_primary_ip,
            "--ep-port",
            str(args.ep_port),
            "--weight-port",
            str(args.weight_port),
            "--weight-mode",
            args.weight_mode,
            "--sub4-bits",
            str(args.sub4_bits),
            "--layer0-mode",
            args.layer0_mode,
            "--sub4-sparse-k",
            str(args.sub4_sparse_k),
            "--fwht64" if use_fwht64 else "--no-fwht64",
            "--fwht64-basis",
            args.fwht64_basis,
            "--preload-experts" if args.preload_experts else "--no-preload-experts",
            "--ws1-vram-expert-gb",
            str(args.ws1_vram_expert_gb),
            "--ws1-ram-expert-gb",
            str(args.ws1_ram_expert_gb),
        ]
        if args.blk64_wires is not None:
            w_args.append("--blk64-wires" if args.blk64_wires else "--no-blk64-wires")
        if args.tma_ws is not None:
            w_args.append("--tma-ws" if args.tma_ws else "--no-tma-ws")
        if args.sub4_codec is not None:
            w_args.extend(["--sub4-codec", args.sub4_codec])
        if args.dual_rail:
            w_args.extend(
                [
                    "--dual-rail",
                    "--coordinator-secondary-ip",
                    args.bind_secondary_ip,
                    "--ep-rail2-port",
                    str(args.ep_rail2_port),
                    "--weight-rail2-port",
                    str(args.weight_rail2_port),
                ]
            )
        if args.ws1_aot_cache_dir:
            w_args.extend(["--ws1-aot-cache-dir", args.ws1_aot_cache_dir])
        if args.salience_path:
            w_args.extend(
                [
                    "--salience-path",
                    args.salience_path,
                    "--salience-power",
                    str(args.salience_power),
                    "--salience-clamp",
                    str(args.salience_clamp),
                    "--salience-w2-mode",
                    str(args.salience_w2_mode),
                    "--salience-w2-prior-tokens",
                    str(args.salience_w2_prior_tokens),
                ]
            )
        launcher = _SshWs1Launcher(
            ssh_host=args.ws1_ssh_host,
            remote_python=args.ws1_python,
            remote_script=args.ws1_script or str(Path(__file__).resolve()),
            worker_args=w_args,
        )

    with DeepSeekV41FlashEp4Coordinator(
        args.checkpoint_dir,
        devices=devs,
        weight_mode=args.weight_mode,
        sub4_bits=args.sub4_bits,
        sub4_codec=args.sub4_codec,
        use_fwht64=use_fwht64,
        fwht64_basis=args.fwht64_basis,
        layer0_mode=args.layer0_mode,
        sub4_sparse_k=args.sub4_sparse_k,
        salience_path=args.salience_path,
        salience_power=args.salience_power,
        salience_clamp=parse_salience_clamp(args.salience_clamp),
        salience_w2_mode=args.salience_w2_mode,
        salience_w2_prior_tokens=args.salience_w2_prior_tokens,
        kv_cache_mode=args.kv_cache_mode,
        dense_tp2=bool(args.dense_tp2),
        tp2_attn=bool(args.tp2_attn),
        preload_experts=bool(args.preload_experts),
        use_cuda_graph=bool(args.cuda_graph),
        profile_breakdown=bool(args.profile_breakdown),
        use_dspark=bool(args.dspark),
        dspark_ram_offload=bool(args.dspark_ram_offload),
        dspark_weight_mode=args.dspark_weight_mode,
        dspark_sub4_codec=args.dspark_sub4_codec,
        dspark_confidence_threshold=args.dspark_confidence_threshold,
        use_blk64_wires=args.blk64_wires,
        use_fusion_pass=args.fusion_pass,
        use_tma_ws=args.tma_ws,
        microbatch_overlap=bool(args.microbatch_overlap),
        vram_expert_gb=args.vram_expert_gb,
        ram_expert_gb=args.ram_expert_gb,
        engram_io_backend=args.engram_io_backend,
        moe_io_backend=args.moe_io_backend,
        engram_dram_cache_mb=args.engram_dram_cache_mb,
        aot_cache_dir=args.aot_cache_dir,
        max_seq_len=args.max_seq_len,
        bind_primary_ip=args.bind_primary_ip,
        ep_port=args.ep_port,
        weight_port=args.weight_port,
        bind_secondary_ip=args.bind_secondary_ip if args.dual_rail else None,
        ep_rail2_port=args.ep_rail2_port,
        weight_rail2_port=args.weight_rail2_port,
        accept_timeout_s=args.connect_timeout,
        ws1_launcher=launcher,
    ) as coord:
        stream_cb = None
        if not args.no_stream:
            print(f"[stream] {args.prompt}", end="", flush=True)

            def _cb(piece: str) -> None:
                print(piece, end="", flush=True)

            stream_cb = _cb

        cold_res = coord.generate(
            args.prompt,
            chat=bool(args.chat),
            thinking_mode=args.thinking_mode,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stream_callback=stream_cb,
        )
        if not args.no_stream:
            print("", flush=True)
        _print_ep4_report(cold_res, label="COLD")

        final_out: dict[str, Any] = cold_res
        if args.warm_repeat:
            coord.reset_telemetry()
            if not args.no_stream:
                print(f"[stream warm] {args.prompt}", end="", flush=True)
            warm_res = coord.generate(
                args.prompt,
                chat=bool(args.chat),
                thinking_mode=args.thinking_mode,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                stream_callback=stream_cb,
            )
            if not args.no_stream:
                print("", flush=True)
            _print_ep4_report(warm_res, label="WARM")
            final_out = {"cold": cold_res, "warm": warm_res}

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
