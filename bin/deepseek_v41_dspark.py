#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM 120 zero-float-dequant VRAM-resident Sub-4 DSpark speculative engine for DeepSeek-V4.1-Flash-1214.

Implements the exact 3-layer DSpark MTP draft model (``mtp.0..2``, ``dspark_block_size=5``,
``dspark_target_layer_ids=[37, 38, 39]``, ``dspark_n_routed_experts=128``,
``dspark_num_experts_per_tok=3``, ``dspark_markov_rank=256``, ``dspark_noise_token_id=128799``)
and lossless greedy/stochastic speculative verification on our compiled SM 120 zero-float-dequant
stack:
- VRAM-resident Sub-4 (default ``trit5_sparse_outlier``, or zero-LUT ``tq1_0_sparse_outlier`` /
  ``tq1_0`` at exact ``2.375`` / ``1.875 bpw`` with ``k=2``, ``FWHT64`` ->
  ~3.75 GiB total VRAM for all 384 MTP experts, ZERO PCIe streaming during draft; loads directly
  from flat AOT ``mtp_00..02.bin`` via ``AotFlatExpertArchive.read_aot_mtp_expert_bytes`` when
  present, or packs on GPU from checkpoint safetensors).
- 100% compiler-emitted zero-BF16 forward pass inside ``DSparkBlock``:
  - Block-64 ``INT8`` + ``UE8M0`` residual stream (``run_sm120_hc_mix_pre_norm``,
    ``run_sm120_hc_post_blk64_i8``),
  - ``Q1.14`` fixed-point RoPE + ``NVFP4`` KV + ``INT8`` ``Q`` sparse attention
    (``run_sm120_q_rope_i8``, ``run_sm120_kv_norm_rope_nvfp4``,
    ``run_sm120_nvfp4_sparse_attn_i8(q_is_i8=True, rope_is_q14=True)``),
  - Compiled ``INT8`` MoE Router (``run_sm120_moe_router_i8``),
  - Fused shared expert (``run_sm120_moe_fused_w13_swiglu(weight_kind="mxfp8", w_scale_row_block=32)``),
  - 2-launch zero-CPU-sync CUDA-Graph-capturable Grouped Indirect MoE
    (``run_sm120_moe_grouped_w13_swiglu`` + ``run_sm120_moe_grouped_w2_reduce(out_mode="i8")``),
  - Compiled ``INT8`` ``lm_head`` & ``markov_head`` (``run_sm120_i8_perchannel_gemm(..., out_mode="i32")``)
    + ``run_sm120_gumbel_max_i32``.

This module lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any, Literal, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DIR = _REPO_ROOT / "compiler"
if str(_COMPILER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPILER_DIR))

import torch
import torch.nn.functional as F

from mesh_compiler.basis_gauge_types import RAD_FWHT64_BASIS
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.sm120_compiler_passes import (
    FusedEpilogueGemm,
    FusedHorizontalGemm,
    FusionPassResult,
    run_sm120_fusion_pass,
)
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    emit_sm120_gumbel_max_i32_cuda,
    emit_sm120_hc_mix_pre_norm_cuda,
    emit_sm120_hc_post_blk64_i8_cuda,
    emit_sm120_hc_sinkhorn_cuda,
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
    run_sm120_gumbel_max_i32,
    run_sm120_hc_mix_pre_norm,
    run_sm120_hc_post_blk64_i8,
    run_sm120_kv_norm_rope_nvfp4,
    run_sm120_moe_router_i8,
    run_sm120_nvfp4_sparse_attn_i8,
    run_sm120_q_rope_i8,
    run_sm120_quant_blk64_i8,
    run_sm120_swar_rmsnorm_blk64,
)
from mesh_compiler.sm120_moe_offload import (
    AotFlatExpertArchive,
    Fwht64BasisKind,
    GpuMoESlabInfo,
    SEPARATE_STREAMS_LAYOUT_ID,
    _ALIGN_BYTES,
    _EXPERT_1214_PROJS,
    _FP4_E2M1_LUT_VALS,
    _MASK64,
    _Mxfp4SlotLayout,
    _Safetensors1214ExpertIndex,
    _Sub4SlotLayout,
    _get_fwht64_matrix,
    _mxfp4_layout_digest,
    _probe_sub4_slot_layout,
    decode_mxfp4_tensor,
    extract_codec_fwht64_mask,
    normalize_fwht64_basis,
    normalize_sub4_codec_name,
    pack_phase3_sub4_tensor,
    require_sm120_cuda,
    resolve_phase3_sub4_codec_expr,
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
    run_sm120_i8_perchannel_gemm,
    run_sm120_moe_fused_w13_swiglu,
    run_sm120_moe_grouped_w13_swiglu,
    run_sm120_moe_grouped_w2_reduce,
    run_sm120_mxfp4_gemm,
    run_sm120_mxfp8_gemm,
)
from mesh_compiler.tile_morphism_ir import (
    WireFormat,
    WireOpKind,
    WireOpNode,
)

KvCacheMode = Literal["nvfp4", "bf16"]
MtpWeightMode = Literal["mxfp4_native", "sm120_sub4"]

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
HEAD_LOGITS_VOCAB_CHUNK = 16384
DEFAULT_GUMBEL_WINDOW = 16.0
Q15_16_INV_SCALE = 1.0 / 65536.0
_QUANT_CHUNK_ROWS = 16384

_RE_PTX_I2F = re.compile(rb"\bcvt\.r[nzmp]\.f(?:16|32|64)\.[su](?:8|16|32|64)\b")
_RE_PTX_F2I = re.compile(rb"\bcvt\.r[nzmp]i\.[su](?:8|16|32|64)\.f(?:16|32|64)\b")
_RE_PTX_F32_TO_BF16 = re.compile(rb"\bcvt\.rn\.bf16\.f32\b")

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


def _require_sm120_device(device: int | str | torch.device) -> torch.device:
    dev = require_sm120_cuda(device)
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) != (12, 0):
        raise NotImplementedError(
            f"TODO: DSparkSpeculativeEngine targets CUDA SM 120 only; got sm_{major}{minor} on {dev}."
        )
    return dev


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
            f"SM 120 zero-float-dequant PTX audit FAILED for DSpark kernel {label!r} "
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


def _read_safetensors_subset_seek(shard_path: Path, keys: Sequence[str]) -> tuple[dict[str, torch.Tensor], int]:
    """Read selected tensors via direct seek/read (zero mmap, fail-closed on missing/corrupt entries)."""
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


def _precompute_dspark_freqs_cis(
    rope_head_dim: int,
    seqlen: int,
    rope_theta: float,
    device: torch.device,
) -> torch.Tensor:
    """Exact non-YaRN RoPE complex exponentials for legacy bf16 mode."""
    freqs = 1.0 / (rope_theta ** (torch.arange(0, rope_head_dim, 2, dtype=torch.float32, device=device) / rope_head_dim))
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles).contiguous()


def _apply_rotary_emb_legacy(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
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


def _rms_norm_legacy(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight * xf).to(dtype)


def _quantize_2d_table_blk64(
    weight: torch.Tensor,
    compiled: Sm120CompiledKernel,
    *,
    prng_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked load-time block-64 INT8 + UE8M0 quantization on ``weight.device``."""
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
    """Chunked load-time per-row symmetric INT8 quantization on ``weight.device`` (bounded peak VRAM)."""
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


def get_dspark_topk_idxs(
    window_size: int,
    bsz: int,
    block_size: int,
    last_main_pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact DSpark sliding-window + bidirectional self-KV index matrix matching ``model.py``."""
    if last_main_pos < 0:
        raise ValueError(f"last_main_pos must be >= 0, got {last_main_pos}")
    n_win = min(window_size, last_main_pos + 1)
    matrix = torch.cat(
        [
            torch.arange(n_win, device=device, dtype=torch.int32),
            window_size + torch.arange(block_size, device=device, dtype=torch.int32),
        ]
    )
    return matrix.view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


@dataclass(frozen=True)
class DSparkConfig:
    """Exact DSpark MTP configuration parsed from DeepSeek-V4.1-Flash-1214 ``config.json``."""

    n_layers: int
    n_mtp_layers: int
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    dspark_n_routed_experts: int
    dspark_num_experts_per_tok: int
    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    window_size: int
    rope_theta: float
    norm_eps: float
    swiglu_limit: float
    score_func: str
    norm_topk_prob: bool
    route_scale: float
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str | Path) -> DSparkConfig:
        cfg_path = Path(checkpoint_dir) / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 config.json at {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw["text_config"] if "text_config" in raw else raw
        n_layers = int(tc["num_hidden_layers"])
        n_mtp = int(tc["num_nextn_predict_layers"])
        block_size = int(tc["dspark_block_size"])
        target_ids = tuple(int(v) for v in tc["dspark_target_layer_ids"])
        if n_mtp <= 0 or block_size <= 0 or not target_ids:
            raise ValueError(
                f"Invalid DSpark config in {cfg_path}: n_mtp={n_mtp}, "
                f"dspark_block_size={block_size}, dspark_target_layer_ids={target_ids}"
            )
        compress_ratios = tuple(int(v) for v in tc["compress_ratios"])
        if len(compress_ratios) < n_layers + n_mtp:
            raise ValueError(
                f"compress_ratios length {len(compress_ratios)} < n_layers + n_mtp_layers ({n_layers + n_mtp})"
            )
        for s in range(n_mtp):
            if compress_ratios[n_layers + s] != 0:
                raise ValueError(
                    f"DSpark stage mtp.{s} requires compress_ratio=0, got {compress_ratios[n_layers + s]}"
                )
        return cls(
            n_layers=n_layers,
            n_mtp_layers=n_mtp,
            dspark_block_size=block_size,
            dspark_noise_token_id=int(tc["dspark_noise_token_id"]),
            dspark_target_layer_ids=target_ids,
            dspark_markov_rank=int(tc["dspark_markov_rank"]),
            dspark_n_routed_experts=int(tc["dspark_n_routed_experts"]),
            dspark_num_experts_per_tok=int(tc["dspark_num_experts_per_tok"]),
            vocab_size=int(tc["vocab_size"]),
            dim=int(tc["hidden_size"]),
            moe_inter_dim=int(tc["moe_intermediate_size"]),
            n_heads=int(tc["num_attention_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_head_dim=int(tc["qk_rope_head_dim"]),
            q_lora_rank=int(tc["q_lora_rank"]),
            o_lora_rank=int(tc["o_lora_rank"]),
            o_groups=int(tc["o_groups"]),
            window_size=int(tc["sliding_window"]),
            rope_theta=float(tc["rope_theta"]),
            norm_eps=float(tc["rms_norm_eps"]),
            swiglu_limit=float(tc["swiglu_limit"]),
            score_func=str(tc["scoring_func"]),
            norm_topk_prob=bool(tc["norm_topk_prob"]),
            route_scale=float(tc["routed_scaling_factor"]),
            hc_mult=int(tc["hc_mult"]),
            hc_sinkhorn_iters=int(tc["hc_sinkhorn_iters"]),
            hc_eps=float(tc["hc_eps"]),
        )


@dataclass
class DSparkDraftResult:
    """Output of a single ``DSparkSpeculativeEngine.draft_step`` call."""

    draft_token_ids: torch.Tensor  # [B, K_draft + 1] long: [last_token_id, d1..dK]
    draft_logits: torch.Tensor  # [B, K_draft, vocab_size] int32 (Q15.16) or float32 (post-Markov bias)
    confidence: torch.Tensor  # [B, block_size] float32 raw confidence head scores
    k_draft: int
    draft_ms: float
    draft_logits_scale: float = 1.0


@dataclass
class DSparkVerifyResult:
    """Output of ``DSparkSpeculativeEngine.verify_draft_and_select``."""

    emitted_token_ids: torch.Tensor  # [B, n_acc + 1] long (exact for B=1; min-prefix padded for B>1)
    accepted_draft_count: int
    num_emitted: int
    next_token_id: int
    n_drafted: int
    accepted_mask: torch.Tensor  # [B, K_draft] bool
    verify_ms: float
    emitted_tokens_per_batch: list[list[int]]
    accepted_counts: torch.Tensor  # [B] long


@dataclass
class DSparkStats:
    """Cumulative DSpark speculative decoding telemetry."""

    total_draft_steps: int = 0
    total_drafted_tokens: int = 0
    total_accepted_draft_tokens: int = 0
    total_emitted_tokens: int = 0
    draft_ms_total: float = 0.0
    verify_ms_total: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted_tokens <= 0:
            return 0.0
        return float(self.total_accepted_draft_tokens) / float(self.total_drafted_tokens)

    @property
    def avg_tokens_per_verify_step(self) -> float:
        if self.total_draft_steps <= 0:
            return 0.0
        return float(self.total_emitted_tokens) / float(self.total_draft_steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_draft_steps": self.total_draft_steps,
            "total_drafted_tokens": self.total_drafted_tokens,
            "total_accepted_draft_tokens": self.total_accepted_draft_tokens,
            "total_emitted_tokens": self.total_emitted_tokens,
            "acceptance_rate": self.acceptance_rate,
            "avg_tokens_per_verify_step": self.avg_tokens_per_verify_step,
            "draft_ms_total": self.draft_ms_total,
            "verify_ms_total": self.verify_ms_total,
        }


@dataclass
class _StageWindowKvSnapshot:
    kv_cache_mode: KvCacheMode
    bf16: torch.Tensor | None
    fp4: torch.Tensor | None
    sf: torch.Tensor | None
    gscale: torch.Tensor | None


@dataclass
class DSparkKvSnapshot:
    """Exact snapshot of all ``mtp.{0,1,2}`` window KV caches for lossless rollback."""

    stages: tuple[_StageWindowKvSnapshot, ...]
    prng_state: int


class _StageWindowKvCache:
    """Per-stage sliding-window KV ring buffer + trailing draft self-KV scratch slots (zero torch.cat)."""

    def __init__(
        self,
        *,
        mode: KvCacheMode,
        max_batch_size: int,
        window_size: int,
        block_size: int,
        head_dim: int,
        device: torch.device,
    ) -> None:
        self.mode: KvCacheMode = mode
        self.max_batch_size = int(max_batch_size)
        self.window_size = int(window_size)
        self.block_size = int(block_size)
        self.total_len = self.window_size + self.block_size
        self.head_dim = int(head_dim)
        self.device = device
        self.bf16: torch.Tensor | None = None
        self.fp4: torch.Tensor | None = None
        self.sf: torch.Tensor | None = None
        self.gscale: torch.Tensor | None = None
        if mode == "bf16":
            self.bf16 = torch.zeros(
                (self.max_batch_size, self.total_len, self.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
        elif mode == "nvfp4":
            self.fp4 = torch.zeros(
                (self.max_batch_size, self.total_len, self.head_dim // 2),
                dtype=torch.uint8,
                device=device,
            )
            self.sf = torch.zeros(
                (self.max_batch_size, self.total_len, self.head_dim // 16),
                dtype=torch.uint8,
                device=device,
            )
            self.gscale = torch.zeros(
                (self.max_batch_size, self.total_len),
                dtype=torch.float32,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported kv_cache_mode={mode!r}; expected 'nvfp4' or 'bf16'")

    @property
    def nbytes(self) -> int:
        total = 0
        for t in (self.bf16, self.fp4, self.sf, self.gscale):
            if t is not None:
                total += int(t.numel()) * int(t.element_size())
        return total

    def reset(self) -> None:
        for t in (self.bf16, self.fp4, self.sf, self.gscale):
            if t is not None:
                t.zero_()

    @staticmethod
    def _write_ring_tensor(dst: torch.Tensor, src: torch.Tensor, start_pos: int, window_size: int) -> None:
        bsz = int(src.size(0))
        seqlen = int(src.size(1))
        if seqlen <= 0:
            return
        if seqlen == 1:
            dst[:bsz, start_pos % window_size] = src[:, 0]
            return
        if seqlen >= window_size:
            tail = src[:, -window_size:]
            cutoff = (start_pos + seqlen) % window_size
            if cutoff == 0:
                dst[:bsz, :window_size] = tail
            else:
                first_n = window_size - cutoff
                dst[:bsz, cutoff:window_size] = tail[:, :first_n]
                dst[:bsz, :cutoff] = tail[:, first_n:]
            return
        slot0 = start_pos % window_size
        if slot0 + seqlen <= window_size:
            dst[:bsz, slot0 : slot0 + seqlen] = src
        else:
            first_n = window_size - slot0
            second_n = seqlen - first_n
            dst[:bsz, slot0:window_size] = src[:, :first_n]
            dst[:bsz, :second_n] = src[:, first_n:]

    def write_bf16(self, kv_bf16: torch.Tensor, start_pos: int) -> None:
        assert self.bf16 is not None
        self._write_ring_tensor(self.bf16, kv_bf16, start_pos, self.window_size)

    def write_nvfp4(
        self,
        kv_fp4: torch.Tensor,
        kv_sf: torch.Tensor,
        kv_gscale: torch.Tensor,
        start_pos: int,
    ) -> None:
        assert self.fp4 is not None and self.sf is not None and self.gscale is not None
        self._write_ring_tensor(self.fp4, kv_fp4, start_pos, self.window_size)
        self._write_ring_tensor(self.sf, kv_sf, start_pos, self.window_size)
        self._write_ring_tensor(self.gscale, kv_gscale, start_pos, self.window_size)

    def snapshot(self) -> _StageWindowKvSnapshot:
        w = self.window_size
        return _StageWindowKvSnapshot(
            kv_cache_mode=self.mode,
            bf16=None if self.bf16 is None else self.bf16[:, :w].clone(),
            fp4=None if self.fp4 is None else self.fp4[:, :w].clone(),
            sf=None if self.sf is None else self.sf[:, :w].clone(),
            gscale=None if self.gscale is None else self.gscale[:, :w].clone(),
        )

    def restore(self, snap: _StageWindowKvSnapshot) -> None:
        if snap.kv_cache_mode != self.mode:
            raise ValueError(f"Snapshot kv_cache_mode={snap.kv_cache_mode!r} != cache mode {self.mode!r}")
        w = self.window_size
        if self.bf16 is not None and snap.bf16 is not None:
            self.bf16[:, :w].copy_(snap.bf16)
        if self.fp4 is not None and snap.fp4 is not None:
            self.fp4[:, :w].copy_(snap.fp4)
        if self.sf is not None and snap.sf is not None:
            self.sf[:, :w].copy_(snap.sf)
        if self.gscale is not None and snap.gscale is not None:
            self.gscale[:, :w].copy_(snap.gscale)


def _build_dspark_stage_fusion_plan(
    cfg: DSparkConfig,
    *,
    use_blk64_wires: bool,
) -> FusionPassResult:
    """Build a model-agnostic ``WireOpNode`` stage DAG and run Pass #3 ``run_sm120_fusion_pass``."""
    wire_fmt = WireFormat.BLK64_I8_UE8M0 if use_blk64_wires else WireFormat.ROW_I8_F32
    nodes = (
        WireOpNode(
            op_id="wq_a",
            kind=WireOpKind.GEMM,
            inputs=("x_attn",),
            outputs=("qr_pre",),
            m=cfg.dspark_block_size,
            n=cfg.q_lora_rank,
            k=cfg.dim,
            input_wire_format=wire_fmt,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wq_a",
        ),
        WireOpNode(
            op_id="wkv",
            kind=WireOpKind.GEMM,
            inputs=("x_attn",),
            outputs=("skv_pre",),
            m=cfg.dspark_block_size,
            n=cfg.head_dim,
            k=cfg.dim,
            input_wire_format=wire_fmt,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wkv",
        ),
        WireOpNode(
            op_id="kv_norm_rope",
            kind=WireOpKind.KV_NORM_ROPE_PACK,
            inputs=("skv_pre",),
            outputs=("skv_nvfp4",),
            m=cfg.dspark_block_size,
            n=cfg.head_dim,
            k=cfg.head_dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.BLK16_NVFP4,
            can_fuse_epilogue=True,
            attrs=(("head_dim", cfg.head_dim),),
        ),
        WireOpNode(
            op_id="q_norm",
            kind=WireOpKind.NORM,
            inputs=("qr_pre",),
            outputs=("qr",),
            m=cfg.dspark_block_size,
            n=cfg.q_lora_rank,
            k=cfg.q_lora_rank,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.ROW_I8_F32,
        ),
        WireOpNode(
            op_id="wq_b",
            kind=WireOpKind.GEMM,
            inputs=("qr",),
            outputs=("q_pre",),
            m=cfg.dspark_block_size,
            n=cfg.n_heads * cfg.head_dim,
            k=cfg.q_lora_rank,
            h_q=cfg.n_heads,
            input_wire_format=wire_fmt,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wq_b",
        ),
        WireOpNode(
            op_id="q_rope",
            kind=WireOpKind.ROPE,
            inputs=("q_pre",),
            outputs=("q_rope_out",),
            m=cfg.dspark_block_size,
            n=cfg.n_heads * cfg.head_dim,
            k=cfg.head_dim,
            h_q=cfg.n_heads,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.ROW_I8_F32,
            can_fuse_epilogue=True,
            attrs=(("head_dim", cfg.head_dim), ("q_sc_per_head", True)),
        ),
        WireOpNode(
            op_id="wo_b",
            kind=WireOpKind.GEMM,
            inputs=("oa",),
            outputs=("y_attn",),
            m=cfg.dspark_block_size,
            n=cfg.dim,
            k=cfg.o_groups * cfg.o_lora_rank,
            input_wire_format=wire_fmt,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="mxfp8",
            weight_id="attn.wo_b",
        ),
        WireOpNode(
            op_id="hc_post_attn",
            kind=WireOpKind.HC_POST,
            inputs=("y_attn", "h_stream"),
            outputs=("h_attn",),
            m=cfg.dspark_block_size,
            n=cfg.dim,
            k=cfg.dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.BLK64_I8_UE8M0,
            can_fuse_epilogue=True,
        ),
        WireOpNode(
            op_id="grouped_w2",
            kind=WireOpKind.GROUPED_MOE_W2,
            inputs=("moe_mid",),
            outputs=("y_moe",),
            m=cfg.dspark_block_size,
            n=cfg.dim,
            k=cfg.moe_inter_dim,
            input_wire_format=wire_fmt,
            output_wire_format=WireFormat.ROW_I8_F32,
            weight_codec="sub4",
            weight_id="ffn.w2",
        ),
        WireOpNode(
            op_id="hc_post_ffn",
            kind=WireOpKind.HC_POST,
            inputs=("y_moe", "h_attn"),
            outputs=("h_ffn",),
            m=cfg.dspark_block_size,
            n=cfg.dim,
            k=cfg.dim,
            input_wire_format=WireFormat.ROW_I8_F32,
            output_wire_format=WireFormat.BLK64_I8_UE8M0,
            can_fuse_epilogue=True,
        ),
    )
    return run_sm120_fusion_pass(nodes, promote_block64=use_blk64_wires)


@dataclass
class _DSparkKernelSuite:
    """All SM 120 zero-float-dequant compiled kernels & workspace used by ``DSparkSpeculativeEngine``."""

    device: torch.device
    workspace: Sm120WireGemmWorkspace
    mxfp8_i8_to_i8: Sm120CompiledKernel
    mxfp8_wo_a_i8_to_i8: Sm120CompiledKernel | None
    shared_w13_swiglu: Sm120CompiledKernel
    moe_grouped_w13: Sm120CompiledKernel
    moe_grouped_w2: Sm120CompiledKernel
    i8_pc_i32: Sm120CompiledKernel
    quant_blk64_bf16: Sm120CompiledKernel
    hc_mix_pre_norm: Sm120CompiledKernel
    hc_post_blk64_i8: Sm120CompiledKernel
    swar_rmsnorm_i8_dim: Sm120CompiledKernel
    swar_rmsnorm_i8_q: Sm120CompiledKernel
    kv_norm_rope_nvfp4: Sm120CompiledKernel | None
    q_rope_i8: Sm120CompiledKernel | None
    nvfp4_sparse_attn_i8: Sm120CompiledKernel | None
    moe_router_i8: Sm120CompiledKernel
    gumbel_max_i32: Sm120CompiledKernel
    # Legacy bf16 / zero_bf16_wire=False kernels (only compiled when requested)
    mxfp8_i8_to_bf16: Sm120CompiledKernel | None
    mxfp8_bf16_to_i8: Sm120CompiledKernel | None
    mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel | None
    mxfp4_i8_to_i8: Sm120CompiledKernel | None
    swar_rmsnorm_bf16_dim: Sm120CompiledKernel | None
    swar_swiglu: Sm120CompiledKernel | None
    swar_weighted_sum_k_bf16: Sm120CompiledKernel | None
    swar_gumbel_max: Sm120CompiledKernel | None
    hc_sinkhorn: Sm120CompiledKernel | None
    kv_quant_nvfp4: Sm120CompiledKernel | None
    sparse_attn_bf16: Sm120CompiledKernel | None
    audit_entries: tuple[dict[str, Any], ...]
    # Wave B Pass #1 (blk64_i8 wires) & Pass #3 (horizontal dual-GEMM & epilogue fusion)
    mxfp8_i8_to_blk64: Sm120CompiledKernel | None = None
    mxfp8_blk64_to_blk64: Sm120CompiledKernel | None = None
    mxfp8_wo_a_i8_to_blk64: Sm120CompiledKernel | None = None
    hc_mix_pre_norm_blk64: Sm120CompiledKernel | None = None
    hc_post_blk64_from_blk64: Sm120CompiledKernel | None = None
    swar_rmsnorm_blk64_dim: Sm120CompiledKernel | None = None
    swar_rmsnorm_blk64_q: Sm120CompiledKernel | None = None
    kv_norm_rope_nvfp4_blk64: Sm120CompiledKernel | None = None
    q_rope_blk64: Sm120CompiledKernel | None = None
    moe_router_blk64: Sm120CompiledKernel | None = None
    fused_wq_a_wkv: Sm120CompiledKernel | None = None
    fused_wq_a_wkv_ep2: str = "none"
    fused_wkv_kvnorm: Sm120CompiledKernel | None = None
    fused_wq_b_qrope: Sm120CompiledKernel | None = None
    fused_wo_b_hc_post: Sm120CompiledKernel | None = None
    moe_grouped_w2_hc: Sm120CompiledKernel | None = None
    fusion_plan: FusionPassResult | None = None


@dataclass
class _ExpertStageSlab:
    """Contiguous VRAM-resident (or pinned-DDR5-offloaded) MTP expert slab for 2-launch grouped MoE."""

    weight_mode: MtpWeightMode
    ram_offload: bool
    num_experts: int
    slot_bytes: int
    slab_info: GpuMoESlabInfo | None  # non-None when VRAM-resident (0 PCIe traffic!)
    host_arena: torch.Tensor | None  # [128, slot_bytes] uint8 pinned host when ram_offload=True
    mxfp4_layout: _Mxfp4SlotLayout | None = None
    sub4_layout: _Sub4SlotLayout | None = None

    @property
    def vram_bytes(self) -> int:
        if self.ram_offload or self.slab_info is None:
            return 0
        return int(self.slab_info.vram_arena.numel()) + int(self.slab_info.expert_to_slot.numel()) * 4

    @property
    def ram_bytes(self) -> int:
        if not self.ram_offload or self.host_arena is None:
            return 0
        return int(self.host_arena.numel())


@dataclass
class _DSparkStageWeights:
    stage_id: int
    # Norms (BF16 raw weights consumed inside compiled CUDA kernels)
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
    # Optional legacy F32 hc_fn (only when zero_bf16_wire=False)
    hc_attn_fn_f32: torch.Tensor | None
    hc_ffn_fn_f32: torch.Tensor | None
    # Attention (native MXFP8 uint8 + F32 attn_sink)
    attn_sink: torch.Tensor
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    wo_a_w: torch.Tensor  # [o_groups, o_lora_rank, group_in] uint8
    wo_a_s: torch.Tensor  # [o_groups, o_lora_rank // 32, group_in // 32] uint8
    wo_b_w: torch.Tensor
    wo_b_s: torch.Tensor
    # MoE gate (pre-quantized INT8 + F32 bias), shared expert (native MXFP8), routed experts (VRAM slab)
    gate_w_i8: torch.Tensor  # [128, 5120] int8
    gate_w_sc: torch.Tensor  # [128] f32
    gate_bias_f32: torch.Tensor  # [128] f32
    gate_w_f32: torch.Tensor | None  # only when zero_bf16_wire=False
    shared_w1_w: torch.Tensor
    shared_w1_s: torch.Tensor
    shared_w2_w: torch.Tensor
    shared_w2_s: torch.Tensor
    shared_w3_w: torch.Tensor
    shared_w3_s: torch.Tensor
    routed_slab: _ExpertStageSlab
    window_kv: _StageWindowKvCache


def _build_slab_info_from_arena(
    *,
    stage_id: int,
    weight_mode: MtpWeightMode,
    arena: torch.Tensor,
    expert_to_slot: torch.Tensor,
    mxfp4_layout: _Mxfp4SlotLayout | None,
    sub4_layout: _Sub4SlotLayout | None,
) -> GpuMoESlabInfo:
    num_slots = int(arena.size(0))
    slot_bytes = int(arena.size(1))
    base_ptr = int(arena.data_ptr())
    if weight_mode == "mxfp4_native":
        assert mxfp4_layout is not None
        lay = mxfp4_layout
        return GpuMoESlabInfo(
            layer=stage_id,
            weight_mode="mxfp4_native",
            num_vram_slots=num_slots,
            slot_stride_bytes=slot_bytes,
            vram_arena=arena,
            vram_base_ptr=base_ptr,
            expert_to_slot=expert_to_slot,
            w1_shape=lay.w1_shape,
            w3_shape=lay.w3_shape,
            w2_shape=lay.w2_shape,
            w1_base_ptr=base_ptr + lay.tensor_offsets[0],
            w3_base_ptr=base_ptr + lay.tensor_offsets[2],
            w2_base_ptr=base_ptr + lay.tensor_offsets[4],
            w1_scale_base_ptr=base_ptr + lay.tensor_offsets[1],
            w3_scale_base_ptr=base_ptr + lay.tensor_offsets[3],
            w2_scale_base_ptr=base_ptr + lay.tensor_offsets[5],
            w1_weight_offset=lay.tensor_offsets[0],
            w1_scale_offset=lay.tensor_offsets[1],
            w3_weight_offset=lay.tensor_offsets[2],
            w3_scale_offset=lay.tensor_offsets[3],
            w2_weight_offset=lay.tensor_offsets[4],
            w2_scale_offset=lay.tensor_offsets[5],
            layout_id="mxfp4_native",
        )
    assert sub4_layout is not None
    slay = sub4_layout
    w1_sp = {sn: base_ptr + slay.proj_offsets["w1"] + so for sn, so, _sl in slay.proj_stream_offsets["w1"]}
    w3_sp = {sn: base_ptr + slay.proj_offsets["w3"] + so for sn, so, _sl in slay.proj_stream_offsets["w3"]}
    w2_sp = {sn: base_ptr + slay.proj_offsets["w2"] + so for sn, so, _sl in slay.proj_stream_offsets["w2"]}
    return GpuMoESlabInfo(
        layer=stage_id,
        weight_mode="sm120_sub4",
        num_vram_slots=num_slots,
        slot_stride_bytes=slot_bytes,
        vram_arena=arena,
        vram_base_ptr=base_ptr,
        expert_to_slot=expert_to_slot,
        w1_shape=slay.w1_shape,
        w3_shape=slay.w3_shape,
        w2_shape=slay.w2_shape,
        w1_base_ptr=base_ptr + slay.proj_offsets["w1"],
        w3_base_ptr=base_ptr + slay.proj_offsets["w3"],
        w2_base_ptr=base_ptr + slay.proj_offsets["w2"],
        w1_scale_base_ptr=w1_sp.get("bulk_scale", w1_sp.get("scale", 0)),
        w3_scale_base_ptr=w3_sp.get("bulk_scale", w3_sp.get("scale", 0)),
        w2_scale_base_ptr=w2_sp.get("bulk_scale", w2_sp.get("scale", 0)),
        w1_blob_offset=slay.proj_offsets["w1"],
        w3_blob_offset=slay.proj_offsets["w3"],
        w2_blob_offset=slay.proj_offsets["w2"],
        w1_stream_offsets=slay.proj_stream_offsets["w1"],
        w3_stream_offsets=slay.proj_stream_offsets["w3"],
        w2_stream_offsets=slay.proj_stream_offsets["w2"],
        w1_stream_ptrs=w1_sp,
        w3_stream_ptrs=w3_sp,
        w2_stream_ptrs=w2_sp,
        codec_expr=slay.codec_expr,
        sub4_codec_name=slay.sub4_codec_name,
        uses_fwht64=slay.uses_fwht64,
        layout_id=slay.layout_id,
    )


def _grouped_moe_emitter_accepts_copacked(fn: Any) -> bool:
    return "copacked" in inspect.signature(fn).parameters


def _lookup_external_kernel(bundle: Any, *names: str) -> Sm120CompiledKernel | None:
    if bundle is None:
        return None
    for name in names:
        val = bundle.get(name) if isinstance(bundle, Mapping) else getattr(bundle, name, None)
        if isinstance(val, Sm120CompiledKernel):
            return val
    return None


def _lookup_external_workspace(device: torch.device, *bundles: Any) -> Sm120WireGemmWorkspace | None:
    for b in bundles:
        if b is None:
            continue
        if isinstance(b, Sm120WireGemmWorkspace) and b.dev_idx == device.index:
            return b
        ws = b.get("workspace") if isinstance(b, Mapping) else getattr(b, "workspace", None)
        if isinstance(ws, Sm120WireGemmWorkspace) and ws.dev_idx == device.index:
            return ws
    return None


class DSparkSpeculativeEngine:
    """SM 120 zero-float-dequant VRAM-resident Sub-4 DSpark speculative draft/verify engine."""

    def __init__(
        self,
        *,
        cfg: DSparkConfig,
        device: torch.device,
        embed_weight: torch.Tensor | None,
        head_weight: torch.Tensor | None,
        embed_q: torch.Tensor | None,
        embed_s: torch.Tensor | None,
        head_w_i8: torch.Tensor | None,
        head_w_sc: torch.Tensor | None,
        kernels: _DSparkKernelSuite,
        main_proj_w: torch.Tensor,
        main_proj_s: torch.Tensor,
        main_norm_w: torch.Tensor,
        stages: tuple[_DSparkStageWeights, ...],
        final_norm_w: torch.Tensor,
        markov_embed_w: torch.Tensor | None,
        markov_embed_i8: torch.Tensor,
        markov_embed_sc: torch.Tensor,
        markov_head_w_f32: torch.Tensor | None,
        markov_head_w_i8: torch.Tensor,
        markov_head_w_sc: torch.Tensor,
        confidence_proj_w_f32: torch.Tensor,
        rope_cos_i16: torch.Tensor,
        rope_sin_i16: torch.Tensor,
        freqs_cis: torch.Tensor | None,
        kv_cache_mode: KvCacheMode,
        ram_offload_mtp_experts: bool,
        mtp_weight_mode: MtpWeightMode,
        mtp_sub4_codec: str,
        mtp_sub4_sparse_k: int,
        mtp_fwht64: bool,
        mtp_fwht64_basis: Fwht64BasisKind = "rad",
        mtp_sub4_copacked: bool = False,
        mtp_sub4_layout: str | None = None,
        use_blk64_wires: bool = False,
        use_fusion_pass: bool = False,
        use_tma_ws: bool | None = None,
        zero_bf16_wire: bool,
        mtp_aot_hits: int,
        mtp_sub4_quant_s: float,
        max_seq_len: int,
        max_batch_size: int,
        mxfp8_runner: Any,
        mxfp4_runner: Any,
        vram_bytes: int,
        ram_bytes: int,
        load_seconds: float,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.embed_weight = embed_weight
        self.head_weight = head_weight
        self.embed_q = embed_q
        self.embed_s = embed_s
        self.head_w_i8 = head_w_i8
        self.head_w_sc = head_w_sc
        self._kernels = kernels
        self.main_proj_w = main_proj_w
        self.main_proj_s = main_proj_s
        self.main_norm_w = main_norm_w
        self.stages = stages
        self.final_norm_w = final_norm_w
        self.markov_embed_w = markov_embed_w
        self.markov_embed_i8 = markov_embed_i8
        self.markov_embed_sc = markov_embed_sc
        self.markov_head_w_f32 = markov_head_w_f32
        self.markov_head_w_i8 = markov_head_w_i8
        self.markov_head_w_sc = markov_head_w_sc
        self.confidence_proj_w_f32 = confidence_proj_w_f32
        self.rope_cos_i16 = rope_cos_i16
        self.rope_sin_i16 = rope_sin_i16
        self.freqs_cis = freqs_cis
        self.kv_cache_mode: KvCacheMode = kv_cache_mode
        self.ram_offload_mtp_experts = bool(ram_offload_mtp_experts)
        self.mtp_weight_mode: MtpWeightMode = mtp_weight_mode
        self.mtp_sub4_codec: str = str(mtp_sub4_codec)
        self.mtp_sub4_sparse_k: int = int(mtp_sub4_sparse_k)
        self.mtp_fwht64: bool = bool(mtp_fwht64)
        self.mtp_fwht64_basis: Fwht64BasisKind = normalize_fwht64_basis(mtp_fwht64_basis)
        self.mtp_sub4_copacked: bool = bool(mtp_sub4_copacked)
        self.mtp_sub4_layout: str | None = mtp_sub4_layout
        self.use_blk64_wires: bool = bool(use_blk64_wires and zero_bf16_wire and kv_cache_mode == "nvfp4")
        self.wire_mode: str = "blk64_i8" if self.use_blk64_wires else "i8"
        self.use_fusion_pass: bool = bool(use_fusion_pass and zero_bf16_wire and kv_cache_mode == "nvfp4")
        self.use_tma_ws: bool | None = use_tma_ws
        self.zero_bf16_wire: bool = bool(zero_bf16_wire and kv_cache_mode == "nvfp4")
        self.mtp_aot_hits: int = int(mtp_aot_hits)
        self.mtp_sub4_quant_s: float = float(mtp_sub4_quant_s)
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = int(max_batch_size)
        self._ext_mxfp8_runner = mxfp8_runner if callable(mxfp8_runner) else None
        self._ext_mxfp4_runner = mxfp4_runner if callable(mxfp4_runner) else None
        self.vram_bytes = int(vram_bytes)
        self.ram_bytes = int(ram_bytes)
        self.load_seconds = float(load_seconds)
        self.stats = DSparkStats()
        self._prng_state: int = 0x5A17D501
        self._closed = False
        self.pytorch_hot_path_bf16_ops: int = 0

        # Pre-allocated small GPU helper buffers for zero-alloc hot path.
        with torch.cuda.device(self.device), allow_compiler_frontend("deepseek_v41_dspark_scratch"):
            self._q16_scale_buf = torch.full(
                (max(self.max_batch_size * self.cfg.dspark_block_size, 16),),
                Q15_16_INV_SCALE,
                dtype=torch.float32,
                device=self.device,
            )
            self._dst_slot_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self._attn_tmp_f32: torch.Tensor | None = None
            self._attn_tmp_amax: torch.Tensor | None = None
            self._attn_tmp_done: torch.Tensor | None = None
            self._attn_tmp_rows: int = 0
            # Pre-split confidence projection weights [dim] and [markov_rank] (FP32, zero BF16).
            self._conf_w_h_col = self.confidence_proj_w_f32[:, : self.cfg.dim].transpose(0, 1).contiguous()
            self._conf_w_m_col = self.confidence_proj_w_f32[:, self.cfg.dim :].transpose(0, 1).contiguous()
            # Pre-allocated staging slab for ram_offload_mtp_experts=True (holds up to 32 active experts).
            self._ram_stage_arena: torch.Tensor | None = None
            self._ram_stage_ets: torch.Tensor | None = None
            self._ram_stage_slab: GpuMoESlabInfo | None = None
            self._h2d_stream: torch.cuda.Stream | None = None
            if self.ram_offload_mtp_experts and self.stages:
                rs0 = self.stages[0].routed_slab
                n_stage_slots = min(
                    self.cfg.dspark_n_routed_experts,
                    max(16, self.max_batch_size * self.cfg.dspark_block_size * self.cfg.dspark_num_experts_per_tok),
                )
                self._h2d_stream = torch.cuda.Stream(device=self.device)
                self._ram_stage_arena = torch.empty((n_stage_slots, rs0.slot_bytes), dtype=torch.uint8, device=self.device)
                self._ram_stage_ets = torch.full(
                    (self.cfg.dspark_n_routed_experts,), -1, dtype=torch.int32, device=self.device
                )
                self._ram_stage_slab = _build_slab_info_from_arena(
                    stage_id=0,
                    weight_mode=self.mtp_weight_mode,
                    arena=self._ram_stage_arena,
                    expert_to_slot=self._ram_stage_ets,
                    mxfp4_layout=rs0.mxfp4_layout,
                    sub4_layout=rs0.sub4_layout,
                )
                self.vram_bytes += int(self._ram_stage_arena.numel()) + int(self._ram_stage_ets.numel()) * 4

    def _next_seed(self) -> int:
        self._prng_state = (self._prng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self._prng_state

    @staticmethod
    def _wire_seed() -> int:
        return 0

    def _ensure_attn_workspace(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_width = self.cfg.n_heads * self.cfg.head_dim
        if (
            self._attn_tmp_f32 is None
            or self._attn_tmp_amax is None
            or self._attn_tmp_done is None
            or rows > self._attn_tmp_rows
        ):
            self._attn_tmp_rows = max(rows, self.cfg.dspark_block_size * self.max_batch_size)
            with torch.cuda.device(self.device):
                self._attn_tmp_f32 = torch.empty(
                    (self._attn_tmp_rows, row_width), dtype=torch.float32, device=self.device
                )
                self._attn_tmp_amax = torch.zeros((self._attn_tmp_rows,), dtype=torch.int32, device=self.device)
                self._attn_tmp_done = torch.zeros((self._attn_tmp_rows,), dtype=torch.int32, device=self.device)
        return self._attn_tmp_f32, self._attn_tmp_amax, self._attn_tmp_done

    @classmethod
    def _build_kernel_suite(
        cls,
        cfg: DSparkConfig,
        device: torch.device,
        kv_cache_mode: KvCacheMode,
        *,
        mtp_weight_mode: MtpWeightMode,
        mtp_sub4_codec_expr: Any,
        mtp_fwht64: bool,
        mtp_sub4_copacked: bool = False,
        use_blk64_wires: bool = False,
        use_fusion_pass: bool = False,
        use_tma_ws: bool | None = None,
        zero_bf16_wire: bool,
        mxfp8_runner: Any = None,
        mxfp4_runner: Any = None,
        swar_ops: Any = None,
    ) -> _DSparkKernelSuite:
        dev_idx = 0 if device.index is None else int(device.index)
        jit_cache = get_default_sm120_jit_cache()
        workspace = _lookup_external_workspace(device, swar_ops, mxfp8_runner, mxfp4_runner)
        if workspace is None:
            workspace = Sm120WireGemmWorkspace(device)

        audit_entries: list[dict[str, Any]] = []

        def _get_or_compile(
            label: str,
            existing: Sm120CompiledKernel | None,
            src_fn: Any,
            *,
            is_i8_wire: bool,
            strict_audit: bool = True,
        ) -> Sm120CompiledKernel:
            compiled = existing if existing is not None else jit_cache.get_or_compile(src_fn(), device=dev_idx)
            if strict_audit:
                audit_entries.append(_audit_compiled_ptx(compiled, label=label, device=device, is_i8_wire=is_i8_wire))
            return compiled

        eff_zero_bf16 = bool(zero_bf16_wire and kv_cache_mode == "nvfp4")
        eff_blk64 = bool(use_blk64_wires and eff_zero_bf16 and _TC_MXFP8_HAS_BLK64 and _TC_MOE_HAS_BLK64 and _TC_FUSED_W13_HAS_BLK64)
        wm = "blk64_i8" if eff_blk64 else "i8"
        mx_tma_kw: dict[str, Any] = {}
        sub4_tma_kw: dict[str, Any] = {"use_tma_ws": use_tma_ws} if _TC_SUB4_HAS_TMA_WS else {}

        fusion_plan: FusionPassResult | None = None
        want_dual = False
        plan_dual_ep2 = "none"
        want_wkv_ep = False
        want_wqb_ep = False
        want_wob_ep = False
        want_w2_hc = False
        if eff_zero_bf16 and bool(use_fusion_pass):
            fusion_plan = _build_dspark_stage_fusion_plan(cfg, use_blk64_wires=eff_blk64)
            for step in fusion_plan.plan:
                if step.kind == "horizontal_gemm" and isinstance(step.node, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                    m_ids = tuple(m.op_id for m in step.node.members)
                    if m_ids == ("wq_a", "wkv"):
                        want_dual = True
                        if (
                            len(step.node.branch_epilogues) > 1
                            and step.node.branch_epilogues[1] is not None
                            and step.node.branch_epilogues[1].epilogue_kind == WireOpKind.KV_NORM_ROPE_PACK
                            and _TC_MXFP8_HAS_EPILOGUE
                        ):
                            plan_dual_ep2 = "kv_norm_rope_nvfp4"
                elif step.kind == "epilogue_gemm" and isinstance(step.node, FusedEpilogueGemm):
                    prod = step.node.producer
                    e_k = step.node.epilogue_spec.epilogue_kind
                    if isinstance(prod, FusedHorizontalGemm) and _TC_HAS_FUSED_DUAL_GEMM:
                        m_ids = tuple(m.op_id for m in prod.members)
                        if m_ids == ("wq_a", "wkv"):
                            want_dual = True
                            if e_k == WireOpKind.KV_NORM_ROPE_PACK and _TC_MXFP8_HAS_EPILOGUE:
                                plan_dual_ep2 = "kv_norm_rope_nvfp4"
                    elif isinstance(prod, WireOpNode):
                        b_id = prod.op_id
                        if b_id == "wkv" and e_k == WireOpKind.KV_NORM_ROPE_PACK and _TC_MXFP8_HAS_EPILOGUE:
                            want_wkv_ep = True
                        elif b_id == "wq_b" and e_k == WireOpKind.ROPE and _TC_MXFP8_HAS_EPILOGUE:
                            want_wqb_ep = True
                        elif b_id == "wo_b" and e_k == WireOpKind.HC_POST and _TC_MXFP8_HAS_EPILOGUE:
                            want_wob_ep = True
                        elif b_id == "grouped_w2" and e_k == WireOpKind.HC_POST and _TC_W2_HAS_EPILOGUE:
                            want_w2_hc = True
            # Even when wkv is horizontally fused with wq_a for draft self-KV, also compile standalone fused wkv+kvnorm for _write_stage_main_kv!
            if _TC_MXFP8_HAS_EPILOGUE:
                want_wkv_ep = True

        with torch.cuda.device(device):
            mxfp8_i8_to_i8 = _get_or_compile(
                "dspark_mxfp8_i8_to_i8",
                None if mx_tma_kw else (
                    _lookup_external_kernel(mxfp8_runner, "mxfp8_i8_to_i8")
                    or _lookup_external_kernel(swar_ops, "mxfp8_i8_to_i8")
                ),
                lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=1, bm=16, **mx_tma_kw),
                is_i8_wire=True,
            )
            sh_w13_kw: dict[str, Any] = {
                "weight_kind": "mxfp8",
                "swiglu_limit": cfg.swiglu_limit,
                "w_scale_row_block": FP8_BLOCK_SIZE,
                "bm": 16,
            }
            if eff_blk64:
                sh_w13_kw["act_mode"] = "blk64_i8"
                sh_w13_kw["out_mode"] = "blk64_i8"
            shared_w13_swiglu = _get_or_compile(
                "dspark_shared_w13_swiglu",
                None if eff_blk64 else _lookup_external_kernel(swar_ops, "shared_w13_swiglu"),
                lambda: emit_sm120_moe_fused_w13_swiglu_cuda(**sh_w13_kw),
                is_i8_wire=True,
            )
            moe_grouped_w2_hc: Sm120CompiledKernel | None = None
            if mtp_weight_mode == "sm120_sub4":
                assert mtp_sub4_codec_expr is not None
                sub4_eff_tma_kw: dict[str, Any] = sub4_tma_kw if mtp_sub4_copacked else {}
                gw13_kw: dict[str, Any] = {
                    "weight_kind": "sub4",
                    "weight_codec": mtp_sub4_codec_expr,
                    "swiglu_limit": cfg.swiglu_limit,
                    "fwht64_act": mtp_fwht64,
                    **sub4_eff_tma_kw,
                }
                if eff_blk64:
                    gw13_kw["act_mode"] = "blk64_i8"
                    gw13_kw["out_mode"] = "blk64_i8"
                if _grouped_moe_emitter_accepts_copacked(emit_sm120_moe_grouped_w13_swiglu_cuda):
                    gw13_kw["copacked"] = bool(mtp_sub4_copacked)
                gw2_kw: dict[str, Any] = {
                    "weight_kind": "sub4",
                    "weight_codec": mtp_sub4_codec_expr,
                    "out_mode": wm,
                    "fwht64_act": mtp_fwht64,
                    **sub4_eff_tma_kw,
                }
                if eff_blk64:
                    gw2_kw["act_mode"] = "blk64_i8"
                    gw2_kw["shared_mode"] = "blk64_i8"
                if _grouped_moe_emitter_accepts_copacked(emit_sm120_moe_grouped_w2_reduce_cuda):
                    gw2_kw["copacked"] = bool(mtp_sub4_copacked)
                moe_grouped_w13 = _get_or_compile(
                    "dspark_moe_grouped_w13_sub4",
                    None,
                    lambda: emit_sm120_moe_grouped_w13_swiglu_cuda(**gw13_kw),
                    is_i8_wire=True,
                )
                moe_grouped_w2 = _get_or_compile(
                    "dspark_moe_grouped_w2_sub4",
                    None,
                    lambda: emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_kw),
                    is_i8_wire=True,
                )
                if want_w2_hc:
                    moe_grouped_w2_hc = _get_or_compile(
                        "dspark_moe_grouped_w2_sub4_hc_post",
                        None,
                        lambda: emit_sm120_moe_grouped_w2_reduce_cuda(
                            **gw2_kw, epilogue="hc_post_blk64", hc_mult=cfg.hc_mult
                        ),
                        is_i8_wire=True,
                    )
            else:
                gw13_fp4_kw: dict[str, Any] = {
                    "weight_kind": "mxfp4",
                    "swiglu_limit": cfg.swiglu_limit,
                    "w_scale_row_block": 1,
                }
                if eff_blk64:
                    gw13_fp4_kw["act_mode"] = "blk64_i8"
                    gw13_fp4_kw["out_mode"] = "blk64_i8"
                gw2_fp4_kw: dict[str, Any] = {
                    "weight_kind": "mxfp4",
                    "out_mode": wm,
                    "w_scale_row_block": 1,
                }
                if eff_blk64:
                    gw2_fp4_kw["act_mode"] = "blk64_i8"
                    gw2_fp4_kw["shared_mode"] = "blk64_i8"
                moe_grouped_w13 = _get_or_compile(
                    "dspark_moe_grouped_w13_mxfp4",
                    None,
                    lambda: emit_sm120_moe_grouped_w13_swiglu_cuda(**gw13_fp4_kw),
                    is_i8_wire=True,
                )
                moe_grouped_w2 = _get_or_compile(
                    "dspark_moe_grouped_w2_mxfp4",
                    None,
                    lambda: emit_sm120_moe_grouped_w2_reduce_cuda(**gw2_fp4_kw),
                    is_i8_wire=True,
                )
                if want_w2_hc:
                    moe_grouped_w2_hc = _get_or_compile(
                        "dspark_moe_grouped_w2_mxfp4_hc_post",
                        None,
                        lambda: emit_sm120_moe_grouped_w2_reduce_cuda(
                            **gw2_fp4_kw, epilogue="hc_post_blk64", hc_mult=cfg.hc_mult
                        ),
                        is_i8_wire=True,
                    )

            i8_pc_i32 = _get_or_compile(
                "dspark_i8_pc_i32",
                _lookup_external_kernel(swar_ops, "i8_pc_i32"),
                lambda: emit_sm120_i8_perchannel_gemm_cuda(out_mode="i32", bm=16, i32_frac_bits=16),
                is_i8_wire=True,
            )
            quant_blk64_bf16 = _get_or_compile(
                "dspark_quant_blk64_bf16",
                _lookup_external_kernel(swar_ops, "quant_blk64_bf16"),
                lambda: emit_sm120_quant_blk64_i8_cuda(in_dtype="bf16"),
                is_i8_wire=True,
            )
            hc_mix_pre_norm = _get_or_compile(
                "dspark_hc_mix_pre_norm",
                _lookup_external_kernel(swar_ops, "hc_mix_pre_norm"),
                lambda: emit_sm120_hc_mix_pre_norm_cuda(
                    dim=cfg.dim,
                    hc_mult=cfg.hc_mult,
                    sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps,
                    hc_eps=cfg.hc_eps,
                    weight_mode="bf16",
                ),
                is_i8_wire=True,
            )
            hc_post_blk64_i8 = _get_or_compile(
                "dspark_hc_post_blk64_i8",
                _lookup_external_kernel(swar_ops, "hc_post_blk64_i8"),
                lambda: emit_sm120_hc_post_blk64_i8_cuda(hc_mult=cfg.hc_mult),
                is_i8_wire=True,
            )
            swar_rmsnorm_i8_dim = _get_or_compile(
                "dspark_swar_rmsnorm_i8_dim",
                _lookup_external_kernel(swar_ops, "swar_rmsnorm_i8_dim"),
                lambda: emit_sm120_swar_i8_rmsnorm_wire_cuda(
                    dim=cfg.dim,
                    eps=cfg.norm_eps,
                    in_mode="i8",
                    weight_mode="bf16",
                ),
                is_i8_wire=True,
            )
            swar_rmsnorm_i8_q = _get_or_compile(
                "dspark_swar_rmsnorm_i8_q",
                _lookup_external_kernel(swar_ops, "swar_rmsnorm_i8_q"),
                lambda: emit_sm120_swar_i8_rmsnorm_wire_cuda(
                    dim=cfg.q_lora_rank,
                    eps=cfg.norm_eps,
                    in_mode="i8",
                    weight_mode="bf16",
                ),
                is_i8_wire=True,
            )
            moe_router_i8 = _get_or_compile(
                "dspark_moe_router_i8",
                None,
                lambda: emit_sm120_moe_router_i8_cuda(
                    dim=cfg.dim,
                    n_experts=cfg.dspark_n_routed_experts,
                    topk=cfg.dspark_num_experts_per_tok,
                    score_func=cfg.score_func,  # type: ignore[arg-type]
                    norm_topk_prob=cfg.norm_topk_prob,
                    route_scale=cfg.route_scale,
                ),
                is_i8_wire=True,
            )
            gumbel_max_i32 = _get_or_compile(
                "dspark_gumbel_max_i32",
                _lookup_external_kernel(swar_ops, "gumbel_max_i32"),
                lambda: emit_sm120_gumbel_max_i32_cuda(),
                is_i8_wire=True,
            )

            mxfp8_wo_a_i8_to_i8: Sm120CompiledKernel | None = None
            kv_norm_rope_nvfp4: Sm120CompiledKernel | None = None
            q_rope_i8: Sm120CompiledKernel | None = None
            nvfp4_sparse_attn_i8: Sm120CompiledKernel | None = None
            mxfp8_i8_to_blk64: Sm120CompiledKernel | None = None
            mxfp8_blk64_to_blk64: Sm120CompiledKernel | None = None
            mxfp8_wo_a_i8_to_blk64: Sm120CompiledKernel | None = None
            hc_mix_pre_norm_blk64: Sm120CompiledKernel | None = None
            hc_post_blk64_from_blk64: Sm120CompiledKernel | None = None
            swar_rmsnorm_blk64_dim: Sm120CompiledKernel | None = None
            swar_rmsnorm_blk64_q: Sm120CompiledKernel | None = None
            kv_norm_rope_nvfp4_blk64: Sm120CompiledKernel | None = None
            q_rope_blk64: Sm120CompiledKernel | None = None
            moe_router_blk64: Sm120CompiledKernel | None = None
            fused_wq_a_wkv: Sm120CompiledKernel | None = None
            fused_wkv_kvnorm: Sm120CompiledKernel | None = None
            fused_wq_b_qrope: Sm120CompiledKernel | None = None
            fused_wo_b_hc_post: Sm120CompiledKernel | None = None

            mxfp8_i8_to_bf16: Sm120CompiledKernel | None = None
            mxfp8_bf16_to_i8: Sm120CompiledKernel | None = None
            mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel | None = None
            mxfp4_i8_to_i8: Sm120CompiledKernel | None = None
            swar_rmsnorm_bf16_dim: Sm120CompiledKernel | None = None
            swar_swiglu: Sm120CompiledKernel | None = None
            swar_weighted_sum_k_bf16: Sm120CompiledKernel | None = None
            swar_gumbel_max: Sm120CompiledKernel | None = None
            hc_sinkhorn: Sm120CompiledKernel | None = None
            kv_quant_nvfp4: Sm120CompiledKernel | None = None
            sparse_attn_bf16: Sm120CompiledKernel | None = None

            if kv_cache_mode == "nvfp4":
                mxfp8_wo_a_i8_to_i8 = _get_or_compile(
                    "dspark_mxfp8_wo_a_i8_to_i8",
                    None if mx_tma_kw else (
                        _lookup_external_kernel(mxfp8_runner, "mxfp8_wo_a_i8_to_i8")
                        or _lookup_external_kernel(swar_ops, "mxfp8_wo_a_i8_to_i8")
                    ),
                    lambda: emit_sm120_mxfp8_gemm_cuda(
                        act_mode="i8", out_mode="i8", groups=cfg.o_groups, bm=16, **mx_tma_kw
                    ),
                    is_i8_wire=True,
                )
                kv_norm_rope_nvfp4 = _get_or_compile(
                    "dspark_kv_norm_rope_nvfp4",
                    _lookup_external_kernel(swar_ops, "kv_norm_rope_nvfp4"),
                    lambda: emit_sm120_kv_norm_rope_nvfp4_cuda(
                        head_dim=cfg.head_dim, eps=cfg.norm_eps, weight_mode="bf16"
                    ),
                    is_i8_wire=True,
                )
                q_rope_i8 = _get_or_compile(
                    "dspark_q_rope_i8",
                    _lookup_external_kernel(swar_ops, "q_rope_i8"),
                    lambda: emit_sm120_q_rope_i8_cuda(head_dim=cfg.head_dim, inverse=False),
                    is_i8_wire=True,
                )
                if eff_zero_bf16:
                    nvfp4_sparse_attn_i8 = _get_or_compile(
                        "dspark_nvfp4_sparse_attn_i8_qi8_q14",
                        _lookup_external_kernel(swar_ops, "nvfp4_sparse_attn_i8_qi8_q14"),
                        lambda: emit_sm120_nvfp4_sparse_attn_cuda(
                            head_dim=cfg.head_dim,
                            out_mode="i8",
                            q_is_i8=True,
                            q_sc_per_head=True,
                            rope_is_q14=True,
                        ),
                        is_i8_wire=True,
                    )
                    if eff_blk64:
                        mxfp8_i8_to_blk64 = _get_or_compile(
                            "dspark_mxfp8_i8_to_blk64",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode="i8", out_mode="blk64_i8", groups=1, bm=16, **mx_tma_kw
                            ),
                            is_i8_wire=True,
                        )
                        mxfp8_blk64_to_blk64 = _get_or_compile(
                            "dspark_mxfp8_blk64_to_blk64",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode="blk64_i8", out_mode="blk64_i8", groups=1, bm=16, **mx_tma_kw
                            ),
                            is_i8_wire=True,
                        )
                        mxfp8_wo_a_i8_to_blk64 = _get_or_compile(
                            "dspark_mxfp8_wo_a_i8_to_blk64",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode="i8", out_mode="blk64_i8", groups=cfg.o_groups, bm=16, **mx_tma_kw
                            ),
                            is_i8_wire=True,
                        )
                        hc_mix_pre_norm_blk64 = _get_or_compile(
                            "dspark_hc_mix_pre_norm_blk64",
                            _lookup_external_kernel(swar_ops, "hc_mix_pre_norm_blk64"),
                            lambda: emit_sm120_hc_mix_pre_norm_cuda(
                                dim=cfg.dim,
                                hc_mult=cfg.hc_mult,
                                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                                norm_eps=cfg.norm_eps,
                                hc_eps=cfg.hc_eps,
                                weight_mode="bf16",
                                out_mode="blk64_i8",
                            ),
                            is_i8_wire=True,
                        )
                        hc_post_blk64_from_blk64 = _get_or_compile(
                            "dspark_hc_post_blk64_from_blk64",
                            _lookup_external_kernel(swar_ops, "hc_post_blk64_from_blk64"),
                            lambda: emit_sm120_hc_post_blk64_i8_cuda(
                                hc_mult=cfg.hc_mult, act_mode="blk64_i8"
                            ),
                            is_i8_wire=True,
                        )
                        swar_rmsnorm_blk64_dim = _get_or_compile(
                            "dspark_swar_rmsnorm_blk64_dim",
                            None,
                            lambda: emit_sm120_swar_rmsnorm_blk64_cuda(
                                dim=cfg.dim, eps=cfg.norm_eps, act_mode="blk64_i8", out_mode="blk64_i8", weight_mode="bf16"
                            ),
                            is_i8_wire=True,
                        )
                        swar_rmsnorm_blk64_q = _get_or_compile(
                            "dspark_swar_rmsnorm_blk64_q",
                            _lookup_external_kernel(swar_ops, "swar_rmsnorm_blk64_q"),
                            lambda: emit_sm120_swar_rmsnorm_blk64_cuda(
                                dim=cfg.q_lora_rank, eps=cfg.norm_eps, act_mode="blk64_i8", out_mode="blk64_i8", weight_mode="bf16"
                            ),
                            is_i8_wire=True,
                        )
                        kv_norm_rope_nvfp4_blk64 = _get_or_compile(
                            "dspark_kv_norm_rope_nvfp4_blk64",
                            _lookup_external_kernel(swar_ops, "kv_norm_rope_nvfp4_blk64"),
                            lambda: emit_sm120_kv_norm_rope_nvfp4_cuda(
                                head_dim=cfg.head_dim, eps=cfg.norm_eps, weight_mode="bf16", act_mode="blk64_i8"
                            ),
                            is_i8_wire=True,
                        )
                        q_rope_blk64 = _get_or_compile(
                            "dspark_q_rope_blk64",
                            _lookup_external_kernel(swar_ops, "q_rope_blk64"),
                            lambda: emit_sm120_q_rope_i8_cuda(
                                head_dim=cfg.head_dim, inverse=False, act_mode="blk64_i8"
                            ),
                            is_i8_wire=True,
                        )
                        moe_router_blk64 = _get_or_compile(
                            "dspark_moe_router_blk64",
                            None,
                            lambda: emit_sm120_moe_router_i8_cuda(
                                dim=cfg.dim,
                                n_experts=cfg.dspark_n_routed_experts,
                                topk=cfg.dspark_num_experts_per_tok,
                                score_func=cfg.score_func,  # type: ignore[arg-type]
                                norm_topk_prob=cfg.norm_topk_prob,
                                route_scale=cfg.route_scale,
                                act_mode="blk64_i8",
                            ),
                            is_i8_wire=True,
                        )
                    if want_dual:
                        _emit_dual = getattr(_sm120_tc_jit_mod, "emit_sm120_mxfp8_fused_dual_gemm_cuda")
                        _dual_params = inspect.signature(_emit_dual).parameters
                        dual_kw: dict[str, Any] = {
                            "act_mode": wm,
                            "out_mode1": wm,
                            "out_mode2": wm,
                            "epilogue1": "none",
                            "epilogue2": plan_dual_ep2,
                            "head_dim2": cfg.head_dim,
                            "norm_eps": cfg.norm_eps,
                            "kv_norm_weight_mode": "bf16",
                        }
                        if "bm" in _dual_params:
                            dual_kw["bm"] = 16
                        fused_wq_a_wkv = _get_or_compile(
                            f"dspark_fused_wq_a_wkv_{plan_dual_ep2}",
                            None,
                            lambda: _emit_dual(**dual_kw),
                            is_i8_wire=True,
                        )
                    if want_wkv_ep:
                        fused_wkv_kvnorm = _get_or_compile(
                            "dspark_fused_wkv_kvnorm",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode=wm,
                                out_mode=wm,
                                groups=1,
                                bm=16,
                                epilogue="kv_norm_rope_nvfp4",
                                head_dim=cfg.head_dim,
                                norm_eps=cfg.norm_eps,
                                kv_norm_weight_mode="bf16",
                                **mx_tma_kw,
                            ),
                            is_i8_wire=True,
                        )
                    if want_wqb_ep:
                        fused_wq_b_qrope = _get_or_compile(
                            "dspark_fused_wq_b_qrope",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode=wm,
                                out_mode="i8",
                                groups=1,
                                bm=16,
                                epilogue="q14_rope",
                                head_dim=cfg.head_dim,
                                q_sc_per_head=True,
                                rope_inverse=False,
                                **mx_tma_kw,
                            ),
                            is_i8_wire=True,
                        )
                    if want_wob_ep:
                        fused_wo_b_hc_post = _get_or_compile(
                            "dspark_fused_wo_b_hc_post",
                            None,
                            lambda: emit_sm120_mxfp8_gemm_cuda(
                                act_mode=wm,
                                out_mode=wm,
                                groups=1,
                                bm=16,
                                epilogue="hc_post_blk64",
                                hc_mult=cfg.hc_mult,
                                **mx_tma_kw,
                            ),
                            is_i8_wire=True,
                        )
                else:
                    kv_quant_nvfp4 = _get_or_compile(
                        "dspark_kv_quant_nvfp4",
                        _lookup_external_kernel(swar_ops, "kv_quant_nvfp4"),
                        lambda: emit_sm120_kv_quant_nvfp4_cuda(head_dim=cfg.head_dim),
                        is_i8_wire=True,
                    )
                    nvfp4_sparse_attn_i8 = _get_or_compile(
                        "dspark_nvfp4_sparse_attn_i8",
                        _lookup_external_kernel(swar_ops, "nvfp4_sparse_attn_i8"),
                        lambda: emit_sm120_nvfp4_sparse_attn_cuda(head_dim=cfg.head_dim, out_mode="i8"),
                        is_i8_wire=True,
                    )

            if not eff_zero_bf16:
                mxfp8_i8_to_bf16 = _get_or_compile(
                    "dspark_mxfp8_i8_to_bf16",
                    _lookup_external_kernel(mxfp8_runner, "mxfp8_i8_to_bf16")
                    or _lookup_external_kernel(swar_ops, "mxfp8_i8_to_bf16"),
                    lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="bf16", groups=1, bm=16),
                    is_i8_wire=False,
                )
                mxfp8_bf16_to_i8 = _get_or_compile(
                    "dspark_mxfp8_bf16_to_i8",
                    _lookup_external_kernel(mxfp8_runner, "mxfp8_bf16_to_i8")
                    or _lookup_external_kernel(swar_ops, "mxfp8_bf16_to_i8"),
                    lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="bf16", out_mode="i8", groups=1, bm=16),
                    is_i8_wire=True,
                )
                if kv_cache_mode == "bf16":
                    sparse_attn_bf16 = _get_or_compile(
                        "dspark_sparse_attn_bf16",
                        _lookup_external_kernel(swar_ops, "sparse_attn", "sparse_attn_bf16"),
                        lambda: emit_sm120_sparse_attn_cuda(head_dim=cfg.head_dim),
                        is_i8_wire=False,
                        strict_audit=False,
                    )
                    mxfp8_wo_a_bf16_to_i8 = _get_or_compile(
                        "dspark_mxfp8_wo_a_bf16_to_i8",
                        _lookup_external_kernel(mxfp8_runner, "mxfp8_wo_a_bf16_to_i8")
                        or _lookup_external_kernel(swar_ops, "mxfp8_wo_a_bf16_to_i8"),
                        lambda: emit_sm120_mxfp8_gemm_cuda(
                            act_mode="bf16", out_mode="i8", groups=cfg.o_groups, bm=16
                        ),
                        is_i8_wire=True,
                    )
                if mtp_weight_mode == "mxfp4_native":
                    mxfp4_i8_to_i8 = _get_or_compile(
                        "dspark_mxfp4_i8_to_i8",
                        _lookup_external_kernel(mxfp4_runner, "mxfp4_i8_to_i8")
                        or _lookup_external_kernel(swar_ops, "mxfp4_i8_to_i8"),
                        lambda: emit_sm120_mxfp4_gemm_cuda(act_mode="i8", out_mode="i8", groups=1, bm=16),
                        is_i8_wire=True,
                    )
                swar_rmsnorm_bf16_dim = _get_or_compile(
                    "dspark_swar_rmsnorm_bf16_dim",
                    _lookup_external_kernel(swar_ops, "swar_rmsnorm_bf16_dim"),
                    lambda: emit_sm120_swar_i8_rmsnorm_wire_cuda(
                        dim=cfg.dim, eps=cfg.norm_eps, in_mode="bf16", weight_mode="bf16"
                    ),
                    is_i8_wire=True,
                )
                swar_swiglu = _get_or_compile(
                    "dspark_swar_swiglu",
                    _lookup_external_kernel(swar_ops, "swar_swiglu"),
                    lambda: emit_sm120_swar_i8_swiglu_wire_cuda(swiglu_limit=cfg.swiglu_limit),
                    is_i8_wire=True,
                )
                max_k_ws = max(8, cfg.dspark_num_experts_per_tok + 1)
                swar_weighted_sum_k_bf16 = _get_or_compile(
                    "dspark_swar_weighted_sum_k_bf16",
                    _lookup_external_kernel(swar_ops, "swar_weighted_sum_k_bf16"),
                    lambda: emit_sm120_swar_i8_weighted_sum_k_cuda(max_k=max_k_ws, out_mode="bf16"),
                    is_i8_wire=True,
                )
                swar_gumbel_max = _get_or_compile(
                    "dspark_swar_gumbel_max",
                    _lookup_external_kernel(swar_ops, "swar_gumbel_max"),
                    lambda: emit_sm120_swar_i8_gumbel_max_wire_cuda(),
                    is_i8_wire=True,
                )
                hc_sinkhorn = _get_or_compile(
                    "dspark_hc_sinkhorn",
                    _lookup_external_kernel(swar_ops, "hc_sinkhorn"),
                    lambda: emit_sm120_hc_sinkhorn_cuda(
                        hc_mult=cfg.hc_mult, sinkhorn_iters=cfg.hc_sinkhorn_iters, eps=cfg.hc_eps
                    ),
                    is_i8_wire=False,
                    strict_audit=False,
                )

        return _DSparkKernelSuite(
            device=device,
            workspace=workspace,
            mxfp8_i8_to_i8=mxfp8_i8_to_i8,
            mxfp8_wo_a_i8_to_i8=mxfp8_wo_a_i8_to_i8,
            shared_w13_swiglu=shared_w13_swiglu,
            moe_grouped_w13=moe_grouped_w13,
            moe_grouped_w2=moe_grouped_w2,
            i8_pc_i32=i8_pc_i32,
            quant_blk64_bf16=quant_blk64_bf16,
            hc_mix_pre_norm=hc_mix_pre_norm,
            hc_post_blk64_i8=hc_post_blk64_i8,
            swar_rmsnorm_i8_dim=swar_rmsnorm_i8_dim,
            swar_rmsnorm_i8_q=swar_rmsnorm_i8_q,
            kv_norm_rope_nvfp4=kv_norm_rope_nvfp4,
            q_rope_i8=q_rope_i8,
            nvfp4_sparse_attn_i8=nvfp4_sparse_attn_i8,
            moe_router_i8=moe_router_i8,
            gumbel_max_i32=gumbel_max_i32,
            mxfp8_i8_to_bf16=mxfp8_i8_to_bf16,
            mxfp8_bf16_to_i8=mxfp8_bf16_to_i8,
            mxfp8_wo_a_bf16_to_i8=mxfp8_wo_a_bf16_to_i8,
            mxfp4_i8_to_i8=mxfp4_i8_to_i8,
            swar_rmsnorm_bf16_dim=swar_rmsnorm_bf16_dim,
            swar_swiglu=swar_swiglu,
            swar_weighted_sum_k_bf16=swar_weighted_sum_k_bf16,
            swar_gumbel_max=swar_gumbel_max,
            hc_sinkhorn=hc_sinkhorn,
            kv_quant_nvfp4=kv_quant_nvfp4,
            sparse_attn_bf16=sparse_attn_bf16,
            audit_entries=tuple(audit_entries),
            mxfp8_i8_to_blk64=mxfp8_i8_to_blk64,
            mxfp8_blk64_to_blk64=mxfp8_blk64_to_blk64,
            mxfp8_wo_a_i8_to_blk64=mxfp8_wo_a_i8_to_blk64,
            hc_mix_pre_norm_blk64=hc_mix_pre_norm_blk64,
            hc_post_blk64_from_blk64=hc_post_blk64_from_blk64,
            swar_rmsnorm_blk64_dim=swar_rmsnorm_blk64_dim,
            swar_rmsnorm_blk64_q=swar_rmsnorm_blk64_q,
            kv_norm_rope_nvfp4_blk64=kv_norm_rope_nvfp4_blk64,
            q_rope_blk64=q_rope_blk64,
            moe_router_blk64=moe_router_blk64,
            fused_wq_a_wkv=fused_wq_a_wkv,
            fused_wq_a_wkv_ep2=plan_dual_ep2,
            fused_wkv_kvnorm=fused_wkv_kvnorm,
            fused_wq_b_qrope=fused_wq_b_qrope,
            fused_wo_b_hc_post=fused_wo_b_hc_post,
            moe_grouped_w2_hc=moe_grouped_w2_hc,
            fusion_plan=fusion_plan,
        )

    @classmethod
    def _required_checkpoint_keys(cls, cfg: DSparkConfig) -> tuple[list[str], list[list[str]]]:
        non_expert_keys: list[str] = [
            "mtp.0.main_proj.weight",
            "mtp.0.main_proj.scale",
            "mtp.0.main_norm.weight",
        ]
        per_stage_expert_keys: list[list[str]] = []
        for s in range(cfg.n_mtp_layers):
            p = f"mtp.{s}"
            non_expert_keys.extend(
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
            e_keys: list[str] = []
            for e in range(cfg.dspark_n_routed_experts):
                ep = f"{p}.ffn.experts.{e}"
                e_keys.extend(
                    [
                        f"{ep}.w1.weight",
                        f"{ep}.w1.scale",
                        f"{ep}.w2.weight",
                        f"{ep}.w2.scale",
                        f"{ep}.w3.weight",
                        f"{ep}.w3.scale",
                    ]
                )
            per_stage_expert_keys.append(e_keys)
        last_p = f"mtp.{cfg.n_mtp_layers - 1}"
        non_expert_keys.extend(
            [
                f"{last_p}.norm.weight",
                f"{last_p}.markov_head.embed.weight",
                f"{last_p}.markov_head.head.weight",
                f"{last_p}.confidence_head.proj.weight",
            ]
        )
        return non_expert_keys, per_stage_expert_keys

    @classmethod
    def _load_stage_experts_slab(
        cls,
        *,
        stage_id: int,
        cfg: DSparkConfig,
        ckpt_dir: Path,
        weight_map: Mapping[str, str],
        e_keys: Sequence[str],
        dev: torch.device,
        mtp_weight_mode: MtpWeightMode,
        ram_offload: bool,
        mxfp4_layout: _Mxfp4SlotLayout,
        sub4_layout: _Sub4SlotLayout | None,
        mxfp4_digest: bytes,
        aot_archive: AotFlatExpertArchive | None,
        fp4_lut_gpu: torch.Tensor | None,
        fwht64_mat_gpu: torch.Tensor | None,
    ) -> tuple[_ExpertStageSlab, int, float]:
        """Load 128 MTP experts for one stage into a contiguous GPU slab (or pinned DDR5 if offloaded)."""
        n_exp = cfg.dspark_n_routed_experts
        slot_bytes = int(mxfp4_layout.slot_bytes if mtp_weight_mode == "mxfp4_native" else sub4_layout.slot_bytes)  # type: ignore[union-attr]
        exp_digest = mxfp4_digest if mtp_weight_mode == "mxfp4_native" else sub4_layout.codec_digest  # type: ignore[union-attr]

        aot_hits = 0
        quant_s = 0.0

        # Check if flat AOT archive has a matching pre-packed mtp_{stage:02d}.bin!
        use_aot = False
        if aot_archive is not None and aot_archive.has_mtp_layer(stage_id):
            lf = aot_archive._mtp_layers[stage_id]
            if lf.weight_mode == mtp_weight_mode:
                if mtp_weight_mode == "sm120_sub4":
                    assert sub4_layout is not None
                    actual_lay = lf.layout_id or SEPARATE_STREAMS_LAYOUT_ID
                    if actual_lay != sub4_layout.layout_id:
                        raise ValueError(
                            f"Flat AOT MTP stage {stage_id} layout mismatch in {aot_archive.root_dir}: "
                            f"manifest has layout={actual_lay!r}, requested {sub4_layout.layout_id!r}"
                        )
                if lf.num_experts != n_exp or lf.slot_bytes != slot_bytes or lf.codec_digest != exp_digest:
                    raise ValueError(
                        f"Flat AOT MTP stage {stage_id} layout/codec mismatch in {aot_archive.root_dir}: "
                        f"manifest=(layout={lf.layout_id!r}, codec={lf.codec_name!r}, fwht64={lf.uses_fwht64}, sparse_k={lf.sparse_k}, "
                        f"slot_bytes={lf.slot_bytes}, digest={lf.codec_digest.hex()}), "
                        f"requested=(mode={mtp_weight_mode!r}, slot_bytes={slot_bytes}, digest={exp_digest.hex()})"
                    )
                use_aot = True

        if ram_offload:
            arena_host = torch.empty((n_exp, slot_bytes), dtype=torch.uint8, pin_memory=True)
            arena_gpu: torch.Tensor | None = None
        else:
            arena_host = None
            arena_gpu = torch.empty((n_exp, slot_bytes), dtype=torch.uint8, device=dev)

        if use_aot:
            assert aot_archive is not None
            if ram_offload:
                assert arena_host is not None
                for eid in range(n_exp):
                    raw = aot_archive.read_aot_mtp_expert_bytes(stage_id, eid)
                    arena_host[eid].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                    aot_hits += 1
            else:
                assert arena_gpu is not None
                stage_pin = torch.empty((slot_bytes,), dtype=torch.uint8, pin_memory=True)
                for eid in range(n_exp):
                    raw = aot_archive.read_aot_mtp_expert_bytes(stage_id, eid)
                    stage_pin.copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                    arena_gpu[eid].copy_(stage_pin, non_blocking=False)
                    aot_hits += 1
                del stage_pin
        else:
            # Read MXFP4 tensors from checkpoint safetensors via direct seek/read.
            by_shard_e: dict[str, list[str]] = {}
            for k in e_keys:
                by_shard_e.setdefault(weight_map[k], []).append(k)

            # Group all 6 tensors per expert before packing into contiguous slab slots.
            per_exp_raw: dict[int, dict[str, torch.Tensor]] = {eid: {} for eid in range(n_exp)}
            loaded_e_count = 0
            for shard_name in sorted(by_shard_e):
                shard_cpu, _ = _read_safetensors_subset_seek(ckpt_dir / shard_name, by_shard_e[shard_name])
                for k, t_cpu in shard_cpu.items():
                    parts = k.split(".")
                    eid = int(parts[4])
                    field_nm = f"{parts[5]}.{parts[6]}"
                    per_exp_raw[eid][field_nm] = t_cpu.view(torch.uint8)
                    loaded_e_count += 1
                del shard_cpu
            if loaded_e_count != len(e_keys):
                raise RuntimeError(f"Loaded {loaded_e_count} expert tensors for mtp.{stage_id}, expected {len(e_keys)}")

            field_order = ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")
            if mtp_weight_mode == "mxfp4_native":
                mlay = mxfp4_layout
                dst_row_pin = torch.zeros((slot_bytes,), dtype=torch.uint8, pin_memory=True) if not ram_offload else None
                for eid in range(n_exp):
                    fmap = per_exp_raw.pop(eid)
                    row_dst = arena_host[eid] if ram_offload else dst_row_pin
                    assert row_dst is not None
                    row_dst.zero_()
                    for idx_t, fnm in enumerate(field_order):
                        off = mlay.tensor_offsets[idx_t]
                        nb = mlay.tensor_nbytes[idx_t]
                        t_flat = fmap[fnm].reshape(-1)
                        if int(t_flat.numel()) != nb:
                            raise ValueError(
                                f"MTP stage {stage_id} expert {eid} {fnm}: got {int(t_flat.numel())} bytes, expected {nb}"
                            )
                        row_dst[off : off + nb].copy_(t_flat)
                    if not ram_offload:
                        assert arena_gpu is not None
                        arena_gpu[eid].copy_(row_dst, non_blocking=False)
                del dst_row_pin
            else:
                assert sub4_layout is not None and fp4_lut_gpu is not None
                slay = sub4_layout
                tq0 = time.perf_counter()
                tmp_slot_gpu = torch.zeros((slot_bytes,), dtype=torch.uint8, device=dev) if ram_offload else None
                with torch.cuda.device(dev):
                    for eid in range(n_exp):
                        fmap = per_exp_raw.pop(eid)
                        dst_gpu = tmp_slot_gpu if ram_offload else arena_gpu[eid]  # type: ignore[index]
                        assert dst_gpu is not None
                        dst_gpu.zero_()
                        for proj_nm in _EXPERT_1214_PROJS:
                            w_gpu = fmap[f"{proj_nm}.weight"].to(device=dev, non_blocking=False)
                            s_gpu = fmap[f"{proj_nm}.scale"].to(device=dev, non_blocking=False)
                            w_f32 = decode_mxfp4_tensor(w_gpu, s_gpu, out_dtype=torch.float32, lut_f32=fp4_lut_gpu)
                            del w_gpu, s_gpu
                            blob, s_offs = pack_phase3_sub4_tensor(
                                w_f32,
                                slay.codec_expr,
                                align_bytes=_ALIGN_BYTES,
                                fwht64_mat=fwht64_mat_gpu,
                                copacked=slay.copacked,
                            )
                            del w_f32
                            exp_nb = slay.proj_nbytes[proj_nm]
                            if int(blob.numel()) != exp_nb or tuple(s_offs) != slay.proj_stream_offsets[proj_nm]:
                                raise RuntimeError(
                                    f"MTP stage {stage_id} expert {eid} {proj_nm} sub4 layout mismatch: "
                                    f"got nbytes={int(blob.numel())} offs={s_offs}, expected nbytes={exp_nb}"
                                )
                            poff = slay.proj_offsets[proj_nm]
                            dst_gpu[poff : poff + exp_nb].copy_(blob, non_blocking=True)
                            del blob
                        if ram_offload:
                            assert arena_host is not None
                            arena_host[eid].copy_(dst_gpu, non_blocking=False)
                    torch.cuda.synchronize(dev)
                del tmp_slot_gpu
                quant_s += time.perf_counter() - tq0

        slab_info: GpuMoESlabInfo | None = None
        if not ram_offload:
            assert arena_gpu is not None
            ets_gpu = torch.arange(n_exp, dtype=torch.int32, device=dev)
            slab_info = _build_slab_info_from_arena(
                stage_id=stage_id,
                weight_mode=mtp_weight_mode,
                arena=arena_gpu,
                expert_to_slot=ets_gpu,
                mxfp4_layout=mxfp4_layout,
                sub4_layout=sub4_layout,
            )

        return (
            _ExpertStageSlab(
                weight_mode=mtp_weight_mode,
                ram_offload=ram_offload,
                num_experts=n_exp,
                slot_bytes=slot_bytes,
                slab_info=slab_info,
                host_arena=arena_host,
                mxfp4_layout=mxfp4_layout,
                sub4_layout=sub4_layout,
            ),
            aot_hits,
            quant_s,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        device: int | str | torch.device,
        embed_weight: torch.Tensor | None = None,
        head_weight: torch.Tensor | None = None,
        embed_blk64: tuple[torch.Tensor, torch.Tensor] | None = None,
        head_i8: tuple[torch.Tensor, torch.Tensor] | None = None,
        mxfp8_runner: Any = None,
        mxfp4_runner: Any = None,
        swar_ops: Any = None,
        kv_cache_mode: KvCacheMode = "nvfp4",
        ram_offload_mtp_experts: bool = False,
        mtp_weight_mode: MtpWeightMode = "sm120_sub4",
        mtp_sub4_codec: str = "trit5_sparse_outlier",
        mtp_sub4_sparse_k: int = 2,
        mtp_fwht64: bool = True,
        mtp_fwht64_basis: Fwht64BasisKind = "rad",
        mtp_copacked: bool | None = None,
        use_blk64_wires: bool | None = None,
        use_fusion_pass: bool | None = None,
        use_tma_ws: bool | None = None,
        aot_cache_dir: str | Path | None = None,
        zero_bf16_wire: bool = True,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
    ) -> DSparkSpeculativeEngine:
        """Strictly load ``mtp.{0,1,2}.*`` directly and compile audited SM 120 zero-dequant kernels."""
        dev = _require_sm120_device(device)
        if kv_cache_mode not in ("nvfp4", "bf16"):
            raise ValueError(f"Unsupported kv_cache_mode={kv_cache_mode!r}; expected 'nvfp4' or 'bf16'")
        if mtp_weight_mode not in ("mxfp4_native", "sm120_sub4"):
            raise ValueError(f"Unsupported mtp_weight_mode={mtp_weight_mode!r}; expected 'mxfp4_native' or 'sm120_sub4'")
        if max_seq_len < 16 or max_batch_size < 1:
            raise ValueError(f"Invalid max_seq_len={max_seq_len} / max_batch_size={max_batch_size}")

        ckpt_dir = Path(checkpoint_dir)
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
        cfg = DSparkConfig.from_checkpoint(ckpt_dir)

        if embed_blk64 is None and embed_weight is None:
            raise ValueError("DSparkSpeculativeEngine.from_checkpoint requires embed_blk64 or embed_weight")
        if head_i8 is None and head_weight is None:
            raise ValueError("DSparkSpeculativeEngine.from_checkpoint requires head_i8 or head_weight")
        if embed_weight is not None and tuple(embed_weight.shape) != (cfg.vocab_size, cfg.dim):
            raise ValueError(
                f"embed_weight shape mismatch: expected {(cfg.vocab_size, cfg.dim)}, got {tuple(embed_weight.shape)}"
            )
        if embed_blk64 is not None:
            if tuple(embed_blk64[0].shape) != (cfg.vocab_size, cfg.dim) or embed_blk64[0].dtype != torch.int8:
                raise ValueError(f"embed_blk64[0] must be int8 {(cfg.vocab_size, cfg.dim)}, got {embed_blk64[0].dtype} {tuple(embed_blk64[0].shape)}")
            if tuple(embed_blk64[1].shape) != (cfg.vocab_size, cfg.dim // 64) or embed_blk64[1].dtype != torch.uint8:
                raise ValueError(f"embed_blk64[1] must be uint8 {(cfg.vocab_size, cfg.dim // 64)}, got {embed_blk64[1].dtype} {tuple(embed_blk64[1].shape)}")
        if head_weight is not None and tuple(head_weight.shape) != (cfg.vocab_size, cfg.dim):
            raise ValueError(
                f"head_weight shape mismatch: expected {(cfg.vocab_size, cfg.dim)}, got {tuple(head_weight.shape)}"
            )
        if head_i8 is not None:
            if tuple(head_i8[0].shape) != (cfg.vocab_size, cfg.dim) or head_i8[0].dtype != torch.int8:
                raise ValueError(f"head_i8[0] must be int8 {(cfg.vocab_size, cfg.dim)}, got {head_i8[0].dtype} {tuple(head_i8[0].shape)}")
            if tuple(head_i8[1].shape) != (cfg.vocab_size,) or head_i8[1].dtype != torch.float32:
                raise ValueError(f"head_i8[1] must be float32 {(cfg.vocab_size,)}, got {head_i8[1].dtype} {tuple(head_i8[1].shape)}")

        index_path = ckpt_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index at {index_path}")
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

        non_expert_keys, per_stage_expert_keys = cls._required_checkpoint_keys(cfg)
        all_req_keys = list(non_expert_keys)
        for ek in per_stage_expert_keys:
            all_req_keys.extend(ek)
        missing = [k for k in all_req_keys if k not in weight_map]
        if missing:
            raise KeyError(f"Missing {len(missing)} required DSpark MTP keys in {index_path}: {missing[:8]}")

        t0 = time.perf_counter()
        eff_zero_bf16 = bool(zero_bf16_wire and kv_cache_mode == "nvfp4")
        tc_full_blk64 = _TC_MXFP8_HAS_BLK64 and _TC_MOE_HAS_BLK64 and _TC_FUSED_W13_HAS_BLK64
        if use_blk64_wires is True and eff_zero_bf16 and not tc_full_blk64:
            raise NotImplementedError(
                "DSpark --blk64-wires requested, but sm120_tc_jit does not yet expose blk64_i8 on MXFP8/MoE GEMMs."
            )
        eff_blk64 = bool(eff_zero_bf16 and (tc_full_blk64 if use_blk64_wires is None else bool(use_blk64_wires)))
        tc_can_fuse = _TC_MXFP8_HAS_EPILOGUE or _TC_HAS_FUSED_DUAL_GEMM or _TC_W2_HAS_EPILOGUE
        if use_fusion_pass is True and eff_zero_bf16 and not tc_can_fuse:
            raise NotImplementedError(
                "DSpark --fusion-pass requested, but sm120_tc_jit does not yet expose fused dual-GEMM/epilogues."
            )
        eff_fusion = bool(eff_zero_bf16 and (tc_can_fuse if use_fusion_pass is None else bool(use_fusion_pass)))
        if use_tma_ws is True and not (_TC_MXFP8_HAS_TMA_WS or _TC_SUB4_HAS_TMA_WS):
            raise NotImplementedError(
                "DSpark --tma-ws requested, but sm120_tc_jit does not yet expose use_tma_ws."
            )

        with allow_compiler_frontend("deepseek_v41_dspark_init"):
            # Discover exact MTP MXFP4 layout (matches deepseek-v41-pack-aot.py bit-for-bit).
            mtp_index = _Safetensors1214ExpertIndex.open(
                ckpt_dir, layers=tuple(range(cfg.n_mtp_layers)), key_prefix="mtp"
            )
            try:
                mxfp4_layout = mtp_index.mxfp4_layout
            finally:
                mtp_index.close()
            mxfp4_digest, _ = _mxfp4_layout_digest(mxfp4_layout)

            sub4_layout: _Sub4SlotLayout | None = None
            sub4_codec_expr: Any = None
            norm_codec_name = str(mtp_sub4_codec)
            fp4_lut_gpu: torch.Tensor | None = None
            fwht64_mat_gpu: torch.Tensor | None = None
            eff_mtp_fwht64_basis = normalize_fwht64_basis(mtp_fwht64_basis)
            if mtp_weight_mode == "sm120_sub4":
                norm_codec_name = normalize_sub4_codec_name(mtp_sub4_codec, sub4_bits=2)
                sub4_codec_expr = resolve_phase3_sub4_codec_expr(
                    norm_codec_name,
                    sub4_bits=2,
                    use_fwht64=bool(mtp_fwht64),
                    fwht64_basis=eff_mtp_fwht64_basis,
                    sparse_k=int(mtp_sub4_sparse_k),
                )
                with torch.cuda.device(dev):
                    fp4_lut_gpu = torch.tensor(_FP4_E2M1_LUT_VALS, dtype=torch.float32, device=dev)
                    if mtp_fwht64:
                        fwht64_mat_gpu = _get_fwht64_matrix(
                            dev, extract_codec_fwht64_mask(sub4_codec_expr), inverse=False
                        )
                    sub4_layout = _probe_sub4_slot_layout(
                        mxfp4_layout,
                        sub4_codec_expr,
                        codec_name=norm_codec_name,
                        uses_fwht64=bool(mtp_fwht64),
                        device=dev,
                        fwht64_mat=fwht64_mat_gpu,
                        copacked=mtp_copacked,
                    )

            kernels = cls._build_kernel_suite(
                cfg,
                dev,
                kv_cache_mode,
                mtp_weight_mode=mtp_weight_mode,
                mtp_sub4_codec_expr=sub4_codec_expr,
                mtp_fwht64=bool(mtp_fwht64),
                mtp_sub4_copacked=bool(sub4_layout.copacked if sub4_layout is not None else False),
                use_blk64_wires=eff_blk64,
                use_fusion_pass=eff_fusion,
                use_tma_ws=use_tma_ws,
                zero_bf16_wire=eff_zero_bf16,
                mxfp8_runner=mxfp8_runner,
                mxfp4_runner=mxfp4_runner,
                swar_ops=swar_ops,
            )

            # Prepare pre-quantized embed_blk64 and head_i8 (shared zero-copy if provided by caller).
            vram_bytes = 0
            ram_bytes = 0
            if embed_blk64 is not None:
                embed_q, embed_s = embed_blk64
            elif eff_zero_bf16 and embed_weight is not None:
                eb_dev = embed_weight.device
                k_qblk = (
                    kernels.quant_blk64_bf16
                    if eb_dev == dev
                    else get_default_sm120_jit_cache().get_or_compile(
                        emit_sm120_quant_blk64_i8_cuda(in_dtype="bf16"),
                        device=0 if eb_dev.index is None else int(eb_dev.index),
                    )
                )
                embed_q, embed_s = _quantize_2d_table_blk64(embed_weight, k_qblk)
                vram_bytes += int(embed_q.numel()) + int(embed_s.numel())
            else:
                embed_q, embed_s = None, None

            if head_i8 is not None:
                head_w_i8, head_w_sc = head_i8
                if head_w_i8.device != dev:
                    head_w_i8 = head_w_i8.to(device=dev, non_blocking=False)
                    head_w_sc = head_w_sc.to(device=dev, non_blocking=False)
                    vram_bytes += int(head_w_i8.numel()) + int(head_w_sc.numel()) * 4
            elif head_weight is not None:
                hw_i8, hw_sc = _quantize_2d_table_perchannel_i8(head_weight)
                if hw_i8.device != dev:
                    hw_i8 = hw_i8.to(device=dev, non_blocking=False)
                    hw_sc = hw_sc.to(device=dev, non_blocking=False)
                head_w_i8, head_w_sc = hw_i8, hw_sc
                vram_bytes += int(head_w_i8.numel()) + int(head_w_sc.numel()) * 4
            else:
                head_w_i8, head_w_sc = None, None

            # Optional flat AOT archive for MTP stages (mtp_00..02.bin).
            aot_archive: AotFlatExpertArchive | None = None
            if aot_cache_dir is not None:
                aot_root = Path(aot_cache_dir).expanduser().resolve()
                if (aot_root / "manifest.json").is_file():
                    aot_archive = AotFlatExpertArchive.open(aot_root, layers=(), include_mtp=True)

            mtp_aot_hits = 0
            mtp_sub4_quant_s = 0.0
            try:
                # 1. Load all non-expert MTP tensors onto target SM 120 GPU.
                by_shard_ne: dict[str, list[str]] = {}
                for k in non_expert_keys:
                    by_shard_ne.setdefault(weight_map[k], []).append(k)
                ne_gpu: dict[str, torch.Tensor] = {}
                with torch.cuda.device(dev):
                    for shard_name in sorted(by_shard_ne):
                        shard_cpu, _ = _read_safetensors_subset_seek(ckpt_dir / shard_name, by_shard_ne[shard_name])
                        for k, t_cpu in shard_cpu.items():
                            ne_gpu[k] = t_cpu.to(device=dev).contiguous()
                        del shard_cpu

                    def _pop_gpu(key: str, dtype: torch.dtype | None = None, *, count_vram: bool = True) -> torch.Tensor:
                        nonlocal vram_bytes
                        t = ne_gpu.pop(key)
                        if dtype is not None and t.dtype != dtype:
                            t = t.to(dtype=dtype).contiguous()
                        else:
                            t = t.contiguous()
                        if count_vram:
                            vram_bytes += int(t.numel()) * int(t.element_size())
                        return t

                    def _pop_u8(key: str) -> torch.Tensor:
                        nonlocal vram_bytes
                        t = ne_gpu.pop(key).view(torch.uint8).contiguous()
                        vram_bytes += int(t.numel()) * int(t.element_size())
                        return t

                    main_proj_w = _pop_u8("mtp.0.main_proj.weight")
                    main_proj_s = _pop_u8("mtp.0.main_proj.scale")
                    main_norm_w = _pop_gpu("mtp.0.main_norm.weight", torch.bfloat16)

                    last_p = f"mtp.{cfg.n_mtp_layers - 1}"
                    final_norm_w = _pop_gpu(f"{last_p}.norm.weight", torch.bfloat16)
                    raw_markov_emb = _pop_gpu(f"{last_p}.markov_head.embed.weight", torch.bfloat16, count_vram=not eff_zero_bf16)
                    markov_embed_i8, markov_embed_sc = _quantize_2d_table_perchannel_i8(raw_markov_emb)
                    vram_bytes += int(markov_embed_i8.numel()) + int(markov_embed_sc.numel()) * 4
                    markov_embed_w = None if eff_zero_bf16 else raw_markov_emb
                    del raw_markov_emb

                    raw_markov_head = _pop_gpu(f"{last_p}.markov_head.head.weight", torch.float32, count_vram=not eff_zero_bf16)
                    markov_head_w_i8, markov_head_w_sc = _quantize_2d_table_perchannel_i8(raw_markov_head)
                    vram_bytes += int(markov_head_w_i8.numel()) + int(markov_head_w_sc.numel()) * 4
                    markov_head_w_f32 = None if eff_zero_bf16 else raw_markov_head
                    del raw_markov_head

                    confidence_proj_w_f32 = _pop_gpu(f"{last_p}.confidence_head.proj.weight", torch.float32)

                    # 2. Load each MTP stage's 128 routed experts into VRAM-resident Sub-4 (or MXFP4) slab.
                    stages: list[_DSparkStageWeights] = []
                    for s in range(cfg.n_mtp_layers):
                        p = f"mtp.{s}"
                        routed_slab, s_aot_hits, s_quant_s = cls._load_stage_experts_slab(
                            stage_id=s,
                            cfg=cfg,
                            ckpt_dir=ckpt_dir,
                            weight_map=weight_map,
                            e_keys=per_stage_expert_keys[s],
                            dev=dev,
                            mtp_weight_mode=mtp_weight_mode,
                            ram_offload=bool(ram_offload_mtp_experts),
                            mxfp4_layout=mxfp4_layout,
                            sub4_layout=sub4_layout,
                            mxfp4_digest=mxfp4_digest,
                            aot_archive=aot_archive,
                            fp4_lut_gpu=fp4_lut_gpu,
                            fwht64_mat_gpu=fwht64_mat_gpu,
                        )
                        mtp_aot_hits += s_aot_hits
                        mtp_sub4_quant_s += s_quant_s
                        vram_bytes += routed_slab.vram_bytes
                        ram_bytes += routed_slab.ram_bytes

                        wo_a_w = _pop_u8(f"{p}.attn.wo_a.weight").view(cfg.o_groups, cfg.o_lora_rank, -1).contiguous()
                        wo_a_s = (
                            _pop_u8(f"{p}.attn.wo_a.scale")
                            .view(cfg.o_groups, cfg.o_lora_rank // FP8_BLOCK_SIZE, -1)
                            .contiguous()
                        )
                        window_kv = _StageWindowKvCache(
                            mode=kv_cache_mode,
                            max_batch_size=max_batch_size,
                            window_size=cfg.window_size,
                            block_size=cfg.dspark_block_size,
                            head_dim=cfg.head_dim,
                            device=dev,
                        )
                        vram_bytes += window_kv.nbytes

                        raw_hc_attn_fn = _pop_gpu(f"{p}.hc_attn_fn", torch.float32, count_vram=not eff_zero_bf16)
                        hc_attn_fn_q, hc_attn_fn_sc = quantize_per_channel_i8(raw_hc_attn_fn)
                        vram_bytes += int(hc_attn_fn_q.numel()) + int(hc_attn_fn_sc.numel()) * 4
                        hc_attn_fn_f32 = None if eff_zero_bf16 else raw_hc_attn_fn
                        del raw_hc_attn_fn

                        raw_hc_ffn_fn = _pop_gpu(f"{p}.hc_ffn_fn", torch.float32, count_vram=not eff_zero_bf16)
                        hc_ffn_fn_q, hc_ffn_fn_sc = quantize_per_channel_i8(raw_hc_ffn_fn)
                        vram_bytes += int(hc_ffn_fn_q.numel()) + int(hc_ffn_fn_sc.numel()) * 4
                        hc_ffn_fn_f32 = None if eff_zero_bf16 else raw_hc_ffn_fn
                        del raw_hc_ffn_fn

                        raw_gate_w = _pop_gpu(f"{p}.ffn.gate.weight", torch.float32, count_vram=not eff_zero_bf16)
                        gate_w_i8, gate_w_sc = quantize_per_channel_i8(raw_gate_w)
                        vram_bytes += int(gate_w_i8.numel()) + int(gate_w_sc.numel()) * 4
                        gate_w_f32 = None if eff_zero_bf16 else raw_gate_w
                        del raw_gate_w

                        stages.append(
                            _DSparkStageWeights(
                                stage_id=s,
                                attn_norm_w=_pop_gpu(f"{p}.attn_norm.weight", torch.bfloat16),
                                ffn_norm_w=_pop_gpu(f"{p}.ffn_norm.weight", torch.bfloat16),
                                q_norm_w=_pop_gpu(f"{p}.attn.q_norm.weight", torch.bfloat16),
                                kv_norm_w=_pop_gpu(f"{p}.attn.kv_norm.weight", torch.bfloat16),
                                hc_attn_fn_q=hc_attn_fn_q,
                                hc_attn_fn_sc=hc_attn_fn_sc,
                                hc_attn_base=_pop_gpu(f"{p}.hc_attn_base", torch.float32),
                                hc_attn_scale=_pop_gpu(f"{p}.hc_attn_scale", torch.float32),
                                hc_ffn_fn_q=hc_ffn_fn_q,
                                hc_ffn_fn_sc=hc_ffn_fn_sc,
                                hc_ffn_base=_pop_gpu(f"{p}.hc_ffn_base", torch.float32),
                                hc_ffn_scale=_pop_gpu(f"{p}.hc_ffn_scale", torch.float32),
                                hc_attn_fn_f32=hc_attn_fn_f32,
                                hc_ffn_fn_f32=hc_ffn_fn_f32,
                                attn_sink=_pop_gpu(f"{p}.attn.attn_sink", torch.float32),
                                wq_a_w=_pop_u8(f"{p}.attn.wq_a.weight"),
                                wq_a_s=_pop_u8(f"{p}.attn.wq_a.scale"),
                                wq_b_w=_pop_u8(f"{p}.attn.wq_b.weight"),
                                wq_b_s=_pop_u8(f"{p}.attn.wq_b.scale"),
                                wkv_w=_pop_u8(f"{p}.attn.wkv.weight"),
                                wkv_s=_pop_u8(f"{p}.attn.wkv.scale"),
                                wo_a_w=wo_a_w,
                                wo_a_s=wo_a_s,
                                wo_b_w=_pop_u8(f"{p}.attn.wo_b.weight"),
                                wo_b_s=_pop_u8(f"{p}.attn.wo_b.scale"),
                                gate_w_i8=gate_w_i8,
                                gate_w_sc=gate_w_sc,
                                gate_bias_f32=_pop_gpu(f"{p}.ffn.gate.bias", torch.float32),
                                gate_w_f32=gate_w_f32,
                                shared_w1_w=_pop_u8(f"{p}.ffn.shared_experts.w1.weight"),
                                shared_w1_s=_pop_u8(f"{p}.ffn.shared_experts.w1.scale"),
                                shared_w2_w=_pop_u8(f"{p}.ffn.shared_experts.w2.weight"),
                                shared_w2_s=_pop_u8(f"{p}.ffn.shared_experts.w2.scale"),
                                shared_w3_w=_pop_u8(f"{p}.ffn.shared_experts.w3.weight"),
                                shared_w3_s=_pop_u8(f"{p}.ffn.shared_experts.w3.scale"),
                                routed_slab=routed_slab,
                                window_kv=window_kv,
                            )
                        )

                    if ne_gpu:
                        raise RuntimeError(f"Unconsumed DSpark non-expert tensors: {sorted(ne_gpu)[:8]}")

                    rope_len = max_seq_len + cfg.dspark_block_size + 2
                    rope_cos_i16, rope_sin_i16 = precompute_rope_q14_tables(
                        cfg.rope_head_dim,
                        rope_len,
                        base=cfg.rope_theta,
                        device=dev,
                    )
                    vram_bytes += int(rope_cos_i16.numel()) * 2 + int(rope_sin_i16.numel()) * 2
                    freqs_cis: torch.Tensor | None = None
                    if not eff_zero_bf16:
                        freqs_cis = _precompute_dspark_freqs_cis(cfg.rope_head_dim, rope_len, cfg.rope_theta, dev)
                        vram_bytes += int(freqs_cis.numel()) * int(freqs_cis.element_size())
            finally:
                if aot_archive is not None:
                    aot_archive.close()
                del fp4_lut_gpu, fwht64_mat_gpu

        load_seconds = time.perf_counter() - t0
        return cls(
            cfg=cfg,
            device=dev,
            embed_weight=None if eff_zero_bf16 else embed_weight,
            head_weight=None if eff_zero_bf16 else head_weight,
            embed_q=embed_q,
            embed_s=embed_s,
            head_w_i8=head_w_i8,
            head_w_sc=head_w_sc,
            kernels=kernels,
            main_proj_w=main_proj_w,
            main_proj_s=main_proj_s,
            main_norm_w=main_norm_w,
            stages=tuple(stages),
            final_norm_w=final_norm_w,
            markov_embed_w=markov_embed_w,
            markov_embed_i8=markov_embed_i8,
            markov_embed_sc=markov_embed_sc,
            markov_head_w_f32=markov_head_w_f32,
            markov_head_w_i8=markov_head_w_i8,
            markov_head_w_sc=markov_head_w_sc,
            confidence_proj_w_f32=confidence_proj_w_f32,
            rope_cos_i16=rope_cos_i16,
            rope_sin_i16=rope_sin_i16,
            freqs_cis=freqs_cis,
            kv_cache_mode=kv_cache_mode,
            ram_offload_mtp_experts=ram_offload_mtp_experts,
            mtp_weight_mode=mtp_weight_mode,
            mtp_sub4_codec=norm_codec_name,
            mtp_sub4_sparse_k=mtp_sub4_sparse_k,
            mtp_fwht64=mtp_fwht64,
            mtp_fwht64_basis=eff_mtp_fwht64_basis,
            mtp_sub4_copacked=bool(sub4_layout.copacked if sub4_layout is not None else False),
            mtp_sub4_layout=(sub4_layout.layout_id if sub4_layout is not None else None),
            use_blk64_wires=eff_blk64,
            use_fusion_pass=eff_fusion,
            use_tma_ws=use_tma_ws,
            zero_bf16_wire=eff_zero_bf16,
            mtp_aot_hits=mtp_aot_hits,
            mtp_sub4_quant_s=mtp_sub4_quant_s,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mxfp8_runner=mxfp8_runner,
            mxfp4_runner=mxfp4_runner,
            vram_bytes=vram_bytes,
            ram_bytes=ram_bytes,
            load_seconds=load_seconds,
        )

    def reset_stats(self) -> None:
        self.stats = DSparkStats()

    def reset_caches(self) -> None:
        with allow_compiler_frontend("deepseek_v41_dspark_reset"):
            self._prng_state = 0x5A17D501
            self.stats = DSparkStats()
            for stage in self.stages:
                stage.window_kv.reset()

    def snapshot_kv_cache(self) -> DSparkKvSnapshot:
        with allow_compiler_frontend("deepseek_v41_dspark_snapshot"):
            return DSparkKvSnapshot(
                stages=tuple(stage.window_kv.snapshot() for stage in self.stages),
                prng_state=self._prng_state,
            )

    def restore_kv_cache(self, snapshot: DSparkKvSnapshot) -> None:
        if len(snapshot.stages) != len(self.stages):
            raise ValueError(f"Snapshot has {len(snapshot.stages)} stages, expected {len(self.stages)}")
        with allow_compiler_frontend("deepseek_v41_dspark_restore"):
            for stage, snap in zip(self.stages, snapshot.stages):
                stage.window_kv.restore(snap)
            self._prng_state = int(snapshot.prng_state)

    def ptx_audit_report(self) -> dict[str, Any]:
        entries = self._kernels.audit_entries
        return {
            "tilelang_imported": "tilelang" in sys.modules,
            "kv_cache_mode": self.kv_cache_mode,
            "mtp_weight_mode": self.mtp_weight_mode,
            "mtp_sub4_codec": self.mtp_sub4_codec if self.mtp_weight_mode == "sm120_sub4" else None,
            "mtp_fwht64": self.mtp_fwht64 if self.mtp_weight_mode == "sm120_sub4" else False,
            "mtp_sub4_copacked": self.mtp_sub4_copacked if self.mtp_weight_mode == "sm120_sub4" else False,
            "mtp_sub4_layout": self.mtp_sub4_layout if self.mtp_weight_mode == "sm120_sub4" else None,
            "use_blk64_wires": self.use_blk64_wires,
            "use_fusion_pass": self.use_fusion_pass,
            "use_tma_ws": self.use_tma_ws,
            "fusion_launches_saved": (
                self._kernels.fusion_plan.launches_saved if self._kernels.fusion_plan is not None else 0
            ),
            "fusion_plan_summary": (
                {
                    "original_op_count": self._kernels.fusion_plan.original_op_count,
                    "fused_op_count": self._kernels.fusion_plan.fused_op_count,
                    "launches_saved": self._kernels.fusion_plan.launches_saved,
                    "barriers_eliminated": self._kernels.fusion_plan.barriers_eliminated,
                }
                if self._kernels.fusion_plan is not None
                else None
            ),
            "zero_bf16_wire": self.zero_bf16_wire,
            "ram_offload_mtp_experts": self.ram_offload_mtp_experts,
            "mtp_aot_hits": self.mtp_aot_hits,
            "mtp_sub4_quant_s": round(self.mtp_sub4_quant_s, 4),
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "load_seconds": self.load_seconds,
            "kernels_audited": len(entries),
            "total_i2f_ptx": sum(int(e["i2f_ptx"]) for e in entries),
            "total_f2i_ptx": sum(int(e["f2i_ptx"]) for e in entries),
            "total_f32_to_bf16_on_i8_wire": sum(int(e["f32_to_bf16_on_i8_wire"]) for e in entries),
            "pytorch_hot_path_bf16_ops": self.pytorch_hot_path_bf16_ops,
            "kernels": list(entries),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stages = ()
        self._ram_stage_arena = None
        self._ram_stage_ets = None
        self._ram_stage_slab = None
        self._h2d_stream = None

    def __enter__(self) -> DSparkSpeculativeEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Low-level SM 120 zero-float-dequant kernel launch helpers
    # ------------------------------------------------------------------

    def _mxfp8_i8_to_i8(
        self,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
        *,
        groups: int = 1,
        act_mode: str | None = None,
        out_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels
        am = act_mode if act_mode is not None else (self.wire_mode if groups == 1 else "i8")
        om = out_mode if out_mode is not None else self.wire_mode
        if groups == 1:
            if am == "blk64_i8" and om == "blk64_i8" and ks.mxfp8_blk64_to_blk64 is not None:
                compiled = ks.mxfp8_blk64_to_blk64
            elif am == "i8" and om == "blk64_i8" and ks.mxfp8_i8_to_blk64 is not None:
                compiled = ks.mxfp8_i8_to_blk64
            else:
                compiled = ks.mxfp8_i8_to_i8
                am = "i8"
                om = "i8"
        else:
            if om == "blk64_i8" and ks.mxfp8_wo_a_i8_to_blk64 is not None:
                compiled = ks.mxfp8_wo_a_i8_to_blk64
                am = "i8"
            else:
                compiled = ks.mxfp8_wo_a_i8_to_i8
                am = "i8"
                om = "i8"
        assert compiled is not None
        runner = self._ext_mxfp8_runner if (self._ext_mxfp8_runner is not None and am == "i8" and om == "i8") else run_sm120_mxfp8_gemm
        return runner(
            compiled,
            act_mode=am,
            out_mode=om,
            a=a_i8,
            a_scale=a_sc,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=groups,
            prng_seed=self._wire_seed(),
            workspace=ks.workspace,
        )

    def _swar_rmsnorm_i8_dim(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_blk64_wires and self._kernels.swar_rmsnorm_blk64_dim is not None:
            return run_sm120_swar_rmsnorm_blk64(
                x_i8,
                x_sc,
                weight_bf16,
                act_mode="blk64_i8",
                out_mode="blk64_i8",
                eps=self.cfg.norm_eps,
                prng_seed=self._wire_seed(),
                compiled=self._kernels.swar_rmsnorm_blk64_dim,
            )
        rows = int(x_i8.size(0))
        out_q = torch.empty((rows, self.cfg.dim), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        if rows == 0:
            return out_q, out_sc
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.swar_rmsnorm_i8_dim.launch(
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

    def _swar_rmsnorm_i8_q(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_blk64_wires and self._kernels.swar_rmsnorm_blk64_q is not None:
            return run_sm120_swar_rmsnorm_blk64(
                x_i8,
                x_sc,
                weight_bf16,
                act_mode="blk64_i8",
                out_mode="blk64_i8",
                eps=self.cfg.norm_eps,
                prng_seed=self._wire_seed(),
                compiled=self._kernels.swar_rmsnorm_blk64_q,
            )
        rows = int(x_i8.size(0))
        out_q = torch.empty((rows, self.cfg.q_lora_rank), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        if rows == 0:
            return out_q, out_sc
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.swar_rmsnorm_i8_q.launch(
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

    # ------------------------------------------------------------------
    # Main hidden state projection (supports BOTH h_blk64 and legacy BF16)
    # ------------------------------------------------------------------

    @staticmethod
    def _blk64_to_f32_unscaled(h_q: torch.Tensor, h_s: torch.Tensor) -> torch.Tensor:
        """Exact UE8M0 block-64 decode to FP32 (zero BF16!)."""
        scales_f32 = (h_s.to(torch.int32) << 23).view(torch.float32)
        return (h_q.unflatten(-1, (-1, 64)).to(torch.float32) * scales_f32.unsqueeze(-1)).flatten(-2)

    def _unpack_h_blk64_to_f32(self, h_blk64: Any) -> torch.Tensor:
        """Convert block-64 INT8 target-layer taps to ``[B, L, 3 * D]`` FP32 (zero BF16)."""
        n_tgt = len(self.cfg.dspark_target_layer_ids)
        dim = self.cfg.dim
        hc = self.cfg.hc_mult

        # Form 1: Sequence of n_tgt (h_q_t, h_s_t) pairs.
        if (
            isinstance(h_blk64, (tuple, list))
            and len(h_blk64) == n_tgt
            and isinstance(h_blk64[0], (tuple, list))
            and len(h_blk64[0]) == 2
        ):
            parts: list[torch.Tensor] = []
            for hq_t, hs_t in h_blk64:
                hq_d = hq_t if hq_t.device == self.device else hq_t.to(device=self.device, non_blocking=True)
                hs_d = hs_t if hs_t.device == self.device else hs_t.to(device=self.device, non_blocking=True)
                xf = self._blk64_to_f32_unscaled(hq_d, hs_d)
                if xf.ndim == 4 and int(xf.size(2)) == hc:
                    xf = xf.mean(dim=2)
                parts.append(xf)
            return torch.cat(parts, dim=-1).contiguous()

        # Form 2: Single (h_q, h_s) tuple.
        if not (isinstance(h_blk64, (tuple, list)) and len(h_blk64) == 2):
            raise ValueError(
                f"Expected h_blk64=(h_q, h_s) or sequence of {n_tgt} (h_q_t, h_s_t) tuples, got {type(h_blk64).__name__}"
            )
        hq, hs = h_blk64[0], h_blk64[1]
        if hq.device != self.device:
            hq = hq.to(device=self.device, non_blocking=True)
        if hs.device != self.device:
            hs = hs.to(device=self.device, non_blocking=True)
        xf = self._blk64_to_f32_unscaled(hq, hs)
        if xf.ndim == 5 and int(xf.size(2)) == n_tgt and int(xf.size(3)) == hc and int(xf.size(4)) == dim:
            # [B, L, n_tgt, hc, D] -> mean over hc -> [B, L, n_tgt * D]
            return xf.mean(dim=3).reshape(int(xf.size(0)), int(xf.size(1)), n_tgt * dim).contiguous()
        if xf.ndim == 4 and int(xf.size(2)) == n_tgt and int(xf.size(3)) == dim:
            return xf.reshape(int(xf.size(0)), int(xf.size(1)), n_tgt * dim).contiguous()
        if xf.ndim == 3 and int(xf.size(2)) == n_tgt * dim:
            return xf.contiguous()
        raise ValueError(
            f"Unsupported h_blk64 shape h_q={tuple(hq.shape)}, h_s={tuple(hs.shape)}; "
            f"expected [B,L,{n_tgt},{hc},{dim}], [B,L,{n_tgt},{dim}], or [B,L,{n_tgt * dim}]"
        )

    def _project_main_hidden(
        self,
        main_hidden: torch.Tensor | tuple[Any, ...] | None = None,
        *,
        h_blk64: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        expected_in = self.cfg.dim * len(self.cfg.dspark_target_layer_ids)
        if h_blk64 is None and isinstance(main_hidden, (tuple, list)):
            h_blk64 = main_hidden
            main_hidden = None

        if h_blk64 is not None:
            mh_f32 = self._unpack_h_blk64_to_f32(h_blk64)
            bsz, seqlen = int(mh_f32.size(0)), int(mh_f32.size(1))
            if bsz > self.max_batch_size:
                raise ValueError(f"Batch size {bsz} exceeds max_batch_size={self.max_batch_size}")
            mh_2d = mh_f32.view(bsz * seqlen, expected_in)
            amax = mh_2d.abs().amax(dim=-1)
            mh_sc = torch.where(amax > 1e-12, amax * (1.0 / 127.0), torch.zeros_like(amax)).contiguous()
            inv = torch.where(amax > 1e-12, 127.0 / amax.clamp_min(1e-12), torch.zeros_like(amax))
            mh_i8 = torch.round(mh_2d * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
            mp_i8, mp_sc = self._mxfp8_i8_to_i8(
                mh_i8, mh_sc, self.main_proj_w, self.main_proj_s, groups=1, act_mode="i8", out_mode=self.wire_mode
            )
            main_x_i8, main_x_sc = self._swar_rmsnorm_i8_dim(mp_i8, mp_sc, self.main_norm_w)
            return main_x_i8, main_x_sc, bsz, seqlen

        if main_hidden is None:
            raise ValueError("Provide either h_blk64=(h_q, h_s) or main_hidden=[B, L, 15360]")
        if main_hidden.ndim != 3 or int(main_hidden.size(-1)) != expected_in:
            raise ValueError(
                f"Expected main_hidden shape [B, L, {expected_in}], got {tuple(main_hidden.shape)}"
            )
        bsz, seqlen = int(main_hidden.size(0)), int(main_hidden.size(1))
        if bsz > self.max_batch_size:
            raise ValueError(f"Batch size {bsz} exceeds max_batch_size={self.max_batch_size}")
        mh = main_hidden if main_hidden.device == self.device else main_hidden.to(device=self.device, non_blocking=True)
        if self.zero_bf16_wire:
            mh_2d = mh.to(torch.float32).contiguous().view(bsz * seqlen, expected_in)
            amax = mh_2d.abs().amax(dim=-1)
            mh_sc = torch.where(amax > 1e-12, amax * (1.0 / 127.0), torch.zeros_like(amax)).contiguous()
            inv = torch.where(amax > 1e-12, 127.0 / amax.clamp_min(1e-12), torch.zeros_like(amax))
            mh_i8 = torch.round(mh_2d * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
            mp_i8, mp_sc = self._mxfp8_i8_to_i8(
                mh_i8, mh_sc, self.main_proj_w, self.main_proj_s, groups=1, act_mode="i8", out_mode=self.wire_mode
            )
        else:
            if mh.dtype != torch.bfloat16:
                mh = mh.to(dtype=torch.bfloat16)
            mh_2d = mh.contiguous().view(bsz * seqlen, expected_in)
            assert self._kernels.mxfp8_bf16_to_i8 is not None
            runner = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm
            mp_i8, mp_sc = runner(
                self._kernels.mxfp8_bf16_to_i8,
                act_mode="bf16",
                out_mode="i8",
                a=mh_2d,
                w_fp8=self.main_proj_w,
                w_scale=self.main_proj_s,
                groups=1,
                prng_seed=self._next_seed(),
                workspace=self._kernels.workspace,
            )
        main_x_i8, main_x_sc = self._swar_rmsnorm_i8_dim(mp_i8, mp_sc, self.main_norm_w)
        return main_x_i8, main_x_sc, bsz, seqlen

    def _write_stage_main_kv(
        self,
        stage: _DSparkStageWeights,
        main_x_i8: torch.Tensor,
        main_x_sc: torch.Tensor,
        bsz: int,
        seqlen: int,
        start_pos: int,
    ) -> None:
        if seqlen <= 0:
            return
        if start_pos + seqlen > int(self.rope_cos_i16.size(0)):
            raise ValueError(
                f"DSpark KV position {start_pos + seqlen} exceeds precomputed RoPE length {int(self.rope_cos_i16.size(0))}"
            )
        rd = self.cfg.rope_head_dim
        if self.zero_bf16_wire:
            ks = self._kernels
            is_b64 = self.use_blk64_wires
            wm = self.wire_mode
            assert ks.kv_norm_rope_nvfp4 is not None
            cos_m = self.rope_cos_i16[start_pos : start_pos + seqlen]
            sin_m = self.rope_sin_i16[start_pos : start_pos + seqlen]
            assert stage.window_kv.fp4 is not None and stage.window_kv.sf is not None and stage.window_kv.gscale is not None
            if ks.fused_wkv_kvnorm is not None:
                if bsz == 1 and seqlen == 1:
                    self._dst_slot_buf.fill_(start_pos % self.cfg.window_size)
                    run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=wm,
                        out_mode=wm,
                        a=main_x_i8,
                        a_scale=main_x_sc,
                        w_fp8=stage.wkv_w,
                        w_scale=stage.wkv_s,
                        epilogue="kv_norm_rope_nvfp4",
                        cos_i16=cos_m,
                        sin_i16=sin_m,
                        rope_dim=rd,
                        head_dim=self.cfg.head_dim,
                        kv_norm_w=stage.kv_norm_w,
                        dst_slots=self._dst_slot_buf,
                        out_fp4=stage.window_kv.fp4[0],
                        out_sf=stage.window_kv.sf[0],
                        out_gscale=stage.window_kv.gscale[0],
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                else:
                    fp4, sf, gscale = run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=wm,
                        out_mode=wm,
                        a=main_x_i8,
                        a_scale=main_x_sc,
                        w_fp8=stage.wkv_w,
                        w_scale=stage.wkv_s,
                        epilogue="kv_norm_rope_nvfp4",
                        cos_i16=cos_m,
                        sin_i16=sin_m,
                        rope_dim=rd,
                        head_dim=self.cfg.head_dim,
                        kv_norm_w=stage.kv_norm_w,
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                    stage.window_kv.write_nvfp4(
                        fp4.view(bsz, seqlen, self.cfg.head_dim // 2),
                        sf.view(bsz, seqlen, self.cfg.head_dim // 16),
                        gscale.view(bsz, seqlen),
                        start_pos,
                    )
                return

            kv_i8, kv_sc = self._mxfp8_i8_to_i8(main_x_i8, main_x_sc, stage.wkv_w, stage.wkv_s)
            k_kv_nr = ks.kv_norm_rope_nvfp4_blk64 if (is_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4
            if bsz == 1 and seqlen == 1:
                self._dst_slot_buf.fill_(start_pos % self.cfg.window_size)
                run_sm120_kv_norm_rope_nvfp4(
                    kv_i8.view(1, 1, self.cfg.head_dim),
                    kv_sc.view(1, 1, self.cfg.head_dim // 64) if is_b64 else kv_sc.view(1, 1),
                    stage.kv_norm_w,
                    cos_m,
                    sin_m,
                    act_mode=wm,
                    eps=self.cfg.norm_eps,
                    rope_dim=rd,
                    dst_slots=self._dst_slot_buf,
                    out_fp4=stage.window_kv.fp4[0],
                    out_sf=stage.window_kv.sf[0],
                    out_gscale=stage.window_kv.gscale[0],
                    compiled=k_kv_nr,
                )
            else:
                fp4, sf, gscale = run_sm120_kv_norm_rope_nvfp4(
                    kv_i8.view(bsz, seqlen, self.cfg.head_dim),
                    kv_sc.view(bsz, seqlen, self.cfg.head_dim // 64) if is_b64 else kv_sc.view(bsz, seqlen),
                    stage.kv_norm_w,
                    cos_m,
                    sin_m,
                    act_mode=wm,
                    eps=self.cfg.norm_eps,
                    rope_dim=rd,
                    compiled=k_kv_nr,
                )
                stage.window_kv.write_nvfp4(fp4, sf, gscale, start_pos)
            return

        # Legacy bf16 / non-zero_bf16_wire path.
        assert self.freqs_cis is not None and self._kernels.mxfp8_i8_to_bf16 is not None
        main_freqs = self.freqs_cis[start_pos : start_pos + seqlen]
        runner = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm
        kv_pre = runner(
            self._kernels.mxfp8_i8_to_bf16,
            act_mode="i8",
            out_mode="bf16",
            a=main_x_i8,
            a_scale=main_x_sc,
            w_fp8=stage.wkv_w,
            w_scale=stage.wkv_s,
            groups=1,
            workspace=self._kernels.workspace,
        ).view(bsz, seqlen, self.cfg.head_dim)
        main_kv = _rms_norm_legacy(kv_pre, stage.kv_norm_w, self.cfg.norm_eps)
        _apply_rotary_emb_legacy(main_kv[..., -rd:], main_freqs)
        if self.kv_cache_mode == "nvfp4":
            assert self._kernels.kv_quant_nvfp4 is not None
            rows = bsz * seqlen
            fp4 = torch.empty((bsz, seqlen, self.cfg.head_dim // 2), dtype=torch.uint8, device=self.device)
            sf = torch.empty((bsz, seqlen, self.cfg.head_dim // 16), dtype=torch.uint8, device=self.device)
            gscale = torch.empty((bsz, seqlen), dtype=torch.float32, device=self.device)
            self._kernels.kv_quant_nvfp4.launch(
                (rows, 1, 1),
                [main_kv.contiguous().view(rows, self.cfg.head_dim).data_ptr(), fp4.data_ptr(), sf.data_ptr(), gscale.data_ptr(), rows],
                stream=torch.cuda.current_stream(self.device).cuda_stream,
            )
            stage.window_kv.write_nvfp4(fp4, sf, gscale, start_pos)
        else:
            stage.window_kv.write_bf16(main_kv, start_pos)

    @torch.inference_mode()
    def seed_prefill(
        self,
        main_hidden: torch.Tensor | tuple[Any, ...] | None = None,
        *,
        h_blk64: Any = None,
    ) -> None:
        """Seed ``mtp.{0,1,2}`` sliding-window KV caches from prefill hidden states (``start_pos=0``)."""
        with allow_compiler_frontend("deepseek_v41_dspark_seed_prefill"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, seqlen = self._project_main_hidden(main_hidden, h_blk64=h_blk64)
            if seqlen == 0:
                return
            for stage in self.stages:
                self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, seqlen, start_pos=0)

    @torch.inference_mode()
    def advance_kv_cache(
        self,
        main_hidden_accepted: torch.Tensor | tuple[Any, ...] | None = None,
        start_pos: int = 0,
        *,
        h_blk64: Any = None,
    ) -> None:
        """Synchronize ``mtp.{0,1,2}`` window KV caches across multi-token accepted verify steps."""
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        with allow_compiler_frontend("deepseek_v41_dspark_advance_kv"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, seqlen = self._project_main_hidden(main_hidden_accepted, h_blk64=h_blk64)
            if seqlen == 0:
                return
            for stage in self.stages:
                self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, seqlen, start_pos=start_pos)

    # ------------------------------------------------------------------
    # Zero-BF16 DSparkBlock Attention & Grouped MoE
    # ------------------------------------------------------------------

    def _run_stage_attention_i8(
        self,
        stage: _DSparkStageWeights,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        bsz: int,
        block_size: int,
        main_x_i8: torch.Tensor,
        main_x_sc: torch.Tensor,
        main_seqlen: int,
        start_pos: int,
        topk_idxs: torch.Tensor,
        draft_cos_i16: torch.Tensor,
        draft_sin_i16: torch.Tensor,
        *,
        h_q: torch.Tensor | None = None,
        h_s: torch.Tensor | None = None,
        attn_post: torch.Tensor | None = None,
        attn_comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """100% zero-BF16 DSpark stage attention returning ``(y_attn_i8, y_attn_sc)`` (or ``(None, None)`` if ``hc_post`` fused)."""
        cfg = self.cfg
        ks = self._kernels
        rd = cfg.rope_head_dim
        win = cfg.window_size
        m_tok = bsz * block_size
        is_b64 = self.use_blk64_wires
        wm = self.wire_mode
        assert ks.kv_norm_rope_nvfp4 is not None and ks.q_rope_i8 is not None and ks.nvfp4_sparse_attn_i8 is not None
        assert stage.window_kv.fp4 is not None and stage.window_kv.sf is not None and stage.window_kv.gscale is not None

        # 1. Write main_x KV into ring buffer slots [0..win-1].
        self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, main_seqlen, start_pos=start_pos)

        # 2 & 3. Draft Q (wq_a -> q_norm -> wq_b -> Q1.14 RoPE) + Draft self-KV (wkv -> kv_norm + Q1.14 RoPE + NVFP4)
        #        Uses Pass #3 horizontal dual-GEMM (wq_a + wkv) & epilogue fusion when enabled!
        skv_done = False
        skv_i8: torch.Tensor | None = None
        skv_sc: torch.Tensor | None = None
        if ks.fused_wq_a_wkv is not None:
            if ks.fused_wq_a_wkv_ep2 == "kv_norm_rope_nvfp4":
                if bsz == 1:
                    (qr_pre_i8, qr_pre_sc), _ = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=wm,
                        out_mode1=wm,
                        out_mode2=wm,
                        a=x_i8,
                        a_scale=x_sc,
                        w1_fp8=stage.wq_a_w,
                        w1_scale=stage.wq_a_s,
                        w2_fp8=stage.wkv_w,
                        w2_scale=stage.wkv_s,
                        epilogue1="none",
                        epilogue2="kv_norm_rope_nvfp4",
                        cos_i16=draft_cos_i16,
                        sin_i16=draft_sin_i16,
                        rope_dim=rd,
                        kv_norm_w=stage.kv_norm_w,
                        out2_fp4=stage.window_kv.fp4[0, win : win + block_size],
                        out2_sf=stage.window_kv.sf[0, win : win + block_size],
                        out2_gscale=stage.window_kv.gscale[0, win : win + block_size],
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                else:
                    (qr_pre_i8, qr_pre_sc), (s_fp4, s_sf, s_gs) = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                        ks.fused_wq_a_wkv,
                        act_mode=wm,
                        out_mode1=wm,
                        out_mode2=wm,
                        a=x_i8,
                        a_scale=x_sc,
                        w1_fp8=stage.wq_a_w,
                        w1_scale=stage.wq_a_s,
                        w2_fp8=stage.wkv_w,
                        w2_scale=stage.wkv_s,
                        epilogue1="none",
                        epilogue2="kv_norm_rope_nvfp4",
                        cos_i16=draft_cos_i16,
                        sin_i16=draft_sin_i16,
                        rope_dim=rd,
                        kv_norm_w=stage.kv_norm_w,
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                    stage.window_kv.fp4[:bsz, win : win + block_size].copy_(s_fp4.view(bsz, block_size, cfg.head_dim // 2))
                    stage.window_kv.sf[:bsz, win : win + block_size].copy_(s_sf.view(bsz, block_size, cfg.head_dim // 16))
                    stage.window_kv.gscale[:bsz, win : win + block_size].copy_(s_gs.view(bsz, block_size))
                skv_done = True
            else:
                (qr_pre_i8, qr_pre_sc), (skv_i8, skv_sc) = _sm120_tc_jit_mod.run_sm120_mxfp8_fused_dual_gemm(
                    ks.fused_wq_a_wkv,
                    act_mode=wm,
                    out_mode1=wm,
                    out_mode2=wm,
                    a=x_i8,
                    a_scale=x_sc,
                    w1_fp8=stage.wq_a_w,
                    w1_scale=stage.wq_a_s,
                    w2_fp8=stage.wkv_w,
                    w2_scale=stage.wkv_s,
                    epilogue1="none",
                    epilogue2="none",
                    prng_seed=self._wire_seed(),
                    workspace=ks.workspace,
                )
        else:
            qr_pre_i8, qr_pre_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.wq_a_w, stage.wq_a_s)

        qr_i8, qr_sc = self._swar_rmsnorm_i8_q(qr_pre_i8, qr_pre_sc, stage.q_norm_w)

        if ks.fused_wq_b_qrope is not None:
            q_rope_i8, q_rope_sc = run_sm120_mxfp8_gemm(
                ks.fused_wq_b_qrope,
                act_mode=wm,
                out_mode="i8",
                a=qr_i8,
                a_scale=qr_sc,
                w_fp8=stage.wq_b_w,
                w_scale=stage.wq_b_s,
                epilogue="q14_rope",
                cos_i16=draft_cos_i16,
                sin_i16=draft_sin_i16,
                rope_dim=rd,
                head_dim=cfg.head_dim,
                prng_seed=self._wire_seed(),
                workspace=ks.workspace,
            )
            q_rope_i8 = q_rope_i8.view(bsz, block_size, cfg.n_heads, cfg.head_dim)
            q_rope_sc = q_rope_sc.view(bsz, block_size, cfg.n_heads)
        else:
            q_pre_i8, q_pre_sc = self._mxfp8_i8_to_i8(qr_i8, qr_sc, stage.wq_b_w, stage.wq_b_s)
            k_q_rope = ks.q_rope_blk64 if (is_b64 and ks.q_rope_blk64 is not None) else ks.q_rope_i8
            q_rope_i8, q_rope_sc = run_sm120_q_rope_i8(
                q_pre_i8.view(bsz, block_size, cfg.n_heads, cfg.head_dim),
                q_pre_sc.view(bsz, block_size, cfg.n_heads, cfg.head_dim // 64) if is_b64 else q_pre_sc.view(bsz, block_size),
                draft_cos_i16,
                draft_sin_i16,
                act_mode=wm,
                rope_dim=rd,
                inverse=False,
                prng_seed=self._wire_seed(),
                compiled=k_q_rope,
            )

        if not skv_done:
            if skv_i8 is None and ks.fused_wkv_kvnorm is not None:
                if bsz == 1:
                    run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=wm,
                        out_mode=wm,
                        a=x_i8,
                        a_scale=x_sc,
                        w_fp8=stage.wkv_w,
                        w_scale=stage.wkv_s,
                        epilogue="kv_norm_rope_nvfp4",
                        cos_i16=draft_cos_i16,
                        sin_i16=draft_sin_i16,
                        rope_dim=rd,
                        head_dim=cfg.head_dim,
                        kv_norm_w=stage.kv_norm_w,
                        out_fp4=stage.window_kv.fp4[0, win : win + block_size],
                        out_sf=stage.window_kv.sf[0, win : win + block_size],
                        out_gscale=stage.window_kv.gscale[0, win : win + block_size],
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                else:
                    s_fp4, s_sf, s_gs = run_sm120_mxfp8_gemm(
                        ks.fused_wkv_kvnorm,
                        act_mode=wm,
                        out_mode=wm,
                        a=x_i8,
                        a_scale=x_sc,
                        w_fp8=stage.wkv_w,
                        w_scale=stage.wkv_s,
                        epilogue="kv_norm_rope_nvfp4",
                        cos_i16=draft_cos_i16,
                        sin_i16=draft_sin_i16,
                        rope_dim=rd,
                        head_dim=cfg.head_dim,
                        kv_norm_w=stage.kv_norm_w,
                        prng_seed=self._wire_seed(),
                        workspace=ks.workspace,
                    )
                    stage.window_kv.fp4[:bsz, win : win + block_size].copy_(s_fp4.view(bsz, block_size, cfg.head_dim // 2))
                    stage.window_kv.sf[:bsz, win : win + block_size].copy_(s_sf.view(bsz, block_size, cfg.head_dim // 16))
                    stage.window_kv.gscale[:bsz, win : win + block_size].copy_(s_gs.view(bsz, block_size))
            else:
                if skv_i8 is None or skv_sc is None:
                    skv_i8, skv_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.wkv_w, stage.wkv_s)
                k_kv_nr = ks.kv_norm_rope_nvfp4_blk64 if (is_b64 and ks.kv_norm_rope_nvfp4_blk64 is not None) else ks.kv_norm_rope_nvfp4
                if bsz == 1:
                    run_sm120_kv_norm_rope_nvfp4(
                        skv_i8.view(1, block_size, cfg.head_dim),
                        skv_sc.view(1, block_size, cfg.head_dim // 64) if is_b64 else skv_sc.view(1, block_size),
                        stage.kv_norm_w,
                        draft_cos_i16,
                        draft_sin_i16,
                        act_mode=wm,
                        eps=cfg.norm_eps,
                        rope_dim=rd,
                        out_fp4=stage.window_kv.fp4[0, win : win + block_size],
                        out_sf=stage.window_kv.sf[0, win : win + block_size],
                        out_gscale=stage.window_kv.gscale[0, win : win + block_size],
                        compiled=k_kv_nr,
                    )
                else:
                    s_fp4, s_sf, s_gs = run_sm120_kv_norm_rope_nvfp4(
                        skv_i8.view(bsz, block_size, cfg.head_dim),
                        skv_sc.view(bsz, block_size, cfg.head_dim // 64) if is_b64 else skv_sc.view(bsz, block_size),
                        stage.kv_norm_w,
                        draft_cos_i16,
                        draft_sin_i16,
                        act_mode=wm,
                        eps=cfg.norm_eps,
                        rope_dim=rd,
                        compiled=k_kv_nr,
                    )
                    stage.window_kv.fp4[:bsz, win : win + block_size].copy_(s_fp4)
                    stage.window_kv.sf[:bsz, win : win + block_size].copy_(s_sf)
                    stage.window_kv.gscale[:bsz, win : win + block_size].copy_(s_gs)

        # 4. NVFP4 Sparse Attention (INT8 Q + Q1.14 inverse RoPE -> INT8 O) reading pre-concatenated buffer!
        tmp_f32, tmp_amax, tmp_done = self._ensure_attn_workspace(m_tok)
        o_i8, o_sc = run_sm120_nvfp4_sparse_attn_i8(
            q_rope_i8,
            q_rope_sc,
            stage.window_kv.fp4[:bsz],
            stage.window_kv.sf[:bsz],
            stage.window_kv.gscale[:bsz],
            stage.attn_sink,
            topk_idxs,
            cos_i16=draft_cos_i16,
            sin_i16=draft_sin_i16,
            rope_dim=rd,
            softmax_scale=cfg.head_dim ** -0.5,
            prng_seed=self._wire_seed(),
            tmp_f32=tmp_f32,
            tmp_amax_u32=tmp_amax,
            tmp_done=tmp_done,
            compiled=ks.nvfp4_sparse_attn_i8,
        )

        # 5. Grouped wo_a (i8 -> wm) + wo_b (wm -> wm, or fused wo_b + hc_post_blk64)!
        oa_i8, oa_sc = self._mxfp8_i8_to_i8(
            o_i8.view(m_tok, cfg.o_groups, -1),
            o_sc,
            stage.wo_a_w,
            stage.wo_a_s,
            groups=cfg.o_groups,
            act_mode="i8",
            out_mode=wm,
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
                w_fp8=stage.wo_b_w,
                w_scale=stage.wo_b_s,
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
        return self._mxfp8_i8_to_i8(oa_i8, oa_sc, stage.wo_b_w, stage.wo_b_s)

    def _stage_ram_offload_slab(self, stage: _DSparkStageWeights, topk_indices: torch.Tensor) -> GpuMoESlabInfo:
        """Stage only active experts from pinned DDR5 into the small GPU staging slab (ram_offload=True only)."""
        assert (
            stage.routed_slab.host_arena is not None
            and self._ram_stage_arena is not None
            and self._ram_stage_ets is not None
            and self._ram_stage_slab is not None
            and self._h2d_stream is not None
        )
        unique_eids = list(dict.fromkeys(int(e) for e in topk_indices.reshape(-1).cpu().tolist()))
        if len(unique_eids) > int(self._ram_stage_arena.size(0)):
            raise RuntimeError(
                f"Active MTP experts ({len(unique_eids)}) exceed ram_offload staging capacity ({int(self._ram_stage_arena.size(0))})"
            )
        ets_cpu = torch.full((self.cfg.dspark_n_routed_experts,), -1, dtype=torch.int32)
        compute_stream = torch.cuda.current_stream(self.device)
        self._h2d_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self._h2d_stream):
            for slot_idx, eid in enumerate(unique_eids):
                self._ram_stage_arena[slot_idx].copy_(stage.routed_slab.host_arena[eid], non_blocking=True)
                ets_cpu[eid] = slot_idx
            self._ram_stage_ets.copy_(ets_cpu, non_blocking=True)
        compute_stream.wait_stream(self._h2d_stream)
        return self._ram_stage_slab

    def _run_stage_moe_i8(
        self,
        stage: _DSparkStageWeights,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        *,
        h_q: torch.Tensor | None = None,
        h_s: torch.Tensor | None = None,
        ffn_post: torch.Tensor | None = None,
        ffn_comb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """100% zero-BF16 DSpark stage MoE: INT8 Router + Fused Shared + 2-launch Grouped Indirect MoE (+ optional fused hc_post)."""
        cfg = self.cfg
        ks = self._kernels
        is_b64 = self.use_blk64_wires
        wm = self.wire_mode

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

        # 1. Compiled INT8 MoE Router (0 I2F/F2I/BF16, reuses x_i8 directly!).
        topk_indices, topk_weights = run_sm120_moe_router_i8(
            x_i8,
            x_sc,
            stage.gate_w_i8,
            stage.gate_w_sc,
            bias=stage.gate_bias_f32,
            act_mode=wm,
            topk=cfg.dspark_num_experts_per_tok,
            score_func=cfg.score_func,  # type: ignore[arg-type]
            norm_topk_prob=cfg.norm_topk_prob,
            route_scale=cfg.route_scale,
            compiled=ks.moe_router_blk64 if (is_b64 and ks.moe_router_blk64 is not None) else ks.moe_router_i8,
        )

        # 2. Fused shared expert (w1+w3+SwiGLU MXFP8 -> w2 MXFP8).
        sh_mid_i8, sh_mid_sc = run_sm120_moe_fused_w13_swiglu(
            ks.shared_w13_swiglu,
            a_i8=x_i8,
            a_row_scale=x_sc,
            w1_data=stage.shared_w1_w,
            w1_scale=stage.shared_w1_s,
            w3_data=stage.shared_w3_w,
            w3_scale=stage.shared_w3_s,
            prng_seed=self._wire_seed(),
            workspace=ks.workspace,
            **sh_w13_extra,
        )
        sh_i8, sh_sc = self._mxfp8_i8_to_i8(sh_mid_i8, sh_mid_sc, stage.shared_w2_w, stage.shared_w2_s)

        # 3. 2-launch zero-CPU-sync Grouped Indirect MoE over VRAM-resident slab (with fused shared_i8 add + optional hc_post!).
        slab = (
            stage.routed_slab.slab_info
            if (not stage.routed_slab.ram_offload and stage.routed_slab.slab_info is not None)
            else self._stage_ram_offload_slab(stage, topk_indices)
        )
        mid_i8, mid_sc = run_sm120_moe_grouped_w13_swiglu(
            ks.moe_grouped_w13,
            a_i8=x_i8,
            a_row_scale=x_sc,
            topk_indices=topk_indices,
            slab=slab,
            n_dim=cfg.moe_inter_dim,
            k_dim=cfg.dim,
            prng_seed=self._wire_seed(),
            workspace=ks.workspace,
            **gw13_extra,
        )
        if (
            ks.moe_grouped_w2_hc is not None
            and h_q is not None
            and h_s is not None
            and ffn_post is not None
            and ffn_comb is not None
        ):
            run_sm120_moe_grouped_w2_reduce(
                ks.moe_grouped_w2_hc,
                mid_i8=mid_i8,
                mid_scale=mid_sc,
                topk_indices=topk_indices,
                topk_weights=topk_weights,
                slab=slab,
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
            return None, None
        y_moe_i8, y_moe_sc = run_sm120_moe_grouped_w2_reduce(
            ks.moe_grouped_w2,
            mid_i8=mid_i8,
            mid_scale=mid_sc,
            topk_indices=topk_indices,
            topk_weights=topk_weights,
            slab=slab,
            n_dim=cfg.dim,
            k_dim=cfg.moe_inter_dim,
            out_mode=wm,
            shared_i8=sh_i8,
            shared_scale=sh_sc,
            prng_seed=self._wire_seed(),
            workspace=ks.workspace,
            **gw2_extra,
        )
        return y_moe_i8, y_moe_sc

    # ------------------------------------------------------------------
    # Legacy bf16 path (only used when kv_cache_mode="bf16" or zero_bf16_wire=False)
    # ------------------------------------------------------------------

    def _draft_step_legacy_bf16(
        self,
        main_x_i8: torch.Tensor,
        main_x_sc: torch.Tensor,
        bsz: int,
        main_seqlen: int,
        last_ids: torch.Tensor,
        start_pos: int,
        temperature: float,
        confidence_threshold: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        cfg = self.cfg
        ks = self._kernels
        block_size = cfg.dspark_block_size
        rd = cfg.rope_head_dim
        win = cfg.window_size
        m_tok = bsz * block_size
        assert (
            self.embed_weight is not None
            and self.head_weight is not None
            and self.freqs_cis is not None
            and self.markov_embed_w is not None
            and self.markov_head_w_f32 is not None
            and ks.hc_sinkhorn is not None
            and ks.swar_rmsnorm_bf16_dim is not None
            and ks.mxfp8_i8_to_bf16 is not None
        )

        draft_input_ids = torch.full((bsz, block_size), cfg.dspark_noise_token_id, dtype=torch.long, device=self.device)
        draft_input_ids[:, 0] = last_ids
        emb_dev = self.embed_weight.device
        x_emb = F.embedding(draft_input_ids.to(device=emb_dev), self.embed_weight)
        if x_emb.device != self.device or x_emb.dtype != torch.bfloat16:
            x_emb = x_emb.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)

        h = x_emb.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1).contiguous()
        pre_mix = torch.zeros((bsz, block_size, cfg.hc_mult), dtype=torch.float32, device=self.device)
        pre_mix[:, :, 0] = 1.0

        draft_pos_start = start_pos + main_seqlen
        freqs_cis = self.freqs_cis[draft_pos_start : draft_pos_start + block_size]
        topk_idxs = get_dspark_topk_idxs(win, bsz, block_size, start_pos + main_seqlen - 1, self.device)
        runner8 = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm

        def _hc_mixes_leg(x_t: torch.Tensor, hc_fn: torch.Tensor, hc_sc: torch.Tensor, hc_bs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xf = x_t.flatten(2).float()
            rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.norm_eps)
            mixes = (F.linear(xf, hc_fn) * rsqrt).contiguous()
            pre = torch.empty((bsz, block_size, cfg.hc_mult), dtype=torch.float32, device=self.device)
            post = torch.empty((bsz, block_size, cfg.hc_mult), dtype=torch.float32, device=self.device)
            comb = torch.empty((bsz, block_size, cfg.hc_mult, cfg.hc_mult), dtype=torch.float32, device=self.device)
            ks.hc_sinkhorn.launch(
                ((m_tok + 127) // 128, 1, 1),
                [mixes.data_ptr(), hc_sc.data_ptr(), hc_bs.data_ptr(), pre.data_ptr(), post.data_ptr(), comb.data_ptr(), m_tok],
                stream=torch.cuda.current_stream(self.device).cuda_stream,
            )
            return pre, post, comb

        def _rmsnorm_bf16(x_t: torch.Tensor, w_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            oq = torch.empty((m_tok, cfg.dim), dtype=torch.int8, device=self.device)
            os_t = torch.empty((m_tok,), dtype=torch.float32, device=self.device)
            ks.swar_rmsnorm_bf16_dim.launch(
                (m_tok, 1, 1),
                [x_t.contiguous().view(m_tok, cfg.dim).data_ptr(), w_t.data_ptr(), oq.data_ptr(), os_t.data_ptr(), m_tok, self._next_seed()],
                stream=torch.cuda.current_stream(self.device).cuda_stream,
            )
            return oq, os_t

        for stage in self.stages:
            assert stage.hc_attn_fn_f32 is not None and stage.hc_ffn_fn_f32 is not None
            residual = h
            attn_pre, attn_post, attn_comb = _hc_mixes_leg(h, stage.hc_attn_fn_f32, stage.hc_attn_scale, stage.hc_attn_base)
            x_pre = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_i8, x_sc = _rmsnorm_bf16(x_pre, stage.attn_norm_w)

            self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, main_seqlen, start_pos=start_pos)
            qr_pre_i8, qr_pre_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.wq_a_w, stage.wq_a_s)
            qr_i8, qr_sc = self._swar_rmsnorm_i8_q(qr_pre_i8, qr_pre_sc, stage.q_norm_w)
            q = runner8(
                ks.mxfp8_i8_to_bf16, act_mode="i8", out_mode="bf16",
                a=qr_i8, a_scale=qr_sc, w_fp8=stage.wq_b_w, w_scale=stage.wq_b_s, groups=1, workspace=ks.workspace,
            ).view(bsz, block_size, cfg.n_heads, cfg.head_dim)
            _apply_rotary_emb_legacy(q[..., -rd:], freqs_cis)
            self_kv_pre = runner8(
                ks.mxfp8_i8_to_bf16, act_mode="i8", out_mode="bf16",
                a=x_i8, a_scale=x_sc, w_fp8=stage.wkv_w, w_scale=stage.wkv_s, groups=1, workspace=ks.workspace,
            ).view(bsz, block_size, cfg.head_dim)
            self_kv = _rms_norm_legacy(self_kv_pre, stage.kv_norm_w, cfg.norm_eps)
            _apply_rotary_emb_legacy(self_kv[..., -rd:], freqs_cis)

            if self.kv_cache_mode == "bf16":
                assert stage.window_kv.bf16 is not None and ks.sparse_attn_bf16 is not None and ks.mxfp8_wo_a_bf16_to_i8 is not None
                stage.window_kv.bf16[:bsz, win : win + block_size].copy_(self_kv)
                o = torch.empty_like(q)
                ks.sparse_attn_bf16.launch(
                    (cfg.n_heads, block_size, bsz),
                    [
                        q.contiguous().data_ptr(), stage.window_kv.bf16[:bsz].contiguous().data_ptr(),
                        stage.attn_sink.data_ptr(), topk_idxs.data_ptr(), o.data_ptr(),
                        bsz, block_size, cfg.n_heads, win + block_size, int(topk_idxs.size(-1)), float(cfg.head_dim ** -0.5),
                    ],
                    stream=torch.cuda.current_stream(self.device).cuda_stream,
                )
                _apply_rotary_emb_legacy(o[..., -rd:], freqs_cis, inverse=True)
                oa_i8, oa_sc = runner8(
                    ks.mxfp8_wo_a_bf16_to_i8, act_mode="bf16", out_mode="i8",
                    a=o.contiguous().view(m_tok, cfg.o_groups, -1), w_fp8=stage.wo_a_w, w_scale=stage.wo_a_s,
                    groups=cfg.o_groups, prng_seed=self._next_seed(), workspace=ks.workspace,
                )
            else:
                assert stage.window_kv.fp4 is not None and stage.window_kv.sf is not None and stage.window_kv.gscale is not None
                assert ks.kv_quant_nvfp4 is not None and ks.nvfp4_sparse_attn_i8 is not None
                s_fp4 = torch.empty((bsz, block_size, cfg.head_dim // 2), dtype=torch.uint8, device=self.device)
                s_sf = torch.empty((bsz, block_size, cfg.head_dim // 16), dtype=torch.uint8, device=self.device)
                s_gs = torch.empty((bsz, block_size), dtype=torch.float32, device=self.device)
                ks.kv_quant_nvfp4.launch(
                    (m_tok, 1, 1),
                    [self_kv.contiguous().view(m_tok, cfg.head_dim).data_ptr(), s_fp4.data_ptr(), s_sf.data_ptr(), s_gs.data_ptr(), m_tok],
                    stream=torch.cuda.current_stream(self.device).cuda_stream,
                )
                stage.window_kv.fp4[:bsz, win : win + block_size].copy_(s_fp4)
                stage.window_kv.sf[:bsz, win : win + block_size].copy_(s_sf)
                stage.window_kv.gscale[:bsz, win : win + block_size].copy_(s_gs)
                rope_f32 = torch.view_as_real(freqs_cis).reshape(block_size, rd).contiguous()
                o_i8 = torch.empty((bsz, block_size, cfg.n_heads, cfg.head_dim), dtype=torch.int8, device=self.device)
                o_sc = torch.empty((m_tok,), dtype=torch.float32, device=self.device)
                tmp_f32, tmp_amax, tmp_done = self._ensure_attn_workspace(m_tok)
                ks.nvfp4_sparse_attn_i8.launch(
                    (cfg.n_heads, block_size, bsz),
                    [
                        q.contiguous().data_ptr(), stage.window_kv.fp4[:bsz].data_ptr(),
                        stage.window_kv.sf[:bsz].data_ptr(), stage.window_kv.gscale[:bsz].data_ptr(),
                        stage.attn_sink.data_ptr(), topk_idxs.data_ptr(), rope_f32.data_ptr(),
                        o_i8.data_ptr(), o_sc.data_ptr(), tmp_f32.data_ptr(), tmp_amax.data_ptr(), tmp_done.data_ptr(),
                        bsz, block_size, cfg.n_heads, win + block_size, int(topk_idxs.size(-1)), rd, float(cfg.head_dim ** -0.5), self._next_seed(),
                    ],
                    stream=torch.cuda.current_stream(self.device).cuda_stream,
                )
                oa_i8, oa_sc = self._mxfp8_i8_to_i8(o_i8.view(m_tok, cfg.o_groups, -1), o_sc, stage.wo_a_w, stage.wo_a_s, groups=cfg.o_groups)
            x_attn = runner8(
                ks.mxfp8_i8_to_bf16, act_mode="i8", out_mode="bf16",
                a=oa_i8, a_scale=oa_sc, w_fp8=stage.wo_b_w, w_scale=stage.wo_b_s, groups=1, workspace=ks.workspace,
            ).view(bsz, block_size, cfg.dim)
            h = (attn_post.unsqueeze(-1) * x_attn.unsqueeze(-2) + torch.sum(attn_comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)).type_as(residual)

            residual = h
            ffn_pre, ffn_post, ffn_comb = _hc_mixes_leg(h, stage.hc_ffn_fn_f32, stage.hc_ffn_scale, stage.hc_ffn_base)
            x_pre = torch.sum(attn_pre.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_i8, x_sc = _rmsnorm_bf16(x_pre, stage.ffn_norm_w)
            y_moe_i8, y_moe_sc = self._run_stage_moe_i8(stage, x_i8, x_sc)
            x_moe = (y_moe_i8.to(torch.float32) * y_moe_sc.unsqueeze(-1)).to(h.dtype).view(bsz, block_size, cfg.dim)
            h = (ffn_post.unsqueeze(-1) * x_moe.unsqueeze(-2) + torch.sum(ffn_comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)).type_as(residual)
            pre_mix = ffn_pre

        x_head = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        x_norm = _rms_norm_legacy(x_head, self.final_norm_w, cfg.norm_eps)
        hw = self.head_weight
        x_f32 = x_norm.reshape(m_tok, cfg.dim).to(device=hw.device, dtype=torch.float32)
        logits = torch.empty((m_tok, cfg.vocab_size), device=hw.device, dtype=torch.float32)
        for v0 in range(0, cfg.vocab_size, HEAD_LOGITS_VOCAB_CHUNK):
            v1 = min(cfg.vocab_size, v0 + HEAD_LOGITS_VOCAB_CHUNK)
            logits[:, v0:v1] = F.linear(x_f32, hw[v0:v1].float())
        logits = logits.to(device=self.device).view(bsz, block_size, cfg.vocab_size)

        output_ids = torch.empty((bsz, block_size + 1), dtype=torch.long, device=self.device)
        output_ids[:, 0] = last_ids
        markov_embeds: list[torch.Tensor] = []
        for i in range(block_size):
            m_emb = F.embedding(output_ids[:, i], self.markov_embed_w)
            logits[:, i].add_(F.linear(m_emb.float(), self.markov_head_w_f32))
            markov_embeds.append(m_emb)
            if temperature == 0.0:
                output_ids[:, i + 1] = logits[:, i].argmax(dim=-1)
            else:
                probs = torch.softmax(logits[:, i] / max(temperature, 1e-5), dim=-1, dtype=torch.float32)
                output_ids[:, i + 1] = probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)
        confidence = F.linear(
            torch.cat([x_head, torch.stack(markov_embeds, dim=1)], dim=-1).float(),
            self.confidence_proj_w_f32,
        ).squeeze(-1)

        k_draft = block_size
        if confidence_threshold is not None:
            thresh = float(confidence_threshold)
            if not (0.0 <= thresh <= 1.0):
                raise ValueError(f"confidence_threshold must be in [0.0, 1.0], got {thresh}")
            keep = (torch.sigmoid(confidence) >= thresh).all(dim=0).tolist()
            k_draft = 0
            for ok in keep:
                if ok:
                    k_draft += 1
                else:
                    break
            output_ids = output_ids[:, : k_draft + 1].contiguous()
            logits = logits[:, :k_draft, :].contiguous()
        return output_ids, logits, confidence, k_draft

    @torch.inference_mode()
    def draft_step(
        self,
        main_hidden_step: torch.Tensor | tuple[Any, ...] | None = None,
        last_token_id: int | torch.Tensor = 0,
        start_pos: int = 0,
        *,
        h_blk64: Any = None,
        temperature: float = 0.0,
        confidence_threshold: float | None = None,
    ) -> DSparkDraftResult:
        """Run 3-stage VRAM-resident zero-BF16 DSpark MTP + 5-step INT8 MarkovHead + GumbelMax."""
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")

        cfg = self.cfg
        ks = self._kernels
        block_size = cfg.dspark_block_size
        t0 = time.perf_counter()

        with allow_compiler_frontend("deepseek_v41_dspark_draft"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, main_seqlen = self._project_main_hidden(main_hidden_step, h_blk64=h_blk64)
            if main_seqlen <= 0:
                raise ValueError("main_hidden_step must have seqlen >= 1")

            if isinstance(last_token_id, int):
                if bsz != 1:
                    raise ValueError(f"Scalar last_token_id requires batch_size=1, got {bsz}")
                last_ids = torch.tensor([last_token_id], dtype=torch.long, device=self.device)
            else:
                last_ids = last_token_id.to(device=self.device, dtype=torch.long).reshape(-1)
                if int(last_ids.size(0)) != bsz:
                    raise ValueError(
                        f"last_token_id batch length {int(last_ids.size(0))} != main_hidden_step batch {bsz}"
                    )

            if not self.zero_bf16_wire:
                output_ids, logits_f32, confidence, k_draft = self._draft_step_legacy_bf16(
                    main_x_i8, main_x_sc, bsz, main_seqlen, last_ids, start_pos, temperature, confidence_threshold
                )
                draft_ms = (time.perf_counter() - t0) * 1000.0
                self.stats.draft_ms_total += draft_ms
                return DSparkDraftResult(
                    draft_token_ids=output_ids,
                    draft_logits=logits_f32,
                    confidence=confidence,
                    k_draft=k_draft,
                    draft_ms=draft_ms,
                    draft_logits_scale=1.0,
                )

            assert self.embed_q is not None and self.embed_s is not None
            assert self.head_w_i8 is not None and self.head_w_sc is not None

            m_tok = bsz * block_size
            draft_pos_start = start_pos + main_seqlen
            if draft_pos_start + block_size > int(self.rope_cos_i16.size(0)):
                raise ValueError(
                    f"DSpark draft positions {draft_pos_start + block_size} exceed RoPE length {int(self.rope_cos_i16.size(0))}"
                )
            draft_cos_i16 = self.rope_cos_i16[draft_pos_start : draft_pos_start + block_size]
            draft_sin_i16 = self.rope_sin_i16[draft_pos_start : draft_pos_start + block_size]
            topk_idxs = get_dspark_topk_idxs(cfg.window_size, bsz, block_size, start_pos + main_seqlen - 1, self.device)

            # 1. Zero-BF16 block-64 INT8 embedding lookup for [last_token_id, noise, noise, noise, noise].
            draft_input_ids = torch.full(
                (bsz, block_size), cfg.dspark_noise_token_id, dtype=torch.long, device=self.device
            )
            draft_input_ids[:, 0] = last_ids
            emb_dev = self.embed_q.device
            idx_for_emb = draft_input_ids if emb_dev == self.device else draft_input_ids.to(device=emb_dev)
            emb_q = self.embed_q[idx_for_emb]
            emb_s = self.embed_s[idx_for_emb]
            if emb_dev != self.device:
                emb_q = emb_q.to(device=self.device, non_blocking=True)
                emb_s = emb_s.to(device=self.device, non_blocking=True)

            h_q = emb_q.unsqueeze(2).expand(bsz, block_size, cfg.hc_mult, cfg.dim).contiguous()
            h_s = emb_s.unsqueeze(2).expand(bsz, block_size, cfg.hc_mult, cfg.dim // 64).contiguous()
            pre_mix = torch.zeros((bsz, block_size, cfg.hc_mult), dtype=torch.float32, device=self.device)
            pre_mix[:, :, 0] = 1.0

            # 2. Run mtp.0 -> mtp.1 -> mtp.2 (100% compiler-emitted SM 120 kernels, 0 BF16 tensors!).
            is_b64 = self.use_blk64_wires
            wm = self.wire_mode
            hc_pre_k = ks.hc_mix_pre_norm_blk64 if (is_b64 and ks.hc_mix_pre_norm_blk64 is not None) else ks.hc_mix_pre_norm
            hc_post_k = ks.hc_post_blk64_from_blk64 if (is_b64 and ks.hc_post_blk64_from_blk64 is not None) else ks.hc_post_blk64_i8
            for stage in self.stages:
                # Attention sub-block: fused hc_mix_pre_norm -> zero-BF16 attention (+ optional fused hc_post)
                x_i8, x_sc, attn_pre, attn_post, attn_comb = run_sm120_hc_mix_pre_norm(
                    h_q,
                    h_s,
                    stage.hc_attn_fn_q,
                    stage.hc_attn_fn_sc,
                    stage.hc_attn_scale,
                    stage.hc_attn_base,
                    stage.attn_norm_w,
                    pre_in=pre_mix,
                    out_mode=wm,
                    sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps,
                    hc_eps=cfg.hc_eps,
                    prng_seed=self._wire_seed(),
                    compiled=hc_pre_k,
                )
                y_attn_i8, y_attn_sc = self._run_stage_attention_i8(
                    stage,
                    x_i8.view(m_tok, cfg.dim),
                    x_sc.view(m_tok, cfg.dim // 64) if is_b64 else x_sc.view(m_tok),
                    bsz,
                    block_size,
                    main_x_i8,
                    main_x_sc,
                    main_seqlen,
                    start_pos,
                    topk_idxs,
                    draft_cos_i16,
                    draft_sin_i16,
                    h_q=h_q,
                    h_s=h_s,
                    attn_post=attn_post,
                    attn_comb=attn_comb,
                )
                if y_attn_i8 is not None and y_attn_sc is not None:
                    h_q, h_s = run_sm120_hc_post_blk64_i8(
                        y_attn_i8.view(bsz, block_size, cfg.dim),
                        y_attn_sc.view(bsz, block_size, cfg.dim // 64) if is_b64 else y_attn_sc.view(bsz, block_size),
                        h_q,
                        h_s,
                        attn_post,
                        attn_comb,
                        act_mode=wm,
                        inplace=True,
                        prng_seed=self._wire_seed(),
                        compiled=hc_post_k,
                    )

                # FFN (MoE) sub-block: fused hc_mix_pre_norm -> INT8 router + fused shared + 2-launch grouped MoE (+ optional fused hc_post)
                x_i8, x_sc, ffn_pre, ffn_post, ffn_comb = run_sm120_hc_mix_pre_norm(
                    h_q,
                    h_s,
                    stage.hc_ffn_fn_q,
                    stage.hc_ffn_fn_sc,
                    stage.hc_ffn_scale,
                    stage.hc_ffn_base,
                    stage.ffn_norm_w,
                    pre_in=attn_pre,
                    out_mode=wm,
                    sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    norm_eps=cfg.norm_eps,
                    hc_eps=cfg.hc_eps,
                    prng_seed=self._wire_seed(),
                    compiled=hc_pre_k,
                )
                y_moe_i8, y_moe_sc = self._run_stage_moe_i8(
                    stage,
                    x_i8.view(m_tok, cfg.dim),
                    x_sc.view(m_tok, cfg.dim // 64) if is_b64 else x_sc.view(m_tok),
                    h_q=h_q,
                    h_s=h_s,
                    ffn_post=ffn_post,
                    ffn_comb=ffn_comb,
                )
                if y_moe_i8 is not None and y_moe_sc is not None:
                    h_q, h_s = run_sm120_hc_post_blk64_i8(
                        y_moe_i8.view(bsz, block_size, cfg.dim),
                        y_moe_sc.view(bsz, block_size, cfg.dim // 64) if is_b64 else y_moe_sc.view(bsz, block_size),
                        h_q,
                        h_s,
                        ffn_post,
                        ffn_comb,
                        act_mode=wm,
                        inplace=True,
                        prng_seed=self._wire_seed(),
                        compiled=hc_post_k,
                    )
                pre_mix = ffn_pre

            # 3. Final Head: fused hc_pre + final_norm -> INT8 IMMA lm_head (Q15.16 int32) -> 5-step INT8 MarkovHead -> GumbelMax.
            last_stage = self.stages[-1]
            x_norm_i8, x_norm_sc, _, _, _ = run_sm120_hc_mix_pre_norm(
                h_q,
                h_s,
                last_stage.hc_ffn_fn_q,
                last_stage.hc_ffn_fn_sc,
                last_stage.hc_ffn_scale,
                last_stage.hc_ffn_base,
                self.final_norm_w,
                pre_in=pre_mix,
                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                norm_eps=cfg.norm_eps,
                hc_eps=cfg.hc_eps,
                prng_seed=self._wire_seed(),
                compiled=ks.hc_mix_pre_norm,
            )

            logits_i32 = run_sm120_i8_perchannel_gemm(
                ks.i8_pc_i32,
                out_mode="i32",
                a_i8=x_norm_i8.view(m_tok, cfg.dim),
                w_i8=self.head_w_i8,
                a_row_scale=x_norm_sc.view(m_tok),
                w_col_scale=self.head_w_sc,
                workspace=ks.workspace,
            ).view(bsz, block_size, cfg.vocab_size)

            output_ids_i32 = torch.empty((bsz, block_size + 1), dtype=torch.int32, device=self.device)
            output_ids_i32[:, 0] = last_ids.to(torch.int32)
            markov_embeds_i8: list[torch.Tensor] = []
            markov_embeds_sc: list[torch.Tensor] = []
            q16_sc = self._q16_scale_buf[:bsz]
            for i in range(block_size):
                tok_idx = output_ids_i32[:, i].to(torch.long)
                me_i8 = self.markov_embed_i8[tok_idx]
                me_sc = self.markov_embed_sc[tok_idx]
                bias_i32 = run_sm120_i8_perchannel_gemm(
                    ks.i8_pc_i32,
                    out_mode="i32",
                    a_i8=me_i8,
                    w_i8=self.markov_head_w_i8,
                    a_row_scale=me_sc,
                    w_col_scale=self.markov_head_w_sc,
                    workspace=ks.workspace,
                )
                logits_i32[:, i].add_(bias_i32)
                markov_embeds_i8.append(me_i8)
                markov_embeds_sc.append(me_sc)
                output_ids_i32[:, i + 1] = run_sm120_gumbel_max_i32(
                    logits_i32[:, i],
                    logit_scale=q16_sc,
                    temperature=temperature,
                    prng_seed=self._next_seed(),
                    compiled=ks.gumbel_max_i32,
                )

            output_ids = output_ids_i32.to(torch.long)
            # Zero-BF16 ConfidenceHead projection ([B, 5] FP32 dot product, ~10 us).
            h_f32 = self._blk64_to_f32_unscaled(h_q, h_s)
            x_head_f32 = torch.sum(pre_mix.unsqueeze(-1) * h_f32, dim=2)  # [B, 5, D] f32
            me_f32 = torch.stack(
                [ei.to(torch.float32) * es.unsqueeze(-1) for ei, es in zip(markov_embeds_i8, markov_embeds_sc)],
                dim=1,
            )
            confidence = (
                torch.matmul(x_head_f32, self._conf_w_h_col) + torch.matmul(me_f32, self._conf_w_m_col)
            ).squeeze(-1)

            k_draft = block_size
            if confidence_threshold is not None:
                thresh = float(confidence_threshold)
                if not (0.0 <= thresh <= 1.0):
                    raise ValueError(f"confidence_threshold must be in [0.0, 1.0], got {thresh}")
                keep = (torch.sigmoid(confidence) >= thresh).all(dim=0).tolist()
                k_draft = 0
                for ok in keep:
                    if ok:
                        k_draft += 1
                    else:
                        break
                output_ids = output_ids[:, : k_draft + 1].contiguous()
                logits_i32 = logits_i32[:, :k_draft, :].contiguous()

        draft_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.draft_ms_total += draft_ms
        return DSparkDraftResult(
            draft_token_ids=output_ids,
            draft_logits=logits_i32,
            confidence=confidence,
            k_draft=k_draft,
            draft_ms=draft_ms,
            draft_logits_scale=Q15_16_INV_SCALE,
        )

    @torch.inference_mode()
    def verify_draft_and_select(
        self,
        draft_token_ids: torch.Tensor,
        main_logits: torch.Tensor,
        *,
        draft_logits: torch.Tensor | None = None,
        temperature: float = 0.0,
    ) -> DSparkVerifyResult:
        """Lossless speculative verification supporting BOTH ``int32`` (Q15.16) and ``float32`` logits."""
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if draft_token_ids.ndim != 2:
            raise ValueError(f"Expected 2D draft_token_ids [B, K+1], got {tuple(draft_token_ids.shape)}")
        if main_logits.ndim != 3:
            raise ValueError(f"Expected 3D main_logits [B, K+1, V], got {tuple(main_logits.shape)}")
        bsz, seq_len = int(draft_token_ids.size(0)), int(draft_token_ids.size(1))
        if int(main_logits.size(0)) != bsz or int(main_logits.size(1)) != seq_len:
            raise ValueError(
                f"Shape mismatch: draft_token_ids={tuple(draft_token_ids.shape)} vs "
                f"main_logits={tuple(main_logits.shape)}"
            )
        k_draft = seq_len - 1
        if k_draft < 0:
            raise ValueError("draft_token_ids must have at least 1 token (last_token_id)")

        t0 = time.perf_counter()
        dev = main_logits.device
        draft_ids = draft_token_ids.to(device=dev, dtype=torch.long)

        with allow_compiler_frontend("deepseek_v41_dspark_verify"):
            accepted_mask = torch.zeros((bsz, k_draft), dtype=torch.bool, device=dev)
            accepted_counts = torch.zeros((bsz,), dtype=torch.long, device=dev)
            emitted_per_batch: list[list[int]] = []

            if temperature == 0.0:
                if main_logits.dtype == torch.int32 and dev == self.device:
                    target_tokens = run_sm120_gumbel_max_i32(
                        main_logits,
                        logit_scale=None,
                        temperature=0.0,
                        compiled=self._kernels.gumbel_max_i32,
                    ).to(torch.long)
                else:
                    target_tokens = main_logits.argmax(dim=-1)
                draft_cpu = draft_ids.cpu().tolist()
                target_cpu = target_tokens.cpu().tolist()
                for b in range(bsz):
                    m = 0
                    row_emit: list[int] = []
                    for i in range(k_draft):
                        d_tok = int(draft_cpu[b][i + 1])
                        t_tok = int(target_cpu[b][i])
                        if t_tok == d_tok:
                            accepted_mask[b, i] = True
                            row_emit.append(d_tok)
                            m += 1
                        else:
                            row_emit.append(t_tok)
                            break
                    else:
                        row_emit.append(int(target_cpu[b][k_draft]))
                    accepted_counts[b] = m
                    emitted_per_batch.append(row_emit)
            else:
                if k_draft > 0 and draft_logits is None:
                    raise ValueError(
                        "Stochastic speculative verification (temperature > 0.0) requires draft_logits "
                        "for lossless rejection sampling."
                    )
                inv_t = 1.0 / max(temperature, 1e-5)
                ml_f32 = (
                    main_logits.to(torch.float32) * Q15_16_INV_SCALE
                    if main_logits.dtype == torch.int32
                    else main_logits.float()
                )
                p_target = torch.softmax(ml_f32 * inv_t, dim=-1)
                if k_draft > 0 and draft_logits is not None:
                    dl_dev = draft_logits.to(device=dev)
                    dl_f32 = (
                        dl_dev.to(torch.float32) * Q15_16_INV_SCALE
                        if dl_dev.dtype == torch.int32
                        else dl_dev.float()
                    )
                    p_draft: torch.Tensor | None = torch.softmax(dl_f32 * inv_t, dim=-1)
                else:
                    p_draft = None
                if p_draft is not None and (int(p_draft.size(0)) != bsz or int(p_draft.size(1)) < k_draft):
                    raise ValueError(
                        f"draft_logits shape {tuple(p_draft.shape)} incompatible with B={bsz}, K_draft={k_draft}"
                    )
                for b in range(bsz):
                    m = 0
                    row_emit = []
                    rejected = False
                    for i in range(k_draft):
                        assert p_draft is not None
                        d_tok = int(draft_ids[b, i + 1].item())
                        pt = float(p_target[b, i, d_tok].item())
                        pd = float(p_draft[b, i, d_tok].item())
                        accept_prob = 1.0 if pd <= 0.0 and pt > 0.0 else (min(1.0, pt / pd) if pd > 0.0 else 0.0)
                        u = float(torch.rand((), device=dev, dtype=torch.float32).item())
                        if u < accept_prob:
                            accepted_mask[b, i] = True
                            row_emit.append(d_tok)
                            m += 1
                        else:
                            residual = torch.clamp(p_target[b, i] - p_draft[b, i], min=0.0)
                            res_sum = float(residual.sum().item())
                            if res_sum > 1e-12:
                                residual = residual / res_sum
                            else:
                                residual = p_target[b, i]
                            corr_tok = int(
                                residual.div(torch.empty_like(residual).exponential_(1)).argmax(dim=-1).item()
                            )
                            row_emit.append(corr_tok)
                            rejected = True
                            break
                    if not rejected:
                        bonus_probs = p_target[b, k_draft]
                        bonus_tok = int(
                            bonus_probs.div(torch.empty_like(bonus_probs).exponential_(1)).argmax(dim=-1).item()
                        )
                        row_emit.append(bonus_tok)
                    accepted_counts[b] = m
                    emitted_per_batch.append(row_emit)

            min_emit_len = min(len(r) for r in emitted_per_batch)
            emitted_tensor = torch.tensor(
                [r[:min_emit_len] for r in emitted_per_batch],
                dtype=torch.long,
                device=dev,
            )
            acc_total = int(accepted_counts.sum().item())
            emit_total = sum(len(r) for r in emitted_per_batch)
            primary_acc = int(accepted_counts[0].item())
            primary_emit = len(emitted_per_batch[0])
            primary_next = int(emitted_per_batch[0][-1])

        verify_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.total_draft_steps += bsz
        self.stats.total_drafted_tokens += bsz * k_draft
        self.stats.total_accepted_draft_tokens += acc_total
        self.stats.total_emitted_tokens += emit_total
        self.stats.verify_ms_total += verify_ms

        return DSparkVerifyResult(
            emitted_token_ids=emitted_tensor,
            accepted_draft_count=primary_acc,
            num_emitted=primary_emit,
            next_token_id=primary_next,
            n_drafted=k_draft,
            accepted_mask=accepted_mask,
            verify_ms=verify_ms,
            emitted_tokens_per_batch=emitted_per_batch,
            accepted_counts=accepted_counts,
        )


__all__ = [
    "DSparkConfig",
    "DSparkDraftResult",
    "DSparkKvSnapshot",
    "DSparkSpeculativeEngine",
    "DSparkStats",
    "DSparkVerifyResult",
    "KvCacheMode",
    "MtpWeightMode",
    "Q15_16_INV_SCALE",
    "get_dspark_topk_idxs",
]
