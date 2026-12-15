#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2-Node 4x RTX 5090 (SM 120) EP=4 + Intra-Node P2P runner for DeepSeek-V4.1-Flash-1214.

Executes all 40 layers of DeepSeek-V4.1-Flash-1214 across 4x RTX 5090 (ws-2 GPU 0+1 &
ws-1 GPU 0+1; 128 GiB VRAM + 118 GiB DDR5 = 246 GiB total) on the zero-float-dequant
SM 120 stack (ZERO TileLang, ZERO inference/kernel.py, ZERO I2F/F2I on Tier-1/Tier-2):
- EP=4 expert partitioning (96 routed experts per RTX 5090 across all 40 layers):
  - Rank 0 (ws-2 cuda:0): experts   0..95  + layers 0..19 attn/mHC/shared + mxfp8_raw Engram
  - Rank 1 (ws-2 cuda:1): experts  96..191 + layers 20..39 attn/mHC/shared + final head
  - Rank 2 (ws-1 cuda:0): experts 192..287 (RemoteSafetensorsMoECache, VRAM + pinned DDR5)
  - Rank 3 (ws-1 cuda:1): experts 288..383 (RemoteSafetensorsMoECache, VRAM + pinned DDR5)
- Overlapped INT8-wire EP dispatch/combine over 10.77.12.0/30 (10GbE, 0.115 ms RTT) with
  optional 10.77.20.0/30 (Thunderbolt) dual-rail weight/activation striping.
- Direct-fd NVMe safetensors weight streaming from ws-2 /mnt/data to ws-1 with zero manual
  checkpoint copy; once warm, ws-1 has 0 network weight reads and 0 SSD reads.

This CLI lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import threading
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
    RemoteMoECacheStats,
    RemoteSafetensorsMoECache,
    RemoteSafetensorsWeightServer,
    SM120Ep4NodeTransport,
    enable_sm120_peer_access,
)
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    emit_sm120_hc_sinkhorn_cuda,
    emit_sm120_kv_quant_nvfp4_cuda,
    emit_sm120_nvfp4_sparse_attn_cuda,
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
    MoEIoBackendKind,
    MoEWeightMode,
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

HEAD_LOGITS_VOCAB_CHUNK = 16384
DEFAULT_WS1_SSH_HOST = "user@ws-1.tailnet.dashcrystal.com"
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


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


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
    return (weight * (xf * torch.rsqrt(var + eps))).to(dtype)


def _get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    start_pos: int,
    device: torch.device,
) -> torch.Tensor:
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    elif seqlen == 1:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size, device=device), torch.arange(oldest, device=device)])
        idxs = torch.where(idxs > start_pos, -1, idxs).unsqueeze(0)
    else:
        # Multi-token incremental verify (e.g., DSpark K_draft+1): KV is [ring(window_size), new_kv(seqlen)].
        rows: list[list[int]] = []
        for t in range(seqlen):
            pos = start_pos + t
            lo = max(0, pos - window_size + 1)
            row: list[int] = []
            for p in range(lo, pos + 1):
                if p < start_pos:
                    row.append(p % window_size)
                else:
                    row.append(window_size + (p - start_pos))
            while len(row) < window_size:
                row.append(-1)
            rows.append(row)
        idxs = torch.tensor(rows, dtype=torch.int32, device=device)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


# ---------------------------------------------------------------------------
# Per-GPU Zero-Float-Dequant SM 120 Kernel Suite (Shared by ws-2 and ws-1)
# ---------------------------------------------------------------------------


class _Sm120DeviceKernelSuite:
    """JIT-compiled & PTX-audited SM 120 Tier-1 TC GEMM + Tier-2 4xi8 SWAR kernels on one GPU."""

    def __init__(
        self,
        device: torch.device,
        *,
        weight_mode: MoEWeightMode,
        sub4_codec_expr: Any | None,
        protected_codec_expr: Any | None = None,
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        fwht64_act: bool = False,
        kv_cache_mode: Literal["nvfp4", "bf16"] = "nvfp4",
        swiglu_limit: float = 10.0,
        norm_eps: float = 1e-6,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        head_dim: int = 512,
        include_coordinator_kernels: bool = True,
    ) -> None:
        self.device = require_sm120_cuda(device)
        self.weight_mode = weight_mode
        self.kv_cache_mode: Literal["nvfp4", "bf16"] = kv_cache_mode
        self.head_dim = int(head_dim)
        with allow_compiler_frontend("deepseek_ep4.kernel_suite_init"):
            self.workspace = Sm120WireGemmWorkspace(self.device)
        self.audit_records: dict[str, dict[str, int]] = {}
        self._prng_seed: int = 0x51A9C301 + int(self.device.index or 0) * 0x9E3779B9
        self._sa_ws_rows: int = 0
        self._sa_tmp_f32: torch.Tensor | None = None
        self._sa_tmp_amax: torch.Tensor | None = None
        self._sa_tmp_done: torch.Tensor | None = None

        jit = get_default_sm120_jit_cache()
        dev_i = 0 if self.device.index is None else int(self.device.index)

        def _compile_and_audit(
            tag: str,
            src: Any,
            *,
            audit: bool = True,
            allow_bf16_out: bool = False,
        ) -> Sm120CompiledKernel:
            with torch.cuda.device(self.device):
                comp = jit.get_or_compile(src, device=dev_i)
            if audit:
                self.audit_records[f"cuda:{dev_i}/{tag}"] = _audit_compiled_ptx(
                    comp, label=f"cuda:{dev_i}/{tag}", allow_bf16_out=allow_bf16_out
                )
            return comp

        # Tier-2 4xi8 SWAR MoE kernels (required on ALL 4 GPUs: ws-2 + ws-1).
        self.swar_swiglu = _compile_and_audit(
            "swar_i8_swiglu",
            emit_sm120_swar_i8_swiglu_wire_cuda(swiglu_limit=swiglu_limit),
            allow_bf16_out=False,
        )
        self.swar_residual_add = _compile_and_audit(
            "swar_i8_residual_add",
            emit_sm120_swar_i8_residual_add_wire_cuda(),
            allow_bf16_out=False,
        )

        # Tier-1 MoE expert GEMM kernels (mxfp4_native OR sm120_sub4 + optional Layer-0 floor).
        self.mxfp4_i8_i8: Sm120CompiledKernel | None = None
        self.sub4_i8_i8: Sm120CompiledKernel | None = None
        self.protected_sub4_i8_i8: Sm120CompiledKernel | None = None
        if weight_mode == "mxfp4_native" or (weight_mode == "sm120_sub4" and layer0_mode == "mxfp4_native"):
            self.mxfp4_i8_i8 = _compile_and_audit(
                "mxfp4_i8_to_i8",
                emit_sm120_mxfp4_gemm_cuda(act_mode="i8", out_mode="i8"),
                allow_bf16_out=False,
            )
        if weight_mode == "sm120_sub4":
            if sub4_codec_expr is None:
                raise ValueError("sub4_codec_expr is required when weight_mode='sm120_sub4'")
            self.sub4_i8_i8 = _compile_and_audit(
                "sub4_i8_to_i8",
                emit_sm120_sub4_i8_gemm_cuda(sub4_codec_expr, out_mode="i8", fwht64_act=bool(fwht64_act)),
                allow_bf16_out=False,
            )
            if protected_codec_expr is not None:
                self.protected_sub4_i8_i8 = _compile_and_audit(
                    "sub4_protected_i8_to_i8",
                    emit_sm120_sub4_i8_gemm_cuda(protected_codec_expr, out_mode="i8", fwht64_act=False),
                    allow_bf16_out=False,
                )

        # Coordinator-only Attention / Engram / Shared / mHC / Sampler kernels.
        self.mxfp8_i8_i8: Sm120CompiledKernel | None = None
        self.mxfp8_i8_bf16: Sm120CompiledKernel | None = None
        self.mxfp8_raw_bf16: Sm120CompiledKernel | None = None
        self.mxfp8_bf16_i8_g8: Sm120CompiledKernel | None = None
        self.mxfp8_i8_i8_g8: Sm120CompiledKernel | None = None
        self.kv_quant_nvfp4: Sm120CompiledKernel | None = None
        self.nvfp4_sparse_attn_i8: Sm120CompiledKernel | None = None
        self.swar_rmsnorm_5120_bf16: Sm120CompiledKernel | None = None
        self.swar_rmsnorm_1280_i8: Sm120CompiledKernel | None = None
        self.swar_weighted_sum_bf16: Sm120CompiledKernel | None = None
        self.swar_gumbel_max: Sm120CompiledKernel | None = None
        self.hc_sinkhorn: Sm120CompiledKernel | None = None
        self.sparse_attn: Sm120CompiledKernel | None = None

        if include_coordinator_kernels:
            self.mxfp8_i8_i8 = _compile_and_audit(
                "mxfp8_i8_to_i8",
                emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8"),
                allow_bf16_out=False,
            )
            self.mxfp8_i8_bf16 = _compile_and_audit(
                "mxfp8_i8_to_bf16",
                emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="bf16"),
                allow_bf16_out=True,
            )
            self.mxfp8_raw_bf16 = _compile_and_audit(
                "mxfp8_raw_to_bf16",
                emit_sm120_mxfp8_gemm_cuda(act_mode="mxfp8_raw", out_mode="bf16"),
                allow_bf16_out=True,
            )
            if kv_cache_mode == "nvfp4":
                self.kv_quant_nvfp4 = _compile_and_audit(
                    "kv_quant_nvfp4",
                    emit_sm120_kv_quant_nvfp4_cuda(head_dim=head_dim),
                    allow_bf16_out=False,
                )
                self.nvfp4_sparse_attn_i8 = _compile_and_audit(
                    "nvfp4_sparse_attn_i8",
                    emit_sm120_nvfp4_sparse_attn_cuda(head_dim=head_dim, out_mode="i8"),
                    allow_bf16_out=False,
                )
                self.mxfp8_i8_i8_g8 = _compile_and_audit(
                    "mxfp8_i8_to_i8_g8",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=8),
                    allow_bf16_out=False,
                )
            else:
                self.mxfp8_bf16_i8_g8 = _compile_and_audit(
                    "mxfp8_bf16_to_i8_g8",
                    emit_sm120_mxfp8_gemm_cuda(act_mode="bf16", out_mode="i8", groups=8),
                    allow_bf16_out=False,
                )
                self.sparse_attn = _compile_and_audit(
                    "sparse_attn",
                    emit_sm120_sparse_attn_cuda(head_dim=head_dim),
                    audit=False,
                )
            self.swar_rmsnorm_5120_bf16 = _compile_and_audit(
                "swar_rmsnorm_5120_bf16_to_i8",
                emit_sm120_swar_i8_rmsnorm_wire_cuda(5120, norm_eps, in_mode="bf16", weight_mode="bf16"),
                allow_bf16_out=False,
            )
            self.swar_rmsnorm_1280_i8 = _compile_and_audit(
                "swar_rmsnorm_1280_i8_to_i8",
                emit_sm120_swar_i8_rmsnorm_wire_cuda(1280, norm_eps, in_mode="i8", weight_mode="bf16"),
                allow_bf16_out=False,
            )
            self.swar_weighted_sum_bf16 = _compile_and_audit(
                "swar_weighted_sum_k_bf16",
                emit_sm120_swar_i8_weighted_sum_k_cuda(max_k=8, out_mode="bf16"),
                allow_bf16_out=False,
            )
            self.swar_gumbel_max = _compile_and_audit(
                "swar_i8_gumbel_max",
                emit_sm120_swar_i8_gumbel_max_wire_cuda(),
                allow_bf16_out=False,
            )
            self.hc_sinkhorn = _compile_and_audit(
                "hc_sinkhorn",
                emit_sm120_hc_sinkhorn_cuda(hc_mult=hc_mult, sinkhorn_iters=hc_sinkhorn_iters, eps=hc_eps),
                audit=False,
            )

    def _next_seed(self) -> int:
        self._prng_seed = (self._prng_seed + 0x9E3779B9) & 0xFFFFFFFF
        return self._prng_seed

    def rmsnorm_bf16_to_i8(self, x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.swar_rmsnorm_5120_bf16 is not None
        x_2d = x_bf16.contiguous().view(-1, 5120)
        rows = int(x_2d.size(0))
        out_q = torch.empty((rows, 5120), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_rmsnorm_5120_bf16.launch(
                (rows, 1, 1),
                [x_2d.data_ptr(), w_bf16.data_ptr(), out_q.data_ptr(), out_sc.data_ptr(), rows, self._next_seed()],
                stream=stream,
            )
        return out_q, out_sc

    def rmsnorm_1280_i8_to_i8(
        self, x_i8: torch.Tensor, x_sc: torch.Tensor, w_bf16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.swar_rmsnorm_1280_i8 is not None
        x_2d = x_i8.contiguous().view(-1, 1280)
        rows = int(x_2d.size(0))
        out_q = torch.empty((rows, 1280), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_rmsnorm_1280_i8.launch(
                (rows, 1, 1),
                [
                    x_2d.data_ptr(),
                    x_sc.contiguous().data_ptr(),
                    w_bf16.data_ptr(),
                    out_q.data_ptr(),
                    out_sc.data_ptr(),
                    rows,
                    self._next_seed(),
                ],
                stream=stream,
            )
        return out_q, out_sc

    def swiglu_i8(
        self,
        gate_q: torch.Tensor,
        gate_sc: torch.Tensor,
        up_q: torch.Tensor,
        up_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(gate_q.size(0)), int(gate_q.size(1))
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_swiglu.launch(
                (rows, 1, 1),
                [
                    gate_q.contiguous().data_ptr(),
                    gate_sc.contiguous().data_ptr(),
                    up_q.contiguous().data_ptr(),
                    up_sc.contiguous().data_ptr(),
                    out_q.data_ptr(),
                    out_sc.data_ptr(),
                    rows,
                    dim,
                    self._next_seed(),
                ],
                stream=stream,
            )
        return out_q, out_sc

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(acc_q.size(0)), int(acc_q.size(1))
        out_q = acc_q if inplace else torch.empty_like(acc_q)
        out_sc = acc_sc if inplace else torch.empty_like(acc_sc)
        rw_ptr = 0 if row_weights is None else int(row_weights.contiguous().data_ptr())
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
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
                    self._next_seed(),
                ],
                stream=stream,
            )
        return out_q, out_sc

    def weighted_sum_k_to_bf16(
        self,
        partials: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Reduce ``k <= 8`` ``(i8, row_scale)`` partial sums directly to BF16 (0 I2F/F2I/f32_to_bf16_rn)."""
        assert self.swar_weighted_sum_bf16 is not None
        k_active = len(partials)
        if k_active == 0:
            raise ValueError("weighted_sum_k_to_bf16 requires at least 1 partial")
        rows, dim = int(partials[0][0].size(0)), int(partials[0][0].size(1))
        x_q = torch.stack([p[0].contiguous() for p in partials], dim=1).contiguous()  # [rows, k, dim]
        x_sc = torch.stack([p[1].contiguous() for p in partials], dim=1).contiguous()  # [rows, k]
        out_bf16 = torch.empty((rows, dim), dtype=torch.bfloat16, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_weighted_sum_bf16.launch(
                (rows, 1, 1),
                [x_q.data_ptr(), x_sc.data_ptr(), 0, out_bf16.data_ptr(), rows, k_active, dim],
                stream=stream,
            )
        return out_bf16

    def gumbel_max_sample(self, logits_f32: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature <= 0.0:
            return logits_f32.argmax(dim=-1)
        assert self.swar_gumbel_max is not None
        l2d = logits_f32.contiguous().view(-1, int(logits_f32.size(-1)))
        rows, vocab = int(l2d.size(0)), int(l2d.size(1))
        amax = l2d.abs().amax(dim=-1).clamp_min(1e-8)
        sc = (amax / 127.0).to(torch.float32).contiguous()
        q = torch.round(l2d / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        out_tok = torch.empty((rows,), dtype=torch.int32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.swar_gumbel_max.launch(
                (rows, 1, 1),
                [q.data_ptr(), sc.data_ptr(), out_tok.data_ptr(), rows, vocab, float(temperature), 16.0, self._next_seed()],
                stream=stream,
            )
        return out_tok.to(torch.long)

    def hc_split_sinkhorn(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.hc_sinkhorn is not None
        lead = mixes.shape[:-1]
        n = int(math.prod(lead))
        m_c = mixes.contiguous().view(n, -1)
        pre = torch.empty((n, hc_mult), dtype=torch.float32, device=self.device)
        post = torch.empty((n, hc_mult), dtype=torch.float32, device=self.device)
        comb = torch.empty((n, hc_mult, hc_mult), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.hc_sinkhorn.launch(
                ((n + 127) // 128, 1, 1),
                [
                    m_c.data_ptr(),
                    hc_scale.contiguous().data_ptr(),
                    hc_base.contiguous().data_ptr(),
                    pre.data_ptr(),
                    post.data_ptr(),
                    comb.data_ptr(),
                    n,
                ],
                stream=stream,
            )
        return pre.view(*lead, hc_mult), post.view(*lead, hc_mult), comb.view(*lead, hc_mult, hc_mult)

    def sparse_attn_forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        assert self.sparse_attn is not None
        if topk_idxs.size(-1) == 0:
            return torch.zeros_like(q)
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.to(torch.int32).contiguous()
        bsz, m, heads, _d = int(q_c.size(0)), int(q_c.size(1)), int(q_c.size(2)), int(q_c.size(3))
        n_kv = int(kv_c.size(1))
        topk = int(idx_c.size(-1))
        out = torch.empty_like(q_c)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.sparse_attn.launch(
                (heads, m, bsz),
                [
                    q_c.data_ptr(),
                    kv_c.data_ptr(),
                    sink_c.data_ptr(),
                    idx_c.data_ptr(),
                    out.data_ptr(),
                    bsz,
                    m,
                    heads,
                    n_kv,
                    topk,
                    float(softmax_scale),
                ],
                stream=stream,
            )
        return out

    def kv_quant_nvfp4_forward(self, kv_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize post-RoPE BF16 KV ``[..., D]`` -> ``(kv_fp4 [..., D//2] u8, kv_sf [..., D//16] u8, kv_gs [...] f32)``."""
        assert self.kv_quant_nvfp4 is not None
        lead = kv_bf16.shape[:-1]
        d = int(kv_bf16.shape[-1])
        rows = int(math.prod(lead))
        kv_2d = kv_bf16.contiguous().view(rows, d)
        kv_fp4 = torch.empty((rows, d // 2), dtype=torch.uint8, device=self.device)
        kv_sf = torch.empty((rows, d // 16), dtype=torch.uint8, device=self.device)
        kv_gs = torch.empty((rows,), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.kv_quant_nvfp4.launch(
                (rows, 1, 1),
                [kv_2d.data_ptr(), kv_fp4.data_ptr(), kv_sf.data_ptr(), kv_gs.data_ptr(), rows],
                stream=stream,
            )
        return kv_fp4.view(*lead, d // 2), kv_sf.view(*lead, d // 16), kv_gs.view(*lead)

    def nvfp4_sparse_attn_i8_forward(
        self,
        q: torch.Tensor,
        kv_fp4: torch.Tensor,
        kv_sf: torch.Tensor,
        kv_gs: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        freqs_cis: torch.Tensor,
        rope_dim: int,
        softmax_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """NVFP4 KV sparse attention + Q5.2->E5M2 SWAR softmax + fused inverse RoPE -> ``(O_i8, O_row_scale)``."""
        assert self.nvfp4_sparse_attn_i8 is not None
        q_c = q.contiguous()
        bsz, m, heads, d = int(q_c.size(0)), int(q_c.size(1)), int(q_c.size(2)), int(q_c.size(3))
        rows = bsz * m
        if topk_idxs.size(-1) == 0:
            return (
                torch.zeros((rows, heads * d), dtype=torch.int8, device=self.device),
                torch.zeros((rows,), dtype=torch.float32, device=self.device),
            )
        if rows > self._sa_ws_rows or self._sa_tmp_f32 is None or self._sa_tmp_amax is None or self._sa_tmp_done is None:
            cap = max(rows, 32)
            self._sa_tmp_f32 = torch.empty((cap, heads * d), dtype=torch.float32, device=self.device)
            self._sa_tmp_amax = torch.zeros((cap,), dtype=torch.int32, device=self.device)
            self._sa_tmp_done = torch.zeros((cap,), dtype=torch.int32, device=self.device)
            self._sa_ws_rows = cap

        fp4_c = kv_fp4.contiguous()
        sf_c = kv_sf.contiguous()
        gs_c = kv_gs.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.to(torch.int32).contiguous()
        rope_buf = torch.view_as_real(freqs_cis).reshape(m, rope_dim).contiguous() if rope_dim > 0 else None
        rope_ptr = int(rope_buf.data_ptr()) if rope_buf is not None else 0
        n_kv = int(fp4_c.size(1))
        topk = int(idx_c.size(-1))
        out_i8 = torch.empty((rows, heads * d), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.nvfp4_sparse_attn_i8.launch(
                (heads, m, bsz),
                [
                    q_c.data_ptr(),
                    fp4_c.data_ptr(),
                    sf_c.data_ptr(),
                    gs_c.data_ptr(),
                    sink_c.data_ptr(),
                    idx_c.data_ptr(),
                    rope_ptr,
                    out_i8.data_ptr(),
                    out_sc.data_ptr(),
                    self._sa_tmp_f32.data_ptr(),
                    self._sa_tmp_amax.data_ptr(),
                    self._sa_tmp_done.data_ptr(),
                    bsz,
                    m,
                    heads,
                    n_kv,
                    topk,
                    int(rope_dim),
                    float(softmax_scale),
                    self._next_seed(),
                ],
                stream=stream,
            )
        return out_i8, out_sc

    def mxfp8_i8_to_i8(
        self, x_i8: torch.Tensor, x_sc: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor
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
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )

    def mxfp8_i8_to_bf16(
        self, x_i8: torch.Tensor, x_sc: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor
    ) -> torch.Tensor:
        assert self.mxfp8_i8_bf16 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_i8_bf16,
            act_mode="i8",
            out_mode="bf16",
            a=x_i8,
            a_scale=x_sc,
            w_fp8=w_fp8,
            w_scale=w_sc,
            workspace=self.workspace,
        )

    def mxfp8_raw_to_bf16(
        self, a_u8: torch.Tensor, a_sc_u8: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor
    ) -> torch.Tensor:
        assert self.mxfp8_raw_bf16 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_raw_bf16,
            act_mode="mxfp8_raw",
            out_mode="bf16",
            a=a_u8,
            a_scale=a_sc_u8,
            w_fp8=w_fp8,
            w_scale=w_sc,
            workspace=self.workspace,
        )

    def mxfp8_wo_a_grouped_bf16_to_i8(
        self, o_bf16_2d: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor, groups: int = 8
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mxfp8_bf16_i8_g8 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_bf16_i8_g8,
            act_mode="bf16",
            out_mode="i8",
            a=o_bf16_2d,
            w_fp8=w_fp8,
            w_scale=w_sc,
            groups=groups,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )

    def mxfp8_wo_a_grouped_i8_to_i8(
        self, o_i8_2d: torch.Tensor, o_sc: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor, groups: int = 8
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mxfp8_i8_i8_g8 is not None
        return run_sm120_mxfp8_gemm(
            self.mxfp8_i8_i8_g8,
            act_mode="i8",
            out_mode="i8",
            a=o_i8_2d,
            a_scale=o_sc,
            w_fp8=w_fp8,
            w_scale=w_sc,
            groups=groups,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )

    def expert_gemm_i8_to_i8(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        view: ExpertMxfp4Views | ExpertSub4Views,
        proj: Literal["w1", "w3", "w2"],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(view, ExpertMxfp4Views):
            assert self.mxfp4_i8_i8 is not None
            if proj == "w1":
                w, s = view.w1_weight_u8, view.w1_scale_u8
            elif proj == "w3":
                w, s = view.w3_weight_u8, view.w3_scale_u8
            else:
                w, s = view.w2_weight_u8, view.w2_scale_u8
            return run_sm120_mxfp4_gemm(
                self.mxfp4_i8_i8,
                act_mode="i8",
                out_mode="i8",
                a=x_i8,
                a_scale=x_sc,
                w_fp4=w,
                w_scale=s,
                prng_seed=self._next_seed(),
                workspace=self.workspace,
            )
        assert isinstance(view, ExpertSub4Views)
        use_prot = bool(getattr(view, "is_protected", False)) and self.protected_sub4_i8_i8 is not None
        kern = self.protected_sub4_i8_i8 if use_prot else self.sub4_i8_i8
        assert kern is not None
        if proj == "w1":
            n_dim, k_dim = view.w1_shape
            streams = view.w1_streams
        elif proj == "w3":
            n_dim, k_dim = view.w3_shape
            streams = view.w3_streams
        else:
            n_dim, k_dim = view.w2_shape
            streams = view.w2_streams
        return run_sm120_sub4_i8_gemm(
            kern,
            out_mode="i8",
            a_i8=x_i8,
            a_row_scale=x_sc,
            streams=streams,
            n_dim=n_dim,
            k_dim=k_dim,
            prng_seed=self._next_seed(),
            workspace=self.workspace,
        )


# ---------------------------------------------------------------------------
# Per-Rank Routed MoE Executor (Identical on Ranks 0, 1, 2, 3)
# ---------------------------------------------------------------------------


class _RankMoEExecutor:
    """Executes one EP rank's 96 routed experts across all 40 layers purely on the INT8 wire."""

    def __init__(
        self,
        *,
        rank: int,
        device: torch.device,
        expert_range: tuple[int, int],
        cache: Safetensors1214MoECache | RemoteSafetensorsMoECache,
        kernels: _Sm120DeviceKernelSuite,
        hidden_dim: int = 5120,
    ) -> None:
        self.rank = int(rank)
        self.device = require_sm120_cuda(device)
        self.expert_lo, self.expert_hi = int(expert_range[0]), int(expert_range[1])
        self.cache = cache
        self.kernels = kernels
        self.hidden_dim = int(hidden_dim)
        self.experts_executed: int = 0
        self.expert_invocations: int = 0
        self.tokens_routed: int = 0
        self.layers_active: int = 0

    def reset_counters(self) -> None:
        self.experts_executed = 0
        self.expert_invocations = 0
        self.tokens_routed = 0
        self.layers_active = 0

    def run_experts_i8(
        self,
        layer: int,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        indices_cpu_or_gpu: torch.Tensor,
        weights_gpu: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        """Compute all active experts owned by this rank on ``self.device`` -> ``(y_i8, y_sc)``."""
        with allow_compiler_frontend("deepseek_ep4.rank_exec"), torch.cuda.device(self.device):
            idx_dev = indices_cpu_or_gpu.to(device=self.device, non_blocking=True) if indices_cpu_or_gpu.device != self.device else indices_cpu_or_gpu
            mask = (idx_dev >= self.expert_lo) & (idx_dev < self.expert_hi)
            if not bool(mask.any().item()):
                return None, None, 0

            local_ids = idx_dev[mask].unique().tolist()
            active_eids = sorted(int(e) for e in local_ids)
            if not active_eids:
                return None, None, 0

            x_d = x_i8.to(device=self.device, non_blocking=True) if x_i8.device != self.device else x_i8
            x_sc_d = x_sc.to(device=self.device, non_blocking=True) if x_sc.device != self.device else x_sc
            w_d = weights_gpu.to(device=self.device, non_blocking=True) if weights_gpu.device != self.device else weights_gpu

            m_tokens = int(x_d.size(0))
            acc_i8 = torch.zeros((m_tokens, self.hidden_dim), dtype=torch.int8, device=self.device)
            acc_sc = torch.zeros((m_tokens,), dtype=torch.float32, device=self.device)

            compute_stream = torch.cuda.current_stream(self.device)
            max_batch = max(1, int(self.cache.num_vram_slots))
            for c0 in range(0, len(active_eids), max_batch):
                batch_eids = active_eids[c0 : c0 + max_batch]
                views = self.cache.get_experts(layer, batch_eids, compute_stream=compute_stream)
                for eid, view in zip(batch_eids, views):
                    tok_idx, top_slot = torch.where(idx_dev == eid)
                    n_tok = int(tok_idx.numel())
                    if n_tok == 0:
                        continue
                    self.tokens_routed += n_tok
                    self.expert_invocations += 1
                    if n_tok == m_tokens and m_tokens == 1:
                        x_e_i8, x_e_sc = x_d, x_sc_d
                        w_e = w_d[0, top_slot[0]].reshape(1).contiguous()
                        gate_q, gate_sc = self.kernels.expert_gemm_i8_to_i8(x_e_i8, x_e_sc, view, "w1")
                        up_q, up_sc = self.kernels.expert_gemm_i8_to_i8(x_e_i8, x_e_sc, view, "w3")
                        mid_q, mid_sc = self.kernels.swiglu_i8(gate_q, gate_sc, up_q, up_sc)
                        out_q, out_sc = self.kernels.expert_gemm_i8_to_i8(mid_q, mid_sc, view, "w2")
                        self.kernels.residual_add_i8(acc_i8, acc_sc, out_q, out_sc, row_weights=w_e, inplace=True)
                    else:
                        x_e_i8 = x_d[tok_idx].contiguous()
                        x_e_sc = x_sc_d[tok_idx].contiguous()
                        w_e = w_d[tok_idx, top_slot].contiguous()
                        gate_q, gate_sc = self.kernels.expert_gemm_i8_to_i8(x_e_i8, x_e_sc, view, "w1")
                        up_q, up_sc = self.kernels.expert_gemm_i8_to_i8(x_e_i8, x_e_sc, view, "w3")
                        mid_q, mid_sc = self.kernels.swiglu_i8(gate_q, gate_sc, up_q, up_sc)
                        out_q, out_sc = self.kernels.expert_gemm_i8_to_i8(mid_q, mid_sc, view, "w2")
                        if n_tok == m_tokens and bool(torch.equal(tok_idx, torch.arange(m_tokens, device=self.device))):
                            self.kernels.residual_add_i8(acc_i8, acc_sc, out_q, out_sc, row_weights=w_e, inplace=True)
                        else:
                            sub_acc_q = acc_i8[tok_idx].contiguous()
                            sub_acc_sc = acc_sc[tok_idx].contiguous()
                            self.kernels.residual_add_i8(sub_acc_q, sub_acc_sc, out_q, out_sc, row_weights=w_e, inplace=True)
                            acc_i8[tok_idx] = sub_acc_q
                            acc_sc[tok_idx] = sub_acc_sc
                self.cache.mark_compute_submitted(compute_stream)

            self.experts_executed += len(active_eids)
            self.layers_active += 1
            return acc_i8, acc_sc, len(active_eids)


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
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        sub4_sparse_k: int = 2,
        vram_expert_gb: float = 24.0,
        ram_expert_gb: float = 22.0,
        aot_cache_dir: str | Path | None = None,
        n_routed_experts: int = 384,
        swiglu_limit: float = 10.0,
        connect_timeout_s: float = 120.0,
        transport_only: bool = False,
    ) -> None:
        if len(devices) != 2:
            raise ValueError(f"EP=4 worker expects exactly 2 RTX 5090 GPUs on ws-1, got {devices!r}")
        self.dev2 = require_sm120_cuda(devices[0])
        self.dev3 = require_sm120_cuda(devices[1])
        self.p2p_enabled = enable_sm120_peer_access(self.dev2, self.dev3)
        self.topology = Ep4Topology.default_1214(n_routed_experts=n_routed_experts)
        self.weight_mode = weight_mode
        self.sub4_bits = int(sub4_bits)
        self.sub4_codec = sub4_codec
        self.use_fwht64 = bool(use_fwht64)
        self.layer0_mode = layer0_mode
        self.sub4_sparse_k = int(sub4_sparse_k)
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
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ws1-ep-rank")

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
                        layer0_mode=layer0_mode,
                        protected_layers=(0,),
                        sub4_sparse_k=sub4_sparse_k,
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
                        swiglu_limit=swiglu_limit,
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
                    )
            except Exception:
                self.close()
                raise

    def _handle_dispatch(
        self, pkt: Ep4WorkerDispatchPacket
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
        if self.transport_only:
            return None, None, 0.0
        t0 = time.perf_counter()

        def _run_rank(rank: int) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
            ex = self.executors[rank]
            with allow_compiler_frontend("deepseek_ep4.worker_rank"), torch.cuda.device(ex.device):
                x_g = pkt.x_i8_pin.to(device=ex.device, non_blocking=True)
                sc_g = pkt.x_sc_pin.to(device=ex.device, non_blocking=True)
                idx_g = pkt.topk_indices_pin.to(device=ex.device, non_blocking=True)
                w_g = pkt.topk_weights_pin.to(device=ex.device, non_blocking=True)
                res = ex.run_experts_i8(pkt.layer, x_g, sc_g, idx_g, w_g)
                torch.cuda.current_stream(ex.device).synchronize()
                return res

        # Run Rank 2 (ws-1 cuda:0, 192..287) and Rank 3 (ws-1 cuda:1, 288..383) IN PARALLEL!
        f3 = self._pool.submit(_run_rank, 3)
        y2_i8, y2_sc, n2 = _run_rank(2)
        y3_i8, y3_sc, n3 = f3.result()

        if n2 == 0 and n3 == 0:
            return None, None, (time.perf_counter() - t0) * 1000.0
        if n2 > 0 and n3 == 0:
            return y2_i8, y2_sc, (time.perf_counter() - t0) * 1000.0
        if n3 > 0 and n2 == 0:
            return y3_i8, y3_sc, (time.perf_counter() - t0) * 1000.0

        # Reduce Rank 3 partial into Rank 2 via intra-node CUDA P2P + 4xi8 SWAR residual add.
        assert y2_i8 is not None and y2_sc is not None and y3_i8 is not None and y3_sc is not None
        with allow_compiler_frontend("deepseek_ep4.worker_p2p_combine"), torch.cuda.device(self.dev2):
            y3_on_2_i8 = y3_i8.to(device=self.dev2, non_blocking=True)
            y3_on_2_sc = y3_sc.to(device=self.dev2, non_blocking=True)
            self.kernels[2].residual_add_i8(y2_i8, y2_sc, y3_on_2_i8, y3_on_2_sc, inplace=True)
            torch.cuda.current_stream(self.dev2).synchronize()
        return y2_i8, y2_sc, (time.perf_counter() - t0) * 1000.0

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
            "ranks": {
                str(r): {
                    "device": str(self.executors[r].device),
                    "expert_range": list(self.topology.range_for_rank(r)),
                    "experts_executed": self.executors[r].experts_executed,
                    "expert_invocations": self.executors[r].expert_invocations,
                    "tokens_routed": self.executors[r].tokens_routed,
                    "layers_active": self.executors[r].layers_active,
                    "moe_cache": self.caches[r].stats().to_dict(),
                }
                for r in sorted(self.executors)
            },
        }

    def _reset_stats(self) -> None:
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
        self._pool.shutdown(wait=True)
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
# Coordinator Node Engine on ws-2 (Ranks 0 & 1 + Attn/Engram/Shared + Weight Server)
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

    def clone(self) -> _Nvfp4KvTriple:
        return _Nvfp4KvTriple(fp4=self.fp4.clone(), sf=self.sf.clone(), gs=self.gs.clone())

    def copy_from(self, other: _Nvfp4KvTriple) -> None:
        self.fp4.copy_(other.fp4)
        self.sf.copy_(other.sf)
        self.gs.copy_(other.gs)


@dataclass
class _SharedAttentionState:
    compress_kv: torch.Tensor | None = None
    compress_kv_nvfp4: _Nvfp4KvTriple | None = None
    index_k: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates: torch.Tensor | None = None

    def reset(self) -> None:
        self.compress_kv = None
        self.compress_kv_nvfp4 = None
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
    norm_w: torch.Tensor
    wkv_w: torch.Tensor
    wgate_w: torch.Tensor | None
    kv_state: torch.Tensor | None
    score_state: torch.Tensor | None
    step_snapshots: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def reset_cache(self) -> None:
        if self.kv_state is not None:
            self.kv_state.zero_()
        if self.score_state is not None:
            self.score_state.fill_(-torch.inf)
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
    weights_proj_w: torch.Tensor
    wk_w: torch.Tensor | None
    k_norm_w: torch.Tensor | None
    k_cache: torch.Tensor | None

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
    attn_norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    kv_norm_w: torch.Tensor
    hc_attn_fn: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn: torch.Tensor
    hc_ffn_base: torch.Tensor
    hc_ffn_scale: torch.Tensor
    attn_sink: torch.Tensor
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    wq_b_w: torch.Tensor
    wq_b_s: torch.Tensor
    wkv_w: torch.Tensor
    wkv_s: torch.Tensor
    wo_a_w: torch.Tensor  # [8, 1024, 4096] native MXFP8 (ZERO BF16 dequant!)
    wo_a_s: torch.Tensor  # [8, 32, 128] native UE8M0
    wo_b_w: torch.Tensor
    wo_b_s: torch.Tensor
    gate_w_f32: torch.Tensor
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
    window_kv_cache: torch.Tensor | None
    compress_kv_cache: torch.Tensor | None
    window_kv_nvfp4: _Nvfp4KvTriple | None
    compress_kv_nvfp4: _Nvfp4KvTriple | None
    freqs_cis: torch.Tensor

    def reset_cache(self) -> None:
        if self.window_kv_cache is not None:
            self.window_kv_cache.zero_()
        if self.compress_kv_cache is not None:
            self.compress_kv_cache.zero_()
        if self.window_kv_nvfp4 is not None:
            self.window_kv_nvfp4.zero_()
        if self.compress_kv_nvfp4 is not None:
            self.compress_kv_nvfp4.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.indexer is not None:
            self.indexer.reset_cache()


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


class DeepSeekV41FlashEp4Coordinator:
    """2-node 4x RTX 5090 EP=4 coordinator on ``ws-2`` (ranks 0 & 1 + remote ranks 2 & 3 on ``ws-1``)."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        devices: Sequence[int] = (0, 1),
        weight_mode: MoEWeightMode = "mxfp4_native",
        sub4_bits: int = 3,
        sub4_codec: str | None = None,
        use_fwht64: bool = False,
        layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = "mxfp4_native",
        sub4_sparse_k: int = 2,
        kv_cache_mode: Literal["nvfp4", "bf16"] = "nvfp4",
        use_dspark: bool = False,
        dspark_ram_offload: bool = True,
        dspark_confidence_threshold: float | None = None,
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
        self.layer0_mode: Literal["mxfp4_native", "lut3b", "same"] = layer0_mode
        self.sub4_sparse_k = int(sub4_sparse_k)
        self.kv_cache_mode: Literal["nvfp4", "bf16"] = kv_cache_mode
        self.use_dspark = bool(use_dspark)
        self.dspark_ram_offload = bool(dspark_ram_offload)
        self.dspark_confidence_threshold = dspark_confidence_threshold
        self.max_seq_len = int(max_seq_len)
        self._closed = False
        self._ws1_launcher = ws1_launcher

        tok_path = self.checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json at {tok_path}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        # Pipeline non-expert layers 0..19 on ws-2 cuda:0, 20..39 on ws-2 cuda:1.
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
        self.embed_weight: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.head_weight_bf16: torch.Tensor | None = None
        self.dspark_engine: Any = None
        self._shared_attn = _SharedAttentionState()
        self._local_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ws2-ep-rank")
        self.non_expert_bytes_loaded: int = 0
        self.load_seconds: float = 0.0

        t_start = time.perf_counter()
        try:
            # 1. Start direct-fd dual-rail Weight Server BEFORE launching/accepting ws-1 worker!
            wt_sec = (bind_secondary_ip, weight_rail2_port) if bind_secondary_ip else None
            self.weight_server = RemoteSafetensorsWeightServer(
                self.checkpoint_dir,
                bind_primary=(bind_primary_ip, weight_port),
                bind_secondary=wt_sec,
                io_backend=moe_io_backend,
            )

            # 2. If --launch-ws1 is enabled, spawn the ws-1 worker now while we bind EP listener.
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

            with allow_compiler_frontend("deepseek_ep4_init"), _default_dtype(torch.bfloat16):
                # 3. Load non-expert weights natively in MXFP8 (ZERO wo_a BF16 dequant!).
                self._load_non_expert_weights()

                # 4. Open Engram NVMe SSD prefetcher in ZERO-FLOAT-DECODE output_mode="mxfp8_raw"!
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

                # 5. Open local 3-tier MoE expert caches for Rank 0 (cuda:0, 0..95) & Rank 1 (cuda:1, 96..191).
                vram_bytes = int(round(float(vram_expert_gb) * (1024 ** 3)))
                ram_bytes = int(round(float(ram_expert_gb) * (1024 ** 3)))
                open_params = inspect.signature(Safetensors1214MoECache.open).parameters
                extra_cache_kw: dict[str, Any] = {}
                if "sub4_codec" in open_params:
                    extra_cache_kw["sub4_codec"] = self.sub4_codec
                if "use_fwht64" in open_params:
                    extra_cache_kw["use_fwht64"] = self.use_fwht64
                if "layer0_mode" in open_params:
                    extra_cache_kw["layer0_mode"] = self.layer0_mode
                if "protected_layers" in open_params:
                    extra_cache_kw["protected_layers"] = (0,)
                if "sub4_sparse_k" in open_params:
                    extra_cache_kw["sub4_sparse_k"] = self.sub4_sparse_k

                for rank, dev in ((0, self.dev0), (1, self.dev1)):
                    cache = Safetensors1214MoECache.open(
                        self.checkpoint_dir,
                        layers=self.active_layers,
                        device=dev,
                        vram_budget_bytes=vram_bytes,
                        ram_budget_bytes=ram_bytes,
                        weight_mode=self.weight_mode,
                        sub4_bits=self.sub4_bits,
                        io_backend=moe_io_backend,
                        aot_cache_dir=aot_cache_dir,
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
                        kv_cache_mode=self.kv_cache_mode,
                        swiglu_limit=self.cfg.swiglu_limit,
                        norm_eps=self.cfg.norm_eps,
                        hc_mult=self.cfg.hc_mult,
                        hc_sinkhorn_iters=self.cfg.hc_sinkhorn_iters,
                        hc_eps=self.cfg.hc_eps,
                        head_dim=self.cfg.head_dim,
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
                    )

                # 6. Optional DSpark speculative draft/verify engine (mtp.0..2, block_size=5).
                if self.use_dspark:
                    bin_dir = str(Path(__file__).resolve().parent)
                    if bin_dir not in sys.path:
                        sys.path.insert(0, bin_dir)
                    from deepseek_v41_dspark import DSparkSpeculativeEngine

                    assert self.embed_weight is not None and self.head_weight_bf16 is not None
                    self.dspark_engine = DSparkSpeculativeEngine.from_checkpoint(
                        self.checkpoint_dir,
                        device=self.dev1,
                        embed_weight=self.embed_weight,
                        head_weight=self.head_weight_bf16,
                        kv_cache_mode=self.kv_cache_mode,
                        ram_offload_mtp_experts=self.dspark_ram_offload,
                        max_seq_len=self.max_seq_len,
                        max_batch_size=1,
                    )
        except Exception:
            self.close()
            raise

        self.load_seconds = time.perf_counter() - t_start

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

    def _load_non_expert_weights(self) -> None:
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

        self.embed_weight = gpu_tensors.pop("embed.weight").to(torch.bfloat16).contiguous()
        self.final_norm_weight = gpu_tensors.pop("norm.weight").to(torch.bfloat16).contiguous()
        self.head_weight_bf16 = gpu_tensors.pop("head.weight").to(torch.bfloat16).contiguous()

        cfg = self.cfg
        rope_cache: dict[tuple[torch.device, bool], torch.Tensor] = {}

        def _get_rope(dev: torch.device, is_comp: bool) -> torch.Tensor:
            key = (dev, is_comp)
            if key not in rope_cache:
                orig_len, theta = (cfg.original_seq_len, cfg.compress_rope_theta) if is_comp else (0, cfg.rope_theta)
                rope_cache[key] = _precompute_freqs_cis(
                    cfg.rope_head_dim, self.max_seq_len, orig_len, theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow, dev
                )
            return rope_cache[key]

        def _pop(key: str, dev: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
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

            # Keep wo_a natively in MXFP8 ([8, 1024, 4096] + [8, 32, 128]) — ZERO BF16 dequant!
            wo_a_w = _pop(f"{p}.attn.wo_a.weight", dev).view(torch.uint8).view(cfg.o_groups, cfg.o_lora_rank, -1).contiguous()
            wo_a_s = _pop(f"{p}.attn.wo_a.scale", dev).view(torch.uint8).view(cfg.o_groups, cfg.o_lora_rank // 32, -1).contiguous()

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
                comp_dtype = torch.float32 if ratio > 1 else torch.bfloat16
                comp_mod = _CompressorState(
                    compress_ratio=ratio,
                    norm_w=_pop(f"{p}.attn.compressor.norm.weight", dev, torch.bfloat16),
                    wkv_w=_pop(f"{p}.attn.compressor.wkv.weight", dev, comp_dtype),
                    wgate_w=_pop(f"{p}.attn.compressor.wgate.weight", dev, torch.float32) if ratio > 1 else None,
                    kv_state=torch.zeros((1, ratio, cfg.head_dim), dtype=torch.float32, device=dev) if ratio > 1 else None,
                    score_state=torch.full((1, ratio, cfg.head_dim), -torch.inf, dtype=torch.float32, device=dev) if ratio > 1 else None,
                )

            idx_mod: _IndexerState | None = None
            if is_idx_src:
                owns_k = is_kv_src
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
                    weights_proj_w=_pop(f"{p}.attn.indexer.weights_proj.weight", dev, torch.bfloat16),
                    wk_w=_pop(f"{p}.attn.indexer.wk.weight", dev, torch.bfloat16) if owns_k else None,
                    k_norm_w=_pop(f"{p}.attn.indexer.k_norm.weight", dev, torch.bfloat16) if owns_k else None,
                    k_cache=torch.zeros((1, self.max_seq_len // ratio, cfg.index_head_dim), dtype=torch.bfloat16, device=dev) if owns_k else None,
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
                hc_attn_fn=_pop(f"{p}.hc_attn_fn", dev, torch.float32),
                hc_attn_base=_pop(f"{p}.hc_attn_base", dev, torch.float32),
                hc_attn_scale=_pop(f"{p}.hc_attn_scale", dev, torch.float32),
                hc_ffn_fn=_pop(f"{p}.hc_ffn_fn", dev, torch.float32),
                hc_ffn_base=_pop(f"{p}.hc_ffn_base", dev, torch.float32),
                hc_ffn_scale=_pop(f"{p}.hc_ffn_scale", dev, torch.float32),
                attn_sink=_pop(f"{p}.attn.attn_sink", dev, torch.float32),
                wq_a_w=_pop(f"{p}.attn.wq_a.weight", dev).view(torch.uint8),
                wq_a_s=_pop(f"{p}.attn.wq_a.scale", dev).view(torch.uint8),
                wq_b_w=_pop(f"{p}.attn.wq_b.weight", dev).view(torch.uint8),
                wq_b_s=_pop(f"{p}.attn.wq_b.scale", dev).view(torch.uint8),
                wkv_w=_pop(f"{p}.attn.wkv.weight", dev).view(torch.uint8),
                wkv_s=_pop(f"{p}.attn.wkv.scale", dev).view(torch.uint8),
                wo_a_w=wo_a_w,
                wo_a_s=wo_a_s,
                wo_b_w=_pop(f"{p}.attn.wo_b.weight", dev).view(torch.uint8),
                wo_b_s=_pop(f"{p}.attn.wo_b.scale", dev).view(torch.uint8),
                gate_w_f32=_pop(f"{p}.ffn.gate.weight", dev, torch.float32),
                gate_bias_f32=_pop(f"{p}.ffn.gate.bias", dev, torch.float32),
                shared_w1_w=_pop(f"{p}.ffn.shared_experts.w1.weight", dev).view(torch.uint8),
                shared_w1_s=_pop(f"{p}.ffn.shared_experts.w1.scale", dev).view(torch.uint8),
                shared_w2_w=_pop(f"{p}.ffn.shared_experts.w2.weight", dev).view(torch.uint8),
                shared_w2_s=_pop(f"{p}.ffn.shared_experts.w2.scale", dev).view(torch.uint8),
                shared_w3_w=_pop(f"{p}.ffn.shared_experts.w3.weight", dev).view(torch.uint8),
                shared_w3_s=_pop(f"{p}.ffn.shared_experts.w3.scale", dev).view(torch.uint8),
                engram=engram_mod,
                compressor=comp_mod,
                indexer=idx_mod,
                window_kv_cache=(
                    torch.zeros((1, cfg.window_size, cfg.head_dim), dtype=torch.bfloat16, device=dev)
                    if self.kv_cache_mode == "bf16"
                    else None
                ),
                compress_kv_cache=(
                    torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim), dtype=torch.bfloat16, device=dev)
                    if (is_kv_src and self.kv_cache_mode == "bf16")
                    else None
                ),
                window_kv_nvfp4=(
                    _Nvfp4KvTriple(
                        fp4=torch.zeros((1, cfg.window_size, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                        sf=torch.zeros((1, cfg.window_size, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                        gs=torch.zeros((1, cfg.window_size), dtype=torch.float32, device=dev),
                    )
                    if self.kv_cache_mode == "nvfp4"
                    else None
                ),
                compress_kv_nvfp4=(
                    _Nvfp4KvTriple(
                        fp4=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 2), dtype=torch.uint8, device=dev),
                        sf=torch.zeros((1, self.max_seq_len // ratio, cfg.head_dim // 16), dtype=torch.uint8, device=dev),
                        gs=torch.zeros((1, self.max_seq_len // ratio), dtype=torch.float32, device=dev),
                    )
                    if (is_kv_src and self.kv_cache_mode == "nvfp4")
                    else None
                ),
                freqs_cis=_get_rope(dev, ratio > 0),
            )

    def reset_caches(self) -> None:
        with allow_compiler_frontend("deepseek_ep4.reset"):
            self._shared_attn.reset()
            for lw in self.layers.values():
                lw.reset_cache()
            if self.engram_prefetcher is not None:
                self.engram_prefetcher.reset_hash_cache()
            if self.dspark_engine is not None:
                self.dspark_engine.reset_caches()

    def reset_telemetry(self) -> None:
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
        slots = sorted({(start_pos + t) % win for t in range(max_draft_len + 1)})
        layer_snaps: dict[int, Any] = {}
        with allow_compiler_frontend("deepseek_ep4.snapshot"):
            for lid, lw in self.layers.items():
                if lw.window_kv_nvfp4 is not None:
                    layer_snaps[lid] = (
                        "nvfp4",
                        slots,
                        lw.window_kv_nvfp4.fp4[:, slots].clone(),
                        lw.window_kv_nvfp4.sf[:, slots].clone(),
                        lw.window_kv_nvfp4.gs[:, slots].clone(),
                    )
                elif lw.window_kv_cache is not None:
                    layer_snaps[lid] = ("bf16", slots, lw.window_kv_cache[:, slots].clone())
        return {"layers": layer_snaps, "start_pos": int(start_pos)}

    def rollback_verify_rejected(
        self,
        snap: dict[str, Any],
        *,
        start_pos: int,
        n_accepted_draft: int,
        verify_seqlen: int,
    ) -> None:
        """Restore exact pre-verify state for rejected draft tokens (positions ``start_pos + n_accepted_draft + 1 ..``)."""
        if n_accepted_draft + 1 >= verify_seqlen:
            for lw in self.layers.values():
                if lw.compressor is not None:
                    lw.compressor.step_snapshots = None
            return
        win = self.cfg.window_size
        rejected_slots = {(start_pos + t) % win for t in range(n_accepted_draft + 1, verify_seqlen)}
        layer_snaps = snap["layers"]
        with allow_compiler_frontend("deepseek_ep4.rollback"):
            for lid, lw in self.layers.items():
                rec = layer_snaps[lid]
                slots = rec[1]
                slot_to_pos = {s: i for i, s in enumerate(slots)}
                for rs in rejected_slots:
                    si = slot_to_pos[rs]
                    if rec[0] == "nvfp4" and lw.window_kv_nvfp4 is not None:
                        lw.window_kv_nvfp4.fp4[:, rs] = rec[2][:, si]
                        lw.window_kv_nvfp4.sf[:, rs] = rec[3][:, si]
                        lw.window_kv_nvfp4.gs[:, rs] = rec[4][:, si]
                    elif rec[0] == "bf16" and lw.window_kv_cache is not None:
                        lw.window_kv_cache[:, rs] = rec[2][:, si]
                if lw.compressor is not None and lw.compressor.step_snapshots is not None:
                    kv_s, sc_s = lw.compressor.step_snapshots[n_accepted_draft]
                    assert lw.compressor.kv_state is not None and lw.compressor.score_state is not None
                    lw.compressor.kv_state[:1].copy_(kv_s)
                    lw.compressor.score_state[:1].copy_(sc_s)
                    lw.compressor.step_snapshots = None
            if self.engram_prefetcher is not None:
                hasher = getattr(self.engram_prefetcher, "_hasher", None)
                if hasher is not None and hasattr(hasher, "cache"):
                    dead = int(getattr(hasher, "DEAD", -1))
                    hasher.cache[:, start_pos + n_accepted_draft + 1 : start_pos + verify_seqlen] = dead

    def _hc_mixes(
        self,
        lw: _LayerWeightsAndCache,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        mixes = F.linear(xf, hc_fn) * rsqrt
        return self.kernels[lw.device].hc_split_sinkhorn(mixes, hc_scale, hc_base, self.cfg.hc_mult)

    @staticmethod
    def _hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        return (post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)).type_as(x)

    def _run_engram_raw(
        self,
        lw: _LayerWeightsAndCache,
        h: torch.Tensor,
        engram_raw_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        assert lw.engram is not None
        bsz, seqlen = int(h.size(0)), int(h.size(1))
        w_u8, s_u8 = engram_raw_pair
        if w_u8.device != lw.device:
            w_u8 = w_u8.to(device=lw.device, non_blocking=True)
            s_u8 = s_u8.to(device=lw.device, non_blocking=True)
        # Direct mxfp8_raw SSD -> GPU -> SM 120 MXFP8 Tensor Core GEMM (ZERO float decode!)
        kv = self.kernels[lw.device].mxfp8_raw_to_bf16(w_u8, s_u8, lw.engram.wkv_w, lw.engram.wkv_s).view(bsz, seqlen, -1)
        dim, hc_mult = self.cfg.dim, self.cfg.hc_mult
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
            produced: list[torch.Tensor] = []
            snaps: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if seqlen > 1 else None
            for t in range(seqlen):
                pos = start_pos + t
                slot = pos % ratio
                comp.kv_state[:bsz, slot] = kv[:, t]
                comp.score_state[:bsz, slot] = score[:, t]
                if snaps is not None:
                    snaps.append((comp.kv_state[:bsz].clone(), comp.score_state[:bsz].clone()))
                if (pos + 1) % ratio == 0:
                    produced.append((comp.kv_state[:bsz] * comp.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True))
            comp.step_snapshots = snaps
            should_compress = bool(produced)
            if should_compress:
                kv = produced[0] if len(produced) == 1 else torch.cat(produced, dim=1)
        if not should_compress:
            return None
        return _rms_norm(kv.to(dtype), comp.norm_w, self.cfg.norm_eps)

    def _run_indexer(
        self,
        lw: _LayerWeightsAndCache,
        idx_mod: _IndexerState,
        x: torch.Tensor,
        qr_i8: torch.Tensor,
        qr_sc: torch.Tensor,
        latent: torch.Tensor | None,
        start_pos: int,
        offset: int,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.size()
        ratio = idx_mod.compress_ratio
        rd = idx_mod.rope_head_dim
        end_pos = start_pos + seqlen
        ks = self.kernels[lw.device]
        with torch.cuda.device(lw.device):
            if idx_mod.owns_k and latent is not None:
                assert idx_mod.wk_w is not None and idx_mod.k_norm_w is not None and idx_mod.k_cache is not None
                n_new = int(latent.size(1))
                first_blk = (end_pos // ratio) - n_new
                freqs = lw.freqs_cis[first_blk * ratio : (first_blk + n_new) * ratio : ratio]
                k = _rms_norm(F.linear(latent, idx_mod.wk_w), idx_mod.k_norm_w, self.cfg.norm_eps)
                _apply_rotary_emb(k[..., -rd:], freqs)
                idx_mod.k_cache[:bsz, first_blk : first_blk + n_new] = k
            if idx_mod.owns_k:
                self._shared_attn.index_k = idx_mod.k_cache

            q = ks.mxfp8_i8_to_bf16(qr_i8, qr_sc, idx_mod.wq_b_w, idx_mod.wq_b_s).view(
                bsz, seqlen, idx_mod.n_heads, idx_mod.index_head_dim
            )
            _apply_rotary_emb(q[..., -rd:], lw.freqs_cis[start_pos:end_pos])

            assert self._shared_attn.index_k is not None
            index_k_full = self._shared_attn.index_k
            if index_k_full.device != lw.device:
                index_k_full = index_k_full.to(device=lw.device, non_blocking=True)
                self._shared_attn.index_k = index_k_full
            index_k = index_k_full[:bsz, : end_pos // ratio]
            weights = F.linear(x, idx_mod.weights_proj_w) * (idx_mod.softmax_scale * (idx_mod.n_heads ** -0.5))
            index_score = (torch.einsum("bshd,btd->bsht", q, index_k).relu_() * weights.unsqueeze(-1)).sum(dim=2)

            if start_pos == 0 or seqlen > 1:
                compress_lens: torch.Tensor | int = (
                    torch.arange(start_pos + 1, end_pos + 1, device=lw.device) // ratio
                ).unsqueeze(-1)
                index_score.masked_fill_(torch.arange(end_pos // ratio, device=lw.device) >= compress_lens, -torch.inf)
            else:
                compress_lens = end_pos // ratio

            if idx_mod.is_candidate_source:
                self._shared_attn.candidates = _select_candidate_blocks(
                    index_score, compress_lens, idx_mod.candidate_topk_blocks, idx_mod.candidate_block_size
                )
            elif idx_mod.uses_candidates:
                assert self._shared_attn.candidates is not None
                cand = self._shared_attn.candidates
                if cand.device != lw.device:
                    cand = cand.to(device=lw.device, non_blocking=True)
                    self._shared_attn.candidates = cand
                index_score = index_score.masked_fill(~cand, -torch.inf)

            topk = min(idx_mod.index_topk, end_pos // ratio)
            idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            return torch.where(idxs < compress_lens, idxs + offset, -1).int()

    def _run_attention(self, lw: _LayerWeightsAndCache, x_pre: torch.Tensor, start_pos: int) -> torch.Tensor:
        cfg = self.cfg
        bsz, seqlen, _ = x_pre.size()
        rd = cfg.rope_head_dim
        win = cfg.window_size
        freqs_cis = lw.freqs_cis[start_pos : start_pos + seqlen]
        ks = self.kernels[lw.device]

        with torch.cuda.device(lw.device):
            # 4xi8 SWAR attn_norm (bf16 -> i8) -> MXFP8 wq_a (i8->i8) -> 4xi8 SWAR q_norm (i8->i8)
            x_i8, x_sc = ks.rmsnorm_bf16_to_i8(x_pre, lw.attn_norm_w)
            qr_i8, qr_sc = ks.mxfp8_i8_to_i8(x_i8, x_sc, lw.wq_a_w, lw.wq_a_s)
            qr_i8, qr_sc = ks.rmsnorm_1280_i8_to_i8(qr_i8, qr_sc, lw.q_norm_w)

            q = ks.mxfp8_i8_to_bf16(qr_i8, qr_sc, lw.wq_b_w, lw.wq_b_s).view(bsz, seqlen, cfg.n_heads, cfg.head_dim)
            _apply_rotary_emb(q[..., -rd:], freqs_cis)

            kv_raw = ks.mxfp8_i8_to_bf16(x_i8, x_sc, lw.wkv_w, lw.wkv_s).view(bsz, seqlen, cfg.head_dim)
            kv = _rms_norm(kv_raw, lw.kv_norm_w, cfg.norm_eps)
            _apply_rotary_emb(kv[..., -rd:], freqs_cis)

            topk_idxs = _get_window_topk_idxs(win, bsz, seqlen, start_pos, lw.device)

            if self.kv_cache_mode == "nvfp4":
                assert lw.window_kv_nvfp4 is not None
                n_fp4, n_sf, n_gs = ks.kv_quant_nvfp4_forward(kv)
                if start_pos == 0:
                    if seqlen <= win:
                        lw.window_kv_nvfp4.fp4[:bsz, :seqlen] = n_fp4
                        lw.window_kv_nvfp4.sf[:bsz, :seqlen] = n_sf
                        lw.window_kv_nvfp4.gs[:bsz, :seqlen] = n_gs
                    else:
                        cutoff = seqlen % win
                        lw.window_kv_nvfp4.fp4[:bsz, cutoff:win], lw.window_kv_nvfp4.fp4[:bsz, :cutoff] = n_fp4[:, -win:].split([win - cutoff, cutoff], dim=1)
                        lw.window_kv_nvfp4.sf[:bsz, cutoff:win], lw.window_kv_nvfp4.sf[:bsz, :cutoff] = n_sf[:, -win:].split([win - cutoff, cutoff], dim=1)
                        lw.window_kv_nvfp4.gs[:bsz, cutoff:win], lw.window_kv_nvfp4.gs[:bsz, :cutoff] = n_gs[:, -win:].split([win - cutoff, cutoff], dim=1)
                    win_fp4, win_sf, win_gs = n_fp4, n_sf, n_gs
                elif seqlen == 1:
                    slot = start_pos % win
                    lw.window_kv_nvfp4.fp4[:bsz, slot] = n_fp4.squeeze(1)
                    lw.window_kv_nvfp4.sf[:bsz, slot] = n_sf.squeeze(1)
                    lw.window_kv_nvfp4.gs[:bsz, slot] = n_gs.squeeze(1)
                    win_fp4 = lw.window_kv_nvfp4.fp4[:bsz]
                    win_sf = lw.window_kv_nvfp4.sf[:bsz]
                    win_gs = lw.window_kv_nvfp4.gs[:bsz]
                else:
                    win_fp4 = torch.cat([lw.window_kv_nvfp4.fp4[:bsz], n_fp4], dim=1)
                    win_sf = torch.cat([lw.window_kv_nvfp4.sf[:bsz], n_sf], dim=1)
                    win_gs = torch.cat([lw.window_kv_nvfp4.gs[:bsz], n_gs], dim=1)
                    for t in range(seqlen):
                        slot = (start_pos + t) % win
                        lw.window_kv_nvfp4.fp4[:bsz, slot] = n_fp4[:, t]
                        lw.window_kv_nvfp4.sf[:bsz, slot] = n_sf[:, t]
                        lw.window_kv_nvfp4.gs[:bsz, slot] = n_gs[:, t]

                if lw.compress_ratio > 0:
                    ratio = lw.compress_ratio
                    compress_len = (start_pos + seqlen) // ratio
                    offset = int(win_fp4.size(1))
                    x_norm_bf16 = _rms_norm(x_pre, lw.attn_norm_w, cfg.norm_eps)
                    latent: torch.Tensor | None = None
                    if lw.is_kv_source:
                        assert lw.compressor is not None and lw.compress_kv_nvfp4 is not None
                        latent = self._run_compressor(lw.compressor, x_norm_bf16, start_pos)
                        self._shared_attn.compress_kv_nvfp4 = lw.compress_kv_nvfp4

                    if lw.is_index_source:
                        if compress_len == 0:
                            compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=lw.device)
                        else:
                            assert lw.indexer is not None
                            compress_idxs = self._run_indexer(lw, lw.indexer, x_norm_bf16, qr_i8, qr_sc, latent, start_pos, offset)
                        self._shared_attn.topk_idxs = compress_idxs
                    else:
                        assert self._shared_attn.topk_idxs is not None
                        compress_idxs = self._shared_attn.topk_idxs
                        if compress_idxs.device != lw.device:
                            compress_idxs = compress_idxs.to(device=lw.device, non_blocking=True)
                            self._shared_attn.topk_idxs = compress_idxs

                    if latent is not None:
                        assert lw.compress_kv_nvfp4 is not None
                        n_new = int(latent.size(1))
                        first_blk = compress_len - n_new
                        c_freqs = lw.freqs_cis[first_blk * ratio : (first_blk + n_new) * ratio : ratio]
                        _apply_rotary_emb(latent[..., -rd:], c_freqs)
                        c_fp4, c_sf, c_gs = ks.kv_quant_nvfp4_forward(latent)
                        lw.compress_kv_nvfp4.fp4[:bsz, first_blk : first_blk + n_new] = c_fp4
                        lw.compress_kv_nvfp4.sf[:bsz, first_blk : first_blk + n_new] = c_sf
                        lw.compress_kv_nvfp4.gs[:bsz, first_blk : first_blk + n_new] = c_gs

                    assert self._shared_attn.compress_kv_nvfp4 is not None
                    comp_nv = self._shared_attn.compress_kv_nvfp4.to_device(lw.device)
                    self._shared_attn.compress_kv_nvfp4 = comp_nv
                    kv_fp4_cat = torch.cat([win_fp4, comp_nv.fp4[:bsz, :compress_len]], dim=1)
                    kv_sf_cat = torch.cat([win_sf, comp_nv.sf[:bsz, :compress_len]], dim=1)
                    kv_gs_cat = torch.cat([win_gs, comp_nv.gs[:bsz, :compress_len]], dim=1)
                    topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
                else:
                    kv_fp4_cat, kv_sf_cat, kv_gs_cat = win_fp4, win_sf, win_gs

                # NVFP4 KV Sparse Attn + Q5.2->E5M2 SWAR Softmax + fused inverse RoPE -> I8 wire -> grouped wo_a(i8) -> wo_b(i8)
                attn_o_i8, attn_o_sc = ks.nvfp4_sparse_attn_i8_forward(
                    q, kv_fp4_cat, kv_sf_cat, kv_gs_cat, lw.attn_sink, topk_idxs, freqs_cis, rd, cfg.head_dim ** -0.5
                )
                o_i8, o_sc = ks.mxfp8_wo_a_grouped_i8_to_i8(attn_o_i8, attn_o_sc, lw.wo_a_w, lw.wo_a_s, groups=cfg.o_groups)
                return ks.mxfp8_i8_to_bf16(o_i8, o_sc, lw.wo_b_w, lw.wo_b_s).view(bsz, seqlen, cfg.dim)

            # BF16 KV cache mode (exact reference path)
            assert lw.window_kv_cache is not None
            if start_pos == 0:
                if seqlen <= win:
                    lw.window_kv_cache[:bsz, :seqlen] = kv
                else:
                    cutoff = seqlen % win
                    lw.window_kv_cache[:bsz, cutoff:win], lw.window_kv_cache[:bsz, :cutoff] = kv[:, -win:].split(
                        [win - cutoff, cutoff], dim=1
                    )
                window_kv = kv
            elif seqlen == 1:
                lw.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
                window_kv = lw.window_kv_cache[:bsz]
            else:
                window_kv = torch.cat([lw.window_kv_cache[:bsz], kv], dim=1)
                for t in range(seqlen):
                    lw.window_kv_cache[:bsz, (start_pos + t) % win] = kv[:, t]

            if lw.compress_ratio > 0:
                ratio = lw.compress_ratio
                compress_len = (start_pos + seqlen) // ratio
                offset = int(window_kv.size(1))
                x_norm_bf16 = _rms_norm(x_pre, lw.attn_norm_w, cfg.norm_eps)
                latent = None
                if lw.is_kv_source:
                    assert lw.compressor is not None and lw.compress_kv_cache is not None
                    latent = self._run_compressor(lw.compressor, x_norm_bf16, start_pos)
                    self._shared_attn.compress_kv = lw.compress_kv_cache

                if lw.is_index_source:
                    if compress_len == 0:
                        compress_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=lw.device)
                    else:
                        assert lw.indexer is not None
                        compress_idxs = self._run_indexer(lw, lw.indexer, x_norm_bf16, qr_i8, qr_sc, latent, start_pos, offset)
                    self._shared_attn.topk_idxs = compress_idxs
                else:
                    assert self._shared_attn.topk_idxs is not None
                    compress_idxs = self._shared_attn.topk_idxs
                    if compress_idxs.device != lw.device:
                        compress_idxs = compress_idxs.to(device=lw.device, non_blocking=True)
                        self._shared_attn.topk_idxs = compress_idxs

                if latent is not None:
                    assert lw.compress_kv_cache is not None
                    n_new = int(latent.size(1))
                    first_blk = compress_len - n_new
                    c_freqs = lw.freqs_cis[first_blk * ratio : (first_blk + n_new) * ratio : ratio]
                    _apply_rotary_emb(latent[..., -rd:], c_freqs)
                    lw.compress_kv_cache[:bsz, first_blk : first_blk + n_new] = latent

                assert self._shared_attn.compress_kv is not None
                comp_kv_full = self._shared_attn.compress_kv
                if comp_kv_full.device != lw.device:
                    comp_kv_full = comp_kv_full.to(device=lw.device, non_blocking=True)
                    self._shared_attn.compress_kv = comp_kv_full
                kv_cat = torch.cat([window_kv, comp_kv_full[:bsz, :compress_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
            else:
                kv_cat = window_kv

            o = ks.sparse_attn_forward(q, kv_cat, lw.attn_sink, topk_idxs, cfg.head_dim ** -0.5)
            _apply_rotary_emb(o[..., -rd:], freqs_cis, True)

            o_i8, o_sc = ks.mxfp8_wo_a_grouped_bf16_to_i8(o.reshape(bsz * seqlen, -1), lw.wo_a_w, lw.wo_a_s, groups=cfg.o_groups)
            return ks.mxfp8_i8_to_bf16(o_i8, o_sc, lw.wo_b_w, lw.wo_b_s).view(bsz, seqlen, cfg.dim)

    def _run_shared_expert_i8(
        self, lw: _LayerWeightsAndCache, x_i8: torch.Tensor, x_sc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self.kernels[lw.device]
        gate_q, gate_sc = ks.mxfp8_i8_to_i8(x_i8, x_sc, lw.shared_w1_w, lw.shared_w1_s)
        up_q, up_sc = ks.mxfp8_i8_to_i8(x_i8, x_sc, lw.shared_w3_w, lw.shared_w3_s)
        mid_q, mid_sc = ks.swiglu_i8(gate_q, gate_sc, up_q, up_sc)
        return ks.mxfp8_i8_to_i8(mid_q, mid_sc, lw.shared_w2_w, lw.shared_w2_s)

    def _run_moe_ep4(self, lw: _LayerWeightsAndCache, x_pre: torch.Tensor) -> torch.Tensor:
        """Overlapped 2-node 4x RTX 5090 EP=4 MoE block purely on the INT8 wire."""
        assert self.ep_transport is not None
        cfg = self.cfg
        shape = x_pre.size()
        x_flat = x_pre.view(-1, cfg.dim)
        owner_dev = lw.device
        owner_rank = 0 if owner_dev == self.dev0 else 1
        peer_rank = 1 - owner_rank
        ks_owner = self.kernels[owner_dev]

        with torch.cuda.device(owner_dev):
            # 1. Exact router gate + 4xi8 SWAR ffn_norm -> (x_i8, x_sc).
            x_norm_f32 = _rms_norm(x_flat, lw.ffn_norm_w, cfg.norm_eps).float()
            logits = F.linear(x_norm_f32, lw.gate_w_f32)
            if cfg.score_func == "softmax":
                scores = logits.softmax(dim=-1)
            elif cfg.score_func == "sigmoid":
                scores = logits.sigmoid()
            elif cfg.score_func == "sqrtsoftplus":
                scores = F.softplus(logits).sqrt()
            else:
                raise ValueError(f"Unsupported scoring_func={cfg.score_func!r}")
            indices = (scores + lw.gate_bias_f32).topk(cfg.n_activated_experts, dim=-1)[1]
            weights = scores.gather(1, indices)
            if cfg.norm_topk_prob and cfg.n_activated_experts > 1:
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            weights = (weights * cfg.route_scale).to(torch.float32)

            x_i8, x_sc = ks_owner.rmsnorm_bf16_to_i8(x_flat, lw.ffn_norm_w)
            cur_stream = torch.cuda.current_stream(owner_dev)

            # 2. IMMEDIATELY dispatch remote INT8 wire (~5 KB/tok) to ws-1 (ranks 2 & 3) BEFORE local work!
            remote_req = self.ep_transport.dispatch_remote_async(
                lw.layer_id, x_i8, x_sc, indices, weights, compute_stream=cur_stream
            )

            # 3. Launch local peer GPU rank on ws-2 in parallel with owner GPU rank + shared expert!
            # Ensure x_i8/x_sc/indices/weights are visible to peer GPU's stream.
            ev_ready = torch.cuda.Event(enable_timing=False)
            ev_ready.record(cur_stream)

            def _run_peer_local() -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
                peer_ex = self.local_executors[peer_rank]
                with allow_compiler_frontend("deepseek_ep4.coord_peer_rank"), torch.cuda.device(peer_ex.device):
                    torch.cuda.current_stream(peer_ex.device).wait_event(ev_ready)
                    res = peer_ex.run_experts_i8(lw.layer_id, x_i8, x_sc, indices, weights)
                    torch.cuda.current_stream(peer_ex.device).synchronize()
                    return res

            peer_fut = self._local_pool.submit(_run_peer_local)

            # Owner GPU computes shared expert + owner's 96 routed experts while peer GPU + ws-1 run!
            y_sh_i8, y_sh_sc = self._run_shared_expert_i8(lw, x_i8, x_sc)
            y_own_i8, y_own_sc, n_own = self.local_executors[owner_rank].run_experts_i8(
                lw.layer_id, x_i8, x_sc, indices, weights
            )

            y_peer_i8, y_peer_sc, n_peer = peer_fut.result()

            partials: list[tuple[torch.Tensor, torch.Tensor]] = [(y_sh_i8, y_sh_sc)]
            if n_own > 0 and y_own_i8 is not None and y_own_sc is not None:
                partials.append((y_own_i8, y_own_sc))
            if n_peer > 0 and y_peer_i8 is not None and y_peer_sc is not None:
                partials.append(
                    (
                        y_peer_i8.to(device=owner_dev, non_blocking=True),
                        y_peer_sc.to(device=owner_dev, non_blocking=True),
                    )
                )

            # 4. Wait for overlapped ws-1 remote combine (hidden behind local MoE compute!).
            y_rem_i8, y_rem_sc = remote_req.wait(target_device=owner_dev, compute_stream=cur_stream)
            if remote_req.has_output:
                partials.append((y_rem_i8, y_rem_sc))

            # 5. Combine all active partials directly into BF16 via 0-I2F/0-F2I SWAR weighted_sum_k!
            y_bf16 = ks_owner.weighted_sum_k_to_bf16(partials)
            return y_bf16.view(shape)

    def run_layer(
        self,
        layer_id: int,
        h: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        engram_handle: EngramSafetensors1214PrefetchHandle | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lw = self.layers[layer_id]
        with allow_compiler_frontend("deepseek_ep4.layer"), _default_dtype(torch.bfloat16):
            if h.device != lw.device:
                h = h.to(device=lw.device, non_blocking=True)
            if pre_mix.device != lw.device:
                pre_mix = pre_mix.to(device=lw.device, non_blocking=True)
            with torch.cuda.device(lw.device):
                if lw.engram is not None:
                    assert engram_handle is not None
                    raw_pair = engram_handle.materialize_layer(
                        layer_id, compute_stream=torch.cuda.current_stream(engram_handle.device)
                    )
                    assert isinstance(raw_pair, tuple)
                    h = self._run_engram_raw(lw, h, raw_pair)

                # Attention sub-block
                residual = h
                attn_pre, attn_post, attn_comb = self._hc_mixes(
                    lw, h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base
                )
                x_pre = self._hc_pre(h, pre_mix)
                x = self._run_attention(lw, x_pre, start_pos)
                h = self._hc_post(x, residual, attn_post, attn_comb)

                # EP=4 MoE sub-block
                residual = h
                ffn_pre, ffn_post, ffn_comb = self._hc_mixes(
                    lw, h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base
                )
                x_pre = self._hc_pre(h, attn_pre)
                x = self._run_moe_ep4(lw, x_pre)
                h = self._hc_post(x, residual, ffn_post, ffn_comb)
                return h, ffn_pre

    def _compute_head_logits_fp32(self, h_in: torch.Tensor) -> torch.Tensor:
        assert self.head_weight_bf16 is not None
        orig_lead = h_in.shape[:-1]
        x_f32 = h_in.reshape(-1, int(h_in.size(-1))).float()
        vocab_size = int(self.head_weight_bf16.size(0))
        out = torch.empty((int(x_f32.size(0)), vocab_size), device=x_f32.device, dtype=torch.float32)
        for v0 in range(0, vocab_size, HEAD_LOGITS_VOCAB_CHUNK):
            v1 = min(vocab_size, v0 + HEAD_LOGITS_VOCAB_CHUNK)
            out[:, v0:v1] = F.linear(x_f32, self.head_weight_bf16[v0:v1].float())
        return out.view(*orig_lead, vocab_size)

    @torch.inference_mode()
    def forward_step_with_hidden(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        *,
        return_all_logits: bool = False,
        capture_dspark_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self.embed_weight is not None and self.final_norm_weight is not None
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        with allow_compiler_frontend("deepseek_ep4.step"), _default_dtype(torch.bfloat16):
            engram_handle = (
                self.engram_prefetcher.prefetch_step(input_ids, start_pos=start_pos)
                if self.engram_prefetcher is not None
                else None
            )
            ids_gpu = input_ids.to(device=self.dev0, dtype=torch.long)
            with torch.cuda.device(self.dev0):
                h = F.embedding(ids_gpu, self.embed_weight).unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
                pre_mix = torch.zeros((int(h.size(0)), int(h.size(1)), self.cfg.hc_mult), dtype=torch.float32, device=self.dev0)
                pre_mix[:, :, 0] = 1.0

            dspark_taps: list[torch.Tensor] = []
            for layer_id in self.active_layers:
                if capture_dspark_hidden and layer_id in (37, 38, 39):
                    h_d = h if h.device == self.dev1 else h.to(device=self.dev1, non_blocking=True)
                    dspark_taps.append(h_d.mean(dim=2).to(torch.bfloat16))
                h, pre_mix = self.run_layer(layer_id, h, start_pos, pre_mix, engram_handle=engram_handle)

            if h.device != self.dev1:
                h = h.to(device=self.dev1, non_blocking=True)
            if pre_mix.device != self.dev1:
                pre_mix = pre_mix.to(device=self.dev1, non_blocking=True)
            with torch.cuda.device(self.dev1):
                h = self._hc_pre(h, pre_mix)
                h = _rms_norm(h, self.final_norm_weight, self.cfg.norm_eps)
                logits = self._compute_head_logits_fp32(h if return_all_logits else h[:, -1])
                main_hidden = torch.cat(dspark_taps, dim=-1).contiguous() if capture_dspark_hidden else None
                return logits, main_hidden

    @torch.inference_mode()
    def forward_step(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        logits, _ = self.forward_step_with_hidden(input_ids, start_pos=start_pos, return_all_logits=False, capture_dspark_hidden=False)
        return logits

    def encode_prompt(self, prompt: str, *, chat: bool = False, thinking_mode: Literal["chat", "thinking"] = "chat") -> list[int]:
        if chat:
            return list(self.tokenizer.encode(format_chat_prompt(prompt, thinking_mode=thinking_mode), add_special_tokens=False).ids)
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
        assert self.ep_transport is not None and self.weight_server is not None
        prompt_ids = self.encode_prompt(prompt, chat=chat, thinking_mode=thinking_mode)
        self.reset_caches()
        for dev in self.devices:
            torch.cuda.synchronize(dev)

        ks_head = self.kernels[self.dev1]
        use_dspark = self.dspark_engine is not None
        with allow_compiler_frontend("deepseek_ep4.generate"), _default_dtype(torch.bfloat16):
            t_pre0 = time.perf_counter()
            logits, main_hidden = self.forward_step_with_hidden(
                torch.tensor([prompt_ids], dtype=torch.long),
                start_pos=0,
                return_all_logits=False,
                capture_dspark_hidden=use_dspark,
            )
            next_tok = int(ks_head.gumbel_max_sample(logits, temperature).item())
            if use_dspark and main_hidden is not None and int(main_hidden.size(1)) > 1:
                self.dspark_engine.seed_prefill(main_hidden[:, :-1])
            for dev in self.devices:
                torch.cuda.synchronize(dev)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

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
                    last_main_hidden = main_hidden[:, -1:].contiguous()
                    while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                        t_dec0 = time.perf_counter()
                        draft = self.dspark_engine.draft_step(
                            last_main_hidden,
                            generated_ids[-1],
                            start_pos=cur_pos - 1,
                            temperature=temperature,
                            confidence_threshold=self.dspark_confidence_threshold,
                        )
                        snap = self.snapshot_decode_state(cur_pos, draft.k_draft)
                        ver_logits, main_hidden_ver = self.forward_step_with_hidden(
                            draft.draft_token_ids,
                            start_pos=cur_pos,
                            return_all_logits=True,
                            capture_dspark_hidden=True,
                        )
                        assert main_hidden_ver is not None
                        ver = self.dspark_engine.verify_draft_and_select(
                            draft.draft_token_ids,
                            ver_logits,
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
                            self.dspark_engine.advance_kv_cache(
                                main_hidden_ver[:, : ver.accepted_draft_count], start_pos=cur_pos
                            )
                        last_main_hidden = main_hidden_ver[:, ver.accepted_draft_count : ver.accepted_draft_count + 1].contiguous()
                        for dev in self.devices:
                            torch.cuda.synchronize(dev)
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
                    while len(generated_ids) < max_new_tokens and not stopped_on_eos:
                        t_dec0 = time.perf_counter()
                        logits = self.forward_step(torch.tensor([[generated_ids[-1]]], dtype=torch.long), start_pos=cur_pos)
                        next_tok = int(ks_head.gumbel_max_sample(logits, temperature).item())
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

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        prefill_tok_s = (len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else 0.0
        decode_total_ms = sum(decode_ms_list)
        denom_toks = max(decode_tokens_emitted, len(decode_ms_list))
        decode_ms_per_tok = (decode_total_ms / denom_toks) if denom_toks > 0 else 0.0
        decode_tok_s = (denom_toks / (decode_total_ms / 1000.0)) if decode_total_ms > 0.0 else 0.0

        ws1_stats = self.ep_transport.query_worker_stats()
        engram_st = self.engram_prefetcher.stats(sync_h2d=True) if self.engram_prefetcher is not None else None
        dspark_st = self.dspark_engine.stats().to_dict() if self.dspark_engine is not None else None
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
            "phase3_codec": phase3_name,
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
        }

        ws2_ranks = {
            str(r): {
                "device": str(self.local_executors[r].device),
                "expert_range": list(self.topology.range_for_rank(r)),
                "experts_executed": self.local_executors[r].experts_executed,
                "expert_invocations": self.local_executors[r].expert_invocations,
                "tokens_routed": self.local_executors[r].tokens_routed,
                "layers_active": self.local_executors[r].layers_active,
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
            "load_seconds": round(self.load_seconds, 3),
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "decode_steps": len(decode_ms_list),
            "decode_tokens_emitted": decode_tokens_emitted,
            "decode_total_ms": round(decode_total_ms, 2),
            "decode_ms_per_tok": round(decode_ms_per_tok, 2),
            "decode_tok_s": round(decode_tok_s, 3),
            "zero_float_dequant_audit": zero_dequant_audit,
            "dspark_stats": dspark_st,
            "ep_transport": self.ep_transport.stats().to_dict(),
            "weight_server": self.weight_server.stats().to_dict(),
            "engram_stats": _engram_stats_to_dict(engram_st),
            "ws2": {"node": "ws-2", "p2p_enabled": self.p2p_enabled, "ranks": ws2_ranks},
            "ws1": ws1_stats,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._local_pool.shutdown(wait=True)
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
    print("\n" + "=" * 82)
    print(f"DeepSeek-V4.1-Flash-1214 2-Node 4x RTX 5090 EP=4 Summary [{label}]")
    print("=" * 82)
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
        f"DSpark={au.get('dspark_enabled', False)} | Load Time: {res['load_seconds']:.3f} s"
    )
    print(f"Prompt ({res['prompt_tokens']} tok, {res['thinking_mode']}): {res['prompt']!r}")
    print(f"Generated ({res['generated_tokens']} tok, eos={res['stopped_on_eos']}):")
    print(res["generated_text"])
    print("-" * 82)
    print(f"Prefill     : {res['prefill_ms']:.2f} ms ({res['prefill_tok_s']:.2f} tok/s)")
    print(
        f"Decode      : {res['decode_ms_per_tok']:.2f} ms/tok ({res['decode_tok_s']:.3f} tok/s "
        f"over {res['decode_steps']} steps, {res.get('decode_tokens_emitted', res['decode_steps'])} tok)"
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
        f"Weight Srv  : experts={ws['experts_served']}, sent={ws['bytes_sent'] / 1e9:.3f} GB "
        f"(rail0={ws['rail0_bytes'] / 1e9:.3f} GB, rail1={ws['rail1_bytes'] / 1e9:.3f} GB), "
        f"ssd={ws['ssd_read_ms']:.1f} ms, net={ws['net_send_ms']:.1f} ms"
    )
    for node_k in ("ws2", "ws1"):
        ninfo = res[node_k]
        print(f"Node {ninfo['node']} (P2P={ninfo['p2p_enabled']}):")
        for rk, rinfo in sorted(ninfo["ranks"].items()):
            mc = rinfo["moe_cache"]
            miss_k = "ssd_misses" if node_k == "ws2" else "net_misses"
            io_mb = (mc.get("ssd_read_bytes", 0) if node_k == "ws2" else mc.get("net_read_bytes", 0)) / 1e9
            print(
                f"  Rank {rk} ({rinfo['device']}, exp {rinfo['expert_range'][0]}..{rinfo['expert_range'][1] - 1}): "
                f"exec={rinfo['experts_executed']} ({rinfo['expert_invocations']} inv, {rinfo['tokens_routed']} tok), "
                f"vram_hit={mc['vram_hit_rate']:.4f} ({mc['vram_hits']}), ram_hit={mc['ram_hit_rate']:.4f} ({mc['ram_hits']}), "
                f"{miss_k}={mc[miss_k]}, io={io_mb:.3f} GB, vram_res={mc['vram_resident_experts']}/{mc['num_vram_slots']}, "
                f"ram_res={mc['ram_resident_experts']}/{mc['num_ram_slots']}"
            )
    print(
        f"Audit       : tilelang_imported={au['tilelang_imported']}, engram={au['engram_output_mode']}, "
        f"wo_a_mxfp8_native={au['wo_a_mxfp8_native']}, kv={au.get('kv_cache_mode', 'nvfp4')}, "
        f"codec={au.get('phase3_codec', res['weight_mode'])}, kernels={au['kernels_audited']}, "
        f"i2f={au['total_i2f_ptx']}, f2i={au['total_f2i_ptx']}, bf16_on_i8={au['total_f32_to_bf16_on_i8_wire']}"
    )
    print("=" * 82)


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
                for m_tok in (1, 16, 64):
                    x_i8 = torch.randint(-127, 128, (m_tok, 5120), dtype=torch.int8, device=dev0)
                    x_sc = torch.linspace(0.01, 0.25, m_tok, dtype=torch.float32, device=dev0)
                    rtts: list[float] = []
                    bit_exact = True
                    for _ in range(10):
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
            out = {"test": "SM120Ep4NodeTransport_int8_wire_loopback", "dual_rail": bool(args.dual_rail), "results": results}
            print(json.dumps(out, indent=2))
            if not all(r["bit_exact"] for r in results):
                return 1
            return 0
    finally:
        if launcher is not None:
            launcher.stop()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2-Node 4x RTX 5090 EP=4 DeepSeek-V4.1-Flash-1214 SM 120 runner.")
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
        choices=(
            "lut3b",
            "lut2b",
            "trit5_mr2x2",
            "swar_tans_mr2x2",
            "trit5_sparse_outlier",
            "lut2b_sparse_outlier",
        ),
        default=None,
        help="Phase-3 sub-4-bit codec for sm120_sub4 (default: derived from --sub4-bits).",
    )
    p.add_argument(
        "--fwht64",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable fused FWHT-64 activation/weight rotation (auto-enabled for Phase-3 <=2.25 bpw codecs).",
    )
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
        help="KV cache precision (default: nvfp4 with zero-BF16 INT8-wire sparse attention).",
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
        default=True,
        help="Keep DSpark MTP experts in pinned DDR5 (<1 GB VRAM) when --dspark is enabled.",
    )
    p.add_argument("--dspark-confidence-threshold", type=float, default=None)
    p.add_argument("--devices", type=str, default="0,1")
    p.add_argument("--vram-expert-gb", type=float, default=20.0, help="Per-GPU VRAM budget on ws-2 (GiB).")
    p.add_argument("--ram-expert-gb", type=float, default=18.0, help="Per-GPU pinned DDR5 budget on ws-2 (GiB).")
    p.add_argument("--ws1-vram-expert-gb", type=float, default=24.0, help="Per-GPU VRAM budget on ws-1 (GiB).")
    p.add_argument("--ws1-ram-expert-gb", type=float, default=22.0, help="Per-GPU pinned DDR5 budget on ws-1 (GiB).")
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
            and args.sub4_codec in ("trit5_mr2x2", "swar_tans_mr2x2", "trit5_sparse_outlier", "lut2b_sparse_outlier")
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
            layer0_mode=args.layer0_mode,
            sub4_sparse_k=args.sub4_sparse_k,
            vram_expert_gb=args.ws1_vram_expert_gb,
            ram_expert_gb=args.ws1_ram_expert_gb,
            aot_cache_dir=args.ws1_aot_cache_dir or args.aot_cache_dir,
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
            "--ws1-vram-expert-gb",
            str(args.ws1_vram_expert_gb),
            "--ws1-ram-expert-gb",
            str(args.ws1_ram_expert_gb),
        ]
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
        layer0_mode=args.layer0_mode,
        sub4_sparse_k=args.sub4_sparse_k,
        kv_cache_mode=args.kv_cache_mode,
        use_dspark=bool(args.dspark),
        dspark_ram_offload=bool(args.dspark_ram_offload),
        dspark_confidence_threshold=args.dspark_confidence_threshold,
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
