#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM 120 zero-float-dequant DSpark speculative draft/verify engine for DeepSeek-V4.1-Flash-1214.

Implements the exact 3-layer DSpark MTP draft model (``mtp.0..2``, ``dspark_block_size=5``,
``dspark_target_layer_ids=[37, 38, 39]``, ``dspark_n_routed_experts=128``,
``dspark_num_experts_per_tok=3``, ``dspark_markov_rank=256``, ``dspark_noise_token_id=128799``)
and lossless greedy/stochastic speculative verification on our compiled SM 120 zero-float-dequant
stack (ZERO TileLang, ZERO ``_dequantize_mxfp8_block_to_bf16``, ZERO ``I2F``/``F2I`` on all
Tier-1/Tier-2 kernels).

This module lives outside ``compiler/mesh_compiler/`` per SPEC-05.
"""

from __future__ import annotations

from dataclasses import dataclass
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

from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.sm120_jit_codegen import (
    Sm120CompiledKernel,
    emit_sm120_hc_sinkhorn_cuda,
    emit_sm120_kv_quant_nvfp4_cuda,
    emit_sm120_nvfp4_sparse_attn_cuda,
    emit_sm120_sparse_attn_cuda,
    emit_sm120_swar_i8_gumbel_max_wire_cuda,
    emit_sm120_swar_i8_rmsnorm_wire_cuda,
    emit_sm120_swar_i8_swiglu_wire_cuda,
    emit_sm120_swar_i8_weighted_sum_k_cuda,
    get_default_sm120_jit_cache,
)
from mesh_compiler.sm120_moe_offload import require_sm120_cuda
from mesh_compiler.sm120_tc_jit import (
    Sm120WireGemmWorkspace,
    audit_sm120_ptx_zero_dequant,
    emit_sm120_mxfp4_gemm_cuda,
    emit_sm120_mxfp8_gemm_cuda,
    run_sm120_mxfp4_gemm,
    run_sm120_mxfp8_gemm,
)

KvCacheMode = Literal["nvfp4", "bf16"]

FP8_BLOCK_SIZE = 32
HEAD_LOGITS_VOCAB_CHUNK = 16384
DEFAULT_GUMBEL_WINDOW = 16.0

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
                int(
                    compiler_audit.get(
                        "bf16_cvt_ptx",
                        compiler_audit.get(
                            "f32_to_bf16_count",
                            compiler_audit.get("f32_to_bf16_rn", compiler_audit.get("bf16_out", 0)),
                        ),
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
    """Exact non-YaRN RoPE complex exponentials for compress_ratio=0 DSpark stages."""
    freqs = 1.0 / (rope_theta ** (torch.arange(0, rope_head_dim, 2, dtype=torch.float32, device=device) / rope_head_dim))
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles).contiguous()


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
    xf = xf * torch.rsqrt(var + eps)
    return (weight * xf).to(dtype)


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
    draft_logits: torch.Tensor  # [B, K_draft, vocab_size] float32 (post-Markov bias)
    confidence: torch.Tensor  # [B, block_size] float32 raw confidence head scores
    k_draft: int
    draft_ms: float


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
    """Per-stage sliding-window KV ring buffer supporting both ``nvfp4`` and ``bf16`` modes."""

    def __init__(
        self,
        *,
        mode: KvCacheMode,
        max_batch_size: int,
        window_size: int,
        head_dim: int,
        device: torch.device,
    ) -> None:
        self.mode: KvCacheMode = mode
        self.max_batch_size = int(max_batch_size)
        self.window_size = int(window_size)
        self.head_dim = int(head_dim)
        self.device = device
        self.bf16: torch.Tensor | None = None
        self.fp4: torch.Tensor | None = None
        self.sf: torch.Tensor | None = None
        self.gscale: torch.Tensor | None = None
        if mode == "bf16":
            self.bf16 = torch.zeros(
                (self.max_batch_size, self.window_size, self.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
        elif mode == "nvfp4":
            self.fp4 = torch.zeros(
                (self.max_batch_size, self.window_size, self.head_dim // 2),
                dtype=torch.uint8,
                device=device,
            )
            self.sf = torch.zeros(
                (self.max_batch_size, self.window_size, self.head_dim // 16),
                dtype=torch.uint8,
                device=device,
            )
            self.gscale = torch.zeros(
                (self.max_batch_size, self.window_size),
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
        return _StageWindowKvSnapshot(
            kv_cache_mode=self.mode,
            bf16=None if self.bf16 is None else self.bf16.clone(),
            fp4=None if self.fp4 is None else self.fp4.clone(),
            sf=None if self.sf is None else self.sf.clone(),
            gscale=None if self.gscale is None else self.gscale.clone(),
        )

    def restore(self, snap: _StageWindowKvSnapshot) -> None:
        if snap.kv_cache_mode != self.mode:
            raise ValueError(f"Snapshot kv_cache_mode={snap.kv_cache_mode!r} != cache mode {self.mode!r}")
        if self.bf16 is not None and snap.bf16 is not None:
            self.bf16.copy_(snap.bf16)
        if self.fp4 is not None and snap.fp4 is not None:
            self.fp4.copy_(snap.fp4)
        if self.sf is not None and snap.sf is not None:
            self.sf.copy_(snap.sf)
        if self.gscale is not None and snap.gscale is not None:
            self.gscale.copy_(snap.gscale)


@dataclass
class _DSparkKernelSuite:
    """All SM 120 zero-float-dequant compiled kernels & workspace used by ``DSparkSpeculativeEngine``."""

    device: torch.device
    workspace: Sm120WireGemmWorkspace
    mxfp8_i8_to_i8: Sm120CompiledKernel
    mxfp8_i8_to_bf16: Sm120CompiledKernel
    mxfp8_bf16_to_i8: Sm120CompiledKernel
    mxfp8_wo_a_i8_to_i8: Sm120CompiledKernel | None
    mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel | None
    mxfp4_i8_to_i8: Sm120CompiledKernel
    swar_rmsnorm_bf16_dim: Sm120CompiledKernel
    swar_rmsnorm_i8_dim: Sm120CompiledKernel
    swar_rmsnorm_i8_q: Sm120CompiledKernel
    swar_swiglu: Sm120CompiledKernel
    swar_weighted_sum_k_bf16: Sm120CompiledKernel
    swar_gumbel_max: Sm120CompiledKernel
    hc_sinkhorn: Sm120CompiledKernel
    kv_quant_nvfp4: Sm120CompiledKernel | None
    nvfp4_sparse_attn_i8: Sm120CompiledKernel | None
    sparse_attn_bf16: Sm120CompiledKernel | None
    audit_entries: tuple[dict[str, Any], ...]


@dataclass
class _ExpertStageBuffers:
    """Stacked native MXFP4 weights for all 128 routed experts of one DSpark MTP stage.

    Stored either directly on GPU (``ram_offload=False``) or in pinned host DDR5
    (``ram_offload=True``) with double-buffered async H2D staging slots.
    """

    ram_offload: bool
    w1_w: torch.Tensor  # [128, 2304, 2560] uint8 (2x e2m1)
    w1_s: torch.Tensor  # [128, 2304, 160] uint8 (ue8m0)
    w2_w: torch.Tensor  # [128, 5120, 1152] uint8 (2x e2m1)
    w2_s: torch.Tensor  # [128, 5120, 72] uint8 (ue8m0)
    w3_w: torch.Tensor  # [128, 2304, 2560] uint8 (2x e2m1)
    w3_s: torch.Tensor  # [128, 2304, 160] uint8 (ue8m0)

    @property
    def nbytes(self) -> int:
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (self.w1_w, self.w1_s, self.w2_w, self.w2_s, self.w3_w, self.w3_s)
        )


@dataclass
class _ExpertStagingSlot:
    w1_w: torch.Tensor
    w1_s: torch.Tensor
    w2_w: torch.Tensor
    w2_s: torch.Tensor
    w3_w: torch.Tensor
    w3_s: torch.Tensor
    h2d_done: torch.cuda.Event
    compute_done: torch.cuda.Event

    @property
    def nbytes(self) -> int:
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (self.w1_w, self.w1_s, self.w2_w, self.w2_s, self.w3_w, self.w3_s)
        )


@dataclass
class _DSparkStageWeights:
    stage_id: int
    # Norms (BF16)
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
    # MoE gate (F32), shared expert (native MXFP8 uint8), routed experts (native MXFP4 uint8)
    gate_w_f32: torch.Tensor  # [128, 5120] f32
    gate_bias_f32: torch.Tensor  # [128] f32
    shared_w1_w: torch.Tensor
    shared_w1_s: torch.Tensor
    shared_w2_w: torch.Tensor
    shared_w2_s: torch.Tensor
    shared_w3_w: torch.Tensor
    shared_w3_s: torch.Tensor
    routed_experts: _ExpertStageBuffers
    window_kv: _StageWindowKvCache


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
    """SM 120 zero-float-dequant DSpark speculative draft/verify engine for DeepSeek-V4.1-Flash-1214."""

    def __init__(
        self,
        *,
        cfg: DSparkConfig,
        device: torch.device,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        kernels: _DSparkKernelSuite,
        main_proj_w: torch.Tensor,
        main_proj_s: torch.Tensor,
        main_norm_w: torch.Tensor,
        stages: tuple[_DSparkStageWeights, ...],
        final_norm_w: torch.Tensor,
        markov_embed_w: torch.Tensor,
        markov_head_w_f32: torch.Tensor,
        confidence_proj_w_f32: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache_mode: KvCacheMode,
        ram_offload_mtp_experts: bool,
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
        self._kernels = kernels
        self.main_proj_w = main_proj_w
        self.main_proj_s = main_proj_s
        self.main_norm_w = main_norm_w
        self.stages = stages
        self.final_norm_w = final_norm_w
        self.markov_embed_w = markov_embed_w
        self.markov_head_w_f32 = markov_head_w_f32
        self.confidence_proj_w_f32 = confidence_proj_w_f32
        self.freqs_cis = freqs_cis
        self.kv_cache_mode: KvCacheMode = kv_cache_mode
        self.ram_offload_mtp_experts = bool(ram_offload_mtp_experts)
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

        self._h2d_stream: torch.cuda.Stream | None = None
        self._staging_slots: tuple[_ExpertStagingSlot, ...] = ()
        if self.ram_offload_mtp_experts:
            with torch.cuda.device(self.device):
                self._h2d_stream = torch.cuda.Stream(device=self.device)
                slots: list[_ExpertStagingSlot] = []
                for _ in range(2):
                    slots.append(
                        _ExpertStagingSlot(
                            w1_w=torch.empty((cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, device=self.device),
                            w1_s=torch.empty((cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, device=self.device),
                            w2_w=torch.empty((cfg.dim, cfg.moe_inter_dim // 2), dtype=torch.uint8, device=self.device),
                            w2_s=torch.empty((cfg.dim, cfg.moe_inter_dim // 32), dtype=torch.uint8, device=self.device),
                            w3_w=torch.empty((cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, device=self.device),
                            w3_s=torch.empty((cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, device=self.device),
                            h2d_done=torch.cuda.Event(),
                            compute_done=torch.cuda.Event(),
                        )
                    )
                self._staging_slots = tuple(slots)
                self.vram_bytes += sum(slot.nbytes for slot in self._staging_slots)

    def _next_seed(self) -> int:
        self._prng_state = (self._prng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self._prng_state

    @classmethod
    def _build_kernel_suite(
        cls,
        cfg: DSparkConfig,
        device: torch.device,
        kv_cache_mode: KvCacheMode,
        *,
        mxfp8_runner: Any = None,
        mxfp4_runner: Any = None,
        swar_ops: Any = None,
    ) -> _DSparkKernelSuite:
        dev_idx = int(device.index)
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

        with torch.cuda.device(device):
            mxfp8_i8_to_i8 = _get_or_compile(
                "dspark_mxfp8_i8_to_i8",
                _lookup_external_kernel(mxfp8_runner, "mxfp8_i8_to_i8")
                or _lookup_external_kernel(swar_ops, "mxfp8_i8_to_i8"),
                lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=1),
                is_i8_wire=True,
            )
            mxfp8_i8_to_bf16 = _get_or_compile(
                "dspark_mxfp8_i8_to_bf16",
                _lookup_external_kernel(mxfp8_runner, "mxfp8_i8_to_bf16")
                or _lookup_external_kernel(swar_ops, "mxfp8_i8_to_bf16"),
                lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="bf16", groups=1),
                is_i8_wire=False,
            )
            mxfp8_bf16_to_i8 = _get_or_compile(
                "dspark_mxfp8_bf16_to_i8",
                _lookup_external_kernel(mxfp8_runner, "mxfp8_bf16_to_i8")
                or _lookup_external_kernel(swar_ops, "mxfp8_bf16_to_i8"),
                lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="bf16", out_mode="i8", groups=1),
                is_i8_wire=True,
            )
            mxfp4_i8_to_i8 = _get_or_compile(
                "dspark_mxfp4_i8_to_i8",
                _lookup_external_kernel(mxfp4_runner, "mxfp4_i8_to_i8")
                or _lookup_external_kernel(swar_ops, "mxfp4_i8_to_i8"),
                lambda: emit_sm120_mxfp4_gemm_cuda(act_mode="i8", out_mode="i8", groups=1),
                is_i8_wire=True,
            )
            swar_rmsnorm_bf16_dim = _get_or_compile(
                "dspark_swar_rmsnorm_bf16_dim",
                _lookup_external_kernel(swar_ops, "swar_rmsnorm_bf16_dim"),
                lambda: emit_sm120_swar_i8_rmsnorm_wire_cuda(
                    dim=cfg.dim,
                    eps=cfg.norm_eps,
                    in_mode="bf16",
                    weight_mode="bf16",
                ),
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
                    hc_mult=cfg.hc_mult,
                    sinkhorn_iters=cfg.hc_sinkhorn_iters,
                    eps=cfg.hc_eps,
                ),
                is_i8_wire=False,
                strict_audit=False,
            )

            mxfp8_wo_a_i8_to_i8: Sm120CompiledKernel | None = None
            mxfp8_wo_a_bf16_to_i8: Sm120CompiledKernel | None = None
            kv_quant_nvfp4: Sm120CompiledKernel | None = None
            nvfp4_sparse_attn_i8: Sm120CompiledKernel | None = None
            sparse_attn_bf16: Sm120CompiledKernel | None = None

            if kv_cache_mode == "nvfp4":
                kv_quant_nvfp4 = _get_or_compile(
                    "dspark_kv_quant_nvfp4",
                    _lookup_external_kernel(swar_ops, "kv_quant_nvfp4"),
                    lambda: emit_sm120_kv_quant_nvfp4_cuda(head_dim=cfg.head_dim),
                    is_i8_wire=True,
                )
                nvfp4_sparse_attn_i8 = _get_or_compile(
                    "dspark_nvfp4_sparse_attn_i8",
                    _lookup_external_kernel(swar_ops, "nvfp4_sparse_attn_i8", "nvfp4_sparse_attn"),
                    lambda: emit_sm120_nvfp4_sparse_attn_cuda(head_dim=cfg.head_dim, out_mode="i8"),
                    is_i8_wire=True,
                )
                mxfp8_wo_a_i8_to_i8 = _get_or_compile(
                    "dspark_mxfp8_wo_a_i8_to_i8",
                    _lookup_external_kernel(mxfp8_runner, "mxfp8_wo_a_i8_to_i8")
                    or _lookup_external_kernel(swar_ops, "mxfp8_wo_a_i8_to_i8"),
                    lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="i8", out_mode="i8", groups=cfg.o_groups),
                    is_i8_wire=True,
                )
            elif kv_cache_mode == "bf16":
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
                    lambda: emit_sm120_mxfp8_gemm_cuda(act_mode="bf16", out_mode="i8", groups=cfg.o_groups),
                    is_i8_wire=True,
                )
            else:
                raise ValueError(f"Unsupported kv_cache_mode={kv_cache_mode!r}; expected 'nvfp4' or 'bf16'")

        return _DSparkKernelSuite(
            device=device,
            workspace=workspace,
            mxfp8_i8_to_i8=mxfp8_i8_to_i8,
            mxfp8_i8_to_bf16=mxfp8_i8_to_bf16,
            mxfp8_bf16_to_i8=mxfp8_bf16_to_i8,
            mxfp8_wo_a_i8_to_i8=mxfp8_wo_a_i8_to_i8,
            mxfp8_wo_a_bf16_to_i8=mxfp8_wo_a_bf16_to_i8,
            mxfp4_i8_to_i8=mxfp4_i8_to_i8,
            swar_rmsnorm_bf16_dim=swar_rmsnorm_bf16_dim,
            swar_rmsnorm_i8_dim=swar_rmsnorm_i8_dim,
            swar_rmsnorm_i8_q=swar_rmsnorm_i8_q,
            swar_swiglu=swar_swiglu,
            swar_weighted_sum_k_bf16=swar_weighted_sum_k_bf16,
            swar_gumbel_max=swar_gumbel_max,
            hc_sinkhorn=hc_sinkhorn,
            kv_quant_nvfp4=kv_quant_nvfp4,
            nvfp4_sparse_attn_i8=nvfp4_sparse_attn_i8,
            sparse_attn_bf16=sparse_attn_bf16,
            audit_entries=tuple(audit_entries),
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
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        device: int | str | torch.device,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        mxfp8_runner: Any = None,
        mxfp4_runner: Any = None,
        swar_ops: Any = None,
        kv_cache_mode: KvCacheMode = "nvfp4",
        ram_offload_mtp_experts: bool = False,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
    ) -> DSparkSpeculativeEngine:
        """Strictly load ``mtp.{0,1,2}.*`` directly via seek/read and compile audited SM 120 kernels."""
        dev = _require_sm120_device(device)
        if kv_cache_mode not in ("nvfp4", "bf16"):
            raise ValueError(f"Unsupported kv_cache_mode={kv_cache_mode!r}; expected 'nvfp4' or 'bf16'")
        if max_seq_len < 16 or max_batch_size < 1:
            raise ValueError(f"Invalid max_seq_len={max_seq_len} / max_batch_size={max_batch_size}")

        ckpt_dir = Path(checkpoint_dir)
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
        cfg = DSparkConfig.from_checkpoint(ckpt_dir)

        if tuple(embed_weight.shape) != (cfg.vocab_size, cfg.dim):
            raise ValueError(
                f"embed_weight shape mismatch: expected {(cfg.vocab_size, cfg.dim)}, got {tuple(embed_weight.shape)}"
            )
        if tuple(head_weight.shape) != (cfg.vocab_size, cfg.dim):
            raise ValueError(
                f"head_weight shape mismatch: expected {(cfg.vocab_size, cfg.dim)}, got {tuple(head_weight.shape)}"
            )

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
        with allow_compiler_frontend("deepseek_v41_dspark_init"):
            kernels = cls._build_kernel_suite(
                cfg,
                dev,
                kv_cache_mode,
                mxfp8_runner=mxfp8_runner,
                mxfp4_runner=mxfp4_runner,
                swar_ops=swar_ops,
            )

            # 1. Load all non-expert MTP tensors onto target SM 120 GPU.
            by_shard_ne: dict[str, list[str]] = {}
            for k in non_expert_keys:
                by_shard_ne.setdefault(weight_map[k], []).append(k)
            ne_gpu: dict[str, torch.Tensor] = {}
            vram_bytes = 0
            ram_bytes = 0
            with torch.cuda.device(dev):
                for shard_name in sorted(by_shard_ne):
                    shard_cpu, _ = _read_safetensors_subset_seek(ckpt_dir / shard_name, by_shard_ne[shard_name])
                    for k, t_cpu in shard_cpu.items():
                        t_gpu = t_cpu.to(device=dev).contiguous()
                        ne_gpu[k] = t_gpu
                    del shard_cpu

                def _pop_gpu(key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
                    nonlocal vram_bytes
                    t = ne_gpu.pop(key)
                    if dtype is not None and t.dtype != dtype:
                        t = t.to(dtype=dtype).contiguous()
                    else:
                        t = t.contiguous()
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
                markov_embed_w = _pop_gpu(f"{last_p}.markov_head.embed.weight", torch.bfloat16)
                markov_head_w_f32 = _pop_gpu(f"{last_p}.markov_head.head.weight", torch.float32)
                confidence_proj_w_f32 = _pop_gpu(f"{last_p}.confidence_head.proj.weight", torch.float32)

                # 2. Load each MTP stage's 128 native MXFP4 routed experts (stacked contiguous tensors).
                stages: list[_DSparkStageWeights] = []
                n_exp = cfg.dspark_n_routed_experts
                for s in range(cfg.n_mtp_layers):
                    p = f"mtp.{s}"
                    e_keys = per_stage_expert_keys[s]
                    by_shard_e: dict[str, list[str]] = {}
                    for k in e_keys:
                        by_shard_e.setdefault(weight_map[k], []).append(k)

                    if ram_offload_mtp_experts:
                        w1_w = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, pin_memory=True)
                        w1_s = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, pin_memory=True)
                        w2_w = torch.empty((n_exp, cfg.dim, cfg.moe_inter_dim // 2), dtype=torch.uint8, pin_memory=True)
                        w2_s = torch.empty((n_exp, cfg.dim, cfg.moe_inter_dim // 32), dtype=torch.uint8, pin_memory=True)
                        w3_w = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, pin_memory=True)
                        w3_s = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, pin_memory=True)
                    else:
                        w1_w = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, device=dev)
                        w1_s = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, device=dev)
                        w2_w = torch.empty((n_exp, cfg.dim, cfg.moe_inter_dim // 2), dtype=torch.uint8, device=dev)
                        w2_s = torch.empty((n_exp, cfg.dim, cfg.moe_inter_dim // 32), dtype=torch.uint8, device=dev)
                        w3_w = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 2), dtype=torch.uint8, device=dev)
                        w3_s = torch.empty((n_exp, cfg.moe_inter_dim, cfg.dim // 32), dtype=torch.uint8, device=dev)

                    loaded_e_count = 0
                    for shard_name in sorted(by_shard_e):
                        shard_cpu, _ = _read_safetensors_subset_seek(ckpt_dir / shard_name, by_shard_e[shard_name])
                        for k, t_cpu in shard_cpu.items():
                            parts = k.split(".")
                            eid = int(parts[4])
                            proj = parts[5]
                            kind = parts[6]
                            t_u8 = t_cpu.view(torch.uint8)
                            if proj == "w1":
                                target = w1_w if kind == "weight" else w1_s
                            elif proj == "w2":
                                target = w2_w if kind == "weight" else w2_s
                            elif proj == "w3":
                                target = w3_w if kind == "weight" else w3_s
                            else:
                                raise KeyError(f"Unexpected MTP expert key {k!r}")
                            if tuple(t_u8.shape) != tuple(target[eid].shape):
                                raise ValueError(
                                    f"Shape mismatch for {k!r}: got {tuple(t_u8.shape)}, "
                                    f"expected {tuple(target[eid].shape)}"
                                )
                            target[eid].copy_(t_u8, non_blocking=False)
                            loaded_e_count += 1
                        del shard_cpu

                    if loaded_e_count != len(e_keys):
                        raise RuntimeError(
                            f"Loaded {loaded_e_count} expert tensors for {p}, expected {len(e_keys)}"
                        )

                    exp_bufs = _ExpertStageBuffers(
                        ram_offload=bool(ram_offload_mtp_experts),
                        w1_w=w1_w,
                        w1_s=w1_s,
                        w2_w=w2_w,
                        w2_s=w2_s,
                        w3_w=w3_w,
                        w3_s=w3_s,
                    )
                    if ram_offload_mtp_experts:
                        ram_bytes += exp_bufs.nbytes
                    else:
                        vram_bytes += exp_bufs.nbytes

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
                        head_dim=cfg.head_dim,
                        device=dev,
                    )
                    vram_bytes += window_kv.nbytes

                    stages.append(
                        _DSparkStageWeights(
                            stage_id=s,
                            attn_norm_w=_pop_gpu(f"{p}.attn_norm.weight", torch.bfloat16),
                            ffn_norm_w=_pop_gpu(f"{p}.ffn_norm.weight", torch.bfloat16),
                            q_norm_w=_pop_gpu(f"{p}.attn.q_norm.weight", torch.bfloat16),
                            kv_norm_w=_pop_gpu(f"{p}.attn.kv_norm.weight", torch.bfloat16),
                            hc_attn_fn=_pop_gpu(f"{p}.hc_attn_fn", torch.float32),
                            hc_attn_base=_pop_gpu(f"{p}.hc_attn_base", torch.float32),
                            hc_attn_scale=_pop_gpu(f"{p}.hc_attn_scale", torch.float32),
                            hc_ffn_fn=_pop_gpu(f"{p}.hc_ffn_fn", torch.float32),
                            hc_ffn_base=_pop_gpu(f"{p}.hc_ffn_base", torch.float32),
                            hc_ffn_scale=_pop_gpu(f"{p}.hc_ffn_scale", torch.float32),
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
                            gate_w_f32=_pop_gpu(f"{p}.ffn.gate.weight", torch.float32),
                            gate_bias_f32=_pop_gpu(f"{p}.ffn.gate.bias", torch.float32),
                            shared_w1_w=_pop_u8(f"{p}.ffn.shared_experts.w1.weight"),
                            shared_w1_s=_pop_u8(f"{p}.ffn.shared_experts.w1.scale"),
                            shared_w2_w=_pop_u8(f"{p}.ffn.shared_experts.w2.weight"),
                            shared_w2_s=_pop_u8(f"{p}.ffn.shared_experts.w2.scale"),
                            shared_w3_w=_pop_u8(f"{p}.ffn.shared_experts.w3.weight"),
                            shared_w3_s=_pop_u8(f"{p}.ffn.shared_experts.w3.scale"),
                            routed_experts=exp_bufs,
                            window_kv=window_kv,
                        )
                    )

                if ne_gpu:
                    raise RuntimeError(f"Unconsumed DSpark non-expert tensors: {sorted(ne_gpu)[:8]}")

                freqs_cis = _precompute_dspark_freqs_cis(
                    cfg.rope_head_dim,
                    max_seq_len + cfg.dspark_block_size + 2,
                    cfg.rope_theta,
                    dev,
                )
                vram_bytes += int(freqs_cis.numel()) * int(freqs_cis.element_size())

        load_seconds = time.perf_counter() - t0
        return cls(
            cfg=cfg,
            device=dev,
            embed_weight=embed_weight,
            head_weight=head_weight,
            kernels=kernels,
            main_proj_w=main_proj_w,
            main_proj_s=main_proj_s,
            main_norm_w=main_norm_w,
            stages=tuple(stages),
            final_norm_w=final_norm_w,
            markov_embed_w=markov_embed_w,
            markov_head_w_f32=markov_head_w_f32,
            confidence_proj_w_f32=confidence_proj_w_f32,
            freqs_cis=freqs_cis,
            kv_cache_mode=kv_cache_mode,
            ram_offload_mtp_experts=ram_offload_mtp_experts,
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
            "ram_offload_mtp_experts": self.ram_offload_mtp_experts,
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "load_seconds": self.load_seconds,
            "kernels_audited": len(entries),
            "total_i2f_ptx": sum(int(e["i2f_ptx"]) for e in entries),
            "total_f2i_ptx": sum(int(e["f2i_ptx"]) for e in entries),
            "total_f32_to_bf16_on_i8_wire": sum(int(e["f32_to_bf16_on_i8_wire"]) for e in entries),
            "kernels": list(entries),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stages = ()
        self._staging_slots = ()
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels
        compiled = ks.mxfp8_i8_to_i8 if groups == 1 else ks.mxfp8_wo_a_i8_to_i8
        assert compiled is not None
        runner = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm
        return runner(
            compiled,
            act_mode="i8",
            out_mode="i8",
            a=a_i8,
            a_scale=a_sc,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=groups,
            prng_seed=self._next_seed(),
            workspace=ks.workspace,
        )

    def _mxfp8_i8_to_bf16(
        self,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
    ) -> torch.Tensor:
        ks = self._kernels
        runner = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm
        return runner(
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

    def _mxfp8_bf16_to_i8(
        self,
        a_bf16: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
        *,
        groups: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels
        compiled = ks.mxfp8_bf16_to_i8 if groups == 1 else ks.mxfp8_wo_a_bf16_to_i8
        assert compiled is not None
        runner = self._ext_mxfp8_runner or run_sm120_mxfp8_gemm
        return runner(
            compiled,
            act_mode="bf16",
            out_mode="i8",
            a=a_bf16,
            w_fp8=w_u8,
            w_scale=s_u8,
            groups=groups,
            prng_seed=self._next_seed(),
            workspace=ks.workspace,
        )

    def _mxfp4_i8_to_i8(
        self,
        a_i8: torch.Tensor,
        a_sc: torch.Tensor,
        w_u8: torch.Tensor,
        s_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ks = self._kernels
        runner = self._ext_mxfp4_runner or run_sm120_mxfp4_gemm
        return runner(
            ks.mxfp4_i8_to_i8,
            act_mode="i8",
            out_mode="i8",
            a=a_i8,
            a_scale=a_sc,
            w_fp4=w_u8,
            w_scale=s_u8,
            groups=1,
            prng_seed=self._next_seed(),
            workspace=ks.workspace,
        )

    def _swar_rmsnorm_bf16_to_i8(
        self,
        x_bf16: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = x_bf16.contiguous().view(-1, self.cfg.dim)
        rows = int(x_2d.size(0))
        out_q = torch.empty((rows, self.cfg.dim), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        if rows == 0:
            return out_q, out_sc
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.swar_rmsnorm_bf16_dim.launch(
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

    def _swar_rmsnorm_i8_dim(
        self,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        weight_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
                self._next_seed(),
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
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return out_q, out_sc

    def _swar_swiglu_i8(
        self,
        gate_q: torch.Tensor,
        gate_sc: torch.Tensor,
        up_q: torch.Tensor,
        up_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, dim = int(gate_q.size(0)), int(gate_q.size(1))
        out_q = torch.empty((rows, dim), dtype=torch.int8, device=self.device)
        out_sc = torch.empty((rows,), dtype=torch.float32, device=self.device)
        if rows == 0:
            return out_q, out_sc
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.swar_swiglu.launch(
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

    def _swar_weighted_sum_k_bf16(
        self,
        x_q: torch.Tensor,
        x_sc: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        rows, k_active, dim = int(x_q.size(0)), int(x_q.size(1)), int(x_q.size(2))
        out_bf16 = torch.empty((rows, dim), dtype=torch.bfloat16, device=self.device)
        if rows == 0:
            return out_bf16
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.swar_weighted_sum_k_bf16.launch(
            (rows, 1, 1),
            [
                x_q.data_ptr(),
                x_sc.data_ptr(),
                weights.data_ptr(),
                out_bf16.data_ptr(),
                rows,
                k_active,
                dim,
            ],
            stream=stream_ptr,
        )
        return out_bf16

    def _kv_quant_nvfp4(self, kv_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._kernels.kv_quant_nvfp4 is not None
        bsz, seqlen, d_dim = int(kv_bf16.size(0)), int(kv_bf16.size(1)), int(kv_bf16.size(2))
        rows = bsz * seqlen
        kv_2d = kv_bf16.contiguous().view(rows, d_dim)
        fp4 = torch.empty((bsz, seqlen, d_dim // 2), dtype=torch.uint8, device=self.device)
        sf = torch.empty((bsz, seqlen, d_dim // 16), dtype=torch.uint8, device=self.device)
        gscale = torch.empty((bsz, seqlen), dtype=torch.float32, device=self.device)
        if rows == 0:
            return fp4, sf, gscale
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.kv_quant_nvfp4.launch(
            (rows, 1, 1),
            [
                kv_2d.data_ptr(),
                fp4.data_ptr(),
                sf.data_ptr(),
                gscale.data_ptr(),
                rows,
            ],
            stream=stream_ptr,
        )
        return fp4, sf, gscale

    def _nvfp4_sparse_attn_i8(
        self,
        q: torch.Tensor,
        kv_fp4: torch.Tensor,
        kv_sf: torch.Tensor,
        kv_gscale: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        freqs_cis: torch.Tensor,
        softmax_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._kernels.nvfp4_sparse_attn_i8 is not None
        q_c = q.contiguous()
        fp4_c = kv_fp4.contiguous()
        sf_c = kv_sf.contiguous()
        gs_c = kv_gscale.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        bsz, m_len, n_heads, d_dim = int(q_c.size(0)), int(q_c.size(1)), int(q_c.size(2)), int(q_c.size(3))
        rope_f32 = torch.view_as_real(freqs_cis).reshape(m_len, self.cfg.rope_head_dim).contiguous()
        n_kv = int(fp4_c.size(1))
        topk = int(idx_c.size(-1))
        tok_rows = bsz * m_len
        o_i8 = torch.empty((bsz, m_len, n_heads, d_dim), dtype=torch.int8, device=self.device)
        o_sc = torch.empty((tok_rows,), dtype=torch.float32, device=self.device)
        tmp_f32_ptr, tmp_amax_ptr, tmp_done_ptr = self._kernels.workspace.ensure(
            tok_rows, n_heads * d_dim, tok_rows
        )
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.nvfp4_sparse_attn_i8.launch(
            (n_heads, m_len, bsz),
            [
                q_c.data_ptr(),
                fp4_c.data_ptr(),
                sf_c.data_ptr(),
                gs_c.data_ptr(),
                sink_c.data_ptr(),
                idx_c.data_ptr(),
                rope_f32.data_ptr(),
                o_i8.data_ptr(),
                o_sc.data_ptr(),
                tmp_f32_ptr,
                tmp_amax_ptr,
                tmp_done_ptr,
                bsz,
                m_len,
                n_heads,
                n_kv,
                topk,
                int(self.cfg.rope_head_dim),
                float(softmax_scale),
                self._next_seed(),
            ],
            stream=stream_ptr,
        )
        return o_i8, o_sc

    def _sparse_attn_bf16(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        assert self._kernels.sparse_attn_bf16 is not None
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        bsz, m_len, n_heads, _ = int(q_c.size(0)), int(q_c.size(1)), int(q_c.size(2)), int(q_c.size(3))
        n_kv = int(kv_c.size(1))
        topk = int(idx_c.size(-1))
        out = torch.empty_like(q_c)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.sparse_attn_bf16.launch(
            (n_heads, m_len, bsz),
            [
                q_c.data_ptr(),
                kv_c.data_ptr(),
                sink_c.data_ptr(),
                idx_c.data_ptr(),
                out.data_ptr(),
                bsz,
                m_len,
                n_heads,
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
        pre = torch.empty((bsz, seqlen, hc_mult), dtype=torch.float32, device=self.device)
        post = torch.empty((bsz, seqlen, hc_mult), dtype=torch.float32, device=self.device)
        comb = torch.empty((bsz, seqlen, hc_mult, hc_mult), dtype=torch.float32, device=self.device)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels.hc_sinkhorn.launch(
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
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    # ------------------------------------------------------------------
    # Exact DSpark forward primitives
    # ------------------------------------------------------------------

    def _project_main_hidden(self, main_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        expected_in = self.cfg.dim * len(self.cfg.dspark_target_layer_ids)
        if main_hidden.ndim != 3 or int(main_hidden.size(-1)) != expected_in:
            raise ValueError(
                f"Expected main_hidden shape [B, L, {expected_in}], got {tuple(main_hidden.shape)}"
            )
        bsz, seqlen = int(main_hidden.size(0)), int(main_hidden.size(1))
        if bsz > self.max_batch_size:
            raise ValueError(f"Batch size {bsz} exceeds max_batch_size={self.max_batch_size}")
        mh = main_hidden
        if mh.device != self.device or mh.dtype != torch.bfloat16:
            mh = mh.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
        mh_2d = mh.contiguous().view(bsz * seqlen, expected_in)
        mp_i8, mp_sc = self._mxfp8_bf16_to_i8(mh_2d, self.main_proj_w, self.main_proj_s, groups=1)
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
        if start_pos + seqlen > int(self.freqs_cis.size(0)):
            raise ValueError(
                f"DSpark KV position {start_pos + seqlen} exceeds precomputed freqs_cis length {int(self.freqs_cis.size(0))}"
            )
        rd = self.cfg.rope_head_dim
        main_freqs = self.freqs_cis[start_pos : start_pos + seqlen]
        kv_pre = self._mxfp8_i8_to_bf16(main_x_i8, main_x_sc, stage.wkv_w, stage.wkv_s).view(
            bsz, seqlen, self.cfg.head_dim
        )
        main_kv = _rms_norm(kv_pre, stage.kv_norm_w, self.cfg.norm_eps)
        _apply_rotary_emb(main_kv[..., -rd:], main_freqs)
        if self.kv_cache_mode == "nvfp4":
            fp4, sf, gscale = self._kv_quant_nvfp4(main_kv)
            stage.window_kv.write_nvfp4(fp4, sf, gscale, start_pos)
        else:
            stage.window_kv.write_bf16(main_kv, start_pos)

    @torch.inference_mode()
    def seed_prefill(self, main_hidden: torch.Tensor) -> None:
        """Seed ``mtp.{0,1,2}`` sliding-window KV caches from prefill ``main_hidden`` (``start_pos=0``)."""
        if main_hidden.ndim != 3:
            raise ValueError(f"Expected 3D main_hidden [B, S, D*3], got {tuple(main_hidden.shape)}")
        if int(main_hidden.size(1)) == 0:
            return
        with allow_compiler_frontend("deepseek_v41_dspark_seed_prefill"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, seqlen = self._project_main_hidden(main_hidden)
            for stage in self.stages:
                self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, seqlen, start_pos=0)

    @torch.inference_mode()
    def advance_kv_cache(self, main_hidden_accepted: torch.Tensor, start_pos: int) -> None:
        """Synchronize ``mtp.{0,1,2}`` window KV caches across multi-token accepted verify steps."""
        if main_hidden_accepted.ndim != 3:
            raise ValueError(f"Expected 3D main_hidden_accepted [B, L, D*3], got {tuple(main_hidden_accepted.shape)}")
        if int(main_hidden_accepted.size(1)) == 0:
            return
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        with allow_compiler_frontend("deepseek_v41_dspark_advance_kv"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, seqlen = self._project_main_hidden(main_hidden_accepted)
            for stage in self.stages:
                self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, seqlen, start_pos=start_pos)

    def _run_stage_attention(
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
    ) -> torch.Tensor:
        cfg = self.cfg
        rd = cfg.rope_head_dim
        win = cfg.window_size
        m_tok = bsz * block_size

        # 1. Write main_x KV at [start_pos .. start_pos + main_seqlen - 1].
        self._write_stage_main_kv(stage, main_x_i8, main_x_sc, bsz, main_seqlen, start_pos=start_pos)

        # 2. Draft Q and self-KV at [start_pos + main_seqlen .. start_pos + main_seqlen + block_size - 1].
        draft_pos_start = start_pos + main_seqlen
        if draft_pos_start + block_size > int(self.freqs_cis.size(0)):
            raise ValueError(
                f"DSpark draft positions {draft_pos_start + block_size} exceed freqs_cis length {int(self.freqs_cis.size(0))}"
            )
        freqs_cis = self.freqs_cis[draft_pos_start : draft_pos_start + block_size]

        qr_pre_i8, qr_pre_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.wq_a_w, stage.wq_a_s)
        qr_i8, qr_sc = self._swar_rmsnorm_i8_q(qr_pre_i8, qr_pre_sc, stage.q_norm_w)
        q = self._mxfp8_i8_to_bf16(qr_i8, qr_sc, stage.wq_b_w, stage.wq_b_s).view(
            bsz, block_size, cfg.n_heads, cfg.head_dim
        )
        _apply_rotary_emb(q[..., -rd:], freqs_cis)

        self_kv_pre = self._mxfp8_i8_to_bf16(x_i8, x_sc, stage.wkv_w, stage.wkv_s).view(
            bsz, block_size, cfg.head_dim
        )
        self_kv = _rms_norm(self_kv_pre, stage.kv_norm_w, cfg.norm_eps)
        _apply_rotary_emb(self_kv[..., -rd:], freqs_cis)

        last_main_pos = start_pos + main_seqlen - 1
        topk_idxs = get_dspark_topk_idxs(win, bsz, block_size, last_main_pos, self.device)

        if self.kv_cache_mode == "nvfp4":
            assert stage.window_kv.fp4 is not None and stage.window_kv.sf is not None and stage.window_kv.gscale is not None
            s_fp4, s_sf, s_gs = self._kv_quant_nvfp4(self_kv)
            kv_fp4 = torch.cat([stage.window_kv.fp4[:bsz], s_fp4], dim=1)
            kv_sf = torch.cat([stage.window_kv.sf[:bsz], s_sf], dim=1)
            kv_gs = torch.cat([stage.window_kv.gscale[:bsz], s_gs], dim=1)
            o_i8, o_sc = self._nvfp4_sparse_attn_i8(
                q,
                kv_fp4,
                kv_sf,
                kv_gs,
                stage.attn_sink,
                topk_idxs,
                freqs_cis,
                cfg.head_dim ** -0.5,
            )
            oa_i8, oa_sc = self._mxfp8_i8_to_i8(
                o_i8.view(m_tok, cfg.o_groups, -1),
                o_sc,
                stage.wo_a_w,
                stage.wo_a_s,
                groups=cfg.o_groups,
            )
        else:
            assert stage.window_kv.bf16 is not None
            kv_cat = torch.cat([stage.window_kv.bf16[:bsz], self_kv], dim=1)
            o = self._sparse_attn_bf16(q, kv_cat, stage.attn_sink, topk_idxs, cfg.head_dim ** -0.5)
            _apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)
            oa_i8, oa_sc = self._mxfp8_bf16_to_i8(
                o.contiguous().view(m_tok, cfg.o_groups, -1),
                stage.wo_a_w,
                stage.wo_a_s,
                groups=cfg.o_groups,
            )

        out_2d = self._mxfp8_i8_to_bf16(oa_i8, oa_sc, stage.wo_b_w, stage.wo_b_s)
        return out_2d.view(bsz, block_size, cfg.dim)

    def _run_stage_shared_expert_i8(
        self,
        stage: _DSparkStageWeights,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_q, gate_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.shared_w1_w, stage.shared_w1_s)
        up_q, up_sc = self._mxfp8_i8_to_i8(x_i8, x_sc, stage.shared_w3_w, stage.shared_w3_s)
        mid_q, mid_sc = self._swar_swiglu_i8(gate_q, gate_sc, up_q, up_sc)
        return self._mxfp8_i8_to_i8(mid_q, mid_sc, stage.shared_w2_w, stage.shared_w2_s)

    def _enqueue_expert_h2d(
        self,
        bufs: _ExpertStageBuffers,
        eid: int,
        slot: _ExpertStagingSlot,
    ) -> None:
        assert self._h2d_stream is not None
        with torch.cuda.stream(self._h2d_stream):
            slot.w1_w.copy_(bufs.w1_w[eid], non_blocking=True)
            slot.w1_s.copy_(bufs.w1_s[eid], non_blocking=True)
            slot.w2_w.copy_(bufs.w2_w[eid], non_blocking=True)
            slot.w2_s.copy_(bufs.w2_s[eid], non_blocking=True)
            slot.w3_w.copy_(bufs.w3_w[eid], non_blocking=True)
            slot.w3_s.copy_(bufs.w3_s[eid], non_blocking=True)
            slot.h2d_done.record(self._h2d_stream)

    def _run_stage_moe(
        self,
        stage: _DSparkStageWeights,
        x_i8: torch.Tensor,
        x_sc: torch.Tensor,
        x_pre_bf16: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        shape = x_pre_bf16.size()
        m_tok = int(x_i8.size(0))
        top_k = cfg.dspark_num_experts_per_tok
        n_routed = cfg.dspark_n_routed_experts

        # Exact FP32 router gate matching model.py:Gate.forward
        gate_in = _rms_norm(x_pre_bf16, stage.ffn_norm_w, cfg.norm_eps).view(m_tok, cfg.dim).float()
        logits = F.linear(gate_in, stage.gate_w_f32)
        if cfg.score_func == "softmax":
            scores = logits.softmax(dim=-1)
        elif cfg.score_func == "sigmoid":
            scores = logits.sigmoid()
        elif cfg.score_func == "sqrtsoftplus":
            scores = F.softplus(logits).sqrt()
        else:
            raise ValueError(f"Unsupported DSpark MoE scoring_func={cfg.score_func!r}")
        indices = (scores + stage.gate_bias_f32).topk(top_k, dim=-1)[1]
        weights = scores.gather(1, indices)
        if cfg.norm_topk_prob and top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = (weights * cfg.route_scale).contiguous()

        k_tot = top_k + 1
        moe_out_q = torch.zeros((m_tok, k_tot, cfg.dim), dtype=torch.int8, device=self.device)
        moe_out_sc = torch.zeros((m_tok, k_tot), dtype=torch.float32, device=self.device)
        moe_w = torch.empty((m_tok, k_tot), dtype=torch.float32, device=self.device)
        moe_w[:, :top_k] = weights
        moe_w[:, top_k] = 1.0

        counts = torch.bincount(indices.flatten(), minlength=n_routed).tolist()
        active_eids = [eid for eid, cnt in enumerate(counts) if cnt > 0]
        bufs = stage.routed_experts

        if active_eids:
            if not bufs.ram_offload:
                for eid in active_eids:
                    tok_idx, top_slot = torch.where(indices == eid)
                    x_e_i8 = x_i8[tok_idx].contiguous()
                    x_e_sc = x_sc[tok_idx].contiguous()
                    gate_q, gate_sc = self._mxfp4_i8_to_i8(x_e_i8, x_e_sc, bufs.w1_w[eid], bufs.w1_s[eid])
                    up_q, up_sc = self._mxfp4_i8_to_i8(x_e_i8, x_e_sc, bufs.w3_w[eid], bufs.w3_s[eid])
                    mid_q, mid_sc = self._swar_swiglu_i8(gate_q, gate_sc, up_q, up_sc)
                    out_q, out_sc = self._mxfp4_i8_to_i8(mid_q, mid_sc, bufs.w2_w[eid], bufs.w2_s[eid])
                    moe_out_q[tok_idx, top_slot] = out_q
                    moe_out_sc[tok_idx, top_slot] = out_sc
            else:
                assert self._h2d_stream is not None and len(self._staging_slots) == 2
                compute_stream = torch.cuda.current_stream(self.device)
                # Double-buffered async H2D prefetch overlapped with SM 120 MXFP4 TC GEMM compute.
                self._h2d_stream.wait_stream(compute_stream)
                self._enqueue_expert_h2d(bufs, active_eids[0], self._staging_slots[0])
                for idx_pos, eid in enumerate(active_eids):
                    cur_slot = self._staging_slots[idx_pos & 1]
                    if idx_pos + 1 < len(active_eids):
                        nxt_slot = self._staging_slots[(idx_pos + 1) & 1]
                        if idx_pos >= 1:
                            self._h2d_stream.wait_event(nxt_slot.compute_done)
                        self._enqueue_expert_h2d(bufs, active_eids[idx_pos + 1], nxt_slot)
                    compute_stream.wait_event(cur_slot.h2d_done)
                    tok_idx, top_slot = torch.where(indices == eid)
                    x_e_i8 = x_i8[tok_idx].contiguous()
                    x_e_sc = x_sc[tok_idx].contiguous()
                    gate_q, gate_sc = self._mxfp4_i8_to_i8(x_e_i8, x_e_sc, cur_slot.w1_w, cur_slot.w1_s)
                    up_q, up_sc = self._mxfp4_i8_to_i8(x_e_i8, x_e_sc, cur_slot.w3_w, cur_slot.w3_s)
                    mid_q, mid_sc = self._swar_swiglu_i8(gate_q, gate_sc, up_q, up_sc)
                    out_q, out_sc = self._mxfp4_i8_to_i8(mid_q, mid_sc, cur_slot.w2_w, cur_slot.w2_s)
                    cur_slot.compute_done.record(compute_stream)
                    moe_out_q[tok_idx, top_slot] = out_q
                    moe_out_sc[tok_idx, top_slot] = out_sc

        sh_q, sh_sc = self._run_stage_shared_expert_i8(stage, x_i8, x_sc)
        moe_out_q[:, top_k] = sh_q
        moe_out_sc[:, top_k] = sh_sc

        y_bf16 = self._swar_weighted_sum_k_bf16(moe_out_q, moe_out_sc, moe_w)
        return y_bf16.view(shape)

    def _compute_head_logits_fp32(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Exact FP32 logits matching ``ParallelHead`` using shared ``head_weight`` (zero duplication)."""
        bsz, seqlen, dim = int(x_norm.size(0)), int(x_norm.size(1)), int(x_norm.size(2))
        hw = self.head_weight
        hw_dev = hw.device
        x_f32 = x_norm.reshape(bsz * seqlen, dim).to(device=hw_dev, dtype=torch.float32)
        vocab_size = int(hw.size(0))
        out = torch.empty((bsz * seqlen, vocab_size), device=hw_dev, dtype=torch.float32)
        with torch.cuda.device(hw_dev):
            for v0 in range(0, vocab_size, HEAD_LOGITS_VOCAB_CHUNK):
                v1 = min(vocab_size, v0 + HEAD_LOGITS_VOCAB_CHUNK)
                w_slice = hw[v0:v1]
                out[:, v0:v1] = F.linear(x_f32, w_slice if w_slice.dtype == torch.float32 else w_slice.float())
        if hw_dev != self.device:
            out = out.to(device=self.device, non_blocking=True)
        return out.view(bsz, seqlen, vocab_size)

    def _sample_draft_token(self, logits_2d: torch.Tensor, temperature: float) -> torch.Tensor:
        """Greedy argmax for temperature == 0.0; exact Gumbel-max matching ``model.py:sample`` for T > 0."""
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if temperature == 0.0:
            return logits_2d.argmax(dim=-1)
        scaled = logits_2d / max(temperature, 1e-5)
        probs = torch.softmax(scaled, dim=-1, dtype=torch.float32)
        return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)

    @torch.inference_mode()
    def draft_step(
        self,
        main_hidden_step: torch.Tensor,
        last_token_id: int | torch.Tensor,
        start_pos: int,
        *,
        temperature: float = 0.0,
        confidence_threshold: float | None = None,
    ) -> DSparkDraftResult:
        """Run 3-stage DSpark MTP + 5-step sequential MarkovHead + ConfidenceHead.

        Args:
            main_hidden_step: ``[B, L, 15360]`` main hidden state(s) at positions
                ``[start_pos .. start_pos + L - 1]`` (typically ``L=1`` at ``cur_pos - 1``).
            last_token_id: ``int`` or ``[B]`` tensor of the last accepted token at ``start_pos + L``.
            start_pos: Position of ``main_hidden_step[:, 0]`` (``>= 0``).
            temperature: ``0.0`` for greedy draft, ``> 0.0`` for Gumbel-max stochastic draft.
            confidence_threshold: Optional probability threshold in ``(0, 1]`` applied to
                ``sigmoid(confidence)`` to truncate low-confidence tail draft tokens.
        """
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")

        cfg = self.cfg
        block_size = cfg.dspark_block_size
        t0 = time.perf_counter()

        with allow_compiler_frontend("deepseek_v41_dspark_draft"), torch.cuda.device(self.device):
            main_x_i8, main_x_sc, bsz, main_seqlen = self._project_main_hidden(main_hidden_step)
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

            # Construct [last_token_id, 128799, 128799, 128799, 128799] and look up shared embed_weight.
            draft_input_ids = torch.full(
                (bsz, block_size),
                cfg.dspark_noise_token_id,
                dtype=torch.long,
                device=self.device,
            )
            draft_input_ids[:, 0] = last_ids
            emb_dev = self.embed_weight.device
            x_emb = F.embedding(draft_input_ids.to(device=emb_dev), self.embed_weight)
            if x_emb.device != self.device or x_emb.dtype != torch.bfloat16:
                x_emb = x_emb.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)

            h = x_emb.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1).contiguous()
            pre_mix = torch.zeros((bsz, block_size, cfg.hc_mult), dtype=torch.float32, device=self.device)
            pre_mix[:, :, 0] = 1.0

            # Run mtp.0 -> mtp.1 -> mtp.2 blocks.
            for stage in self.stages:
                residual = h
                attn_pre, attn_post, attn_comb = self._hc_mixes(
                    h, stage.hc_attn_fn, stage.hc_attn_scale, stage.hc_attn_base
                )
                x_pre = self._hc_pre(h, pre_mix)
                x_i8, x_sc = self._swar_rmsnorm_bf16_to_i8(x_pre, stage.attn_norm_w)
                x_attn = self._run_stage_attention(
                    stage,
                    x_i8,
                    x_sc,
                    bsz,
                    block_size,
                    main_x_i8,
                    main_x_sc,
                    main_seqlen,
                    start_pos,
                )
                h = self._hc_post(x_attn, residual, attn_post, attn_comb)

                residual = h
                ffn_pre, ffn_post, ffn_comb = self._hc_mixes(
                    h, stage.hc_ffn_fn, stage.hc_ffn_scale, stage.hc_ffn_base
                )
                x_pre = self._hc_pre(h, attn_pre)
                x_i8, x_sc = self._swar_rmsnorm_bf16_to_i8(x_pre, stage.ffn_norm_w)
                x_moe = self._run_stage_moe(stage, x_i8, x_sc, x_pre)
                h = self._hc_post(x_moe, residual, ffn_post, ffn_comb)
                pre_mix = ffn_pre

            # Final DSparkBlock.forward_head: hc_pre -> norm -> shared head -> 5-step Markov -> ConfidenceHead.
            x_head = self._hc_pre(h, pre_mix)
            x_norm = _rms_norm(x_head, self.final_norm_w, cfg.norm_eps)
            logits = self._compute_head_logits_fp32(x_norm)

            output_ids = torch.empty((bsz, block_size + 1), dtype=torch.long, device=self.device)
            output_ids[:, 0] = last_ids
            markov_embeds: list[torch.Tensor] = []
            for i in range(block_size):
                m_emb = F.embedding(output_ids[:, i], self.markov_embed_w)
                logits_bias = F.linear(m_emb.float(), self.markov_head_w_f32)
                logits[:, i].add_(logits_bias)
                markov_embeds.append(m_emb)
                output_ids[:, i + 1] = self._sample_draft_token(logits[:, i], temperature)

            markov_embed = torch.stack(markov_embeds, dim=1)
            confidence = F.linear(
                torch.cat([x_head, markov_embed], dim=-1).float(),
                self.confidence_proj_w_f32,
            ).squeeze(-1)

            k_draft = block_size
            if confidence_threshold is not None:
                thresh = float(confidence_threshold)
                if not (0.0 <= thresh <= 1.0):
                    raise ValueError(f"confidence_threshold must be in [0.0, 1.0], got {thresh}")
                conf_probs = torch.sigmoid(confidence)
                keep = (conf_probs >= thresh).all(dim=0).tolist()
                k_draft = 0
                for ok in keep:
                    if ok:
                        k_draft += 1
                    else:
                        break
                output_ids = output_ids[:, : k_draft + 1].contiguous()
                logits = logits[:, :k_draft, :].contiguous()

        draft_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.draft_ms_total += draft_ms
        return DSparkDraftResult(
            draft_token_ids=output_ids,
            draft_logits=logits,
            confidence=confidence,
            k_draft=k_draft,
            draft_ms=draft_ms,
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
        """Lossless speculative verification (exact greedy or rejection-sampled stochastic).

        Args:
            draft_token_ids: ``[B, K_draft + 1]`` where col 0 is ``last_token_id`` and
                cols ``1..K_draft`` are the drafted tokens (``K_draft >= 0``).
            main_logits: ``[B, K_draft + 1, vocab_size]`` logits produced by ONE main 40-layer
                forward pass over ``draft_token_ids``.
            draft_logits: ``[B, K_draft, vocab_size]`` draft logits (required iff ``temperature > 0``).
            temperature: ``0.0`` for exact greedy match; ``> 0.0`` for lossless rejection sampling.
        """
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
                target_tokens = main_logits.argmax(dim=-1)  # [B, K_draft + 1]
                for b in range(bsz):
                    m = 0
                    row_emit: list[int] = []
                    for i in range(k_draft):
                        d_tok = int(draft_ids[b, i + 1].item())
                        t_tok = int(target_tokens[b, i].item())
                        if t_tok == d_tok:
                            accepted_mask[b, i] = True
                            row_emit.append(d_tok)
                            m += 1
                        else:
                            row_emit.append(t_tok)
                            break
                    else:
                        row_emit.append(int(target_tokens[b, k_draft].item()))
                    accepted_counts[b] = m
                    emitted_per_batch.append(row_emit)
            else:
                if k_draft > 0 and draft_logits is None:
                    raise ValueError(
                        "Stochastic speculative verification (temperature > 0.0) requires draft_logits "
                        "for lossless rejection sampling."
                    )
                inv_t = 1.0 / max(temperature, 1e-5)
                p_target = torch.softmax(main_logits.float() * inv_t, dim=-1)
                p_draft = (
                    torch.softmax(draft_logits.to(device=dev, dtype=torch.float32) * inv_t, dim=-1)
                    if k_draft > 0 and draft_logits is not None
                    else None
                )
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

            # Rectangular emitted tensor (exact for B=1; min-length prefix for B>1).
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
    "get_dspark_topk_idxs",
]
