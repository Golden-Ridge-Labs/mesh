#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline <4-bit AOT checkpoint quantizer & SM 120 compiler CLI for DeepSeek-V4.1-Flash.

Runs FWHT64 + DiagFold + LDLQ + codec_optimizer.py DP bit allocation across all 40 layers
(20 encoder + 20 decoder), enforcing 8-16 bit sensitivity floors on MoE routers, mHC mixing
weights, Engram gates, Layer 0, and lm_head while compressing routed MoE experts to ~1.6-2.25 bpw.

Real checkpoint shard loading is strict (raises FileNotFoundError when shards are absent; zero
silent fallbacks). Synthetic 40-layer data generation must be requested explicitly via --synthetic.
Targets CUDA SM 120 exclusively.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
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
    ATOM_INT2,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    CodecExpr,
    DiagonalGauge,
    MixedRadixPack,
    OrthoWrap,
    RAD_FWHT64_BASIS,
    ScaleFmt,
    SparseOutlierSplit,
    StreamLutCode,
    TensorMoments,
)
from mesh_compiler.codec_optimizer import (
    DEFAULT_SENSITIVITY_FLOOR_ROLES,
    NetworkCodecPlan,
    QuantizedWeightArtifact,
    measure_2d_operand_moments,
    optimize_network_codecs,
    pack_weights_for_solved_graph,
    quantize_nvfp4_2d,
    quantize_weight_fwht_diag_ldlq,
)
from mesh_compiler.codec_types import ExecCodomain
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.hardware_model import NodeArch, RTX_5090_NODE
from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

DEFAULT_CHECKPOINT_DIR = Path.home() / "models" / "DeepSeek-V4.1-Flash-1017"

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
}


def require_live_sm120_cuda(device_index: int = 0) -> torch.device:
    """Strictly require live CUDA SM 120 silicon; never silently fall back to CPU or other GPUs."""
    if not torch.cuda.is_available():
        raise NotImplementedError(
            "TODO: DeepSeek-V4.1-Flash live execution targets CUDA SM 120 only; CUDA is unavailable on this host."
        )
    major, minor = torch.cuda.get_device_capability(device_index)
    if major < 12:
        raise NotImplementedError(
            f"TODO: DeepSeek-V4.1-Flash live execution targets CUDA SM 120 (cc >= 12.0); "
            f"found compute capability {major}.{minor}."
        )
    return torch.device("cuda", device_index)


def _read_safetensors_file(shard_path: Path, keys: set[str] | None = None) -> dict[str, torch.Tensor]:
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash safetensors shard: {shard_path}")
    out: dict[str, torch.Tensor] = {}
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
            if dt_tag not in _SAFETENSORS_DTYPE_MAP:
                raise NotImplementedError(f"TODO: Unsupported safetensors dtype {dt_tag!r} for tensor {name!r}")
            dt = _SAFETENSORS_DTYPE_MAP[dt_tag]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            fh.seek(data_base + start)
            buf = bytearray(fh.read(end - start))
            if len(buf) != (end - start):
                raise ValueError(f"Truncated tensor payload for {name!r} in {shard_path}")
            out[name] = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
    return out


def load_real_deepseek_checkpoint_strict(
    checkpoint_dir: str | Path,
    required_keys: Sequence[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Strictly load real DeepSeek-V4.1-Flash-1017 safetensors shards; zero silent fallbacks."""
    ckpt_path = Path(checkpoint_dir).expanduser()
    if not ckpt_path.is_dir():
        raise FileNotFoundError(
            f"Real DeepSeek-V4.1-Flash-1017 checkpoint directory not found: {ckpt_path}. "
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
    wanted = set(required_keys) if required_keys is not None else None
    loaded: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        wmap: Mapping[str, str] = idx_data.get("weight_map", {})
        if not wmap:
            raise ValueError(f"Empty weight_map in {index_path}")
        by_shard: dict[str, set[str]] = {}
        target_keys = wanted if wanted is not None else set(wmap.keys())
        missing_in_index = sorted(k for k in target_keys if k not in wmap)
        if missing_in_index:
            raise FileNotFoundError(
                f"Checkpoint index {index_path} is missing {len(missing_in_index)} required keys "
                f"(first 5: {missing_in_index[:5]})"
            )
        for k in target_keys:
            by_shard.setdefault(str(wmap[k]), set()).add(k)
        for shard_name, shard_keys in sorted(by_shard.items()):
            loaded.update(_read_safetensors_file(ckpt_path / shard_name, keys=shard_keys))
    else:
        for sf in shard_files:
            loaded.update(_read_safetensors_file(sf, keys=wanted))
    if wanted is not None:
        missing = sorted(k for k in wanted if k not in loaded)
        if missing:
            raise FileNotFoundError(
                f"Real checkpoint {ckpt_path} is missing {len(missing)} required tensors (first 5: {missing[:5]})"
            )
    return loaded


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


def generate_synthetic_deepseek_data(
    spec: DeepSeekV41FlashGraphSpec,
    *,
    seed: int = 1017,
    dtype: torch.dtype = torch.bfloat16,
    calib_samples: int = 64,
) -> SyntheticDeepSeekDataset:
    """Explicitly generate synthetic 40-layer DeepSeek-V4.1-Flash weights, Hessians, and NVFP4 KV pools."""
    with allow_compiler_frontend("deepseek_v41_flash.generate_synthetic_data"):
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        cfg = spec.config
        sd: dict[str, torch.Tensor] = {}
        act_rms_map: dict[str, torch.Tensor] = {}
        hess_map: dict[str, torch.Tensor] = {}

        # Cache shared per-K-width calibration activation RMS and block-64 Hessians for speed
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
        max_pages = (spec.max_seq_len + cfg.page_size - 1) // cfg.page_size
        num_pages = max(1, spec.batch * max_pages)
        eff_topk = min(spec.max_seq_len, cfg.csa2_topk)
        inputs: dict[str, torch.Tensor] = {}
        for s in range(cfg.mhc_streams):
            inputs[f"h_stream_{s}"] = (torch.randn((m_tok, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.25).to(dtype).contiguous()
        inputs["block_tables"] = torch.arange(num_pages, dtype=torch.int32).reshape(spec.batch, max_pages).contiguous()
        inputs["kv_seq_lens"] = torch.full((spec.batch,), spec.max_seq_len, dtype=torch.int32)
        inputs["ctx_idx"] = torch.arange(eff_topk, dtype=torch.int32).unsqueeze(0).expand(spec.batch, eff_topk).contiguous()
        inputs["ctx_valid"] = torch.ones((spec.batch, eff_topk), dtype=torch.uint8)

        used_pools = sorted(set(spec.kv_pool_map.values()))
        rows_per_pool = num_pages * cfg.num_kv_heads * cfg.page_size
        for p in used_pools:
            k_raw = torch.randn((rows_per_pool, cfg.d_k), generator=gen, dtype=torch.float32) * 0.25
            v_raw = torch.randn((rows_per_pool, cfg.d_v), generator=gen, dtype=torch.float32) * 0.25
            k_u8, k_sc, k_g = quantize_nvfp4_2d(k_raw)
            v_u8, v_sc, v_g = quantize_nvfp4_2d(v_raw)
            inputs[f"kv_pool_{p}_k"] = k_u8.reshape(num_pages, cfg.num_kv_heads, cfg.page_size, cfg.d_k // 2).contiguous()
            inputs[f"kv_pool_{p}_v"] = v_u8.reshape(num_pages, cfg.num_kv_heads, cfg.page_size, cfg.d_v // 2).contiguous()
            inputs[f"kv_pool_{p}_k_scale"] = k_sc.reshape(num_pages, cfg.num_kv_heads, cfg.page_size, cfg.d_k // 16).contiguous()
            inputs[f"kv_pool_{p}_v_scale"] = v_sc.reshape(num_pages, cfg.num_kv_heads, cfg.page_size, cfg.d_v // 16).contiguous()
            inputs[f"kv_pool_{p}_k_gscale"] = k_g.contiguous()
            inputs[f"kv_pool_{p}_v_gscale"] = v_g.contiguous()

        for l in cfg.engram_layers:
            ename = f"engram_l{l}_lookup"
            if ename in spec.input_names:
                inputs[ename] = (torch.randn((m_tok, cfg.engram_dim), generator=gen, dtype=torch.float32) * 0.25).to(dtype).contiguous()

        if spec.moe_mode == "grouped_indirect":
            for l in range(1, cfg.num_layers):
                tn = f"moe_l{l}_tile_tasks"
                if tn in spec.input_names:
                    tasks = torch.zeros((cfg.num_routed_experts * 4,), dtype=torch.int32)
                    for e in range(min(cfg.top_k, cfg.num_routed_experts)):
                        tasks[e * 4 + 0] = e
                        tasks[e * 4 + 1] = 0
                        tasks[e * 4 + 2] = min(4, m_tok)
                        tasks[e * 4 + 3] = 0
                    inputs[tn] = tasks
                    inputs[f"moe_l{l}_token_indices"] = torch.arange(m_tok * cfg.top_k, dtype=torch.int32) % max(1, m_tok)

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
    max_avg_bpe: float = 2.35,
    temperature: float = 0.7,
    weight_moments: Mapping[str, TensorMoments] | None = None,
    include_all_routed_experts_per_layer: bool = False,
) -> NetworkCodecPlan:
    """Run 40-layer DP bit allocation via ``codec_optimizer.py`` with strict sensitivity floors."""
    arch = require_sm120_node(node)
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
        max_avg_bpe=max_avg_bpe,
        max_total_bytes=float("inf"),
        temperature=temperature,
        cost_objective="total_bytes",
    )
    # Strictly verify every sensitivity floor and routed MoE <2.25 bpw target on the DP plan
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


def _default_packable_moe_codec(expr: CodecExpr) -> CodecExpr:
    """Select the exact SM 120 AOT-packable <2.25 bpw codec matching DP choice."""
    unw = expr.unwrap_transforms()
    if isinstance(unw.core, (MixedRadixPack, SparseOutlierSplit)):
        return expr
    if isinstance(unw.core, StreamLutCode):
        # Use dense 5-trit/byte ternary + FP8 sparse outlier split when rANS pair-state stream isn't compacted
        if unw.core.entropy_wrap in ("rans", "mealy_rans"):
            trit5 = MixedRadixPack(
                ATOM_INT2, row_pack=1, col_pack=5, base_a=1, base_w=3,
                q_a_max=1, q_w_max=1, hw_a_bits=8, hw_w_bits=8,
                carry_free_mma=False, scale_fmt=ScaleFmt.PER_ROW_FP32,
            )
            return OrthoWrap(RAD_FWHT64_BASIS, DiagonalGauge(SparseOutlierSplit(1, 64, ATOM_FP8_E4M3, trit5), alpha=0.5, folded_into_norm=True))
    return expr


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
    max_avg_bpe: float = 2.35,
    measure_moments: bool = False,
) -> DeepSeekAOTQuantResult:
    """Execute full 40-layer FWHT64 + DiagFold + LDLQ + DP bit allocation offline AOT quantizer."""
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
            return _default_packable_moe_codec(assign_by_name[ckpt_key])
        if role == "moe_expert":
            for suffix in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                if ckpt_key.endswith(suffix):
                    agg = f"layers.{layer_idx}.moe.experts.{suffix}"
                    if agg in assign_by_name:
                        return _default_packable_moe_codec(assign_by_name[agg])
            agg_g = f"layers.{layer_idx}.moe.experts.gate_proj.weight"
            if agg_g in assign_by_name:
                return _default_packable_moe_codec(assign_by_name[agg_g])
            raise KeyError(f"Missing DP codec assignment for routed MoE expert {ckpt_key!r}")
        if role in DEFAULT_SENSITIVITY_FLOOR_ROLES:
            fl = DEFAULT_SENSITIVITY_FLOOR_ROLES[role]
            return ATOM_WIRE_BF16 if fl >= 16.0 else OrthoWrap(RAD_FWHT64_BASIS, DiagonalGauge(ATOM_INT8, alpha=0.5, folded_into_norm=True))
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

        rs = role_stats.setdefault(role, {"count": 0, "elems": 0, "raw_bytes": 0, "packed_bytes": 0, "min_snr_db": math.inf, "snr_sum": 0.0})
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
        "model": "DeepSeek-V4.1-Flash-1017",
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash offline <4-bit AOT quantizer & SM 120 compiler")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR, help="Path to real DeepSeek-V4.1-Flash-1017 safetensors shards")
    p.add_argument("--synthetic", action="store_true", help="Explicitly generate 40-layer synthetic data (never a silent fallback)")
    p.add_argument("--plan-only-748b", action="store_true", help="Run full 748B 40-layer DP bit allocation plan without loading shards")
    p.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    p.add_argument("--moe-mode", choices=("explicit_active", "grouped_indirect"), default="explicit_active")
    p.add_argument("--dspark-topology", choices=("parallel", "causal", "block_recurrent"), default="block_recurrent")
    p.add_argument("--max-avg-bpe", type=float, default=2.35)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--q-len", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--compile-sm120", action="store_true", help="Compile declarative 40-layer graph through fx_lower -> SolvedTileGraph")
    p.add_argument("--run-sm120", action="store_true", help="Compile and execute live on SM 120 CUDA silicon via CompiledSM120MeshGraph")
    p.add_argument("--output-dir", type=Path, default=None, help="Optional directory to write AOT manifest & packed weights")
    p.add_argument("--seed", type=int, default=1017)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    node = require_sm120_node(RTX_5090_NODE)

    if args.plan_only_748b:
        cfg = DeepSeekV41FlashConfig.full_748b()
        plan = plan_deepseek_v41_flash_codecs(cfg, node=node, max_avg_bpe=args.max_avg_bpe)
        print(json.dumps({
            "mode": "plan_only_748b",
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
        )
        syn = generate_synthetic_deepseek_data(spec, seed=args.seed)
        state_dict = syn.state_dict
        act_rms_map = syn.act_rms_by_key
        hess_map = syn.hessian_64_by_key
        live_inputs = syn.inputs
    else:
        cfg = DeepSeekV41FlashConfig.full_748b()
        spec = build_deepseek_v41_flash_fx_graph(
            cfg,
            batch=args.batch,
            q_len=args.q_len,
            max_seq_len=args.max_seq_len,
            phase=args.phase,
            moe_mode=args.moe_mode,
            dspark_topology=args.dspark_topology,
        )
        # Strict real shard loading — raises FileNotFoundError immediately when absent
        state_dict = load_real_deepseek_checkpoint_strict(args.checkpoint_dir, required_keys=list(spec.weight_key_map.values()))
        act_rms_map = None
        hess_map = None
        live_inputs = None

    aot = quantize_deepseek_v41_flash_aot(
        spec,
        state_dict,
        node=node,
        act_rms_by_key=act_rms_map,
        hessian_64_by_key=hess_map,
        max_avg_bpe=args.max_avg_bpe,
    )
    report: dict[str, Any] = {
        "mode": "synthetic_40l" if args.synthetic else "real_checkpoint",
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
            if live_inputs is None:
                raise NotImplementedError("TODO: Live SM 120 execution requires explicit input tensors for real checkpoint mode.")
            with allow_compiler_frontend("deepseek_v41_flash.sm120_inputs"):
                gpu_inputs = {k: v.to(device=dev).contiguous() for k, v in live_inputs.items()}
                gpu_params = {k: v.to(device=dev).contiguous() for k, v in bundle.packed_tensors.items()}
            compiled = CompiledSM120MeshGraph(solved, node=node, param_tensors=gpu_params)
            try:
                out = compiled(*[gpu_inputs[nm] for nm in spec.input_names])
                logits = out[0] if isinstance(out, (tuple, list)) else out
                torch.cuda.synchronize(dev)
                report["sm120_live_executed"] = True
                report["logits_shape"] = list(logits.shape)
                report["logits_finite"] = bool(torch.isfinite(logits).all().item())
            finally:
                compiled.close()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
