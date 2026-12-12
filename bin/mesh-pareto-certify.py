#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fleet-wide Statistical Pareto-Frontier Certifier & Regression Ledger CLI.

Certifies the Mesh compiler across real silicon on all live hardware pools:
  - ctrl  : controller-mbp (Apple M5 Max, 1 rank)
  - tb5   : 5x TB5 Apple Silicon cluster (4x M5 Ultra + 1x M4 Pro, W in {1,2,4,5})
  - m6    : 12x M6 Mac Mini TB4 cluster (12x Apple M6, W in {1,2,4,6,12})
  - sm120 : 4x NVIDIA GeForce RTX 5090 across ws-1 (2 GPUs) & ws-2 (2 GPUs), W in {1,2,4}

Design principles (non-negotiable):
  - NO A/B dual-compiler harness: VCS holds every prior commit; each commit emits ONE
    immutable ParetoCertificate appended to etc/pareto-certificates/ledger.jsonl.
  - NO external performance oracles or brittle scalar asserts: measures real compiled
    execution over a mixture of reference programs + unseen random linear-algebraic DAGs
    (rolling bank + per-commit fresh bank), recording full (mean mu, k x k covariance Sigma).
  - Underusing hardware or shrinking TP domains below available cluster ranks is explicitly
    detected and flagged as a regression.
  - Zero numpy imports, zero /tmp paths, zero eager GPU PyTorch execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import statistics
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryFile
from typing import Any, Mapping, Sequence
from uuid import uuid4

_BIN_DIR = Path(__file__).resolve().parent
if str(_BIN_DIR) not in sys.path:
    sys.path.insert(0, str(_BIN_DIR))

from mesh_pareto_dist import DistMode, PoolKind, ProgramPorts, TopologyKind
from mesh_pareto_stats import (  # noqa: E402
    CERT_SCHEMA_VERSION,
    DEFAULT_AXES,
    KVectorMoments,
    ParetoCertificate,
    ProgramCertEntry,
    REALISTIC_SNR_AXES,
    REALISTIC_SNR_MIN_DB,
    SplitMix64,
    TRADEOFF_PROJECTIONS,
    append_certificate,
    compare_certificates,
    load_ledger,
    normalized_hypervolume_diff,
    pareto_frontier_indices,
)

DOMAIN_SPEC_VERSION = 12
DEFAULT_ROLLING_SEED = 0x20261208
DEFAULT_LEDGER_REL = Path("etc/pareto-certificates/ledger.jsonl")

# Fleet pool specifications: full hardware inventory (never shrink available_cluster_ranks)
@dataclass(frozen=True)
class PoolTarget:
    pool: PoolKind
    host_id: str
    ssh_host: str  # "local" for controller-mbp
    python_bin: str
    node_sku: str
    hw_model: str
    available_cluster_ranks: int
    tp_ladder: tuple[int, ...]
    link_transport: str
    link_bw_gbs: float
    link_lat_us: float
    inter_node_bw_gbs: float
    inter_node_lat_us: float
    gpus_per_host: int = 1


FLEET_TARGETS: tuple[PoolTarget, ...] = (
    PoolTarget(
        pool=PoolKind.CTRL,
        host_id="controller-mbp",
        ssh_host="local",
        python_bin="/Users/mdot/vllm/.venv/bin/python",
        node_sku="m5_max",
        hw_model="Mac17,6",
        available_cluster_ranks=1,
        tp_ladder=(1,),
        link_transport="local",
        link_bw_gbs=546.0,
        link_lat_us=0.5,
        inter_node_bw_gbs=546.0,
        inter_node_lat_us=0.5,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool=PoolKind.TB5,
        host_id="studio-1",
        ssh_host="mdots-Mac-Studio-ts",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="m5_ultra",
        hw_model="Mac17,15",
        available_cluster_ranks=5,
        tp_ladder=(1, 2, 4, 5),
        link_transport="tb5_rdma",
        link_bw_gbs=8.7,
        link_lat_us=3.0,
        inter_node_bw_gbs=8.7,
        inter_node_lat_us=3.0,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool=PoolKind.TB5,
        host_id="m4-mini",
        ssh_host="Ms-Mac-mini-ts",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="m4_pro",
        hw_model="Mac16,11",
        available_cluster_ranks=5,
        tp_ladder=(1, 2, 4, 5),
        link_transport="tb5_rdma",
        link_bw_gbs=8.7,
        link_lat_us=3.0,
        inter_node_bw_gbs=8.7,
        inter_node_lat_us=3.0,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool=PoolKind.M6,
        host_id="m6v1",
        ssh_host="m6v1",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="apple_m6",
        hw_model="Mac18,5",
        available_cluster_ranks=12,
        tp_ladder=(1, 2, 4, 6, 12),
        link_transport="tb4_rdma",
        link_bw_gbs=4.74,
        link_lat_us=2.90,
        inter_node_bw_gbs=4.74,
        inter_node_lat_us=2.90,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool=PoolKind.SM120,
        host_id="ws-1",
        ssh_host="ws-1",
        python_bin="/home/user/vllm/.venv/bin/python",
        node_sku="sm120_rtx5090",
        hw_model="RTX_5090_x2",
        available_cluster_ranks=4,
        tp_ladder=(1, 2, 4),
        link_transport="pcie_gen5_p2p",
        link_bw_gbs=26.0,
        link_lat_us=2.2,
        inter_node_bw_gbs=25.0,
        inter_node_lat_us=4.5,
        gpus_per_host=2,
    ),
    PoolTarget(
        pool=PoolKind.SM120,
        host_id="ws-2",
        ssh_host="ws-2",
        python_bin="/home/user/vllm/.venv/bin/python",
        node_sku="sm120_rtx5090",
        hw_model="RTX_5090_x2",
        available_cluster_ranks=4,
        tp_ladder=(1, 2, 4),
        link_transport="pcie_gen5_p2p",
        link_bw_gbs=26.0,
        link_lat_us=2.2,
        inter_node_bw_gbs=25.0,
        inter_node_lat_us=4.5,
        gpus_per_host=2,
    ),
)

POOL_BY_KEY: dict[tuple[str, str], PoolTarget] = {(t.pool, t.host_id): t for t in FLEET_TARGETS}

# 14 idle cluster worker nodes used for sharded wide-OOD random DAG sweeps (zero extra wall time)
OOD_SHARD_POOLS: dict[str, tuple[PoolTarget, ...]] = {
    "tb5_ood": (
        PoolTarget("tb5_ood", "studio-2", "mdots-Mac-Studio-2-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
        PoolTarget("tb5_ood", "studio-3", "mdots-Mac-Studio-3-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
        PoolTarget("tb5_ood", "m5ult2", "m5ult2-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
    ),
    "m6_ood": tuple(
        PoolTarget("m6_ood", f"m6v{i}", f"m6v{i}", "~/.venv-mesh-uv/bin/python", "apple_m6", "Mac18,5", 12, (1,), "tb4_rdma", 4.74, 2.90, 4.74, 2.90, 1)
        for i in range(2, 13)
    ),
}


@dataclass(frozen=True)
class ProgramSpec:
    """Versioned, serializable specification of a linear-algebraic program to certify."""

    program_id: str
    is_reference: bool
    topology: TopologyKind  # linear | chain | rms_linear | swiglu_mlp | res_diamond | gated_branch | norm_lin_chain | tp_linear
    m: int
    d_in: int
    d_out: int
    d_hidden: int
    depth: int
    codecs: tuple[str, ...]
    activation: str = "silu"
    world_size: int = 1
    pin_interior_bf16: bool = True
    input_seed_offset: int | None = None
    outlier_channels: int = 0
    outlier_energy_fraction: float = 0.0
    max_rel_rmse: float | None = None
    dead_k: int = 0
    dead_n: int = 0
    dead_energy: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "topology", TopologyKind(self.topology))

    def to_canonical_dict(self) -> dict[str, Any]:
        data = {
            "program_id": self.program_id,
            "is_reference": self.is_reference,
            "topology": self.topology,
            "m": self.m,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "d_hidden": self.d_hidden,
            "depth": self.depth,
            "codecs": list(self.codecs),
            "activation": self.activation,
            "world_size": self.world_size,
            "pin_interior_bf16": self.pin_interior_bf16,
        }
        if self.input_seed_offset is not None:
            data["input_seed_offset"] = self.input_seed_offset
        if self.dead_k or self.dead_n:
            data.update(dead_k=self.dead_k, dead_n=self.dead_n, dead_energy=self.dead_energy)
        if self.outlier_channels:
            data["outlier_channels"] = self.outlier_channels
            data["outlier_energy_fraction"] = self.outlier_energy_fraction
        if self.max_rel_rmse is not None:
            data["max_rel_rmse"] = self.max_rel_rmse
        return data


def _program_seed_offset(index: int) -> int:
    return index * 97 + 13


def default_tp_ladder_for_ranks(available_ranks: int) -> tuple[int, ...]:
    if available_ranks <= 1:
        return (1,)
    if available_ranks == 4:
        return (1, 2, 4)
    if available_ranks == 5:
        return (1, 2, 4, 5)
    if available_ranks == 12:
        return (1, 2, 4, 6, 12)
    ladder = [1]
    w = 2
    while w < available_ranks:
        ladder.append(w)
        w *= 2
    if ladder[-1] != available_ranks:
        ladder.append(available_ranks)
    return tuple(ladder)


def generate_certified_domain(
    *,
    available_cluster_ranks: int,
    tp_ladder: Sequence[int] | None = None,
    rolling_seed: int = DEFAULT_ROLLING_SEED,
    fresh_seed: int = 0,
    n_rolling: int = 8,
    n_fresh: int = 4,
) -> tuple[list[ProgramSpec], str]:
    """Generate (D_ref U D_rolling U D_fresh, domain_spec_hash).

    domain_spec_hash commits strictly to (DOMAIN_SPEC_VERSION, available_cluster_ranks,
    tp_ladder, D_ref, D_rolling) so commit-to-commit comparisons verify domain integrity
    while D_fresh adds unseen per-commit DAGs that cannot be overfit.
    """
    eff_ladder = tuple(int(w) for w in (tp_ladder if tp_ladder else default_tp_ladder_for_ranks(available_cluster_ranks)))
    ref_specs: list[ProgramSpec] = [
        # 1. Batch-size & codec roofline anchors
        ProgramSpec("ref_lin_bf16_m16", True, TopologyKind.LINEAR, 16, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m512", True, TopologyKind.LINEAR, 512, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m2048", True, TopologyKind.LINEAR, 2048, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_fp8_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_lin_fp8_m512", True, TopologyKind.LINEAR, 512, 2048, 2048, 2048, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_lin_nvfp4_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("nvfp4",)),
        ProgramSpec("ref_lin_nvfp4_m512", True, TopologyKind.LINEAR, 512, 2048, 2048, 2048, 1, ("nvfp4",)),
        ProgramSpec("ref_lin_int4_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("int4_asym",)),
        ProgramSpec("ref_lin_lut4had_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("lut4_16_had",)),
        ProgramSpec("ref_lin_mr1x2_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_lin_umr1x2_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("umr1x2_i8",)),
        ProgramSpec("ref_lin_mr2x2_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("mr2x2_i8",)),
        ProgramSpec("ref_lin_ozaki3c_p2_m64", True, TopologyKind.LINEAR, 64, 2048, 2048, 2048, 1, ("ozaki3c_p2_m4",)),
        ProgramSpec("ref_decode_splitk_mr1x2_m16", True, TopologyKind.LINEAR, 16, 4096, 4096, 4096, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_decode_splitk_mr2x2_m16", True, TopologyKind.LINEAR, 16, 4096, 4096, 4096, 1, ("mr2x2_i8",)),
        ProgramSpec("ref_decode_splitk_lut4had_m16", True, TopologyKind.LINEAR, 16, 4096, 4096, 4096, 1, ("lut4_16_had",)),
        # 1b. High-compute 4096x4096 ridgeline anchors (saturate NAX / SM120 TC roof)
        ProgramSpec("ref_ridge_bf16_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("bf16",)),
        ProgramSpec("ref_ridge_fp8_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_ridge_lut4had_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("lut4_16_had",)),
        ProgramSpec("ref_ridge_mr1x2_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_ridge_ozaki3_4096", True, TopologyKind.LINEAR, 512, 4096, 4096, 4096, 1, ("ozaki3_p1_m4",)),
        ProgramSpec("ref_ridge_bs64_res_mr1x2_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("bs64_bf16__res_mr1x2_i8__mr1x2_i8",)),
        ProgramSpec("ref_ridge_carry_mr1x2_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("carry_mr1x2_i8__mr1x2_i8",)),
        ProgramSpec("ref_ridge_autosynth_4096", True, TopologyKind.LINEAR, 2048, 4096, 4096, 4096, 1, ("auto",)),
        # 2. Homomorphic chains (interior edges UNPINNED to catch disguised repr_convert seams)
        ProgramSpec("ref_chain2_had", True, TopologyKind.CHAIN, 64, 1024, 1024, 1024, 2, ("lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_chain4_had", True, TopologyKind.CHAIN, 64, 1024, 1024, 1024, 4, ("lut4_16_had", "lut4_16_had", "lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_chain8_had", True, TopologyKind.CHAIN, 64, 512, 512, 512, 8, ("lut4_16_had",) * 8, pin_interior_bf16=False),
        ProgramSpec("ref_chain2_bf16", True, TopologyKind.CHAIN, 64, 1024, 1024, 1024, 2, ("bf16", "bf16"), pin_interior_bf16=True),
        # 3. Multi-op linear-algebraic DAGs (including zero-copy LayoutMorphism pullbacks & shared-weight coherence)
        ProgramSpec("ref_rms_linear", True, TopologyKind.RMS_LINEAR, 64, 1024, 1024, 1024, 2, ("fp8_e4m3",)),
        ProgramSpec("ref_swiglu_mlp", True, TopologyKind.SWIGLU_MLP, 64, 1024, 1024, 2048, 3, ("fp8_e4m3", "fp8_e4m3", "bf16"), activation="silu"),
        ProgramSpec("ref_res_diamond", True, TopologyKind.RES_DIAMOND, 64, 1024, 1024, 1024, 2, ("fp8_e4m3", "fp8_e4m3")),
        ProgramSpec("ref_slice_linear", True, TopologyKind.SLICE_LINEAR, 64, 2048, 1024, 1024, 2, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_transpose_linear", True, TopologyKind.TRANSPOSE_LINEAR, 64, 1024, 1024, 1024, 2, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_shared_w_dual", True, TopologyKind.SHARED_W_DUAL, 64, 1024, 1024, 1024, 2, ("bf16", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_egraph_ortho_bypass", True, TopologyKind.EGRAPH_ORTHO_BYPASS, 64, 1024, 1024, 1024, 4, ("lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        # 3b. Differentiated forward+backward AD DAGs (independent multi-output per-gradient verification, coded vs dense BF16)
        ProgramSpec("ref_ad_bf16_linear_bwd", True, TopologyKind.AD_LINEAR_BWD, 256, 256, 256, 256, 3, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_ad_coded_fwht64_bwd", True, TopologyKind.AD_LINEAR_BWD, 256, 256, 256, 256, 3, ("had_bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_ad_bf16_swiglu_bwd", True, TopologyKind.AD_GATE_UP_BWD, 256, 256, 256, 256, 6, ("bf16", "bf16"), activation="silu", pin_interior_bf16=False),
        ProgramSpec("ref_ad_coded_swiglu_bwd", True, TopologyKind.AD_GATE_UP_BWD, 256, 256, 256, 256, 6, ("had_bf16", "had_bf16"), activation="silu", pin_interior_bf16=False),
    ]

    ridge_baselines = {"ref_ridge_ozaki3_4096", "ref_ridge_bf16_4096"}
    ridge_seed_offsets: dict[int, int] = {}
    for index, spec in enumerate(ref_specs):
        if spec.program_id in ridge_baselines:
            offset = _program_seed_offset(index)
            ridge_seed_offsets[spec.m] = offset
            ref_specs[index] = replace(spec, input_seed_offset=offset)

    # 4. Full-cluster TP scaling ladder (K=3840 is divisible by 1,2,3,4,5,6,8,10,12,64!)
    for w in eff_ladder:
        ref_specs.append(
            ProgramSpec(
                program_id=f"ref_tp_w{w}",
                is_reference=True,
                topology=TopologyKind.TP_LINEAR,
                m=128,
                d_in=3840,
                d_out=2048,
                d_hidden=2048,
                depth=1,
                codecs=("fp8_e4m3",),
                world_size=w,
            )
        )

    for m, seed_offset in sorted(ridge_seed_offsets.items()):
        flat = (
            (("bf16_m512", "bf16"), ("res_i8_m512", "res_i8_bk64__i8_bk64"))
            if m == 512 else (("ozaki3_m2048", "ozaki3_p1_m4"), ("res_i8", "res_i8_bk64__i8_bk64"))
        )
        for label, codec in (*flat, (f"auto54_flat_m{m}", "auto")):
            ref_specs.append(ProgramSpec(
                f"ref_ridge_{label}_4096", True, "linear", m, 4096, 4096, 4096, 1, (codec,),
                input_seed_offset=seed_offset, max_rel_rmse=0.001995 if codec == "auto" else None,
            ))
        for label, codec in (
            ("bf16", "bf16"), ("ozaki3", "ozaki3_p1_m4"),
            ("res_i8", "res_i8_bk64__i8_bk64"), ("auto54", "auto"),
        ):
            ref_specs.append(ProgramSpec(
                f"ref_ridge_{label}_ht_m{m}_4096", True, "linear", m, 4096, 4096, 4096, 1, (codec,),
                input_seed_offset=seed_offset, outlier_channels=256, outlier_energy_fraction=0.95,
                max_rel_rmse=0.001995 if codec == "auto" else None,
            ))

    for label, m, k, n, dk, dn, energy in (
        ("dead50k", 128, 1280, 256, 640, 0, 0.0),
        ("dead50n", 64, 640, 128, 0, 64, 0.0),
        ("neardead50k", 64, 640, 128, 320, 0, 1e-5),
    ):
        ref_specs.append(ProgramSpec(
            f"ref_{label}_out5_auto54", True, TopologyKind.LINEAR, m, k, n, n, 1, ("auto",),
            input_seed_offset=_program_seed_offset(len(ref_specs) - len(eff_ladder) + 1),
            dead_k=dk, dead_n=dn, dead_energy=energy, outlier_channels=k // 20, max_rel_rmse=0.001995,
        ))

    cohorts = {}
    for index, spec in enumerate(ref_specs):
        if spec.topology == TopologyKind.TP_LINEAR:
            continue
        key = (spec.topology, spec.m, spec.d_in, spec.d_out, spec.d_hidden, spec.depth,
               spec.outlier_channels, spec.outlier_energy_fraction)
        offset = cohorts.setdefault(key, spec.input_seed_offset if spec.input_seed_offset is not None
                                    else _program_seed_offset(index))
        ref_specs[index] = replace(spec, input_seed_offset=offset)

    rolling_specs = sample_random_dag_specs("rand", rolling_seed, n_rolling)
    fresh_specs = sample_random_dag_specs("fresh", fresh_seed, n_fresh) if (fresh_seed and n_fresh > 0) else []

    hash_payload = {
        "domain_spec_version": DOMAIN_SPEC_VERSION,
        "available_cluster_ranks": int(available_cluster_ranks),
        "tp_ladder": list(eff_ladder),
        "rolling_seed": int(rolling_seed),
        "programs": [p.to_canonical_dict() for p in (*ref_specs, *rolling_specs)],
    }
    domain_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    return [*ref_specs, *rolling_specs, *fresh_specs], domain_hash


def sample_random_dag_specs(
    prefix: str,
    seed: int,
    count: int,
    *,
    offset: int = 0,
    include_auto: bool = False,
) -> list[ProgramSpec]:
    codec_pool = ("bf16", "fp8_e4m3", "nvfp4", "int4_asym", "lut4_16_had", "mr1x2_i8") + (("auto",) if include_auto else ())
    topo_pool = (TopologyKind.CHAIN, TopologyKind.RMS_LINEAR, TopologyKind.RES_DIAMOND, TopologyKind.GATED_BRANCH, TopologyKind.NORM_LIN_CHAIN)
    m_pool = (1, 17, 32, 64, 65, 128, 256, 512)
    d_pool = (256, 512, 1024, 1536)
    h_pool = (512, 1024, 2048)
    act_pool = ("silu", "gelu", "relu")

    rng = SplitMix64(seed)
    out: list[ProgramSpec] = []
    total = offset + count
    for idx in range(total):
        topo = TopologyKind(rng.choice(topo_pool))
        m = int(rng.choice(m_pool))
        d_in = int(rng.choice(d_pool))
        d_out = d_in if topo in (TopologyKind.RES_DIAMOND,) else int(rng.choice(d_pool))
        d_hid = int(rng.choice(h_pool))
        act = str(rng.choice(act_pool))
        if topo == TopologyKind.CHAIN:
            depth = rng.randint(2, 3)
            codecs = tuple(str(rng.choice(codec_pool)) for _ in range(depth))
        elif topo == TopologyKind.RMS_LINEAR:
            depth = 1
            codecs = (str(rng.choice(codec_pool)),)
        elif topo == TopologyKind.RES_DIAMOND:
            depth = 2
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        elif topo == TopologyKind.GATED_BRANCH:
            depth = 3
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        else:  # norm_lin_chain
            depth = 2
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        if idx >= offset:
            pid = f"{prefix}_{idx:03d}" if total >= 100 else f"{prefix}_{idx:02d}"
            out.append(
                ProgramSpec(
                    program_id=pid,
                    is_reference=False,
                    topology=topo,
                    m=m,
                    d_in=d_in,
                    d_out=d_out,
                    d_hidden=d_hid,
                    depth=depth,
                    codecs=codecs,
                    activation=act,
                    world_size=1,
                    pin_interior_bf16=True,
                )
            )
    return out


def generate_ood_shard_domain(
    *,
    pool: PoolKind,
    seed: int,
    total_count: int,
    offset: int,
    count: int,
) -> tuple[list[ProgramSpec], str]:
    """Generate a disjoint slice of a sharded OOD random-DAG bank and its full-bank domain hash."""
    all_specs = sample_random_dag_specs("ood", seed, total_count, offset=0, include_auto=True)
    hash_payload = {
        "domain_spec_version": DOMAIN_SPEC_VERSION,
        "ood_pool": pool,
        "ood_seed": int(seed),
        "ood_total": int(total_count),
        "programs": [p.to_canonical_dict() for p in all_specs],
    }
    domain_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    return all_specs[offset : offset + count], domain_hash


def _resolve_codec_expr(name: str) -> Any:
    import mesh_compiler.codec_algebra as ca

    k = name.strip().lower()
    if k == "bf16":
        return ca.ATOM_WIRE_BF16
    if k in ("had_bf16", "fwht64_bf16"):
        return ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_WIRE_BF16)
    if k == "fp8_e4m3":
        return ca.ATOM_FP8_E4M3
    if k in ("nvfp4", "fp4_e2m1"):
        return ca.ATOM_FP4_E2M1
    if k == "int4_asym":
        return ca.ATOM_INT4_ASYM
    if k in ("lut4_16_had", "fwht64_lut4_16"):
        return ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)
    if k == "mr1x2_i8":
        return ca.parse_codec_expr("mr1x2_i8")
    if k == "mr2x2_i8":
        return ca.parse_codec_expr("mr2x2_i8")
    return ca.parse_codec_expr(name)


def _codec_bpe(cexpr: Any) -> float:
    from mesh_compiler.codec_algebra import effective_bpe

    return float(effective_bpe(cexpr))


def _ew_code_for_act(act: str) -> int:
    import mesh_compiler.numerics_ir as nir

    return {
        "silu": nir.MG_EW_SILU,
        "gelu": nir.MG_EW_GELU,
        "relu": nir.MG_EW_RELU,
    }[act.lower()]


def _build_ir(
    spec: ProgramSpec,
    *,
    seed_offset: int,
    tp_shard: tuple[int, int] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any, list[str], list[str], float, float, dict[str, Any]]:
    """Construct (MeshIRGraph, weight_codecs, param_tensors_cpu, x_cpu, output_names, pin_bf16_edges, total_flops, weight_bytes, build_meta)."""
    import torch
    import mesh_compiler.abi_schema as abi
    import mesh_compiler.algebra as alg
    import mesh_compiler.numerics_ir as nir
    from mesh_compiler.eager_guard import allow_compiler_frontend

    dt = abi.MG_DTYPE_BF16
    nodes: list[Any] = []
    values: dict[str, Any] = {}
    wcodecs: dict[str, Any] = {}
    params: dict[str, Any] = {}
    output_names: list[str] = ["y"]
    build_meta: dict[str, Any] = {}
    pin_edges: list[str] = ["y"]
    total_flops = 0.0
    weight_bytes = 0.0

    def _add_val(nm: str, sh: tuple[int, ...], *, is_weight: bool = False) -> None:
        nb = math.prod(sh) * 2
        domain = nir.DataDomain.WEIGHT if is_weight else nir.DataDomain.RESIDUAL_ACT
        values[nm] = nir.IRValue(nm, sh, dt, nb, domain=domain)

    def _add_lin(nid: str, x_nm: str, w_nm: str, y_nm: str, m: int, n: int, k: int, cname: str, w_t: Any) -> None:
        nonlocal total_flops, weight_bytes
        _add_val(w_nm, (n, k), is_weight=True)
        _add_val(y_nm, (m, n))
        params[w_nm] = w_t
        if cname.strip().lower() == "auto":
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_LINEAR,
                    mg_dtype=dt,
                    inputs=[x_nm, w_nm],
                    outputs=[y_nm],
                    u=[m, n, k, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id=nid),
                    op=alg.ContractOp(),
                )
            )
            total_flops += 2.0 * float(m) * float(n) * float(k)
            weight_bytes += float(n) * float(k) * 2.0
            return
        cexpr = _resolve_codec_expr(cname)
        wcodecs[w_nm] = cexpr
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_WCODEC_LINEAR,
                mg_dtype=dt,
                inputs=[x_nm, w_nm],
                outputs=[y_nm],
                u=[m, n, k, 0, 0, 0, 0, 0],
                attrs=nir.NodeAnnotations(node_id=nid, weight_codec=cexpr),
                op=alg.ContractOp(),
            )
        )
        total_flops += 2.0 * float(m) * float(n) * float(k)
        weight_bytes += float(n) * float(k) * (_codec_bpe(cexpr) / 8.0)

    def _add_rms(nid: str, x_nm: str, g_nm: str, y_nm: str, m: int, k: int, g_t: Any) -> None:
        nonlocal total_flops, weight_bytes
        _add_val(g_nm, (k,))
        _add_val(y_nm, (m, k))
        params[g_nm] = g_t
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_RMS_NORM,
                mg_dtype=dt,
                inputs=[x_nm, None, g_nm],
                outputs=[y_nm],
                u=[m, k, 0, 0, 0, 0, 0, 0],
                f=[1e-6, 0.0, 0.0, 0.0],
                attrs=nir.NodeAnnotations(node_id=nid),
                op=alg.RowFoldOp(combine=alg.RMS_SQ_SUM_COMBINE_IR, has_affine_weight=True),
            )
        )
        total_flops += 4.0 * float(m) * float(k)
        weight_bytes += float(k) * 2.0

    def _add_ew(nid: str, sub_op: int, ins: list[str], out_nm: str, sh: tuple[int, ...]) -> None:
        nonlocal total_flops
        _add_val(out_nm, sh)
        numel = math.prod(sh)
        ew_op = {
            nir.MG_EW_ADD: alg.PointwiseOp(expr=alg.scalar_expr_from_op("add")),
            nir.MG_EW_MUL: alg.PointwiseOp(expr=alg.scalar_expr_from_op("mul")),
            nir.MG_EW_SILU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("silu")),
            nir.MG_EW_GELU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("gelu")),
            nir.MG_EW_RELU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("relu")),
        }[sub_op]
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_ELEMENTWISE,
                mg_dtype=dt,
                inputs=list(ins),
                outputs=[out_nm],
                u=[numel, sub_op, 0, 0, 0, 0, 0, 0],
                attrs=nir.NodeAnnotations(node_id=nid),
                op=ew_op,
            )
        )
        total_flops += float(numel)

    with allow_compiler_frontend("mesh_pareto_build_program"):
        if spec.input_seed_offset is not None:
            seed_offset = spec.input_seed_offset
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0xC0FFEE + seed_offset)
        channel_scale = None
        if spec.outlier_channels or spec.dead_k or spec.dead_n:
            high = spec.outlier_channels
            low = spec.d_in - high
            fraction = spec.outlier_energy_fraction
            channel_scale = torch.ones(spec.d_in, dtype=torch.float32)
            order = torch.randperm(spec.d_in, generator=gen)
            channel_scale[order[:high]] = 30.0 if spec.dead_k or spec.dead_n else math.sqrt(fraction * low / ((1.0 - fraction) * high))

        def _scaled_signal(t: Any) -> Any:
            return t if channel_scale is None else t * channel_scale

        def _mk_x(m: int, k: int) -> Any:
            return _scaled_signal((torch.rand((m, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * 0.8660254)

        def _mk_w(n: int, k: int) -> Any:
            scale = math.sqrt(3.0 / float(max(1, k)))
            return _scaled_signal((torch.rand((n, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale)

        def _mk_gamma(k: int) -> Any:
            return (torch.ones((k,), dtype=torch.float32) + 0.08660254 * (torch.rand((k,), generator=gen, dtype=torch.float32) * 2.0 - 1.0))

        M, D_in, D_out, D_hid = spec.m, spec.d_in, spec.d_out, spec.d_hidden

        if spec.topology in (TopologyKind.LINEAR, TopologyKind.TP_LINEAR):
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, D_in)
            if spec.dead_k or spec.dead_n:
                def rational(rows):
                    return torch.randint(-1023, 1024, (rows, D_in), generator=gen).float() / 1024
                x = rational(M) * channel_scale
                w0 = rational(D_out) * channel_scale / math.sqrt(D_in)
                w0[:, order[D_in-spec.dead_k:]] *= math.sqrt(spec.dead_energy)
                w0[torch.randperm(D_out, generator=gen)[:spec.dead_n]] = 0
            if channel_scale is not None:
                mask = order[:spec.outlier_channels]
                build_meta["activation_outlier_energy_fraction"] = float(x[:, mask].float().square().sum() / x.float().square().sum())
                build_meta["weight_outlier_energy_fraction"] = float(w0[:, mask].square().sum() / w0.square().sum()) if w0.any() else 0.0
            if tp_shard is not None:
                build_meta["global_operands"] = (x, w0)
                start_k, local_k = tp_shard
                x = x[:, start_k : start_k + local_k].contiguous()
                w0 = w0[:, start_k : start_k + local_k].contiguous()
                D_in = local_k
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)

        elif spec.topology == TopologyKind.CHAIN:
            x = _mk_x(M, D_in)
            _add_val("x", (M, D_in))
            cur_nm = "x"
            cur_k = D_in
            for i in range(spec.depth):
                is_last = i == spec.depth - 1
                n_i = D_out if is_last else D_hid
                out_nm = "y" if is_last else f"h{i}"
                w_i = _mk_w(n_i, cur_k)
                _add_lin(f"lin{i}", cur_nm, f"w{i}", out_nm, M, n_i, cur_k, spec.codecs[i % len(spec.codecs)], w_i)
                if not is_last and spec.pin_interior_bf16:
                    pin_edges.append(out_nm)
                cur_nm = out_nm
                cur_k = n_i

        elif spec.topology == TopologyKind.RMS_LINEAR:
            x = _mk_x(M, D_in)
            g0 = _mk_gamma(D_in)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (M, D_in))
            _add_rms("rms0", "x", "g0", "xn", M, D_in, g0)
            if spec.pin_interior_bf16:
                pin_edges.append("xn")
            _add_lin("lin0", "xn", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)

        elif spec.topology in (TopologyKind.SWIGLU_MLP, TopologyKind.GATED_BRANCH):
            x = _mk_x(M, D_in)
            wg = _mk_w(D_hid, D_in)
            wu = _mk_w(D_hid, D_in)
            wd = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("gate_proj", "x", "wg", "hg", M, D_hid, D_in, spec.codecs[0], wg)
            _add_lin("up_proj", "x", "wu", "hu", M, D_hid, D_in, spec.codecs[1 % len(spec.codecs)], wu)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["hg"], "ha", (M, D_hid))
            _add_ew("mul0", nir.MG_EW_MUL, ["ha", "hu"], "hm", (M, D_hid))
            _add_lin("down_proj", "hm", "wd", "y", M, D_out, D_hid, spec.codecs[2 % len(spec.codecs)], wd)
            if spec.pin_interior_bf16:
                pin_edges.extend(("hg", "hu", "ha", "hm"))

        elif spec.topology == TopologyKind.RES_DIAMOND:
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_in, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["h0"], "ha", (M, D_hid))
            _add_lin("lin1", "ha", "w1", "h1", M, D_in, D_hid, spec.codecs[1 % len(spec.codecs)], w1)
            _add_ew("add0", nir.MG_EW_ADD, ["x", "h1"], "y", (M, D_in))
            if spec.pin_interior_bf16:
                pin_edges.extend(("h0", "ha", "h1"))

        elif spec.topology == TopologyKind.NORM_LIN_CHAIN:
            x = _mk_x(M, D_in)
            g0 = _mk_gamma(D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_rms("rms0", "x", "g0", "xn", M, D_in, g0)
            _add_lin("lin0", "xn", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["h0"], "ha", (M, D_hid))
            _add_lin("lin1", "ha", "w1", "y", M, D_out, D_hid, spec.codecs[1 % len(spec.codecs)], w1)
            if spec.pin_interior_bf16:
                pin_edges.extend(("xn", "h0", "ha"))

        elif spec.topology == TopologyKind.SLICE_LINEAR:
            k_sub = D_hid
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, k_sub)
            _add_val("x", (M, D_in))
            _add_val("xs", (M, k_sub))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=dt,
                    inputs=["x"],
                    outputs=["xs"],
                    u=[M * k_sub, 0, 0, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="slice0", slice_dim=1, slice_offset=64),
                    op=alg.IndexMapOp(kind="slice", concat_dim=1),
                )
            )
            _add_lin("lin0", "xs", "w0", "y", M, D_out, k_sub, spec.codecs[0], w0)

        elif spec.topology == TopologyKind.TRANSPOSE_LINEAR:
            x = _mk_x(D_in, M)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (D_in, M))
            _add_val("xt", (M, D_in))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_TRANSPOSE,
                    mg_dtype=dt,
                    inputs=["x"],
                    outputs=["xt"],
                    u=[M * D_in, 0, 0, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="tr0", perm=(1, 0)),
                    op=alg.IndexMapOp(kind="transpose", perm=(1, 0)),
                )
            )
            _add_lin("lin0", "xt", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)

        elif spec.topology == TopologyKind.SHARED_W_DUAL:
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (M, D_in))
            _add_val("w0", (D_out, D_in))
            _add_val("y_id", (M, D_out))
            _add_val("y_had", (M, D_out))
            params["w0"] = w0
            c_id = _resolve_codec_expr(spec.codecs[0])
            c_had = _resolve_codec_expr(spec.codecs[1 % len(spec.codecs)])
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_LINEAR,
                    mg_dtype=dt,
                    inputs=["x", "w0"],
                    outputs=["y_id"],
                    u=[M, D_out, D_in, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="lin_id", weight_codec=c_id),
                    op=alg.ContractOp(),
                )
            )
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_WCODEC_LINEAR,
                    mg_dtype=dt,
                    inputs=["x", "w0"],
                    outputs=["y_had"],
                    u=[M, D_out, D_in, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="lin_had", weight_codec=c_had),
                    op=alg.ContractOp(),
                )
            )
            _add_ew("add0", nir.MG_EW_ADD, ["y_id", "y_had"], "y", (M, D_out))
            total_flops += 4.0 * float(M) * float(D_out) * float(D_in)
            weight_bytes += float(D_out) * float(D_in) * ((_codec_bpe(c_id) + _codec_bpe(c_had)) / 8.0)

        elif spec.topology == TopologyKind.EGRAPH_ORTHO_BYPASS:
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_val("h1", (M, D_hid))
            _add_val("h2", (M, D_hid))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=dt,
                    inputs=["h0"],
                    outputs=["h1"],
                    u=[M, D_hid, 0, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="ortho_fwd"),
                    op=alg.FrameCastOp(src_basis="id", dst_basis="fwht64", src_codomain="bf16", dst_codomain="bf16", src_gauge="unit", dst_gauge="unit"),
                )
            )
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=dt,
                    inputs=["h1"],
                    outputs=["h2"],
                    u=[M, D_hid, 0, 0, 0, 0, 0, 0],
                    attrs=nir.NodeAnnotations(node_id="ortho_inv"),
                    op=alg.FrameCastOp(src_basis="fwht64", dst_basis="id", src_codomain="bf16", dst_codomain="bf16", src_gauge="unit", dst_gauge="unit"),
                )
            )
            _add_lin("lin1", "h2", "w1", "y", M, D_out, D_hid, spec.codecs[1 % len(spec.codecs)], w1)

        elif spec.topology in (TopologyKind.AD_LINEAR_BWD, TopologyKind.AD_GATE_UP_BWD):
            from mesh_compiler.tile_graph_ad import differentiate_mesh_ir_graph

            x = _mk_x(M, D_in)
            if spec.topology == TopologyKind.AD_LINEAR_BWD:
                w0 = _mk_w(D_out, D_in)
                c0 = _resolve_codec_expr(spec.codecs[0])
                use_had = c0.has_hadamard_basis
                params["w0"] = w0
                lin_attrs = nir.NodeAnnotations(node_id="ad_lin0", weight_codec=c0)
                if use_had:
                    lin_attrs = lin_attrs.updated(in_hadamard_basis=True, walsh_row=5)
                g_fwd = nir.MeshIRGraph(
                    values={
                        "x": nir.IRValue("x", (M, D_in), dt, M * D_in * 2, buf_kind=1),
                        "w0": nir.IRValue("w0", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "y_fwd": nir.IRValue("y_fwd", (M, D_out), dt, M * D_out * 2, buf_kind=1),
                    },
                    nodes=[
                        nir.IRNode(
                            kind=nir.MG_OP_LINEAR, mg_dtype=dt, inputs=["x", "w0"], outputs=["y_fwd"],
                            u=[M, D_out, D_in, 0, 0, 0, 0, 0], op=alg.ContractOp(trans_a=False, trans_b=True),
                            attrs=lin_attrs,
                        )
                    ],
                )
                ad_res = differentiate_mesh_ir_graph(g_fwd, wrt_inputs=["x", "w0"], output_names=["y_fwd"])
                cot_nm = ad_res.cotangent_inputs[0]
                gx_nm, gw_nm = ad_res.input_grads["x"], ad_res.input_grads["w0"]
                ad_g = ad_res.fwd_bwd_graph
                values.update({k: v for k, v in ad_g.values.items() if k != cot_nm})
                for nd in ad_g.nodes:
                    nd.inputs = ["y_fwd" if i == cot_nm else i for i in nd.inputs]
                    nodes.append(nd)
                output_names = [gx_nm, gw_nm]
                # Keep coded dW natively in its RAD_FWHT64 weight frame (zero inverse-FWHT64 seam; verified independently against RAD_FWHT64(dW))
                pin_edges = [gx_nm] if use_had else [gx_nm, gw_nm]
                total_flops += 6.0 * float(M) * float(D_out) * float(D_in)
                weight_bytes += float(D_out) * float(D_in) * (_codec_bpe(c0) / 8.0)
                build_meta["remat_checkpoint_count"] = int(ad_res.remat_node_count)
                build_meta["ad_grad_names"] = [gx_nm, gw_nm]
                build_meta["ad_dw_native_hadamard"] = bool(use_had)
            else:
                wg = _mk_w(D_out, D_in)
                wu = _mk_w(D_out, D_in)
                cg = _resolve_codec_expr(spec.codecs[0])
                cu = _resolve_codec_expr(spec.codecs[1 % len(spec.codecs)])
                use_had = cg.has_hadamard_basis
                params["wg"] = wg
                params["wu"] = wu
                glu_attrs = nir.NodeAnnotations(
                    node_id="ad_glu0", dual_contract_act=True, act_kind=spec.activation,
                    gate_weight_codec=cg, up_weight_codec=cu,
                )
                if use_had:
                    glu_attrs = glu_attrs.updated(in_hadamard_basis=True, walsh_row=7)
                g_fwd = nir.MeshIRGraph(
                    values={
                        "x": nir.IRValue("x", (M, D_in), dt, M * D_in * 2, buf_kind=1),
                        "wg": nir.IRValue("wg", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "wu": nir.IRValue("wu", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "y_fwd": nir.IRValue("y_fwd", (M, D_out), dt, M * D_out * 2, buf_kind=1),
                    },
                    nodes=[
                        nir.IRNode(
                            kind=nir.MG_OP_GATE_UP_ACT, mg_dtype=dt, inputs=["x", "wg", "wu"], outputs=["y_fwd"],
                            u=[M, D_out, D_in, 1, 0, 0, 0, 0], op=alg.ContractOp(trans_a=False, trans_b=True, is_dual=True),
                            attrs=glu_attrs,
                        )
                    ],
                )
                ad_res = differentiate_mesh_ir_graph(g_fwd, wrt_inputs=["x", "wg", "wu"], output_names=["y_fwd"])
                assert ad_res.remat_node_count == 0
                cot_nm = ad_res.cotangent_inputs[0]
                gx_nm, gwg_nm, gwu_nm = ad_res.input_grads["x"], ad_res.input_grads["wg"], ad_res.input_grads["wu"]
                ad_g = ad_res.fwd_bwd_graph
                values.update({k: v for k, v in ad_g.values.items() if k != cot_nm})
                for nd in ad_g.nodes:
                    nd.inputs = ["y_fwd" if i == cot_nm else i for i in nd.inputs]
                    nodes.append(nd)
                output_names = [gx_nm, gwg_nm, gwu_nm]
                pin_edges = [gx_nm] if use_had else [gx_nm, gwg_nm, gwu_nm]
                total_flops += 12.0 * float(M) * float(D_out) * float(D_in)
                weight_bytes += float(D_out) * float(D_in) * ((_codec_bpe(cg) + _codec_bpe(cu)) / 8.0)
                build_meta["remat_checkpoint_count"] = int(ad_res.remat_node_count)
                build_meta["ad_grad_names"] = [gx_nm, gwg_nm, gwu_nm]
                build_meta["ad_dw_native_hadamard"] = bool(use_had)

        else:
            raise ValueError(f"Unsupported topology {spec.topology!r}")

    for name in ("x", *params):
        values[name] = replace(values[name], mg_dtype=abi.MG_DTYPE_F32, nbytes=4 * math.prod(values[name].shape))
    ir_graph = nir.MeshIRGraph(nodes=nodes, values=values)
    return ir_graph, wcodecs, params, x, output_names, pin_edges, total_flops, weight_bytes, build_meta


def _build_metal_tp_shard(
    spec: ProgramSpec, node: Any, start_k: int, local_k: int,
) -> tuple[Any, ...]:
    from mesh_compiler.basis_gauge_types import IdentityBasis, UnitGauge
    from mesh_compiler.codec_algebra import ATOM_WIRE_BF16
    from mesh_compiler.graph_lowering_dp import PhysicalEdgeRepr, compile_to_solved_tile_graph

    ir, codecs, params, x, outputs, pins, _, _, meta = _build_ir(
        spec, seed_offset=13, tp_shard=(start_k, local_k),
    )
    bf16 = PhysicalEdgeRepr(basis=IdentityBasis(), gauge=UnitGauge(), codec=ATOM_WIRE_BF16)
    ports = ProgramPorts((ir.nodes[0].inputs[0],), tuple(params), tuple(outputs))
    solved = compile_to_solved_tile_graph(
        ir, node, input_names=ports.input_ports, output_names=ports.output_ports,
        pinned_edge_states=dict.fromkeys(pins, bf16), weight_codecs=codecs,
    )
    return solved, params, x, meta["global_operands"], ports


def _unavailable_tp_entry(spec: ProgramSpec, available_ranks: int, reason: str) -> ProgramCertEntry:
    zero = (0.0,) * len(DEFAULT_AXES)
    return ProgramCertEntry(
        spec.program_id, spec.is_reference, spec.topology,
        (spec.m, spec.d_in, spec.d_out, spec.d_hidden), spec.codecs,
        spec.world_size, available_ranks, 0, 0.0, 0, 0, None,
        KVectorMoments(DEFAULT_AXES, zero, (zero,) * len(zero), 0),
        status="ERROR", error=reason,
        extra={"live_multi_gpu_ranks": 0, "live_dist_executed": False},
    )


def _is_cuda_node(node: Any) -> bool:
    backend = str(getattr(node, "backend", "")).lower()
    name = str(getattr(node, "name", "")).lower()
    return backend.startswith(("cuda", "sm")) or name.startswith("sm")


def _fnv1a_32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return max(1, h)


def _media_bps(media: str) -> int | None:
    speed = re.search(r"\b(\d+(?:\.\d+)?)\s*([kmgt]?)(?:base|b(?:it)?/s)", media, re.I)
    if not speed:
        return None
    unit = speed[2].lower() or ("m" if "base" in media.lower() else "")
    value = int(float(speed[1]) * 1000 ** " kmgt".index(unit))
    return value or None


def _probe_apple_node_live(ssh_host: str, host_id: str, *, probe_tb_ip: bool) -> dict[str, Any]:
    cmd_script = (
        "echo MODEL:$(sysctl -n hw.model 2>/dev/null || echo unknown); "
        "echo STAT:$(~/mesh/rdma/.build/mesh-stat 2>/dev/null || ~/mesh/rdma/mesh-stat 2>/dev/null || echo '{}'); "
    )
    if probe_tb_ip:
        cmd_script += r"""
        echo "TB:$(system_profiler SPThunderboltDataType -json 2>/dev/null | tr -d '\n')"
        networksetup -listallhardwareports | awk '
            /^Hardware Port:/ {port=substr($0,16)}
            /^Device:/ && port ~ /^(Thunderbolt|.*Ethernet)/ {print $2,port}
        ' | while read -r i port; do
            out=$(ifconfig "$i" 2>/dev/null) || continue
            echo "$out" | grep -q 'status: active' || continue
            mtu=$(echo "$out" | awk '/mtu/{print $NF; exit}')
            ll=$(echo "$out" | awk '/inet6 fe80::/{print $2; exit}' | cut -d% -f1)
            [ -n "$ll" ] || continue
            media=$(echo "$out" | awk '/media:/{print; exit}')
            echo "IFACE:$i:$mtu:$port:$media:$ll"
            ping6 -c 5 -i 0.03 "ff02::1%$i" 2>/dev/null | grep 'bytes from' | sed "s/^/PING:$i:/"
        done
        """
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_host, cmd_script],
        capture_output=True, text=True, check=False, timeout=18,
    )
    out: dict[str, Any] = {"host_id": host_id, "ssh_host": ssh_host, "ok": res.returncode == 0, "model": "", "stat": None, "ifaces": [], "pings": []}
    if res.returncode != 0:
        return out
    ports: dict[str, int | None] = {}
    for ln in res.stdout.splitlines():
        if ln.startswith("MODEL:"):
            out["model"] = ln[6:].strip()
        elif ln.startswith("STAT:"):
            raw_s = ln[5:].strip()
            if raw_s.startswith("{") and len(raw_s) > 4:
                try:
                    d = json.loads(raw_s)
                    if isinstance(d, dict) and int(d.get("node", 0) or 0) > 0:
                        out["stat"] = d
                except Exception:
                    pass
        elif ln.startswith("TB:"):
            try:
                buses = json.loads(ln[3:] or "{}").get("SPThunderboltDataType", ())
            except json.JSONDecodeError:
                buses = ()
            for bus in buses:
                for item in bus.values():
                    if isinstance(item, dict) and "receptacle_id_key" in item:
                        ports[str(item["receptacle_id_key"])] = _media_bps(str(item.get("current_speed_key", "")))
        elif ln.startswith("IFACE:"):
            _, iface, mtu, port, media, ll = ln.replace("media:", "", 1).split(":", 5)
            tb = port.startswith("Thunderbolt")
            speed = ports.get(port.split()[-1]) if tb else _media_bps(media)
            out["ifaces"].append({"iface": iface, "mtu": int(mtu) if mtu.isdigit() else None,
                                  "transport": "ip" if tb else "tcp", "bandwidth_bps": speed, "ll": ll.strip().lower()})
        elif ln.startswith("PING:"):
            m_p = re.search(r"from\s+(fe80::[0-9a-fA-F:]+)%([^,\s]+)", ln)
            if m_p:
                out["pings"].append({"iface": m_p.group(2), "ll": m_p.group(1).lower()})
    return out


def _cuda_topology(info: dict[str, Any]) -> list[dict[str, Any]]:
    matrix: dict[tuple[str, str], str] = {}
    columns: list[str] = []
    for line in re.sub(r"\x1b\[[\d;]*m", "", info.get("topo", "")).splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"GPU\d+", fields[0]):
            continue
        if not columns:
            columns = [f for f in fields if re.fullmatch(r"GPU\d+", f)]
        else:
            matrix.update({(fields[0], gpu): cell for gpu, cell in zip(columns, fields[1:])})
    links = []
    devices = info["devices"]
    for i, j, ok in info["p2p"]:
        if not ok:
            continue
        a, b = devices[i], devices[j]
        cell = matrix.get((a.get("gpu"), b.get("gpu")), "")
        nv = re.fullmatch(r"NV(\d+)", cell)
        pcie = cell in ("SYS", "NODE", "PHB", "PXB", "PIX")
        speed = min(a.get("bps", 0), b.get("bps", 0)) if pcie else 0
        links.append({
            "u": i + 1, "v": j + 1, "transport": "nvlink" if nv else "pcie_p2p" if pcie else "cuda_ipc",
            "bandwidth_bps": speed or None, "topology_cell": cell or None, "allow_parallel": False,
        })
    return links


def _probe_sm120_host_live(target: PoolTarget) -> dict[str, Any]:
    py_probe = """
import json, shutil, subprocess, torch
from pathlib import Path

def query(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout if shutil.which(cmd[0]) else ''

n = torch.cuda.device_count()
devices = {}
for line in query('nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader,nounits').splitlines():
    index, uuid, bus = [f.strip() for f in line.split(',')]
    port = Path('/sys/bus/pci/devices') / bus[-12:].lower()
    device = devices[uuid.removeprefix('GPU-').lower()] = {'gpu': 'GPU'+index}
    try:
        gt = float((port/'current_link_speed').read_text().split()[0])
        lanes = int((port/'current_link_width').read_text())
        if gt > 0 and lanes > 0:
            device['bps'] = int(gt * 1e9 * lanes)
    except (OSError, ValueError, IndexError):
        pass
visible = [devices.get(str(getattr(torch.cuda.get_device_properties(i), 'uuid', '')).lower().removeprefix('gpu-'), {}) for i in range(n)]
p2p = []
for i in range(n):
    for j in range(i + 1, n):
        try:
            ok = torch.cuda.can_device_access_peer(i,j) and torch.cuda.can_device_access_peer(j,i)
        except RuntimeError:
            ok = None
        p2p.append([i,j,ok])
print(json.dumps(dict(gpu_count=n, devices=visible, p2p=p2p, topo=query('nvidia-smi','topo','-m'), ibv=query('ibv_devinfo','-l'))))
"""
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target.ssh_host, f"{target.python_bin} -c {shlex.quote(py_probe)}"],
        capture_output=True, text=True, check=False, timeout=20,
    )
    if res.returncode != 0:
        return {"source": "live_cuda_probe_failed", "pool": "sm120", "stats": [], "extra_links": [], "node_models": {}, "local_nodes_by_host": {}}
    lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
    info = json.loads(lines[-1]) if lines else {}
    n_gpu = int(info["gpu_count"])
    extra_links = _cuda_topology(info)
    ibv_txt = str(info.get("ibv", ""))
    has_ib = ("0 HCAs found" not in ibv_txt) and bool(ibv_txt.strip()) and ("hca" in ibv_txt.lower() or "mlx" in ibv_txt.lower())
    return {
        "source": "live_cuda_p2p+ibv",
        "pool": "sm120",
        "gpu_count": n_gpu,
        "p2p": info["p2p"],
        "has_ib_hca": has_ib,
        "stats": [],
        "extra_links": extra_links,
        "node_models": {str(i + 1): target.node_sku for i in range(n_gpu)},
        "local_nodes_by_host": {target.host_id: 1},
    }


def _probe_sm120_pool_live(targets: Sequence[PoolTarget]) -> dict[str, Any]:
    """Probe ALL live SM120 hosts (e.g. ws-1 + ws-2 = 4 GPUs) and their inter-host direct NIC rails."""
    ordered = sorted(targets, key=lambda t: t.host_id)
    per_host: list[tuple[PoolTarget, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(ordered))) as ex:
        futs = {ex.submit(_probe_sm120_host_live, t): t for t in ordered}
        for t in ordered:
            # Find future for t
            for fut, ft in futs.items():
                if ft is t:
                    per_host.append((t, fut.result()))
                    break
    extra_links: list[dict[str, Any]] = []
    node_models: dict[str, str] = {}
    local_nodes_by_host: dict[str, int] = {}
    host_gpu_ids: list[tuple[PoolTarget, list[int]]] = []
    next_nid = 1
    has_ib = False
    for t, info in per_host:
        n_g = int(info.get("gpu_count", 0))
        if not n_g:
            continue
        has_ib = has_ib or bool(info.get("has_ib_hca", False))
        gids = list(range(next_nid, next_nid + n_g))
        local_nodes_by_host[t.host_id] = gids[0]
        for gid in gids:
            node_models[str(gid)] = t.node_sku
        for ex_lk in info.get("extra_links") or ():
            u_loc, v_loc = int(ex_lk["u"]) - 1, int(ex_lk["v"]) - 1
            if 0 <= u_loc < n_g and 0 <= v_loc < n_g:
                extra_links.append({
                    **ex_lk,
                    "u": gids[u_loc],
                    "v": gids[v_loc],
                })
        host_gpu_ids.append((t, gids))
        next_nid += n_g

    # Probe live direct inter-host NIC rails between ws-1 (10.77.12.1 / 10.77.20.1) and ws-2 (10.77.12.2 / 10.77.20.2)
    nic_rails_live: list[tuple[str, str, int]] = []
    if len(host_gpu_ids) >= 2:
        t0, gids0 = host_gpu_ids[0]
        t1, gids1 = host_gpu_ids[1]
        rail_probe_cmd = (
            "for pair in 10.77.12.1:10.77.12.2 10.77.20.1:10.77.20.2; do "
            "lip=${pair%:*}; pip=${pair#*:}; "
            "dev=$(ip -o -4 addr show | awk -v ip=\"$lip\" 'split($4,a,\"/\") && a[1]==ip {print $2; exit}'); "
            "[ -n \"$dev\" ] || continue; "
            "speed=$(cat /sys/class/net/\"$dev\"/speed 2>/dev/null || echo 0); "
            "ping -I \"$lip\" -c 2 -i 0.05 -W 1 \"$pip\" >/dev/null 2>&1 && echo \"RAIL:$lip:$pip:$speed\"; "
            "done"
        )
        res = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", t0.ssh_host, rail_probe_cmd],
            capture_output=True, text=True, check=False, timeout=15,
        )
        for ln in res.stdout.splitlines():
            if ln.startswith("RAIL:"):
                parts = ln.split(":")
                if len(parts) == 4:
                    nic_rails_live.append((parts[1], parts[2], max(0, int(parts[3])) * 1_000_000))
        if nic_rails_live:
            aggregate_bps = sum(r[2] for r in nic_rails_live) if all(r[2] for r in nic_rails_live) else None
            pairs = min(len(gids0), len(gids1))
            for idx_g in range(pairs):
                extra_links.append({
                    "u": gids0[idx_g],
                    "v": gids1[idx_g],
                    "transport": "nic_rail",
                    "bandwidth_bps": aggregate_bps // pairs if aggregate_bps else None,
                    "shared_capacity_bps": aggregate_bps,
                    "shared_pairs": pairs,
                    "allow_parallel": True,
                })
    return {
        "source": "live_cuda_p2p+nic_rails" if nic_rails_live else "live_cuda_p2p+ibv",
        "pool": "sm120",
        "gpu_count": next_nid - 1,
        "has_ib_hca": has_ib,
        "nic_rails": [{"local_ip": r[0], "peer_ip": r[1], "bandwidth_bps": r[2] or None} for r in nic_rails_live],
        "stats": [],
        "extra_links": extra_links,
        "node_models": node_models,
        "local_nodes_by_host": local_nodes_by_host,
    }


def _probe_live_pool_fabric(pool: PoolKind, targets: Sequence[PoolTarget], repo_root: Path) -> dict[str, Any]:
    """Query the literal live mesh topology for `pool` (zero static snapshots, zero synthetic rings)."""
    if pool == PoolKind.SM120:
        return _probe_sm120_pool_live(targets)

    probe_hosts: list[tuple[str, str]] = []
    if pool == PoolKind.M6:
        roster_p = repo_root / "etc" / "fleet-ops-roster.json"
        if roster_p.exists():
            try:
                roster = json.loads(roster_p.read_text(encoding="utf-8"))
                for nd in roster.get("nodes") or ():
                    nid_s = str(nd.get("id", "")).strip()
                    ssh_s = str(nd.get("ssh", "")).strip()
                    if nid_s.startswith("m6v") and ssh_s:
                        probe_hosts.append((nid_s, ssh_s))
            except Exception:
                pass
    if not probe_hosts:
        probe_hosts = [(t.host_id, t.ssh_host) for t in targets if t.ssh_host != "local"]
        if pool == PoolKind.TB5:
            seen_h = {h for h, _ in probe_hosts}
            for ood_t in OOD_SHARD_POOLS.get("tb5_ood", ()):
                if ood_t.host_id not in seen_h:
                    probe_hosts.append((ood_t.host_id, ood_t.ssh_host))
                    seen_h.add(ood_t.host_id)

    if not probe_hosts:
        return {"source": "live_local_single", "pool": pool, "stats": [], "extra_links": [], "node_models": {}, "local_nodes_by_host": {}}

    probe_tb_ip = (pool == PoolKind.M6)
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(probe_hosts)))) as ex:
        futs = [ex.submit(_probe_apple_node_live, sh, hid, probe_tb_ip=probe_tb_ip) for hid, sh in probe_hosts]
        for f in futs:
            try:
                records.append(f.result())
            except Exception:
                pass

    stats: list[dict[str, Any]] = []
    node_models: dict[str, str] = {}
    local_nodes_by_host: dict[str, int] = {}
    ll_to_nid: dict[str, int] = {}
    ll_to_iface: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not rec.get("ok"):
            continue
        st = rec.get("stat")
        nid = int(st.get("node", 0)) if isinstance(st, dict) and int(st.get("node", 0) or 0) > 0 else _fnv1a_32(str(rec["host_id"]))
        local_nodes_by_host[str(rec["host_id"])] = nid
        if rec.get("model"):
            node_models[str(nid)] = str(rec["model"])
        if isinstance(st, dict):
            stats.append({**st, "host_id": str(rec["host_id"]), "ssh_host": str(rec["ssh_host"])})
            for nd in st.get("nodes") or ():
                if isinstance(nd, dict) and nd.get("node") is not None and nd.get("model"):
                    node_models[str(int(nd["node"]))] = str(nd["model"])
        for ifc in rec.get("ifaces") or ():
            ll_to_nid[str(ifc["ll"])] = nid
            ll_to_iface[str(ifc["ll"])] = ifc

    ports: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:
        u = local_nodes_by_host.get(str(rec["host_id"]), 0)
        if not u:
            continue
        local = {ifc["iface"]: ifc for ifc in rec["ifaces"]}
        for pg in rec["pings"]:
            a, b = local.get(pg["iface"]), ll_to_iface.get(pg["ll"])
            v = ll_to_nid.get(pg["ll"])
            if not a or not b or not v or u == v:
                continue
            pair = (a["ll"], b["ll"]) if u < v else (b["ll"], a["ll"])
            if pair in ports:
                continue
            rates = [i["bandwidth_bps"] for i in (a, b) if i["bandwidth_bps"]]
            mtus = [i["mtu"] for i in (a, b) if i["mtu"]]
            ports[pair] = {
                "u": min(u, v), "v": max(u, v),
                "transport": "ip" if a["transport"] == b["transport"] == "ip" else "tcp",
                "mtu": min(mtus) if len(mtus) == 2 else None,
                "bandwidth_bps": min(rates) if rates else None, "allow_parallel": False,
            }
    extra_links = [ports[key] for key in sorted(ports)]

    src_lbl = "live_mesh_stat+ip_ping6" if (stats and extra_links) else ("live_mesh_stat" if stats else "live_ip_ping6")
    return {
        "source": src_lbl,
        "pool": pool,
        "stats": stats,
        "extra_links": extra_links,
        "node_models": node_models,
        "local_nodes_by_host": local_nodes_by_host,
    }


def _metal_run_timed_gpu_and_wall(exe: Any, x: Any) -> tuple[Any, float | None, float, str]:
    """Measure the full call and report a GPU span only from device timestamps."""
    from mesh_compiler.fabric_flow_ir import ExecutionTransport
    from mesh_compiler.metal_solved_exec import _ObjCRuntime

    transport = exe.active_transport
    k_names = tuple(str(k).lower() for k in exe.kernel_names)
    has_coprocessor = any("apple_ane" in k or "apple_sme2" in k for k in k_names)
    if has_coprocessor or transport is ExecutionTransport.PERSISTENT_MEGAKERNEL:
        t0 = time.perf_counter()
        out = exe.run(x)
        wall_us = (time.perf_counter() - t0) * 1e6
        return out, None, wall_us, "unavailable"

    if transport is ExecutionTransport.PERSISTENT_ICB:
        t0 = time.perf_counter()
        out = exe.run(x)
        wall_us = (time.perf_counter() - t0) * 1e6
        timing = exe.slot_timing((exe._step_gen - 1) % exe._gen_slots)
        source = str(timing["timing_source"])
        gpu_us = float(timing["gpu_us"])
        if source == "gpu_counters" and math.isfinite(gpu_us) and gpu_us > 0.0:
            return out, gpu_us, wall_us, source
        return out, None, wall_us, source

    rt = _ObjCRuntime.get()
    msg_f64 = rt.msg_double
    gpu_start, gpu_end = rt.sel(b"GPUStartTime"), rt.sel(b"GPUEndTime")
    t0 = time.perf_counter()
    pending = exe.submit_step(x)
    cmds = (pending.cmd, *pending.extra_cmds)
    handles = [rt.retain(c._cmd_buf) for c in cmds]
    try:
        out = exe.wait_step(pending)
        wall_us = (time.perf_counter() - t0) * 1e6
        spans = [(msg_f64(h, gpu_start), msg_f64(h, gpu_end)) for h in handles if h]
    finally:
        for h in handles:
            rt.release(h)
    if len(spans) == len(handles) and all(math.isfinite(e) and e > s > 0 for s, e in spans):
        gpu_us = (max(e for _, e in spans) - min(s for s, _ in spans)) * 1e6
        return out, gpu_us, wall_us, "command_buffer"
    return out, None, wall_us, "unavailable"


def _peak_bf16_tflops(node: Any) -> float:
    from mesh_compiler.hardware_model import HwOperand

    return node.mma_tflops(HwOperand.BF16)


def _launch_sm120_direct_cufuncs(
    exe: Any,
    x_dev: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Execute CompiledSM120MeshGraph directly via CUDA Driver cuLaunchKernel when native .so isn't built.

    Zero mocks: invokes the exact compiled sm_120a CUBIN CUfunctions produced by
    CompiledSM120MeshGraph._resolve_cu_func_entries(device) with exact slot buffers.
    """
    import torch
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.sm120_backend import SM120_GRAPH_OP_CU_FUNCTION
    from mesh_compiler.sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding, check_cuda_rc
    from mesh_compiler.solved_graph_executor import torch_dtype_nbytes

    exe._resolve_cu_func_entries(device)
    drv = CudaDriverBinding()
    cu_launch = drv.lib.cuLaunchKernel
    cu_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    cu_launch.restype = ctypes.c_int

    with allow_compiler_frontend("mesh_pareto_sm120_direct_alloc"):
        slot_bufs: list[Any] = [None] * exe.num_slots
        slot_ptrs: list[int] = [0] * exe.num_slots
        # Bind user input slot 0
        xc = x_dev if x_dev.is_contiguous() else x_dev.contiguous()
        slot_bufs[0] = xc
        slot_ptrs[0] = int(xc.data_ptr())
        # Bind param slots
        for sid, nm in exe._io_param_slots:
            pt = exe.param_tensors[nm]
            td = pt if (pt.device == device and pt.is_contiguous()) else pt.detach().to(device=device).contiguous()
            slot_bufs[sid] = td
            slot_ptrs[sid] = int(td.data_ptr())
        # Allocate remaining slots (outputs + scratch/arena)
        for sid in range(exe.num_slots):
            if slot_bufs[sid] is not None:
                continue
            base = int(exe.slot_alias_base[sid]) if sid < len(exe.slot_alias_base) else -1
            if base >= 0 and slot_bufs[base] is not None:
                slot_ptrs[sid] = slot_ptrs[base] + int(exe.slot_alias_offset[sid])
                slot_bufs[sid] = slot_bufs[base]
            else:
                nb = max(256, int(exe.slot_bytes[sid]))
                b = torch.zeros((nb,), dtype=torch.uint8, device=device)
                slot_bufs[sid] = b
                slot_ptrs[sid] = int(b.data_ptr())
        # Resolve any deferred aliases
        for sid in range(exe.num_slots):
            base = int(exe.slot_alias_base[sid]) if sid < len(exe.slot_alias_base) else -1
            if base >= 0:
                slot_ptrs[sid] = slot_ptrs[base] + int(exe.slot_alias_offset[sid])

        # Patch slot pointers into each _Sm120CuFuncEntry's arg_storage per op_desc.u[1]/u[2] slot maps
        cf_iter = iter(exe._cu_func_entries)
        for op_desc in exe.op_descs:
            if int(op_desc.op_kind) != int(SM120_GRAPH_OP_CU_FUNCTION):
                continue
            cf = next(cf_iter, None)
            if cf is None:
                break
            in_map = int(op_desc.u[1]) & 0xFFFFFFFFFFFFFFFF
            out_map = int(op_desc.u[2]) & 0xFFFFFFFFFFFFFFFF
            for k in range(int(op_desc.num_in)):
                pidx = (in_map >> (k * 8)) & 0xFF
                sid = int(op_desc.in_slots[k])
                if pidx != 0xFF and sid >= 0:
                    cf.arg_storage[pidx].value = slot_ptrs[sid]
            for k in range(int(op_desc.num_out)):
                pidx = (out_map >> (k * 8)) & 0xFF
                sid = int(op_desc.out_slots[k])
                if pidx != 0xFF and sid >= 0:
                    cf.arg_storage[pidx].value = slot_ptrs[sid]

        # Build output views (respecting any slot_alias_offset!) with fail-closed bounds check
        out_views: list[Any] = []
        for out_sid, out_nm, out_sh, out_dt in exe._io_output_specs:
            nb_out = (math.prod(out_sh) if out_sh else 1) * torch_dtype_nbytes(out_dt)
            out_off = int(exe.slot_alias_offset[out_sid]) if (out_sid < len(exe.slot_alias_base) and int(exe.slot_alias_base[out_sid]) >= 0) else 0
            flat_out = slot_bufs[out_sid].view(torch.uint8).reshape(-1)
            if out_off < 0 or out_off + nb_out > int(flat_out.numel()):
                raise ValueError(
                    f"SM120 direct output {out_nm!r} (slot={out_sid}, shape={out_sh}, dtype={out_dt}, nbytes={nb_out}) "
                    f"exceeds backing buffer bounds (offset={out_off}, total={int(flat_out.numel())})"
                )
            out_views.append(flat_out[out_off : out_off + nb_out].view(out_dt).view(out_sh))
        out_ret: Any = out_views[0] if len(out_views) == 1 else tuple(out_views)

    def _run_once(stream_ptr: int) -> Any:
        for cf in exe._cu_func_entries:
            gx, gy, gz = cf.grid
            bx, by, bz = cf.block
            rc = cu_launch(
                ctypes.c_void_p(int(cf.launch_desc.cu_func)),
                int(gx), int(gy), int(gz),
                int(bx), int(by), int(bz),
                int(cf.smem_bytes),
                ctypes.c_void_p(int(stream_ptr)),
                cf.param_ptrs,
                ctypes.c_void_p(0),
            )
            if rc != CUDA_SUCCESS:
                check_cuda_rc(rc, f"cuLaunchKernel({cf.kernel_name})")
        return out_ret

    return _run_once, (slot_bufs, out_views)


def _certify_single_program(
    spec: ProgramSpec,
    *,
    node: Any,
    available_cluster_ranks: int,
    n_trials: int,
    seed_offset: int,
) -> ProgramCertEntry:
    """Compile and execute one ProgramSpec on real Metal or SM120 silicon, returning full (mu, Sigma)."""
    import torch
    import mesh_compiler.codec_algebra as ca
    import mesh_compiler.graph_lowering_dp as _dp
    from mesh_compiler.basis_gauge_types import IdentityBasis, UnitGauge
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.tile_monoid_ir import LoweringISA

    EdgeStateCls = getattr(_dp, "PhysicalEdgeRepr", None) or getattr(_dp, "EdgeReprState")
    compile_to_solved_tile_graph = _dp.compile_to_solved_tile_graph

    is_sm120 = _is_cuda_node(node)
    peak_dram_bw_gbs = node.total_dram_bw_gbs
    peak_bf16_tf = _peak_bf16_tflops(node)
    req_w = int(spec.world_size)

    if req_w > 1:
        return _unavailable_tp_entry(spec, available_cluster_ranks, "Multi-rank TP measurements require the live fleet launcher")

    solved_codec_labels: dict[str, str] = {}
    rmse_limit = spec.max_rel_rmse
    try:
        ir_graph, wcodecs, params_cpu, x_cpu, output_names, pin_edges, local_flops, local_wbytes, build_meta = _build_ir(
            spec, seed_offset=13 if spec.topology == TopologyKind.TP_LINEAR else seed_offset
        )
        state_bf16 = EdgeStateCls(basis=IdentityBasis(), gauge=UnitGauge(), codec=ca.ATOM_WIRE_BF16)
        pinned = {nm: state_bf16 for nm in pin_edges if nm in ir_graph.values}

        from mesh_compiler.basis_gauge_types import ErrorBudget

        has_auto_codec = any(str(c).strip().lower() == "auto" for c in spec.codecs)
        # Fixed anchors must execute even when their measured error misses the target.
        error_budget = None
        if has_auto_codec:
            rmse_limit = spec.max_rel_rmse if spec.max_rel_rmse is not None else 0.05
            error_budget = ErrorBudget(max_total_kl=0.05, max_rel_rmse=rmse_limit)
        deferred_ms = []
        t_compile_0 = time.perf_counter()
        if has_auto_codec and spec.max_rel_rmse is not None and node.supports_isa(LoweringISA.APPLE_NAX):
            from mesh_compiler.algebra import ContractOp
            from mesh_compiler.codec_optimizer import measure_nax_contraction_moments

            operands = {"x": x_cpu, **params_cpu}
            moments_by_node = {}
            refined_edges = None
            with allow_compiler_frontend("mesh_pareto_measure_contraction"):
                for contraction in ir_graph.nodes:
                    if not isinstance(contraction.op, ContractOp):
                        continue
                    a_edge, w_edge = contraction.inputs[:2]
                    if a_edge not in operands or w_edge not in operands:
                        from mesh_compiler.dyadic_refinement import execute_dyadic, U
                        if refined_edges is None:
                            refined_edges = execute_dyadic(ir_graph, operands)
                        for edge in (a_edge, w_edge):
                            if edge not in operands:
                                operands[edge] = refined_edges[edge].q.float() / U
                    a, w = operands[a_edge], operands[w_edge]
                    if contraction.op.trans_a:
                        a = a.T.contiguous()
                    if not contraction.op.trans_b:
                        w = w.T.contiguous()
                    moments_by_node[contraction.attrs.node_id] = measure_nax_contraction_moments(a, w, node, record_deferred_ms=deferred_ms.append)
            ir_graph = ir_graph.derive(metadata={**ir_graph.metadata, "contraction_moments": moments_by_node})

            calibration_ms = (time.perf_counter() - t_compile_0) * 1e3
        else:
            calibration_ms = 0.0

        def solve(graph):
            return compile_to_solved_tile_graph(
                graph,
                node,
                input_names=["x"],
                output_names=output_names,
                pinned_edge_states=pinned,
                weight_codecs=wcodecs or None,
                error_budget=error_budget,
            )

        solve_start = time.perf_counter()
        solved = solve(ir_graph)
        solve_ms = (time.perf_counter() - solve_start) * 1e3
        total_calibration_ms = calibration_ms + math.fsum(deferred_ms)
        solved_codec_labels = {
            choice.node_id: choice.weight_codec.label()
            for choice in solved.dp_plan.choices.values() if choice.weight_codec is not None
        }

        compute_solved, compute_params, compute_x, compute_output_names = solved, params_cpu, x_cpu, output_names
        witness = None
        refinement_ms = 0.0

        def evaluate(out_val):
            nonlocal witness, refinement_ms
            start_refine = time.perf_counter()
            from mesh_compiler.dyadic_refinement import compare, refine
            outputs = out_val if isinstance(out_val, (tuple, list)) else [out_val]
            with allow_compiler_frontend("mesh_pareto_refine"):
                if witness is None:
                    witness = refine(compute_solved, compute_x, compute_params, output_names,
                                     build_meta.get("ad_dw_native_hadamard", False))
                result = {nm: compare(t, witness[nm]) for nm, t in zip(output_names, outputs, strict=True)}
                refinement_ms += (time.perf_counter() - start_refine) * 1e3
                return result

        def worst_snr(scores):
            return max(scores.values(), key=lambda s: s["distortion_mse"])["snr_db"]

        trial_gpu_us: list[float | None] = []
        trial_wall_us: list[float] = []
        ordinary_wall_us: list[float] = []
        ordinary_snr_db: float | None = None
        timing_sources: list[str] = []
        active_transport: str | None = None
        dispatch_count = 0
        transient_bytes = 0
        kernel_names: list[str] = []
        if not is_sm120:
            from mesh_compiler.fabric_flow_ir import ExecutionTransport
            from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

            def build_metal_graph(plan=compute_solved, *, sample_icb_counters: bool, packed_weights: Any = None) -> Any:
                counter_env = "MESH_METAL_ICB_GPU_COUNTERS"
                prior_counter_env = os.environ.get(counter_env)
                os.environ[counter_env] = "1" if sample_icb_counters else "0"
                try:
                    return CompiledMetalSolvedGraph(
                        plan,
                        node_arch=node,
                        param_tensors=compute_params,
                        packed_weights=packed_weights,
                        input_names=["x"],
                        output_names=compute_output_names,
                    )
                finally:
                    if prior_counter_env is None:
                        del os.environ[counter_env]
                    else:
                        os.environ[counter_env] = prior_counter_env

            def warm_metal_graph(graph: Any) -> Any:
                out = None
                t_warm0 = time.perf_counter()
                w_iters = 0
                while w_iters < 2 or ((time.perf_counter() - t_warm0) < 0.70 and w_iters < 32768):
                    out = graph.run(compute_x)
                    w_iters += 1
                return out

            def sample_ordinary_metal_wall(graph: Any) -> float | None:
                warm_metal_graph(graph)
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    output = graph.run(compute_x)
                    ordinary_wall_us.append((time.perf_counter() - t0) * 1e6)
                return worst_snr(evaluate(output))

            exe = build_metal_graph(sample_icb_counters=True)
            compile_ms = (time.perf_counter() - t_compile_0) * 1e3
            active_transport = exe.active_transport.value
            try:
                local_wbytes = exe.resident_weight_bytes
                dispatch_count = int(exe.dispatch_count)
                transient_bytes = int(getattr(exe, "arena_bytes", getattr(exe, "_arena_bytes", 0)) or 0)
                kernel_names = [str(k) for k in getattr(exe, "kernel_names", ())]
                warm_metal_graph(exe)
                sampled_icb = (
                    exe.active_transport is ExecutionTransport.PERSISTENT_ICB
                    and exe._native_lib.mesh_metal_graph_uses_gpu_counters(exe._native_graph)
                )
                for _ in range(n_trials):
                    output, g_us, w_us, source = _metal_run_timed_gpu_and_wall(exe, compute_x)
                    trial_gpu_us.append(g_us)
                    trial_wall_us.append(w_us)
                    timing_sources.append(source)
                scores = evaluate(output)
                if exe.active_transport is ExecutionTransport.DIRECT_CB or "command_buffer" in timing_sources:
                    ordinary_snr_db = sample_ordinary_metal_wall(exe)
            finally:
                exe.close()
            warm_start = time.perf_counter()
            warm = build_metal_graph(solve(ir_graph), sample_icb_counters=True, packed_weights=exe.packed_weights)
            warm_compile_ms = (time.perf_counter() - warm_start) * 1e3
            warm.close()
            if sampled_icb:
                ordinary = build_metal_graph(sample_icb_counters=False, packed_weights=exe.packed_weights)
                try:
                    if (ordinary.active_transport.value != active_transport
                            or ordinary.dispatch_count != dispatch_count
                            or list(ordinary.kernel_names) != kernel_names):
                        raise RuntimeError("Ordinary Metal run changed the sampled graph execution plan")
                    ordinary_snr_db = sample_ordinary_metal_wall(ordinary)
                finally:
                    ordinary.close()
        else:
            from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

            dev = torch.device("cuda:0")
            with allow_compiler_frontend("mesh_pareto_sm120_inputs"):
                x_d = compute_x.to(device=dev).contiguous()
                p_d = {k: v.to(device=dev).contiguous() for k, v in compute_params.items()}

            def build_cuda(plan):
                exe_sm = CompiledSM120MeshGraph(
                    plan, node=node, sample_inputs=[x_d], param_tensors=p_d,
                    input_names=["x"], output_names=compute_output_names,
                )
                try:
                    try:
                        exe_sm(x_d)
                        torch.cuda.synchronize(dev)
                        stream = torch.cuda.current_stream(dev).cuda_stream
                        run = lambda n: exe_sm.replay_captured(stream, n_reps=n)
                    except Exception:
                        direct, keepalive = _launch_sm120_direct_cufuncs(exe_sm, x_d, dev)

                        def run(n: int, _buffers=keepalive) -> Any:
                            for _ in range(n):
                                output = direct(torch.cuda.current_stream(dev).cuda_stream)
                            return output

                    return exe_sm, run
                except Exception:
                    exe_sm.close()
                    raise

            exe_sm, run = build_cuda(compute_solved)
            compile_ms = (time.perf_counter() - t_compile_0) * 1e3
            try:
                local_wbytes = sum(exe_sm.param_tensors[name].nbytes for _, name in exe_sm._io_param_slots)
                dispatch_count = len(getattr(exe_sm, "_cu_func_entries", ()) or getattr(exe_sm, "op_descs", ()))
                transient_bytes = max(0, sum(getattr(exe_sm, "slot_bytes", ())) - sum(t.numel() * t.element_size() for t in compute_params.values()))
                kernel_names = [str(getattr(cf, "kernel_name", "")) for cf in getattr(exe_sm, "_cu_func_entries", ())]
                for _ in range(10):
                    output = run(1)
                torch.cuda.synchronize(dev)

                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                run(1)
                ev_end.record()
                torch.cuda.synchronize(dev)
                n_rep = 10 if ev_start.elapsed_time(ev_end) < 0.2 else 1
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    ev_start.record()
                    output = run(n_rep)
                    ev_end.record()
                    torch.cuda.synchronize(dev)
                    trial_wall_us.append((time.perf_counter() - t0) * 1e6 / n_rep)
                    trial_gpu_us.append(ev_start.elapsed_time(ev_end) * 1e3 / n_rep)
                    timing_sources.append("cuda_event")
                scores = evaluate(output)

                for _ in range(10):
                    output = run(1)
                torch.cuda.synchronize(dev)
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    output = run(n_rep)
                    torch.cuda.synchronize(dev)
                    ordinary_wall_us.append((time.perf_counter() - t0) * 1e6 / n_rep)
                ordinary_snr_db = worst_snr(evaluate(output))
            finally:
                exe_sm.close()
            warm_start = time.perf_counter()
            warm, _ = build_cuda(solve(ir_graph))
            warm_compile_ms = (time.perf_counter() - warm_start) * 1e3
            warm.close()

        eff_flops = local_flops
        eff_wbytes = local_wbytes
        total_w_elems = max(1.0, sum(float(t.numel()) for t in compute_params.values()))
        eff_bytes = eff_wbytes + sum(edge.nbytes for edge in compute_solved.edges.values() if edge.is_input or edge.is_output)
        eff_peak_bw_gbs = peak_dram_bw_gbs
        eff_peak_bf16_tf = peak_bf16_tf
        snr_db = worst_snr(scores)
        per_out_snr_db = {k: v["snr_db"] for k, v in scores.items()}
        distortion_mse = max(v["distortion_mse"] for v in scores.values())
        bound = max(v["certified_rel_rmse_bound"] for v in scores.values())
        output_bytes = output_elems = 0.0
        solved_edge_bytes = 0.0
        solved_edge_elems = 0.0
        split_partial_edges: set[str] = set()
        for sop in (getattr(compute_solved, "ops", None) or ()):
            sop_a = sop.attrs
            if int((sop_a.split_stage if sop_a.split_stage is not None else 0) or 0) == 1:
                for _pk, pname in (sop_a.split_partial_edge_map or ()):
                    if isinstance(pname, str) and pname:
                        split_partial_edges.add(pname)
        for ename, edge in (getattr(compute_solved, "edges", None) or {}).items():
            if ename in params_cpu or ename in split_partial_edges:
                continue
            ne = float(getattr(edge, "num_elems", 0) or 0)
            nb = float(getattr(edge, "nbytes", 0) or 0)
            if ne > 0 and nb > 0:
                solved_edge_elems += ne
                solved_edge_bytes += nb
                if edge.is_output:
                    output_bytes += nb
                    output_elems += ne
        weight_bpe = 8 * eff_wbytes / total_w_elems
        legacy_graph_bpe = 8.0 * (eff_wbytes + solved_edge_bytes) / max(1.0, total_w_elems + solved_edge_elems)

        from mesh_pareto_stats import scheduled_work
        native_peak, native_op, native_engine = node.peak_native_mma_tflops()
        work = scheduled_work(compute_solved, node)
        physical_seconds = work["physical_seconds"]
        observed_gpu_us = [g for g in trial_gpu_us if g is not None]
        have_complete_gpu_timing = len(observed_gpu_us) == len(trial_wall_us)
        score_us = observed_gpu_us if have_complete_gpu_timing else trial_wall_us
        samples: list[list[float]] = []
        for g_us, w_us in zip(score_us, trial_wall_us):
            t_s = max(g_us * 1e-6, 1e-12)
            gpu_lat_per_item_us = g_us / float(max(1, spec.m)) if have_complete_gpu_timing else math.nan
            host_ovh_us = max(0.0, w_us - g_us) if have_complete_gpu_timing else math.nan
            throughput_tf = (eff_flops / t_s) * 1e-12
            achieved_bw_gbs = (eff_bytes / t_s) * 1e-9
            bw_util = achieved_bw_gbs / max(eff_peak_bw_gbs, 1e-6)
            pct_native = throughput_tf / native_peak
            flops_per_byte = eff_flops / max(eff_bytes, 1.0)
            samples.append([
                gpu_lat_per_item_us,
                host_ovh_us,
                -throughput_tf,
                -bw_util,
                -pct_native,
                -flops_per_byte,
                -1.0,
                0.0,
                weight_bpe,
                float(dispatch_count),
                compile_ms,
                distortion_mse,
            ])

        moments = KVectorMoments.from_samples(samples, DEFAULT_AXES)
        sorted_score = sorted(score_us)
        sorted_wall = sorted(trial_wall_us)
        if not ordinary_wall_us:
            ordinary_wall_us = trial_wall_us
            ordinary_snr_db = snr_db
        sorted_ordinary_wall = sorted(ordinary_wall_us)
        med_ordinary_wall_us = sorted_ordinary_wall[len(sorted_ordinary_wall) // 2]
        med_score_us = sorted_score[len(sorted_score) // 2]
        med_gpu_us = med_score_us if have_complete_gpu_timing else None
        med_wall_us = sorted_wall[len(sorted_wall) // 2]
        split_k_max = 1
        for sop in (getattr(compute_solved, "ops", None) or ()):
            sk_v = int(getattr(getattr(sop, "plan", None), "split_factor", 1) or 1)
            sop_a = sop.attrs
            sk_v = max(sk_v, int((sop_a.split_k if sop_a.split_k is not None else sop_a.splits if sop_a.splits is not None else 1) or 1))
            split_k_max = max(split_k_max, sk_v)
        eg_rep = getattr(compute_solved, "egraph_report", None)
        eg_sum = eg_rep.to_summary_dict() if (eg_rep is not None and hasattr(eg_rep, "to_summary_dict")) else {}
        peak_live_bytes = int(getattr(compute_solved, "transient_peak_bytes", transient_bytes) or transient_bytes)
        extra_payload: dict[str, Any] = {
            "available_axes": list(moments.available_axes),
            "gpu_lat_per_item_us": med_gpu_us / spec.m if med_gpu_us is not None else None,
            "host_overhead_us": sorted(s[1] for s in samples)[len(samples)//2] if have_complete_gpu_timing else None,
            "resident_weight_bytes": int(local_wbytes),
            "extra_weight_layout_bytes": exe.extra_weight_layout_bytes if not is_sm120 else None,
            "median_gpu_us": round(med_gpu_us, 3) if med_gpu_us is not None else None,
            "median_wall_us": round(med_wall_us, 3),
            "median_gpu_tflops": round(eff_flops / (med_gpu_us * 1e6), 3) if med_gpu_us is not None else None,
            "median_wall_tflops": round(eff_flops / (med_wall_us * 1e6), 3),
            "sampled_wall_us": [round(us, 3) for us in trial_wall_us],
            "uninstrumented_wall_us": [round(us, 3) for us in ordinary_wall_us],
            "median_uninstrumented_wall_us": round(med_ordinary_wall_us, 3),
            "median_uninstrumented_wall_tflops": round(eff_flops / (med_ordinary_wall_us * 1e6), 3),
            "uninstrumented_snr_db": ordinary_snr_db,
            "median_us": round(med_score_us, 3),
            "timing_source": timing_sources,
            "pareto_timing_source": "gpu" if have_complete_gpu_timing else "wall_clock",
            "active_transport": active_transport,
            "compile_ms": compile_ms,
            "warm_compile_ms": warm_compile_ms,
            "calibration_ms": total_calibration_ms,
            "calibration_setup_ms": calibration_ms,
            "deferred_calibration_ms": total_calibration_ms - calibration_ms,
            "total_calibration_ms": total_calibration_ms,
            "weight_bpe": weight_bpe,
            **work,
            "host_io_bpe": 8 * compute_x.element_size(),
            "legacy_graph_bpe": legacy_graph_bpe,
            "native_mma_peak": native_peak, "native_operand": native_op.value, "native_engine": native_engine,
            "physical_mma_util": (statistics.mean(physical_seconds / (us * 1e-6) for us in score_us)
                                  if physical_seconds is not None and have_complete_gpu_timing else None),
            "pct_bf16_ref": -moments.mean[2] / eff_peak_bf16_tf if eff_peak_bf16_tf else None,
            "output_bpe": 8 * output_bytes / max(1, output_elems),
            "cold_synthesis_ms": compile_ms,
            "first_compile_ms": compile_ms,
            "solve_ms": solve_ms,
            "compile_samples": 2,
            "effective_bpe": weight_bpe,
            "total_flops": eff_flops,
            "total_bytes": round(eff_bytes, 1),
            "dram_traffic_bytes": round(eff_bytes + 2.0 * float(transient_bytes), 1),
            "solved_op_count": int(len(getattr(compute_solved, "ops", ()) or ())),
            "peak_live_bytes": peak_live_bytes,
            "split_k_factor": split_k_max,
            "live_multi_gpu_ranks": 1,
            "kernel_names": kernel_names[:8],
            "solved_codec_label": ", ".join(solved_codec_labels.values()),
            "solved_codec_labels": solved_codec_labels,
            "snr_db": snr_db, "distortion_mse": distortion_mse,
            "verification_mode": "same_representation_autobisection",
            "refinement_ms": refinement_ms,
            "refinement": scores, "refinement_codec": "dyadic_q50_i128",
            "requested_max_rel_rmse": spec.max_rel_rmse, "effective_max_rel_rmse": rmse_limit,
            "certified_rel_rmse_bound": bound,
            "budget_satisfied": None if rmse_limit is None else bound <= rmse_limit,
        }
        if rmse_limit is not None:
            extra_payload["max_rel_rmse"] = rmse_limit
        if spec.outlier_channels:
            extra_payload["activation_outlier_energy_fraction"] = build_meta["activation_outlier_energy_fraction"]
            extra_payload["weight_outlier_energy_fraction"] = build_meta["weight_outlier_energy_fraction"]
        if len(per_out_snr_db) > 1 or spec.topology in (TopologyKind.AD_LINEAR_BWD, TopologyKind.AD_GATE_UP_BWD):
            extra_payload["per_grad_snr_db"] = per_out_snr_db
            extra_payload["min_grad_snr_db"] = snr_db
            extra_payload["bwd_transient_bytes"] = int(transient_bytes)
            extra_payload["remat_checkpoint_count"] = int(build_meta.get("remat_checkpoint_count", 0))
        if eg_sum:
            extra_payload["egraph_ortho_pairs_cancelled"] = int(len(eg_sum.get("cancelled_ortho_pairs") or ()))
            extra_payload["egraph_nodes_removed"] = int(eg_sum.get("nodes_removed", 0) or 0)
            extra_payload["egraph_rewrites_applied"] = int(eg_sum.get("rewrites_applied", 0) or 0)
        return ProgramCertEntry(
            program_id=spec.program_id,
            is_reference=spec.is_reference,
            topology=spec.topology,
            shape=(spec.m, spec.d_in, spec.d_out, spec.d_hidden),
            codecs=spec.codecs,
            requested_world_size=req_w,
            available_world_size=available_cluster_ranks,
            realized_world_size=1,
            hw_utilization_frac=1.0,
            dispatch_count=dispatch_count,
            transient_bytes=transient_bytes,
            realized_snr_db=snr_db,
            moments=moments,
            status="OK",
            error="",
            extra=extra_payload,
        )
    except Exception as exc:
        zero_m = KVectorMoments(
            axes=DEFAULT_AXES,
            mean=(1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 32.0, 1e6, 1e6, 1e6),
            cov=tuple(tuple(0.0 for _ in DEFAULT_AXES) for _ in DEFAULT_AXES),
            n_trials=0,
        )
        return ProgramCertEntry(
            program_id=spec.program_id,
            is_reference=spec.is_reference,
            topology=spec.topology,
            shape=(spec.m, spec.d_in, spec.d_out, spec.d_hidden),
            codecs=spec.codecs,
            requested_world_size=req_w,
            available_world_size=available_cluster_ranks,
            realized_world_size=0,
            hw_utilization_frac=0.0,
            dispatch_count=0,
            transient_bytes=0,
            realized_snr_db=None,
            moments=zero_m,
            status="ERROR",
            error=f"{type(exc).__name__}: {exc}",
            extra={"requested_max_rel_rmse": spec.max_rel_rmse, "effective_max_rel_rmse": rmse_limit, "solved_codec_label": ", ".join(solved_codec_labels.values()), "solved_codec_labels": solved_codec_labels},
        )


def _git_metadata(repo_root: Path, git_rev: str) -> tuple[str, str, bool]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    if git_rev and git_rev.upper() != "WORKTREE":
        sha = _run(["rev-parse", git_rev]) or git_rev
        parent = _run(["rev-parse", f"{sha}^"]) or ""
        return sha, parent, False
    sha = _run(["rev-parse", "HEAD"]) or "unknown"
    parent = _run(["rev-parse", "HEAD^"]) or ""
    dirty = bool(_run(["status", "--porcelain", "--", "compiler/mesh_compiler"]))
    return sha, parent, dirty


def _entry_frontier(entries):
    groups = {}
    for i, entry in enumerate(entries):
        if entry.budget_satisfied is not False:
            groups.setdefault(entry.moments.available_axes, []).append(i)
    return sorted(indices[j] for axes, indices in groups.items()
                  for j in pareto_frontier_indices([entries[i].moments.project(axes).mean for i in indices]))


def _summarize_certificate(
    entries: Sequence[ProgramCertEntry], available_ranks: int, *,
    live_fabric_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ok = [e for e in entries if e.status == "OK"]
    ref_ok = [e for e in ok if e.is_reference]
    rand_ok = [e for e in ok if not e.is_reference]
    tp_entries = [e for e in ok if e.topology == TopologyKind.TP_LINEAR]
    max_realized_w = max((e.realized_world_size for e in tp_entries), default=1)
    idx_host = DEFAULT_AXES.index("host_overhead_us")
    idx_tf = DEFAULT_AXES.index("neg_throughput_tf")
    idx_bwu = DEFAULT_AXES.index("neg_bw_util")
    idx_roof = DEFAULT_AXES.index("neg_pct_native_mma_roof")
    peak_tf = max((-e.moments.mean[idx_tf] for e in ok), default=0.0)
    ok_snr20 = [e for e in ok if e.budget_satisfied is not False and e.snr_value >= REALISTIC_SNR_MIN_DB]
    peak_tf_snr20 = max((-e.moments.mean[idx_tf] for e in ok_snr20), default=0.0)
    peak_pct_native_mma = max((-e.moments.mean[idx_roof] for e in ok), default=0.0)
    peak_bw_util = max((-e.moments.mean[idx_bwu] for e in ok), default=0.0)
    bws = sorted(-e.moments.mean[idx_bwu] for e in ok)
    med_bw_util = bws[len(bws) // 2] if bws else 0.0
    hosts = sorted(e.moments.mean[idx_host] for e in ok if math.isfinite(e.moments.mean[idx_host]))
    med_host_us = hosts[len(hosts) // 2] if hosts else None
    proj_hvs: dict[str, float] = {}
    for pname, paxes in TRADEOFF_PROJECTIONS.items():
        pts = [e.moments.project(paxes).mean for e in ok if e.budget_satisfied is not False and e.moments.covers(paxes)]
        front = [pts[i] for i in pareto_frontier_indices(pts)]
        hv, _, _, _ = normalized_hypervolume_diff(front, front, n_samples=4096)
        proj_hvs[pname] = round(hv, 5)
    pts_s20 = [e.moments.project(REALISTIC_SNR_AXES).mean for e in ok_snr20 if e.moments.covers(REALISTIC_SNR_AXES)]
    front_s20 = [pts_s20[i] for i in pareto_frontier_indices(pts_s20)]
    hv_s20, _, _, _ = normalized_hypervolume_diff(front_s20, front_s20, n_samples=4096)
    proj_hvs["realistic_snr_ge_20db"] = round(hv_s20, 5)
    live_dist_entries = [e for e in entries if e.extra.get("live_dist_executed")]
    live_dist_ok = [e for e in live_dist_entries if e.status == "OK"]
    live_relay_verified = any(bool(e.extra.get("relay_verified")) for e in live_dist_ok)
    live_vcoll_verified = any(bool(e.extra.get("vcoll_verified")) for e in live_dist_ok)
    return {
        **{key: value for key, value in (live_fabric_summary or {}).items() if key.startswith("live_fabric_")},
        "total_programs": len(entries),
        "ok_programs": len(ok),
        "budget_misses": [e.program_id for e in ok if e.budget_satisfied is False],
        "error_programs": len(entries) - len(ok),
        "ref_ok": len(ref_ok),
        "rand_ok": len(rand_ok),
        "live_dist_ok": len(live_dist_ok),
        "live_dist_total": len(live_dist_entries),
        "live_relay_verified": live_relay_verified,
        "live_vcoll_verified": live_vcoll_verified,
        "max_realized_world_size": max_realized_w,
        "available_cluster_ranks": available_ranks,
        "cluster_tp_coverage_frac": round(float(max_realized_w) / float(max(1, available_ranks)), 4),
        "peak_tflops": round(peak_tf, 3),
        "peak_tflops_snr20": round(peak_tf_snr20, 3),
        "peak_pct_native_mma_roof": round(peak_pct_native_mma * 100.0, 2),
        "peak_bw_util": round(peak_bw_util, 4),
        "median_bw_util": round(med_bw_util, 4),
        "median_host_overhead_us": round(med_host_us, 2) if med_host_us is not None else None,
        "projection_hv_self": proj_hvs,
    }


def _cuda_worker_loop(conn: Any, cfg: dict[str, Any]) -> None:
    """Persistent spawned CUDA worker that isolates sticky CUDA context faults."""
    from mesh_compiler.hardware_model import get_node_arch

    node = get_node_arch(cfg["sku"])
    while True:
        msg = conn.recv()
        if msg is None:
            break
        spec, seed_offset = msg
        entry = _certify_single_program(
            spec, node=node, available_cluster_ranks=cfg["cluster_ranks"],
            n_trials=cfg["trials"], seed_offset=seed_offset,
        )
        poisoned = (
            entry.status != "OK"
            and any(k in entry.error.lower() for k in ("illegal memory access", "cudaerror", "device-side assert", "acceleratorerror"))
        )
        conn.send((entry, poisoned))
        if poisoned:
            break


def cmd_certify(args: argparse.Namespace) -> int:
    from mesh_compiler.hardware_model import get_node_arch

    node = get_node_arch(args.sku)
    is_cuda = _is_cuda_node(node)
    gpu_count = 1
    if is_cuda:
        import torch
        gpu_count = max(1, int(torch.cuda.device_count()))

    git_sha = args.git_sha or "unknown"
    parent_sha = args.parent_sha or ""
    git_dirty = bool(args.git_dirty)
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    day_key = ts_utc[:10]
    fresh_seed = int(hashlib.sha256(f"{git_sha}:{day_key}:{args.pool}".encode("utf-8")).hexdigest()[:16], 16)
    tp_ladder = tuple(int(x) for x in args.tp_ladder.split(",") if x.strip()) if args.tp_ladder else default_tp_ladder_for_ranks(args.cluster_ranks)

    if getattr(args, "ood_only", False):
        ood_seed = int(args.ood_seed) if args.ood_seed else int(args.rolling_seed) ^ 0x00D5EEED
        specs, domain_hash = generate_ood_shard_domain(
            pool=args.pool,
            seed=ood_seed,
            total_count=int(args.ood_total or args.ood_count),
            offset=int(args.ood_offset),
            count=int(args.ood_count),
        )
    else:
        specs, domain_hash = generate_certified_domain(
            available_cluster_ranks=args.cluster_ranks,
            tp_ladder=tp_ladder,
            rolling_seed=args.rolling_seed,
            fresh_seed=fresh_seed,
            n_rolling=args.n_rolling,
            n_fresh=args.n_fresh,
        )

    entries: list[ProgramCertEntry] = []

    live_fabric_data: dict[str, Any] | None = None
    lf_path = str(getattr(args, "live_fabric_json", "") or "").strip()
    if lf_path:
        lf_file = Path(lf_path).expanduser()
        if lf_file.exists():
            try:
                live_fabric_data = json.loads(lf_file.read_text(encoding="utf-8"))
            except Exception:
                live_fabric_data = None

    worker_ctx = mp.get_context("spawn") if is_cuda else None
    worker_cfg = {"sku": args.sku, "cluster_ranks": args.cluster_ranks, "trials": args.trials}
    w_proc: Any = None
    w_conn: Any = None

    def _ensure_cuda_worker() -> None:
        nonlocal w_proc, w_conn
        if w_proc is not None and w_proc.is_alive():
            return
        assert worker_ctx is not None
        p_conn, c_conn = worker_ctx.Pipe()
        w_proc = worker_ctx.Process(target=_cuda_worker_loop, args=(c_conn, worker_cfg))
        w_proc.start()
        c_conn.close()
        w_conn = p_conn

    def _stop_cuda_worker() -> None:
        nonlocal w_proc, w_conn
        if w_conn is not None:
            try:
                w_conn.send(None)
            except Exception:
                pass
            try:
                w_conn.close()
            except Exception:
                pass
            w_conn = None
        if w_proc is not None:
            w_proc.join(timeout=3.0)
            if w_proc.is_alive():
                w_proc.terminate()
                w_proc.join(timeout=2.0)
            w_proc = None

    try:
        for idx, spec in enumerate(specs):
            if is_cuda:
                _ensure_cuda_worker()
                try:
                    w_conn.send((spec, _program_seed_offset(idx)))
                    entry, poisoned = w_conn.recv()
                except EOFError:
                    zero_m = KVectorMoments(
                        axes=DEFAULT_AXES,
                        mean=(1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 32.0, 1e6, 1e6, 1e6),
                        cov=tuple(tuple(0.0 for _ in DEFAULT_AXES) for _ in DEFAULT_AXES),
                        n_trials=0,
                    )
                    entry = ProgramCertEntry(
                        spec.program_id, spec.is_reference, spec.topology,
                        (spec.m, spec.d_in, spec.d_out, spec.d_hidden), spec.codecs,
                        int(spec.world_size), args.cluster_ranks, 0, 0.0, 0, 0, None,
                        zero_m, status="ERROR", error="CUDA worker crashed", extra={},
                    )
                    poisoned = True
                if poisoned:
                    _stop_cuda_worker()
            else:
                entry = _certify_single_program(
                    spec, node=node, available_cluster_ranks=args.cluster_ranks,
                    n_trials=args.trials, seed_offset=_program_seed_offset(idx),
                )
            entries.append(entry)
            if getattr(args, "stream_progress", False):
                event = {"domain": domain_hash, "index": idx, "total": len(specs), "entry": entry.to_dict()}
                print("MESH_PROGRESS " + json.dumps(event), flush=True)
            if args.verbose:
                tf = -entry.moments.mean[DEFAULT_AXES.index("neg_throughput_tf")]
                bwu = -entry.moments.mean[DEFAULT_AXES.index("neg_bw_util")]
                host_ovh = entry.moments.mean[DEFAULT_AXES.index("host_overhead_us")]
                roof_pct = -entry.moments.mean[DEFAULT_AXES.index("neg_pct_native_mma_roof")] * 100.0
                gpu_us = entry.extra.get("median_gpu_us")
                timing = f"gpu={gpu_us:.1f}us host={host_ovh:.1f}us" if gpu_us is not None else "gpu=unavailable"
                print(
                    f"  [{args.host_id}/{args.pool}] {spec.program_id:22s} status={entry.status:5s} "
                    f"W={entry.realized_world_size}/{entry.requested_world_size} disp={entry.dispatch_count} "
                    f"{timing} wall={entry.extra.get('median_wall_us', 0):.1f}us "
                    f"tf={tf:.2f} ({roof_pct:.0f}%MMA) bwu={bwu:.3f} snr={entry.snr_value:.1f}dB"
                    + (f" budget_satisfied={entry.budget_satisfied}" if entry.budget_satisfied is not None else "")
                    + (f" err={entry.error}" if entry.error else ""),
                    file=sys.stderr,
                )
    finally:
        _stop_cuda_worker()

    ok_entries = [e for e in entries if e.status == "OK"]
    hull_idx = _entry_frontier(ok_entries)
    hull_ids = tuple(ok_entries[i].program_id for i in hull_idx)
    summary = _summarize_certificate(entries, args.cluster_ranks)
    if isinstance(live_fabric_data, dict):
        summary["live_fabric_source"] = str(live_fabric_data.get("source", ""))
        summary["live_fabric_stats_count"] = len(live_fabric_data.get("stats") or ())
        summary["live_fabric_extra_links_count"] = len(live_fabric_data.get("extra_links") or ())

    cert = ParetoCertificate(
        schema_version=CERT_SCHEMA_VERSION,
        git_sha=git_sha,
        parent_sha=parent_sha,
        git_dirty=git_dirty,
        timestamp_utc=ts_utc,
        host_id=args.host_id,
        pool=args.pool,
        hw_model=args.hw_model or platform.machine(),
        node_sku=args.sku,
        gpu_count=gpu_count,
        available_cluster_ranks=args.cluster_ranks,
        domain_spec_hash=domain_hash,
        rolling_seed=args.rolling_seed,
        fresh_seed=fresh_seed,
        entries=tuple(entries),
        hull_program_ids=hull_ids,
        summary=summary,
    )

    line = cert.to_json_line()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(line + "\n", encoding="utf-8")
    elif args.ledger:
        append_certificate(Path(args.ledger), cert)
    else:
        sys.stdout.write(line + "\n")
    return 0


def _prepare_stage_dir(
    repo_root: Path, stage_dir: Path, git_rev: str, *, committed_driver: bool = False,
) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    if git_rev and git_rev.upper() != "WORKTREE":
        cmd = [
            "git", "-C", str(repo_root), "archive", git_rev,
            "compiler/mesh_compiler",
            "etc/node-capabilities.json",
            "etc/air-capabilities.json",
            "rdma/mesh-codec.h",
            "rdma/mesh-as4-ane.h",
        ]
        if committed_driver:
            cmd.extend(("bin/mesh-pareto-certify.py", "bin/mesh_pareto_stats.py", "bin/mesh_pareto_dist.py"))
        arc = subprocess.run(cmd, capture_output=True, check=False)
        if arc.returncode != 0:
            raise RuntimeError(f"git archive {git_rev} failed: {arc.stderr.decode('utf-8', errors='replace')}")
        tar = subprocess.run(["tar", "-x", "-C", str(stage_dir)], input=arc.stdout, capture_output=True, check=False)
        if tar.returncode != 0:
            raise RuntimeError(f"tar extract failed: {tar.stderr.decode('utf-8', errors='replace')}")
    else:
        shutil.copytree(repo_root / "compiler" / "mesh_compiler", stage_dir / "compiler" / "mesh_compiler")
        (stage_dir / "etc").mkdir(parents=True, exist_ok=True)
        for fn in ("node-capabilities.json", "air-capabilities.json"):
            shutil.copy2(repo_root / "etc" / fn, stage_dir / "etc" / fn)
        (stage_dir / "rdma").mkdir(parents=True, exist_ok=True)
        for fn in ("mesh-codec.h", "mesh-as4-ane.h"):
            shutil.copy2(repo_root / "rdma" / fn, stage_dir / "rdma" / fn)
    if not committed_driver:
        (stage_dir / "bin").mkdir(parents=True, exist_ok=True)
        for name in ("mesh-pareto-certify.py", "mesh_pareto_stats.py", "mesh_pareto_dist.py"):
            shutil.copy2(repo_root / "bin" / name, stage_dir / "bin" / name)


def _prepare_remote_branch(
    host: str, stage_dir: str, branch: str, git_sha: str, live_fabric: str,
) -> None:
    repo = f"{stage_dir}/repo"
    cmd = (
        f"mkdir -p {stage_dir} && "
        f'git clone --quiet --no-local --single-branch --branch {shlex.quote(branch)} -- "$HOME/mesh" {repo} && '
        f'test "$(git -C {repo} rev-parse HEAD)" = {shlex.quote(git_sha)} && '
        f'test "$(git -C {repo} symbolic-ref --short HEAD)" = {shlex.quote(branch)} && '
        f'git -C {repo} status --porcelain --untracked-files=all > {stage_dir}/git-status && '
        f"test ! -s {stage_dir}/git-status && "
        f"cat > {stage_dir}/live_fabric_tb5.json"
    )
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
        input=live_fabric, capture_output=True, text=True, check=False, timeout=120,
    )
    if res.returncode:
        raise RuntimeError(
            f"{host}: clean checkout of {branch} at {git_sha} failed against ~/mesh "
            f"(exit {res.returncode}): {res.stderr.strip()}"
        )


def _checkpoint(path: Path, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time_ns": time.time_ns(), **event}) + "\n")


def _collect_target(cmd, target, progress, env=None):
    # Drain stdout continuously. Stderr cannot fill a pipe while the host is compiling.
    line = None
    with TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=log, text=True) as child:
            for data in child.stdout:
                if data.startswith("MESH_PROGRESS "):
                    _checkpoint(progress, {"phase": "program", **json.loads(data.split(" ", 1)[1])})
                elif data.lstrip().startswith("{"):
                    line = data
        log.seek(0)
        logs = log.read()
    if child.returncode or line is None:
        return target, None, f"certify on {target.host_id} exited {child.returncode} without a usable certificate: {logs[-800:]}"
    return target, ParetoCertificate.from_json_line(line), logs


def _run_target_cert(
    target: PoolTarget,
    *,
    local_stage: Path,
    git_sha: str,
    parent_sha: str,
    git_dirty: bool,
    trials: int,
    n_rolling: int,
    n_fresh: int,
    rolling_seed: int,
    verbose: bool,
    progress_dir: Path,
    extra_flags: Sequence[str] = (),
    checkout_stage: str = "",
) -> tuple[PoolTarget, ParetoCertificate | None, str]:
    progress = progress_dir / f"{target.pool}-{target.host_id}.jsonl"
    _checkpoint(progress, {"phase": "start", "host": target.host_id, "pool": target.pool, "revision": git_sha, "dirty": git_dirty, "trials": trials, "rolling_seed": rolling_seed})
    tp_str = ",".join(str(w) for w in target.tp_ladder)
    common_flags = [
        "certify", "--stream-progress",
        "--pool", target.pool,
        "--sku", target.node_sku,
        "--host-id", target.host_id,
        "--hw-model", target.hw_model,
        "--cluster-ranks", str(target.available_cluster_ranks),
        "--tp-ladder", tp_str,
        "--link-transport", target.link_transport,
        "--link-bw-gbs", str(target.link_bw_gbs),
        "--link-lat-us", str(target.link_lat_us),
        "--inter-node-bw-gbs", str(target.inter_node_bw_gbs),
        "--inter-node-lat-us", str(target.inter_node_lat_us),
        "--trials", str(trials),
        "--n-rolling", str(n_rolling),
        "--n-fresh", str(n_fresh),
        "--rolling-seed", str(rolling_seed),
        "--git-sha", git_sha,
        "--parent-sha", parent_sha,
        *extra_flags,
    ]
    if git_dirty:
        common_flags.append("--git-dirty")
    if verbose:
        common_flags.append("--verbose")

    if target.ssh_host == "local":
        env = dict(os.environ)
        env["PYTHONPATH"] = str(local_stage / "compiler")
        lf_local = local_stage / f"live_fabric_{target.pool}.json"
        loc_flags = list(common_flags) + (["--live-fabric-json", str(lf_local)] if lf_local.exists() else [])
        cmd = [target.python_bin, str(local_stage / "bin" / "mesh-pareto-certify.py"), *loc_flags]
        return _collect_target(cmd, target, progress, env)

    stage_name = f"mesh-pareto-worker-{uuid4().hex}"
    remote_dir = f"{checkout_stage}/repo" if checkout_stage else f"~/{stage_name}"
    try:
        if not checkout_stage:
            mk = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target.ssh_host, f"mkdir {remote_dir}"],
                capture_output=True, text=True, check=False,
            )
            if mk.returncode != 0:
                return target, None, f"ssh mkdir failed on {target.ssh_host}: {mk.stderr.strip()}"
            rs = subprocess.run(
                ["rsync", "-az", "--delete", "--exclude", "__pycache__", "--exclude", "*.pyc", f"{local_stage}/", f"{target.ssh_host}:{stage_name}/"],
                capture_output=True, text=True, check=False,
            )
            if rs.returncode != 0:
                return target, None, f"rsync failed to {target.ssh_host}: {rs.stderr.strip()}"
        lf_local = local_stage / f"live_fabric_{target.pool}.json"
        flag_str = shlex.join(common_flags)
        if lf_local.exists():
            flag_str += f" --live-fabric-json {checkout_stage or remote_dir}/live_fabric_{target.pool}.json"
        remote_cmd = f"PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={remote_dir}/compiler {target.python_bin} {remote_dir}/bin/mesh-pareto-certify.py {flag_str}"
        return _collect_target(["ssh", "-o", "BatchMode=yes", target.ssh_host, remote_cmd], target, progress)
    finally:
        if not checkout_stage:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target.ssh_host, f"rm -rf {remote_dir}"],
                capture_output=True, text=True, check=False,
            )


def cmd_dist_worker(args: argparse.Namespace) -> int:
    from mesh_pareto_dist import (
        _parse_int_csv,
        run_metal_dist_worker,
        run_metal_tcp_dist_worker,
        run_metal_tp_worker,
        run_sm120_dist_worker,
        run_sm120_host_4gpu_worker,
    )

    sh_rows = _parse_int_csv(args.shard_rows)
    relays = _parse_int_csv(args.relay_ranks)
    if args.mode == DistMode.TP_LINEAR:
        from mesh_compiler.fabric_flow_ir import TpRankCandidate

        payload = json.loads(args.tp_plan)
        spec_data = payload["spec"]
        spec_data["codecs"] = tuple(spec_data["codecs"])
        spec = ProgramSpec(**spec_data)
        def rank_candidate(raw: dict[str, Any]) -> TpRankCandidate:
            return TpRankCandidate(**{key: tuple(value) for key, value in raw.items()})

        res = run_metal_tp_worker(
            rank=args.rank, comm_id=args.comm_id, rows=spec.m, cols=spec.d_out,
            candidate=rank_candidate(payload["candidate"]), requested_world_size=spec.world_size, trials=args.trials,
            candidates=tuple(rank_candidate(raw) for raw in payload["candidates"]),
            build_shard=lambda node, start_k, local_k: _build_metal_tp_shard(spec, node, start_k, local_k),
        )
    elif args.backend == "metal":
        res = run_metal_dist_worker(
            mode=args.mode,
            rank=args.rank,
            world_size=args.world_size,
            comm_id=args.comm_id,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            wire_codec=args.wire_codec,
            trials=args.trials,
        )
    elif args.backend == "metal_tcp":
        peer_addrs = [s.strip() for s in str(args.peer_addrs or "").split(",") if s.strip()]
        res = run_metal_tcp_dist_worker(
            mode=args.mode,
            rank=args.rank,
            world_size=args.world_size,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            peer_addrs=peer_addrs,
            base_port=int(args.base_port),
            trials=args.trials,
        )
    elif args.backend == "sm120_4gpu":
        loc_ips = [s.strip() for s in str(args.local_ips or "").split(",") if s.strip()]
        peer_ips = [s.strip() for s in str(args.peer_ips or "").split(",") if s.strip()]
        res = run_sm120_host_4gpu_worker(
            mode=args.mode,
            host_idx=int(args.host_idx),
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            local_ips=loc_ips,
            peer_ips=peer_ips,
            base_port=int(args.base_port),
            trials=args.trials,
        )
    else:
        res = run_sm120_dist_worker(
            mode=args.mode,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            trials=args.trials,
        )
    print(json.dumps(res, sort_keys=True, allow_nan=False), flush=True)
    return 0 if res.get("ok") else 1


def cmd_fleet(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    progress_dir = ledger_path.parent / ".progress" / uuid4().hex
    progress_dir.mkdir(parents=True)
    print(f"Partial results in {progress_dir}", file=sys.stderr, flush=True)
    want_pools = {PoolKind(p.strip().lower()) for p in args.pools.split(",") if p.strip()}
    want_hosts = {h.strip() for h in (args.hosts or "").split(",") if h.strip()}
    targets = [t for t in FLEET_TARGETS if t.pool in want_pools and (not want_hosts or t.host_id in want_hosts)]
    if not targets:
        print(f"No fleet targets matched --pools={args.pools!r}", file=sys.stderr)
        return 2

    git_sha, parent_sha, git_dirty = _git_metadata(repo_root, args.git_rev)
    checkout_stage = ""
    checkout_hosts: set[str] = set()
    branch = ""
    if want_pools == {PoolKind.TB5} and args.git_rev == "HEAD":
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "symbolic-ref", "--short", "HEAD"], text=True,
        ).strip()
        checkout_stage = f"~/.cache/mesh/pareto-checkout-{uuid4().hex}"
    local_stage = Path.home() / f".cache/mesh/pareto-stage-{os.getpid()}"
    print(f"Minting Pareto certificates for rev={args.git_rev} (sha={git_sha[:10]}, dirty={git_dirty}) across {len(targets)} hosts ({sorted(want_pools)})...")

    certs: list[ParetoCertificate] = []
    failures: list[str] = []
    try:
        _prepare_stage_dir(repo_root, local_stage, branch or args.git_rev, committed_driver=bool(branch))
        if branch:
            for name in ("mesh-pareto-certify.py", "mesh_pareto_dist.py", "mesh_pareto_stats.py"):
                if (_BIN_DIR / name).read_bytes() != (local_stage / "bin" / name).read_bytes():
                    raise RuntimeError(f"Controller driver {name} differs from the {branch} checkout")
            if _git_metadata(repo_root, branch)[0] != git_sha:
                raise RuntimeError(f"Branch {branch} moved while preparing the certification")
        sys.path.insert(0, str(local_stage / "compiler"))
        pools_to_probe: dict[str, list[PoolTarget]] = {}
        for t in targets:
            pools_to_probe.setdefault(t.pool, []).append(t)
        live_fabric_by_pool: dict[str, dict[str, Any]] = {}
        lf_cache_dir = Path(args.live_fabric_cache_dir).expanduser().resolve() if getattr(args, "live_fabric_cache_dir", "") else None
        if lf_cache_dir is not None:
            lf_cache_dir.mkdir(parents=True, exist_ok=True)
        pools_missing_cache: dict[str, list[PoolTarget]] = {}
        for p, pts in pools_to_probe.items():
            cached_p = (lf_cache_dir / f"live_fabric_{p}.json") if lf_cache_dir is not None else None
            if cached_p is not None and cached_p.exists():
                lfd = json.loads(cached_p.read_text(encoding="utf-8"))
                live_fabric_by_pool[p] = lfd
                (local_stage / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                print(
                    f"  [TOPO] {p:5s} source={lfd.get('source')} (session-cached) stats={len(lfd.get('stats') or ())} "
                    f"extra_links={len(lfd.get('extra_links') or ())} nodes={len(lfd.get('node_models') or {})}",
                    file=sys.stderr,
                )
            else:
                pools_missing_cache[p] = pts
        with ThreadPoolExecutor(max_workers=max(1, len(pools_missing_cache))) as probe_exec:
            pfuts = {probe_exec.submit(_probe_live_pool_fabric, p, pts, repo_root): p for p, pts in pools_missing_cache.items()}
            for pf in as_completed(pfuts):
                p = pfuts[pf]
                try:
                    lfd = pf.result()
                    live_fabric_by_pool[p] = lfd
                    (local_stage / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                    if lf_cache_dir is not None:
                        (lf_cache_dir / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                    print(
                        f"  [TOPO] {p:5s} source={lfd.get('source')} stats={len(lfd.get('stats') or ())} "
                        f"extra_links={len(lfd.get('extra_links') or ())} nodes={len(lfd.get('node_models') or {})}",
                        file=sys.stderr,
                    )
                except Exception as exc:
                    print(f"  [TOPO] {p:5s} probe warning: {exc}", file=sys.stderr)
        if checkout_stage:
            checkout_hosts.update(t.ssh_host for t in (*targets, *OOD_SHARD_POOLS["tb5_ood"]))
            checkout_hosts.update(
                str(st["ssh_host"]) for st in live_fabric_by_pool.get("tb5", {}).get("stats", ())
                if st.get("up") and st.get("ssh_host")
            )
            live_fabric = json.dumps(live_fabric_by_pool.get("tb5", {}))
            with ThreadPoolExecutor(max_workers=len(checkout_hosts)) as checkout_exec:
                prep = [
                    checkout_exec.submit(_prepare_remote_branch, h, checkout_stage, branch, git_sha, live_fabric)
                    for h in sorted(checkout_hosts)
                ]
                for fut in as_completed(prep):
                    fut.result()
        # Mandatory live multi-node / multi-GPU Point-3 distributed suite (packed_tree_allreduce + s_r=0 switch relay + ragged v-collectives)
        from mesh_pareto_dist import run_live_distributed_suite, run_live_metal_tp_suite

        def finish_pool(p: PoolKind, pool_certs: list[ParetoCertificate]) -> list[ParetoCertificate]:
            journal = progress_dir / f"{p}-distributed.jsonl"

            def observe(entry):
                _checkpoint(journal, {"phase": "distributed", "entry": entry.to_dict()})

            if not pool_certs:
                return pool_certs
            avail_r = pool_certs[0].available_cluster_ranks
            if avail_r < 2:
                return pool_certs
            sm_targets = sorted((t for t in pools_to_probe[p] if t.pool == PoolKind.SM120), key=lambda t: t.host_id)
            sm_t = sm_targets[0] if sm_targets else None
            anchor = min(pool_certs, key=lambda c: c.host_id)
            tp_entries = []
            tp_widths = tuple(e.requested_world_size for e in anchor.entries if e.topology == TopologyKind.TP_LINEAR)
            if sm_t is None and any(w > 1 for w in tp_widths):
                tp_specs, _ = generate_certified_domain(
                    available_cluster_ranks=avail_r, tp_ladder=tp_widths, rolling_seed=args.rolling_seed,
                    n_rolling=0, n_fresh=0,
                )
                baseline_gpu_us = next(
                    (e.extra.get("median_gpu_us") for e in anchor.entries if e.program_id == "ref_tp_w1" and e.status == "OK"),
                    None,
                )
                tp_entries = run_live_metal_tp_suite(
                    [s for s in tp_specs if s.topology == TopologyKind.TP_LINEAR and s.world_size > 1],
                    fabric_data=live_fabric_by_pool.get(p, {}), local_stage=local_stage, trials=args.trials,
                    available_cluster_ranks=avail_r, resolve_codec=_resolve_codec_expr, standalone_gpu_us=baseline_gpu_us,
                    on_result=observe, remote_checkout=f"{checkout_stage}/repo" if checkout_stage else "",
                )
            other_dist_entries = run_live_distributed_suite(
                p,
                live_fabric_data=live_fabric_by_pool.get(p, {}),
                local_stage=local_stage,
                trials=max(4, min(args.trials, 8)),
                available_cluster_ranks=avail_r,
                sm120_ssh_host=sm_t.ssh_host if sm_t is not None else "ws-1",
                sm120_python=sm_t.python_bin if sm_t is not None else "/home/user/vllm/.venv/bin/python",
                sm120_hosts=tuple(t.ssh_host for t in sm_targets),
                repo_root=repo_root,
                on_result=observe, remote_checkout=f"{checkout_stage}/repo" if checkout_stage else "",
            )
            dist_entries = tp_entries + other_dist_entries
            for de in dist_entries:
                tag = "DIST-OK  " if de.status == "OK" else "DIST-FAIL"
                print(
                    f"  [{tag}] {p:5s} {de.program_id:30s} W={de.realized_world_size}/{de.requested_world_size} "
                    f"gpu={de.extra.get('median_gpu_us') or 0:.1f}us bw={de.extra.get('effective_bw_gbs', 0):.2f}GB/s "
                    f"snr={de.snr_value:.1f}dB relay={de.extra.get('relay_verified')} vcoll={de.extra.get('vcoll_verified')}"
                    + (f" err={de.error}" if de.error else "")
                )
                if de.status != "OK":
                    failures.append(f"{p}/{de.program_id}: {de.error}")
            # These pool-wide measurements share one run and one standalone scaling reference.
            tp_by_id = {
                e.program_id: replace(e, extra={**e.extra, "standalone_reference_host": anchor.host_id,
                                               "standalone_reference_gpu_us": baseline_gpu_us})
                for e in tp_entries
            }
            for host_cert in pool_certs if tp_entries else (anchor,):
                entries = tuple(tp_by_id.get(e.program_id, e) for e in host_cert.entries) + tuple(other_dist_entries)
                ok = [e for e in entries if e.status == "OK"]
                frontier = _entry_frontier(ok) if ok else ()
                pool_certs[pool_certs.index(host_cert)] = replace(
                    host_cert, entries=entries, hull_program_ids=tuple(ok[i].program_id for i in frontier),
                    summary=_summarize_certificate(
                        entries, host_cert.available_cluster_ranks, live_fabric_summary=host_cert.summary,
                    ),
                )
            return pool_certs

        pending = {p: len(group) for p, group in pools_to_probe.items()}
        completed = {p: [] for p in pending}
        with ThreadPoolExecutor(max_workers=len(targets)) as pool_exec:
            futs = {
                pool_exec.submit(
                    _run_target_cert,
                    t,
                    local_stage=local_stage,
                    git_sha=git_sha,
                    parent_sha=parent_sha,
                    git_dirty=git_dirty,
                    trials=args.trials,
                    n_rolling=args.n_rolling,
                    n_fresh=args.n_fresh,
                    rolling_seed=args.rolling_seed,
                    verbose=args.verbose,
                    progress_dir=progress_dir,
                    checkout_stage=checkout_stage,
                ): t
                for t in targets
            }
            suites = {}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    _, cert, logs = fut.result()
                except Exception as exc:
                    cert, logs = None, str(exc)
                _checkpoint(progress_dir / f"{t.pool}-{t.host_id}.jsonl",
                            {"phase": "host", "error": logs if cert is None else None,
                             "certificate": json.loads(cert.to_json_line()) if cert else None})
                if args.verbose and logs:
                    sys.stderr.write(logs)
                if cert is None:
                    failures.append(f"{t.pool}/{t.host_id}: {logs}")
                    print(f"  [FAIL] {t.pool:5s} {t.host_id:15s} -> {logs}", file=sys.stderr)
                else:
                    completed[t.pool].append(cert)
                    s = cert.summary
                    print(
                        f"  [OK]   {cert.pool:5s} {cert.host_id:15s} sku={cert.node_sku:13s} "
                        f"ok={s['ok_programs']}/{s['total_programs']} TP={s['max_realized_world_size']}/{s['available_cluster_ranks']} "
                        f"peak={s['peak_tflops']:.2f}TF(>=20dB:{s.get('peak_tflops_snr20', 0):.1f}TF,{s['peak_pct_native_mma_roof']:.0f}%MMA) "
                        f"medBWu={s['median_bw_util']:.3f} host={s['median_host_overhead_us']}us hull={len(cert.hull_program_ids)} dom={cert.domain_spec_hash[:12]}"
                    )
                pending[t.pool] -= 1
                if not pending[t.pool]:
                    suites[pool_exec.submit(finish_pool, t.pool, completed[t.pool])] = t.pool
            for future in as_completed(suites):
                p = suites[future]
                try:
                    certs.extend(future.result())
                except Exception as exc:
                    failures.append(f"{p} distributed suite: {exc}")
                    _checkpoint(progress_dir / f"{p}-distributed.jsonl", {"phase": "failure", "error": str(exc)})
    finally:
        from mesh_pareto_dist import cleanup_dist_stages
        cleanup_dist_stages()
        if checkout_hosts:
            def remove_checkout(host: str) -> None:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, f"rm -rf {checkout_stage}"],
                    capture_output=True, text=True, check=False,
                )

            with ThreadPoolExecutor(max_workers=len(checkout_hosts)) as cleanup_exec:
                list(cleanup_exec.map(remove_checkout, checkout_hosts))
        if str(local_stage / "compiler") in sys.path:
            sys.path.remove(str(local_stage / "compiler"))
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)

    # Sort deterministically by (pool, host_id) before appending to the append-only ledger
    certs.sort(key=lambda c: (c.pool, c.host_id))
    for cert in certs:
        append_certificate(ledger_path, cert)
        _checkpoint(progress_dir / f"{cert.pool}-{cert.host_id}.jsonl",
                    {"phase": "published", "sha256": hashlib.sha256(cert.to_json_line().encode()).hexdigest()})
    print(f"Appended {len(certs)} certificates to {ledger_path}")
    if failures:
        print(f"FAILED targets ({len(failures)}):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


def cmd_ood_sweep(args: argparse.Namespace) -> int:
    """Fan out a wide unseen random-DAG sweep in parallel across the 14 idle cluster nodes."""
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    progress_dir = ledger_path.parent / ".progress" / uuid4().hex
    progress_dir.mkdir(parents=True)
    print(f"Partial results in {progress_dir}", file=sys.stderr, flush=True)
    want_pools = [p.strip().lower() for p in args.ood_pools.split(",") if p.strip()]
    git_sha, parent_sha, git_dirty = _git_metadata(repo_root, args.git_rev)
    local_stage = Path.home() / f".cache/mesh/pareto-ood-stage-{os.getpid()}"
    per_node = max(1, int(args.per_node))
    ood_seed = int(args.ood_seed) if args.ood_seed else (int(args.rolling_seed) ^ 0x00D5EEED)

    jobs: list[tuple[str, PoolTarget, int, int, int]] = []
    for pname in want_pools:
        workers = OOD_SHARD_POOLS.get(pname)
        if not workers:
            print(f"Unknown OOD shard pool {pname!r}; expected one of {sorted(OOD_SHARD_POOLS)}", file=sys.stderr)
            return 2
        total_cnt = len(workers) * per_node
        for w_idx, tgt in enumerate(workers):
            jobs.append((pname, tgt, total_cnt, w_idx * per_node, per_node))

    print(
        f"Running sharded wide-OOD sweep for rev={args.git_rev} (sha={git_sha[:10]}, dirty={git_dirty}) "
        f"across {len(jobs)} idle cluster nodes ({per_node} DAGs/node = {len(jobs) * per_node} unseen DAGs)..."
    )
    by_pool: dict[str, list[ParetoCertificate]] = {p: [] for p in want_pools}
    failures: list[str] = []
    try:
        _prepare_stage_dir(repo_root, local_stage, args.git_rev)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool_exec:
            futs = {}
            for pname, tgt, total_cnt, off, cnt in jobs:
                ex_flags = [
                    "--ood-only",
                    "--ood-seed", str(ood_seed),
                    "--ood-total", str(total_cnt),
                    "--ood-offset", str(off),
                    "--ood-count", str(cnt),
                ]
                futs[
                    pool_exec.submit(
                        _run_target_cert,
                        tgt,
                        local_stage=local_stage,
                        git_sha=git_sha,
                        parent_sha=parent_sha,
                        git_dirty=git_dirty,
                        trials=args.trials,
                        n_rolling=0,
                        n_fresh=0,
                        rolling_seed=args.rolling_seed,
                        verbose=args.verbose,
                        progress_dir=progress_dir,
                        extra_flags=ex_flags,
                    )
                ] = (pname, tgt)
            for fut in as_completed(futs):
                pname, tgt = futs[fut]
                try:
                    _, cert, logs = fut.result()
                except Exception as exc:
                    cert, logs = None, str(exc)
                _checkpoint(progress_dir / f"{tgt.pool}-{tgt.host_id}.jsonl",
                            {"phase": "host", "error": logs if cert is None else None,
                             "certificate": json.loads(cert.to_json_line()) if cert else None})
                if args.verbose and logs:
                    sys.stderr.write(logs)
                if cert is None:
                    failures.append(f"{pname}/{tgt.host_id}: {logs}")
                    print(f"  [FAIL] {pname:7s} {tgt.host_id:12s} -> {logs}", file=sys.stderr)
                else:
                    by_pool[pname].append(cert)
                    s = cert.summary
                    print(
                        f"  [SHARD] {pname:7s} {tgt.host_id:12s} ok={s['ok_programs']}/{s['total_programs']} "
                        f"peak={s['peak_tflops']:.2f}TF (>=20dB:{s.get('peak_tflops_snr20', 0):.1f}TF)"
                    )
    finally:
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)

    # Aggregate each pool's sharded worker outputs into ONE pool-level OOD ParetoCertificate
    emitted = 0
    for pname in want_pools:
        shard_certs = by_pool.get(pname, [])
        if not shard_certs:
            continue
        shard_certs.sort(key=lambda c: c.host_id)
        all_entries: list[ProgramCertEntry] = []
        for sc in shard_certs:
            all_entries.extend(sc.entries)
        all_entries.sort(key=lambda e: e.program_id)
        ok_entries = [e for e in all_entries if e.status == "OK"]
        hull_ids = tuple(ok_entries[i].program_id for i in _entry_frontier(ok_entries))
        agg_summary = _summarize_certificate(all_entries, shard_certs[0].available_cluster_ranks)
        agg_summary["shard_hosts"] = [sc.host_id for sc in shard_certs]
        agg_host = f"{shard_certs[0].host_id}..{shard_certs[-1].host_id}({len(shard_certs)}x)"
        agg_cert = ParetoCertificate(
            schema_version=CERT_SCHEMA_VERSION,
            git_sha=git_sha,
            parent_sha=parent_sha,
            git_dirty=git_dirty,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            host_id=agg_host,
            pool=pname,
            hw_model=shard_certs[0].hw_model,
            node_sku=shard_certs[0].node_sku,
            gpu_count=len(shard_certs),
            available_cluster_ranks=shard_certs[0].available_cluster_ranks,
            domain_spec_hash=shard_certs[0].domain_spec_hash,
            rolling_seed=ood_seed,
            fresh_seed=0,
            entries=tuple(all_entries),
            hull_program_ids=hull_ids,
            summary=agg_summary,
        )
        append_certificate(ledger_path, agg_cert)
        emitted += 1
        print(
            f"  [AGG]  {pname:7s} {agg_host:22s} ok={agg_summary['ok_programs']}/{agg_summary['total_programs']} "
            f"peak={agg_summary['peak_tflops']:.2f}TF (>=20dB:{agg_summary['peak_tflops_snr20']:.1f}TF) "
            f"HV_full={agg_summary['projection_hv_self']['full_hull']:.4f} HV_s20={agg_summary['projection_hv_self']['realistic_snr_ge_20db']:.4f} "
            f"dom={agg_cert.domain_spec_hash[:12]}"
        )
    print(f"Appended {emitted} aggregated wide-OOD certificates to {ledger_path}")
    return 1 if failures else 0


def cmd_compare(args: argparse.Namespace) -> int:
    if args.new_file and args.old_file:
        c_new = ParetoCertificate.from_json_line(Path(args.new_file).read_text(encoding="utf-8").strip().splitlines()[-1])
        c_old = ParetoCertificate.from_json_line(Path(args.old_file).read_text(encoding="utf-8").strip().splitlines()[-1])
        pairs = [(c_new, c_old)]
    else:
        repo_root = Path(args.repo).resolve()
        ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
        all_certs = load_ledger(ledger_path)
        if not all_certs:
            print(f"Ledger is empty or missing: {ledger_path}", file=sys.stderr)
            return 2

        by_key: dict[tuple[str, str], list[ParetoCertificate]] = {}
        for c in all_certs:
            if args.pool and c.pool != args.pool:
                continue
            by_key.setdefault((c.pool, c.host_id), []).append(c)

        pairs = []
        for key, seq in sorted(by_key.items()):
            if args.new_sha and args.old_sha:
                cn = next((c for c in reversed(seq) if c.git_sha.startswith(args.new_sha)), None)
                co = next((c for c in reversed(seq) if c.git_sha.startswith(args.old_sha)), None)
                if cn is None or co is None:
                    print(f"  [MISSING] {key[0]}/{key[1]}: missing cert for new={args.new_sha} or old={args.old_sha}")
                    return 1
                pairs.append((cn, co))
            elif len(seq) >= 2:
                pairs.append((seq[-1], seq[-2]))
            else:
                pairs.append((seq[-1], seq[-1]))

    any_bad = False
    for cn, co in pairs:
        rep = compare_certificates(cn, co, alpha=args.alpha, min_rel_effect=args.min_rel_effect)
        tag = rep.overall_status
        if tag in ("REGRESSION", "DOMAIN_MISMATCH", "INCOMPLETE"):
            any_bad = True
        fh = rep.projection_metrics["full_hull"]
        rd = rep.projection_metrics["rate_distortion"]
        tp = rep.projection_metrics["tp_scaling"]
        sm = rep.projection_metrics["seam_and_overhead"]
        s20 = rep.projection_metrics.get("realistic_snr_ge_20db", {"hv_lost": 0.0})
        print(
            f"[{tag:15s}] {rep.pool:7s}/{rep.host_id:18s} "
            f"{rep.old_sha[:8]} -> {rep.new_sha[:8]} | dom={rep.domain_hash_match} | "
            f"fib(D/E/I/R)={rep.fiber_verdicts['DOMINATES']}/{rep.fiber_verdicts['EQUIVALENT_NOISE']}/"
            f"{rep.fiber_verdicts['INCOMPARABLE_REGRESSED']}/{rep.fiber_verdicts['REGRESSED']} | "
            f"HV_full(g={fh['hv_gained']:.4f},l={fh['hv_lost']:.4f},rl={fh['hv_risk_lost']:.4f},eps={fh['eps_add']:+.3f}) "
            f"s20_l={s20['hv_lost']:.4f} rd_l={rd['hv_lost']:.4f} tp_l={tp['hv_lost']:.4f} seam_l={sm['hv_lost']:.4f}"
        )
        if rep.budget_misses:
            print(f"    missed error budgets {list(rep.budget_misses)}")
        if rep.missing_program_ids:
            print(f"    missing_programs:      {list(rep.missing_program_ids)}")
        if rep.newly_failed_program_ids:
            print(f"    newly_failed_programs: {list(rep.newly_failed_program_ids)}")
        if rep.fixed_program_ids:
            print(f"    fixed_programs:        {list(rep.fixed_program_ids)}")
        if rep.failed_program_ids and not rep.newly_failed_program_ids:
            print(f"    preexisting_failed:    {len(rep.failed_program_ids)} programs")
        if rep.underutilized_tp_ids:
            print(f"    underutilized_tp:      {list(rep.underutilized_tp_ids)}")
        for w in rep.regressed_witnesses[:8]:
            print(f"    REGRESSED witness: {w}")
    return 1 if any_bad else 0


def cmd_history(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    certs = load_ledger(ledger_path)
    if args.pool:
        certs = [c for c in certs if c.pool == args.pool]
    if not certs:
        print(f"No certificates in {ledger_path}")
        return 0
    hdr = f"{'TIMESTAMP':20s} {'SHA':9s} {'POOL':7s} {'HOST':22s} {'SKU':13s} {'OK':7s} {'TP':5s} {'PEAK_TF':8s} {'SNR20TF':8s} {'%ROOF':10s} {'MED_BWU':7s} {'HOST_US':7s} {'HV_FULL':7s} {'DOM_HASH':12s}"
    print(hdr)
    print("-" * len(hdr))
    for c in certs:
        s = c.summary
        hv = (s.get("projection_hv_self") or {}).get("full_hull", 0.0)
        ok_s = f"{s.get('ok_programs', 0)}/{s.get('total_programs', 0)}"
        tp_s = f"{s.get('max_realized_world_size', 1)}/{c.available_cluster_ranks}"
        s20_tf = float(s.get("peak_tflops_snr20", 0.0))
        print(
            f"{c.timestamp_utc:20s} {c.git_sha[:8] + ('*' if c.git_dirty else ' '):9s} "
            f"{c.pool:7s} {c.host_id:22s} {c.node_sku:13s} {ok_s:7s} {tp_s:5s} "
            f"{float(s.get('peak_tflops', 0.0)):8.2f} {s20_tf:8.2f} {float(s.get('peak_pct_native_mma_roof', s.get('peak_pct_bf16_roof', 0.0))):5.1f}%{'MMA' if 'peak_pct_native_mma_roof' in s else 'BF16'} "
            f"{float(s.get('median_bw_util', 0.0)):7.3f} {float(s['median_host_overhead_us']) if s.get('median_host_overhead_us') is not None else math.nan:7.1f} "
            f"{float(hv):7.4f} {c.domain_spec_hash[:12]:12s}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Statistical Pareto-frontier certification & ledger tool for Mesh compiler")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("certify", help="Certify one host and emit a ParetoCertificate JSON line")
    pc.add_argument("--pool", type=PoolKind, required=True)
    pc.add_argument("--sku", required=True)
    pc.add_argument("--host-id", required=True)
    pc.add_argument("--stream-progress", action="store_true", help=argparse.SUPPRESS)
    pc.add_argument("--hw-model", default="")
    pc.add_argument("--cluster-ranks", type=int, default=1)
    pc.add_argument("--tp-ladder", default="")
    pc.add_argument("--link-transport", default="tb5_rdma")
    pc.add_argument("--link-bw-gbs", type=float, default=8.7)
    pc.add_argument("--link-lat-us", type=float, default=3.0)
    pc.add_argument("--inter-node-bw-gbs", type=float, default=8.7)
    pc.add_argument("--inter-node-lat-us", type=float, default=3.0)
    pc.add_argument("--trials", type=int, default=8)
    pc.add_argument("--n-rolling", type=int, default=8)
    pc.add_argument("--n-fresh", type=int, default=4)
    pc.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    pc.add_argument("--git-sha", default="unknown")
    pc.add_argument("--parent-sha", default="")
    pc.add_argument("--git-dirty", action="store_true")
    pc.add_argument("--ood-only", action="store_true")
    pc.add_argument("--ood-seed", type=int, default=0)
    pc.add_argument("--ood-total", type=int, default=0)
    pc.add_argument("--ood-offset", type=int, default=0)
    pc.add_argument("--ood-count", type=int, default=8)
    pc.add_argument("--live-fabric-json", default="")
    pc.add_argument("--out", default="")
    pc.add_argument("--ledger", default="")
    pc.add_argument("--verbose", action="store_true")
    pc.set_defaults(func=cmd_certify)

    pf = sub.add_parser("fleet", help="Mint ParetoCertificates across all live hardware pools in parallel")
    pf.add_argument("--repo", default=str(_BIN_DIR.parent))
    pf.add_argument("--pools", default="tb5,m6,sm120")
    pf.add_argument("--hosts", default="", help="Optional comma-separated host_id filter")
    pf.add_argument("--git-rev", default="WORKTREE", help="Git revision to certify (e.g. HEAD or WORKTREE)")
    pf.add_argument("--ledger", default="")
    pf.add_argument("--trials", type=int, default=8)
    pf.add_argument("--n-rolling", type=int, default=8)
    pf.add_argument("--n-fresh", type=int, default=4)
    pf.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    pf.add_argument("--live-fabric-cache-dir", default="", help="Optional session dir to reuse one live fabric probe across baseline+HEAD runs")
    pf.add_argument("--verbose", action="store_true")
    pf.set_defaults(func=cmd_fleet)

    pdw = sub.add_parser("dist-worker", help="Run one live distributed collective worker rank (Metal /mesh0, Metal 12n TCP, or SM120 IPC/NIC)")
    pdw.add_argument("--backend", choices=("metal", "metal_tcp", "sm120", "sm120_4gpu"), required=True)
    pdw.add_argument("--mode", type=DistMode, choices=tuple(DistMode), required=True)
    pdw.add_argument("--tp-plan", default="")
    pdw.add_argument("--rank", type=int, default=0)
    pdw.add_argument("--world-size", type=int, default=2)
    pdw.add_argument("--comm-id", default="p3_dist")
    pdw.add_argument("--rows", type=int, default=128)
    pdw.add_argument("--cols", type=int, default=2048)
    pdw.add_argument("--shard-rows", default="")
    pdw.add_argument("--relay-ranks", default="")
    pdw.add_argument("--wire-codec", default="bf16")
    pdw.add_argument("--trials", type=int, default=6)
    pdw.add_argument("--host-idx", type=int, default=0)
    pdw.add_argument("--local-ips", default="")
    pdw.add_argument("--peer-ips", default="")
    pdw.add_argument("--peer-addrs", default="")
    pdw.add_argument("--base-port", type=int, default=29100)
    pdw.set_defaults(func=cmd_dist_worker)

    po = sub.add_parser("ood-sweep", help="Fan out wide-OOD random DAG sweep across the 14 idle cluster nodes")
    po.add_argument("--repo", default=str(_BIN_DIR.parent))
    po.add_argument("--ood-pools", default="tb5_ood,m6_ood")
    po.add_argument("--per-node", type=int, default=8, help="Unseen random DAGs per idle worker node")
    po.add_argument("--ood-seed", type=int, default=0)
    po.add_argument("--git-rev", default="HEAD", help="Git revision to certify")
    po.add_argument("--ledger", default="")
    po.add_argument("--trials", type=int, default=6)
    po.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    po.add_argument("--verbose", action="store_true")
    po.set_defaults(func=cmd_ood_sweep)

    pd = sub.add_parser("compare", help="Compare two commit certificates via (mu, Sigma) Pareto set dominance")
    pd.add_argument("--repo", default=str(_BIN_DIR.parent))
    pd.add_argument("--ledger", default="")
    pd.add_argument("--pool", default="")
    pd.add_argument("--new-sha", default="")
    pd.add_argument("--old-sha", default="")
    pd.add_argument("--new-file", default="")
    pd.add_argument("--old-file", default="")
    pd.add_argument("--alpha", type=float, default=0.05)
    pd.add_argument("--min-rel-effect", type=float, default=0.03)
    pd.set_defaults(func=cmd_compare)

    ph = sub.add_parser("history", help="Display chronological Pareto certificate ledger history")
    ph.add_argument("--repo", default=str(_BIN_DIR.parent))
    ph.add_argument("--ledger", default="")
    ph.add_argument("--pool", default="")
    ph.set_defaults(func=cmd_history)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
