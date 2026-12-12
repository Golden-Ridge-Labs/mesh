# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib statistical Pareto frontier & (mean, covariance) set-dominance library.

Zero numpy imports, zero external dependencies. Implements:
  - Sample (mean, full k x k covariance) estimation on parametric k-value vectors.
  - Cone-ordered Pareto frontiers on R^k and product cone R^k_+ x S^k_+ (Mean + Loewner PSD).
  - Fiberwise confidence-ellipsoid dominance and set-over-set Pareto dominance.
  - Exact one-sided lost/gained hypervolume and multiplicative/additive epsilon-dominance.
  - Immutable ParetoCertificate serialization and commit-to-commit ledger diffing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

CERT_SCHEMA_VERSION = 3

DEFAULT_AXES: tuple[str, ...] = (
    "gpu_lat_per_item_us",  # minimize: true GPU silicon latency / M (us/item)
    "host_overhead_us",     # minimize: max(0, wall_us - gpu_us) host/submit overhead (us)
    "neg_throughput_tf",    # minimize: -aggregate_tflops (on GPU + comm time)
    "neg_bw_util",          # minimize: -(achieved_bw / peak_dram_bw)
    "neg_pct_native_mma_roof",    # minimize: -(aggregate_tflops / peak_native_mma_tflops) (<-1.0 = >100% native MMA roof)
    "neg_flops_per_byte",   # minimize: -realized_arithmetic_intensity (FLOP/B)
    "neg_tp_scaling",       # minimize: -(tp_speedup * realized_W / available_W)
    "exposed_comm_frac",    # minimize: comm_us / max(total_us, 1e-6)
    "weight_bpe",           # minimize: resident weight storage bits/elem
    "dispatch_count",       # minimize: exact GPU kernel dispatches (catches disguised interior seams)
    "compile_ms",           # minimize: compile + lower + JIT/metallib build time (ms)
    "distortion_mse",       # minimize: 10^(-snr_db / 10) (0 for exact agreement)
)

TRADEOFF_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "full_hull": (
        "gpu_lat_per_item_us",
        "neg_throughput_tf",
        "neg_bw_util",
        "neg_pct_native_mma_roof",
        "neg_tp_scaling",
        "distortion_mse",
    ),
    "rate_distortion": ("gpu_lat_per_item_us", "weight_bpe", "distortion_mse"),
    "batch_bw_roofline": ("gpu_lat_per_item_us", "neg_bw_util", "neg_pct_native_mma_roof", "neg_flops_per_byte"),
    "tp_scaling": ("gpu_lat_per_item_us", "neg_throughput_tf", "neg_tp_scaling", "exposed_comm_frac"),
    "seam_and_overhead": ("gpu_lat_per_item_us", "host_overhead_us", "dispatch_count", "compile_ms"),
}

REALISTIC_SNR_MIN_DB: float = 20.0
REALISTIC_SNR_AXES: tuple[str, ...] = (
    "gpu_lat_per_item_us",
    "neg_throughput_tf",
    "neg_bw_util",
    "neg_pct_native_mma_roof",
    "distortion_mse",
)
# Single-sample host-side axes like compile_ms have cov=0; require a larger relative shift to avoid jitter spam.
DEFAULT_AXIS_MIN_REL_EFFECT: dict[str, float] = {
    "compile_ms": 0.25,
}


def scheduled_work(solved, node):
    """Account for encoded streams and issued MMA work on the selected schedule."""
    from mesh_compiler.hardware_model import isa_engine_id
    from mesh_compiler.tile_monoid_ir import LoweringISA, scheduled_nax_macs
    physical_seconds = 0.0
    physical_macs = 0
    engine_peaks = {}
    active_rows = {}
    encoded_bytes = encoded_elems = 0
    for op in solved.ops:
        ts = op.attrs.nax_activation_transducer
        if ts is not None:
            encoded_bytes += sum(solved.edges[e].nbytes for e in op.out_edges)
            encoded_elems += op.tile_program.m * ts.k_dim
        elif op.is_inserted_seam and op.out_edges and not op.out_state.is_f32:
            encoded_bytes += sum(solved.edges[e].nbytes for e in op.out_edges)
            encoded_elems += solved.edges[op.out_edges[0]].num_elems
        prog, codec = op.tile_program, op.attrs.weight_codec
        if prog is None or not prog.has_contraction:
            continue
        if op.lowering_isa in (LoweringISA.APPLE_SIMT, LoweringISA.SM120_SIMT):
            continue
        codec = codec or prog.weight_codec
        if codec is None or op.lowering_isa == LoweringISA.PYTHON_REF:
            physical_seconds = math.nan
            continue
        if support := dict(prog.metadata).get("output_row_support"):
            active_rows[op.op_id] = support.n_active
        engine_peak, _, engine = node.peak_engine_mma_tflops(isa_engine_id(op.lowering_isa))
        engine_peaks[engine] = engine_peak
        if op.lowering_isa == LoweringISA.APPLE_NAX:
            macs = scheduled_nax_macs(codec, node, prog, op.plan)
        elif op.lowering_isa in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2):
            macs = prog.batch * prog.m * prog.n * prog.k
        elif op.lowering_isa == LoweringISA.SM120_TC:
            from mesh_compiler.codec_micro_ir import lower_codec_to_transducer
            ts = lower_codec_to_transducer(codec, prog.k, node)
            bm, bn, bk = op.plan.bm, op.plan.bn, op.plan.bk
            macs = 0
            for product in ts.products:
                rad = product.radix_spec
                st = ts.strata[product.a_stratum]
                tm = math.ceil(prog.m / (bm * (rad.row_pack if rad else 1)))
                tn = math.ceil(prog.n / (bn * (rad.col_pack if rad else 1)))
                passes = st.ozaki_spec.total_slices if st.ozaki_spec else 1
                macs += prog.batch * tm * tn * bm * bn * math.ceil(st.k_len / bk) * bk * passes
        else:
            physical_seconds = math.nan
            continue
        physical_macs += macs
        physical_seconds += 2 * macs / (engine_peak * 1e12)
    return {
        "encoded_act_bpe": 8 * encoded_bytes / max(1, encoded_elems),
        "active_output_rows": active_rows, "selected_engine_peaks": engine_peaks,
        "physical_macs": physical_macs if math.isfinite(physical_seconds) else None,
        "physical_seconds": physical_seconds if math.isfinite(physical_seconds) else None,
    }


class SplitMix64:
    """Deterministic 64-bit PRNG (zero external dependencies, reproducible across Python versions)."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def uniform(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def choice(self, seq: Sequence[Any]) -> Any:
        return seq[self.next_u64() % len(seq)]

    def randint(self, lo: int, hi: int) -> int:
        return lo + int(self.next_u64() % (hi - lo + 1))


@dataclass(frozen=True)
class KVectorMoments:
    """Second-order statistical summary (mean mu in R^k, covariance Sigma in S^k_+) of a k-vector."""

    axes: tuple[str, ...]
    mean: tuple[float, ...]
    cov: tuple[tuple[float, ...], ...]
    n_trials: int

    @classmethod
    def from_samples(cls, samples: Sequence[Sequence[float]], axes: Sequence[str]) -> KVectorMoments:
        if not samples:
            raise ValueError("KVectorMoments.from_samples requires at least 1 sample")
        k = len(axes)
        n = len(samples)
        for s in samples:
            if len(s) != k:
                raise ValueError(f"Sample dim {len(s)} != axes dim {k}")
        mu = [float(samples[0][j]) if all(s[j] == samples[0][j] for s in samples)
              else math.fsum(float(s[j]) for s in samples) / n for j in range(k)]
        if n == 1:
            cov = [[0.0 if math.isfinite(a) and math.isfinite(b) else math.nan for b in mu] for a in mu]
        else:
            inv_df = 1.0 / float(n - 1)
            cov = [[0.0] * k for _ in range(k)]
            for s in samples:
                ds = [float(s[j]) - mu[j] for j in range(k)]
                for i in range(k):
                    di = ds[i]
                    row = cov[i]
                    for j in range(i, k):
                        row[j] += di * ds[j]
            for i in range(k):
                for j in range(i, k):
                    v = cov[i][j] * inv_df
                    cov[i][j] = v
                    cov[j][i] = v
        return cls(
            axes=tuple(axes),
            mean=tuple(mu),
            cov=tuple(tuple(r) for r in cov),
            n_trials=n,
        )

    @property
    def available_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis, value in zip(self.axes, self.mean) if math.isfinite(value))

    def covers(self, axes: Sequence[str]) -> bool:
        return set(axes).issubset(self.available_axes)

    def diag_std(self) -> tuple[float, ...]:
        return tuple(math.sqrt(max(0.0, self.cov[i][i])) for i in range(len(self.mean)))

    def upper_risk_bound(self, z: float = 1.96) -> tuple[float, ...]:
        """Minimize-oriented upper confidence / tail-risk coordinate mu_j + z * sigma_j."""
        stds = self.diag_std()
        return tuple(self.mean[i] + z * stds[i] for i in range(len(self.mean)))

    def project(self, axis_names: Sequence[str]) -> KVectorMoments:
        idx = [self.axes.index(a) for a in axis_names]
        mu = tuple(self.mean[i] for i in idx)
        cov = tuple(tuple(self.cov[i][j] for j in idx) for i in idx)
        return KVectorMoments(axes=tuple(axis_names), mean=mu, cov=cov, n_trials=self.n_trials)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": list(self.axes),
            "available_axes": list(self.available_axes),
            "mean": [x if math.isfinite(x) else None for x in self.mean],
            "cov": [[v if math.isfinite(v) else None for v in row] for row in self.cov],
            "n_trials": self.n_trials,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KVectorMoments:
        return cls(
            axes=tuple(str(a) for a in d["axes"]),
            mean=tuple(float(x) if x is not None else math.nan for x in d["mean"]),
            cov=tuple(tuple(float(v) if v is not None else math.nan for v in row) for row in d["cov"]),
            n_trials=int(d["n_trials"]),
        )


def is_psd_symmetric(mat: Sequence[Sequence[float]], *, tol: float = 1e-9) -> bool:
    """Exact LDL^T positive-semidefiniteness test for the Loewner cone S^k_+."""
    k = len(mat)
    if k == 0:
        return True
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(k)] for i in range(k)]
    d = [0.0] * k
    l = [[0.0] * k for _ in range(k)]
    for j in range(k):
        s = a[j][j] - sum(l[j][p] * l[j][p] * d[p] for p in range(j))
        if s < -tol:
            return False
        d[j] = max(0.0, s)
        l[j][j] = 1.0
        for i in range(j + 1, k):
            num = a[i][j] - sum(l[i][p] * l[j][p] * d[p] for p in range(j))
            if d[j] > tol:
                l[i][j] = num / d[j]
            elif abs(num) > math.sqrt(tol):
                return False
            else:
                l[i][j] = 0.0
    return True


def point_weak_dominates(a: Sequence[float], b: Sequence[float], *, tol: float = 0.0) -> bool:
    return all(float(aj) <= float(bj) + tol for aj, bj in zip(a, b))


def point_strict_dominates(a: Sequence[float], b: Sequence[float], *, tol: float = 0.0) -> bool:
    return point_weak_dominates(a, b, tol=tol) and any(float(aj) < float(bj) - tol for aj, bj in zip(a, b))


def pareto_frontier_indices(points: Sequence[Sequence[float]], *, tol: float = 1e-12) -> tuple[int, ...]:
    """Return indices of the non-dominated antichain P(A) under minimization cone R^k_+."""
    n = len(points)
    kept: list[int] = []
    for i in range(n):
        pi = points[i]
        if any(j != i and point_strict_dominates(points[j], pi, tol=tol) for j in range(n)):
            continue
        # Deduplicate exact ties deterministically (keep lowest index)
        if any(point_weak_dominates(points[k], pi, tol=tol) and point_weak_dominates(pi, points[k], tol=tol) for k in kept):
            continue
        kept.append(i)
    return tuple(kept)


def chi2_critical_radius(k: int, alpha: float = 0.05) -> float:
    """Distribution-free Markov/Chebyshev Mahalanobis radius sqrt(k / alpha)."""
    return math.sqrt(float(max(1, int(k))) / max(1e-12, float(alpha)))


@dataclass(frozen=True)
class EllipsoidDiff:
    """Result of comparing (mu_new, Sigma_new) vs (mu_old, Sigma_old) at one parameter theta."""

    verdict: str  # "DOMINATES" | "EQUIVALENT_NOISE" | "INCOMPARABLE_REGRESSED" | "REGRESSED"
    delta_mean: tuple[float, ...]
    se_diag: tuple[float, ...]
    z_scores: tuple[float, ...]
    loewner_cov_le: bool
    regressed_axes: tuple[str, ...]
    improved_axes: tuple[str, ...]


def compare_moment_vectors(
    new_m: KVectorMoments,
    old_m: KVectorMoments,
    *,
    alpha: float = 0.05,
    min_rel_effect: float = 0.03,
    axis_min_rel_effect: Mapping[str, float] | None = None,
) -> EllipsoidDiff:
    """Test whether (mu_new, Sigma_new) statistically dominates or regresses vs (mu_old, Sigma_old).

    Uses distribution-free Bonferroni-Chebyshev ellipsoid margins on the combined standard-error
    covariance Sigma_SE = Sigma_new / r_new + Sigma_old / r_old, plus a minimum practical effect
    guard ``min_rel_effect`` so sub-percent floating jitter never triggers spurious alarms while
    real regressions (>3% beyond the confidence ellipsoid) are flagged with exact axis attribution.
    """
    if new_m.axes != old_m.axes:
        raise ValueError(f"Axis mismatch: {new_m.axes} != {old_m.axes}")
    common = [a for a in new_m.available_axes if a in old_m.available_axes]
    new_m, old_m = new_m.project(common), old_m.project(common)
    k = len(new_m.axes)
    z_crit = math.sqrt(float(max(1, k)) / max(1e-12, float(alpha)))
    r_new = max(1, new_m.n_trials)
    r_old = max(1, old_m.n_trials)
    dmu = tuple(new_m.mean[j] - old_m.mean[j] for j in range(k))
    se_cov = [
        [new_m.cov[i][j] / float(r_new) + old_m.cov[i][j] / float(r_old) for j in range(k)]
        for i in range(k)
    ]
    se_diag = tuple(math.sqrt(max(0.0, se_cov[j][j])) for j in range(k))
    z_scores = tuple((dmu[j] / se_diag[j]) if se_diag[j] > 1e-15 else (math.copysign(1e6, dmu[j]) if abs(dmu[j]) > 1e-12 else 0.0) for j in range(k))

    cov_diff = [[old_m.cov[i][j] - new_m.cov[i][j] for j in range(k)] for i in range(k)]
    loewner_le = is_psd_symmetric(cov_diff, tol=1e-7)

    eff_axis_rel = dict(DEFAULT_AXIS_MIN_REL_EFFECT)
    if axis_min_rel_effect:
        eff_axis_rel.update(axis_min_rel_effect)
    reg_axes: list[str] = []
    imp_axes: list[str] = []
    for j, ax in enumerate(new_m.axes):
        scale = max(abs(old_m.mean[j]), abs(new_m.mean[j]), 1e-9)
        ax_rel = max(min_rel_effect, float(eff_axis_rel.get(ax, min_rel_effect)))
        margin = max(z_crit * se_diag[j], ax_rel * scale)
        if dmu[j] > margin:
            reg_axes.append(ax)
        elif dmu[j] < -margin:
            imp_axes.append(ax)

    if reg_axes and not imp_axes:
        verdict = "REGRESSED"
    elif reg_axes and imp_axes:
        verdict = "INCOMPARABLE_REGRESSED"
    elif imp_axes:
        verdict = "DOMINATES"
    else:
        verdict = "EQUIVALENT_NOISE"

    return EllipsoidDiff(
        verdict=verdict,
        delta_mean=dmu,
        se_diag=se_diag,
        z_scores=z_scores,
        loewner_cov_le=loewner_le,
        regressed_axes=tuple(reg_axes),
        improved_axes=tuple(imp_axes),
    )


def normalized_hypervolume_diff(
    front_new: Sequence[Sequence[float]],
    front_old: Sequence[Sequence[float]],
    *,
    n_samples: int = 12288,
    seed: int = 0x51A7F00D,
) -> tuple[float, float, float, float]:
    """Deterministic normalized Lebesgue hypervolume (HV_new, HV_old, gained_HV, lost_HV) in [0, 1].

    Normalizes both fronts jointly into [0, 1]^k using the combined nadir + 10% headroom reference
    point so all k physical coordinates contribute comparably regardless of units.
    """
    if not front_new and not front_old:
        return 0.0, 0.0, 0.0, 0.0
    all_pts = [*front_new, *front_old]
    k = len(all_pts[0])
    lo = [min(p[j] for p in all_pts) for j in range(k)]
    hi_raw = [max(p[j] for p in all_pts) for j in range(k)]
    span = [max(hi_raw[j] - lo[j], 1e-9) for j in range(k)]
    hi = [hi_raw[j] + 0.10 * span[j] for j in range(k)]
    norm_span = [hi[j] - lo[j] for j in range(k)]

    fn_n = [[(p[j] - lo[j]) / norm_span[j] for j in range(k)] for p in front_new]
    fo_n = [[(p[j] - lo[j]) / norm_span[j] for j in range(k)] for p in front_old]

    rng = SplitMix64(seed)
    c_new = c_old = c_gain = c_loss = 0
    for _ in range(n_samples):
        q = [rng.uniform() for _ in range(k)]
        in_new = any(all(a[j] <= q[j] for j in range(k)) for a in fn_n)
        in_old = any(all(b[j] <= q[j] for j in range(k)) for b in fo_n)
        if in_new:
            c_new += 1
        if in_old:
            c_old += 1
        if in_new and not in_old:
            c_gain += 1
        elif in_old and not in_new:
            c_loss += 1
    inv_n = 1.0 / float(n_samples)
    return c_new * inv_n, c_old * inv_n, c_gain * inv_n, c_loss * inv_n


def additive_epsilon_indicator(front_new: Sequence[Sequence[float]], front_old: Sequence[Sequence[float]]) -> float:
    """Normalized additive epsilon-indicator I_eps^+(new, old): <= 0 iff new weakly dominates old."""
    if not front_old:
        return 0.0
    if not front_new:
        return float("inf")
    all_pts = [*front_new, *front_old]
    k = len(all_pts[0])
    lo = [min(p[j] for p in all_pts) for j in range(k)]
    span = [max(max(p[j] for p in all_pts) - lo[j], 1e-9) for j in range(k)]
    fn_n = [[(p[j] - lo[j]) / span[j] for j in range(k)] for p in front_new]
    fo_n = [[(p[j] - lo[j]) / span[j] for j in range(k)] for p in front_old]
    return max(min(max(a[j] - b[j] for j in range(k)) for a in fn_n) for b in fo_n)


@dataclass(frozen=True)
class ProgramCertEntry:
    """Measured physical & statistical certification record for one linear-algebraic program theta."""

    program_id: str
    is_reference: bool
    topology: str
    shape: tuple[int, ...]
    codecs: tuple[str, ...]
    requested_world_size: int
    available_world_size: int
    realized_world_size: int
    hw_utilization_frac: float
    dispatch_count: int
    transient_bytes: int
    realized_snr_db: float | None
    moments: KVectorMoments
    status: str = "OK"
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def snr_value(self) -> float:
        if self.realized_snr_db is None:
            return math.inf if self.extra.get("distortion_mse") == 0 else -math.inf
        return self.realized_snr_db

    @property
    def budget_satisfied(self) -> bool | None:
        return self.extra.get("budget_satisfied")

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "is_reference": self.is_reference,
            "topology": self.topology,
            "shape": list(self.shape),
            "codecs": list(self.codecs),
            "requested_world_size": self.requested_world_size,
            "available_world_size": self.available_world_size,
            "realized_world_size": self.realized_world_size,
            "hw_utilization_frac": round(self.hw_utilization_frac, 4),
            "dispatch_count": self.dispatch_count,
            "transient_bytes": self.transient_bytes,
            "realized_snr_db": self.realized_snr_db,
            "distortion_mse": self.extra.get("distortion_mse"),
            "budget_satisfied": self.budget_satisfied,
            "certified_rel_rmse_bound": self.extra.get("certified_rel_rmse_bound"),
            "effective_max_rel_rmse": self.extra.get("effective_max_rel_rmse"),
            "requested_max_rel_rmse": self.extra.get("requested_max_rel_rmse"),
            "moments": self.moments.to_dict(),
            "status": self.status,
            "error": self.error,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ProgramCertEntry:
        raw = d["moments"]
        if (d.get("extra") or {}).get("pareto_timing_source") == "wall_clock":
            valid = [a not in ("gpu_lat_per_item_us", "host_overhead_us") for a in raw["axes"]]
            raw = {**raw, "mean": [v if ok else None for v, ok in zip(raw["mean"], valid)],
                   "cov": [[v if a and b else None for v, b in zip(row, valid)] for row, a in zip(raw["cov"], valid)]}
        return cls(
            program_id=str(d["program_id"]),
            is_reference=bool(d["is_reference"]),
            topology=str(d["topology"]),
            shape=tuple(
                int(x) for x in (d["shape"].values() if isinstance(d["shape"], Mapping) else d["shape"])
                if isinstance(x, int) or (isinstance(x, str) and x.lstrip("-").isdigit())
            ),
            codecs=tuple(str(c) for c in d["codecs"]),
            requested_world_size=int(d["requested_world_size"]),
            available_world_size=int(d["available_world_size"]),
            realized_world_size=int(d["realized_world_size"]),
            hw_utilization_frac=float(d["hw_utilization_frac"]),
            dispatch_count=int(d["dispatch_count"]),
            transient_bytes=int(d["transient_bytes"]),
            realized_snr_db=None if d["realized_snr_db"] is None else float(d["realized_snr_db"]),
            moments=KVectorMoments.from_dict(raw),
            status=str(d.get("status", "OK")),
            error=str(d.get("error", "")),
            extra={**(d.get("extra") or {}), **{key: d[key] for key in (
                "budget_satisfied", "certified_rel_rmse_bound", "requested_max_rel_rmse", "effective_max_rel_rmse", "distortion_mse"
            ) if key in d}},
        )


@dataclass(frozen=True)
class ParetoCertificate:
    """Immutable commit-keyed statistical Pareto-frontier certificate for one hardware pool/host."""

    schema_version: int
    git_sha: str
    parent_sha: str
    git_dirty: bool
    timestamp_utc: str
    host_id: str
    pool: str
    hw_model: str
    node_sku: str
    gpu_count: int
    available_cluster_ranks: int
    domain_spec_hash: str
    rolling_seed: int
    fresh_seed: int
    entries: tuple[ProgramCertEntry, ...]
    hull_program_ids: tuple[str, ...]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "git_sha": self.git_sha,
            "parent_sha": self.parent_sha,
            "git_dirty": self.git_dirty,
            "timestamp_utc": self.timestamp_utc,
            "host_id": self.host_id,
            "pool": self.pool,
            "hw_model": self.hw_model,
            "node_sku": self.node_sku,
            "gpu_count": self.gpu_count,
            "available_cluster_ranks": self.available_cluster_ranks,
            "domain_spec_hash": self.domain_spec_hash,
            "rolling_seed": self.rolling_seed,
            "fresh_seed": self.fresh_seed,
            "entries": [e.to_dict() for e in self.entries],
            "hull_program_ids": list(self.hull_program_ids),
            "summary": self.summary,
        }
        return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json_line(cls, line: str) -> ParetoCertificate:
        d = json.loads(line)
        return cls(
            schema_version=int(d["schema_version"]),
            git_sha=str(d["git_sha"]),
            parent_sha=str(d["parent_sha"]),
            git_dirty=bool(d["git_dirty"]),
            timestamp_utc=str(d["timestamp_utc"]),
            host_id=str(d["host_id"]),
            pool=str(d["pool"]),
            hw_model=str(d["hw_model"]),
            node_sku=str(d["node_sku"]),
            gpu_count=int(d["gpu_count"]),
            available_cluster_ranks=int(d["available_cluster_ranks"]),
            domain_spec_hash=str(d["domain_spec_hash"]),
            rolling_seed=int(d["rolling_seed"]),
            fresh_seed=int(d["fresh_seed"]),
            entries=tuple(ProgramCertEntry.from_dict(e) for e in d["entries"]),
            hull_program_ids=tuple(str(x) for x in d["hull_program_ids"]),
            summary=dict(d.get("summary") or {}),
        )


def load_ledger(path: Path) -> list[ParetoCertificate]:
    if not path.exists():
        return []
    out: list[ParetoCertificate] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s:
            out.append(ParetoCertificate.from_json_line(s))
    return out


def append_certificate(path: Path, cert: ParetoCertificate) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(cert.to_json_line() + "\n")


@dataclass(frozen=True)
class CertificateDiffReport:
    """Complete Pareto set-dominance diff between two immutable commit certificates."""

    new_sha: str
    old_sha: str
    pool: str
    host_id: str
    domain_hash_match: bool
    missing_program_ids: tuple[str, ...]
    failed_program_ids: tuple[str, ...]
    newly_failed_program_ids: tuple[str, ...]
    fixed_program_ids: tuple[str, ...]
    budget_misses: tuple[str, ...]
    underutilized_tp_ids: tuple[str, ...]
    fiber_verdicts: dict[str, int]
    regressed_witnesses: tuple[dict[str, Any], ...]
    improved_witnesses: tuple[dict[str, Any], ...]
    projection_metrics: dict[str, dict[str, float]]
    overall_status: str  # "DOMINATES" | "EQUIVALENT" | "REGRESSION" | "DOMAIN_MISMATCH" | "INCOMPLETE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_certificates(
    cert_new: ParetoCertificate,
    cert_old: ParetoCertificate,
    *,
    alpha: float = 0.05,
    min_rel_effect: float = 0.03,
) -> CertificateDiffReport:
    """Compare two ParetoCertificates (new vs old) across integrity, fibers, and tradeoff projections."""
    domain_match = (cert_new.domain_spec_hash == cert_old.domain_spec_hash) and (cert_new.rolling_seed == cert_old.rolling_seed)
    old_by_id = {e.program_id: e for e in cert_old.entries}
    new_by_id = {e.program_id: e for e in cert_new.entries}

    # Comparable domain: all reference + rolling entries (exclude fresh-epoch-only IDs prefixed "fresh_")
    old_comp = {pid: e for pid, e in old_by_id.items() if not pid.startswith("fresh_")}
    new_comp = {pid: e for pid, e in new_by_id.items() if not pid.startswith("fresh_")}
    missing = tuple(sorted(pid for pid in old_comp if pid not in new_comp))
    failed_new_set = {pid for pid, e in new_comp.items() if e.status != "OK"}
    failed_old_set = {pid for pid, e in old_comp.items() if e.status != "OK"}
    failed = tuple(sorted(e.program_id for e in cert_new.entries if e.status != "OK"))
    newly_failed = tuple(sorted(failed_new_set - failed_old_set))
    fixed_ids = tuple(sorted(failed_old_set - failed_new_set))
    budget_misses = tuple(sorted(e.program_id for e in cert_new.entries if e.budget_satisfied is False))
    underutil = tuple(
        sorted(
            e.program_id
            for e in cert_new.entries
            if (
                e.status == "OK"
                and e.requested_world_size > 1
                and e.realized_world_size < e.requested_world_size
                and (
                    e.realized_world_size <= 1
                    or not (
                        e.extra.get("dropped_participants")
                        and float(e.extra.get("optimal_subset_speedup", 0.0) or 0.0) >= 1.0
                    )
                )
            )
        )
    )

    counts = {"DOMINATES": 0, "EQUIVALENT_NOISE": 0, "INCOMPARABLE_REGRESSED": 0, "REGRESSED": 0}
    reg_wits: list[dict[str, Any]] = []
    imp_wits: list[dict[str, Any]] = []
    def same_compile_protocol(en, eo):
        def warm(e):
            return e.extra.get("warm_compile_ms") is not None or bool(e.extra.get("warm_compile_trials_ms"))
        return warm(en) == warm(eo)

    for pid in sorted(set(old_comp) & set(new_comp)):
        en, eo = new_comp[pid], old_comp[pid]
        if en.status != "OK" or eo.status != "OK":
            continue
        axes = [a for a in en.moments.available_axes if a in eo.moments.available_axes
                and (a != "compile_ms" or same_compile_protocol(en, eo))]
        ed = compare_moment_vectors(en.moments.project(axes), eo.moments.project(axes),
                                    alpha=alpha, min_rel_effect=min_rel_effect)
        counts[ed.verdict] = counts.get(ed.verdict, 0) + 1
        disp_delta = en.dispatch_count - eo.dispatch_count
        if ed.verdict in ("REGRESSED", "INCOMPARABLE_REGRESSED") or (disp_delta > 0 and ed.verdict != "DOMINATES"):
            reg_wits.append({
                "program_id": pid,
                "verdict": ed.verdict,
                "regressed_axes": list(ed.regressed_axes),
                "improved_axes": list(ed.improved_axes),
                "compared_axes": axes,
                "delta_mean": [round(x, 6) for x in ed.delta_mean],
                "z_scores": [round(x, 3) for x in ed.z_scores],
                "dispatch_delta": disp_delta,
                "tp_util_new": en.hw_utilization_frac,
                "tp_util_old": eo.hw_utilization_frac,
            })
        elif ed.verdict == "DOMINATES":
            imp_wits.append({
                "program_id": pid,
                "improved_axes": list(ed.improved_axes),
                "loewner_cov_le": ed.loewner_cov_le,
                "dispatch_delta": disp_delta,
            })

    proj_metrics: dict[str, dict[str, float]] = {}
    ok_new = [e for e in new_comp.values() if e.status == "OK" and e.budget_satisfied is not False]
    ok_old = [e for e in old_comp.values() if e.status == "OK" and e.budget_satisfied is not False]
    compile_protocol_changed = any(not same_compile_protocol(en, old_comp[pid]) for pid, en in new_comp.items()
                                   if pid in old_comp and en.status == old_comp[pid].status == "OK")
    def comparable_axes(axes):
        common = set.intersection(*(set(e.moments.axes) for e in (*ok_new, *ok_old))) if ok_new or ok_old else set()
        legacy = {"weight_bpe": "effective_bpe", "neg_pct_native_mma_roof": "neg_pct_bf16_roof"}
        return tuple(a if a in common else legacy[a] for a in axes if a in common or legacy.get(a) in common)

    for pname, paxes in TRADEOFF_PROJECTIONS.items():
        paxes = comparable_axes(paxes)
        if compile_protocol_changed:
            paxes = tuple(a for a in paxes if a != "compile_ms")
        pts_n = [e.moments.project(paxes).mean for e in ok_new if e.moments.covers(paxes)]
        pts_o = [e.moments.project(paxes).mean for e in ok_old if e.moments.covers(paxes)]
        fn = [pts_n[i] for i in pareto_frontier_indices(pts_n)]
        fo = [pts_o[i] for i in pareto_frontier_indices(pts_o)]
        hv_n, hv_o, hv_gain, hv_loss = normalized_hypervolume_diff(fn, fo)
        eps_add = additive_epsilon_indicator(fn, fo)

        # Risk-averse tail-bound (mean + 1.96*std) Pareto frontier HV
        rpts_n = [e.moments.project(paxes).upper_risk_bound(1.96) for e in ok_new if e.moments.covers(paxes)]
        rpts_o = [e.moments.project(paxes).upper_risk_bound(1.96) for e in ok_old if e.moments.covers(paxes)]
        rfn = [rpts_n[i] for i in pareto_frontier_indices(rpts_n)]
        rfo = [rpts_o[i] for i in pareto_frontier_indices(rpts_o)]
        rhv_n, rhv_o, rhv_gain, rhv_loss = normalized_hypervolume_diff(rfn, rfo)

        proj_metrics[pname] = {
            "hv_new": round(hv_n, 5),
            "hv_old": round(hv_o, 5),
            "hv_gained": round(hv_gain, 5),
            "hv_lost": round(hv_loss, 5),
            "hv_risk_new": round(rhv_n, 5),
            "hv_risk_old": round(rhv_o, 5),
            "hv_risk_gained": round(rhv_gain, 5),
            "hv_risk_lost": round(rhv_loss, 5),
            "eps_add": round(eps_add, 5),
            "front_size_new": float(len(fn)),
            "front_size_old": float(len(fo)),
        }

    # Realistic-SNR (>= 20 dB) projection so low-SNR ternary peaks cannot mask realistic-SNR regressions
    snr_axes = comparable_axes(REALISTIC_SNR_AXES)
    ok_n_snr = [e for e in ok_new if e.snr_value >= REALISTIC_SNR_MIN_DB and e.moments.covers(snr_axes)]
    ok_o_snr = [e for e in ok_old if e.snr_value >= REALISTIC_SNR_MIN_DB and e.moments.covers(snr_axes)]
    pts_ns = [e.moments.project(snr_axes).mean for e in ok_n_snr]
    pts_os = [e.moments.project(snr_axes).mean for e in ok_o_snr]
    fns = [pts_ns[i] for i in pareto_frontier_indices(pts_ns)]
    fos = [pts_os[i] for i in pareto_frontier_indices(pts_os)]
    shv_n, shv_o, shv_gain, shv_loss = normalized_hypervolume_diff(fns, fos)
    seps_add = additive_epsilon_indicator(fns, fos)
    rpts_ns = [e.moments.project(snr_axes).upper_risk_bound(1.96) for e in ok_n_snr]
    rpts_os = [e.moments.project(snr_axes).upper_risk_bound(1.96) for e in ok_o_snr]
    rfns = [rpts_ns[i] for i in pareto_frontier_indices(rpts_ns)]
    rfos = [rpts_os[i] for i in pareto_frontier_indices(rpts_os)]
    srhv_n, srhv_o, srhv_gain, srhv_loss = normalized_hypervolume_diff(rfns, rfos)
    proj_metrics["realistic_snr_ge_20db"] = {
        "hv_new": round(shv_n, 5),
        "hv_old": round(shv_o, 5),
        "hv_gained": round(shv_gain, 5),
        "hv_lost": round(shv_loss, 5),
        "hv_risk_new": round(srhv_n, 5),
        "hv_risk_old": round(srhv_o, 5),
        "hv_risk_gained": round(srhv_gain, 5),
        "hv_risk_lost": round(srhv_loss, 5),
        "eps_add": round(seps_add, 5),
        "front_size_new": float(len(fns)),
        "front_size_old": float(len(fos)),
    }

    is_self_diff = (cert_new.git_sha == cert_old.git_sha) and (cert_new.timestamp_utc == cert_old.timestamp_utc)
    if not domain_match:
        overall = "DOMAIN_MISMATCH"
    elif budget_misses or missing or newly_failed or not ok_new or (is_self_diff and failed):
        overall = "INCOMPLETE"
    elif (
        reg_wits
        or underutil
        or proj_metrics["full_hull"]["hv_lost"] > 0.02
        or proj_metrics["full_hull"]["hv_risk_lost"] > 0.03
        or proj_metrics["realistic_snr_ge_20db"]["hv_lost"] > 0.02
    ):
        overall = "REGRESSION"
    elif fixed_ids or imp_wits or proj_metrics["full_hull"]["hv_gained"] > 0.005:
        overall = "DOMINATES"
    else:
        overall = "EQUIVALENT"

    return CertificateDiffReport(
        new_sha=cert_new.git_sha,
        old_sha=cert_old.git_sha,
        pool=cert_new.pool,
        host_id=cert_new.host_id,
        domain_hash_match=domain_match,
        missing_program_ids=missing,
        failed_program_ids=failed,
        newly_failed_program_ids=newly_failed,
        fixed_program_ids=fixed_ids,
        budget_misses=budget_misses,
        underutilized_tp_ids=underutil,
        fiber_verdicts=counts,
        regressed_witnesses=tuple(reg_wits),
        improved_witnesses=tuple(imp_wits),
        projection_metrics=proj_metrics,
        overall_status=overall,
    )
