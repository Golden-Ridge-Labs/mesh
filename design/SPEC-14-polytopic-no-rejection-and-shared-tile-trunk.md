# SPEC-14 — Polytopic Optimization (No Interior Rejections) & Shared Hardware-Independent Scheduled Tile IR Trunk

> **Authority:** Operator architectural directives across 82 turns of the development transcript (2026-11 through 2026-12-12, notably Turn 1, `SPEC-01`, `SPEC-02`, `SPEC-11`, `SPEC-13`, and 2026-12-12 polytopic / shared-trunk synthesis).
> **Scope:** Governs all compiler solvers, IR transforms, cost models, certificate accounting, and target lowerers across Apple Silicon (AS4 / AS5 / AS6 GPU NAX, SIMT, ANE, SME2), NVIDIA (SM120 / SM103 TC, SIMT, TMA), heterogeneous interconnects (TB4/TB5 direct-NHI, IB/RDMA, IP), and the universal scalar baseline.
> **Purpose:** Subsumes and simplifies overlapping work across [Checklist 13](../docs/checklists/13-true-compression-dead-zero-and-native-mma-flops.md) (`Z1`–`Z4`) and [Checklist 14](../docs/checklists/14-joint-compiler-closure.md) (`J01`, `J02`, `J04`, `N01`–`N07`, `B01`–`B09`, `W4`) so separate sessions share one canonical decomposition instead of duplicating backend-specific patches or triggering circular feature deletions.

---

## 1. Zero Interior Rejection Filters — Polytopic Formulation

Many optimization problems in this compiler **cannot be represented by rejection, exclusion, or filtering**, and MUST be expressed as **polytopic / multi-objective optimization over vector-typed annotations** of the AST/IR parameterized by explicit capabilitiesfiles (`etc/node-capabilities.json`, `etc/air-capabilities.json`, `etc/sm120-capabilities.json`, live fabric topology):

1. **No unary exclusion predicates inside compiler passes:**
   - Hardware limits (e.g., lack of GPU `INT8` NAX on M4 Pro, IP instead of RDMA on `m6v1/v2/v4`, no `FP4` on M5, multi-die L2 coherence granularity on M5 Ultra / B300) are **numeric coordinates in the capability vector** ($R_{n,\text{isa}}$, $B_{ij}$, $\alpha_{ij}$, $S_{\text{SRAM}}$, $D_{\text{coherence}}$), never imperative `if not supported: reject/fallback` gates.
   - Resource bounds (SRAM capacity, register pressure, VRAM residency, carry-window accumulator width $K_{\text{win}}$, global error budget $\sum_v J_v e_v \le E_{\text{budget}}$) are **coupled defining half-spaces $A x \le b$ of the global polytope $\mathcal{P}$**, never per-candidate filters.
   - Every node's capability set includes a total universal baseline lowering (priced honestly at its slow scalar/ALU cost) so well-typed unconstrained programs always have a non-empty polytope $\mathcal{P} \neq \emptyset$.
2. **Only two legal outer-boundary exits exist (neither is an interior rejection filter):**
   - **Front-end type boundary:** syntactically ill-typed source (e.g., contracting mismatched inner dimensions).
   - **Solver-output Farkas infeasibility ($\mathcal{P} = \emptyset$):** caller-supplied simultaneous constraints contradict one another (e.g., caller pins `int2` *and* demands `80 dB` SNR on full-rank flat inputs), answered by an explicit dual infeasibility certificate naming the conflicting inequalities.

---

## 2. No Constraint-Driven Sampling in Joint-Degree $\ge 2$ Problems

For any genuinely coupled optimization problem of joint-degree $k \ge 2$ over $(x_1, x_2, \dots, x_k) \in \mathcal{P}$ (e.g., codec $\times$ tile/`K_chunk`, op $1$ codec $\times$ op $2$ codec under shared error budget, placement $\times$ collective routing):

- **A constraint on subproblem 1 may NEVER make a sampling or selection decision** that commits $x_1$, drops candidates via heuristic proxies (such as `(-k_window, 1/q_a + 1/q_w)`), or mutates/prematurely lowers the IR seen by subproblem 2.
- **Only three lossless eliminations exist**, each requiring a universal quantifier over all remaining subproblems $x_2$:
  1. **Empty joint fiber (exact projection):** $\forall x_2,\ (x_1', x_2) \notin \mathcal{P}$ over the full capability set.
  2. **Single-witness uniform dominance over the complete observable coupling interface $\phi(x_1)$:** $\exists x_1^*$ such that $\forall x_2$, $x_1^*$ dominates $x_1'$ simultaneously on *every* coordinate $x_2$ can observe (`time_us`, `weight_bpe`, outward-rounded `error_upper_bound`, `sram_bytes`, `vram_bytes`, basis/gauge, layout/compactness, phase support, coherence domain, rank ownership).
  3. **True block separability:** $\mathcal{P} = \mathcal{P}_1 \times \mathcal{P}_2$ and $F = F_1 + F_2$ (true joint-degree $= 1$).
- **Scaling without sampling:** Use exact dual-priced column generation / Benders / Lagrangian exchange (subproblem 2 sends marginal prices $\lambda$ back to subproblem 1 without mutating the IR) and exact Branch-and-Bound (pruning only when an exact joint lower bound exceeds a complete joint feasible incumbent).

---

## 3. The Shared Hardware-Independent Scheduled Tile IR Trunk (`scheduled_tile_ir.py`)

To eliminate backend-forked solvers (`if node.supports_isa(APPLE_NAX)` vs `SM120_TC`), emitter-private SRAM/MMA decisions, and cost-model-vs-codegen drift, ALL targets share one abstract lowering trunk between `MeshIRGraph`/`CodecMicroIR` and thin target ISA syntax emitters:

```text
PyTorch FX
  -> MeshIRGraph (algebra + vector-typed annotations: shapes, frames, outward error bounds, liveness)
  -> Joint Polytopic Solver (parameterized ONLY by capabilitiesfiles; exchanges full coupling interface phi(x) + dual prices lambda)
  -> ScheduledTileProgram (compiler/mesh_compiler/scheduled_tile_ir.py)   <-- SHARED HARDWARE-INDEPENDENT TRUNK
       - Explicit loop nest: grid(m_tiles, n_tiles, split_k)
                              -> k_block(scale_block_k)
                              -> k_chunk(sram_chunk_k)
                              -> mma_atom(m_atom, n_atom, k_atom, acc_bits, k_window_subdivisions)
       - Explicit operand stream ops: permute/gather, quantize/encode, vectorized sub-byte unpack,
         LUT gather, sparse outlier add, zero-support skip, active N-row scatter, carry extract, scale fold
       - Explicit staging & sync: SRAM bytes(bm, bn, chunk_k, scale_batch, exchange_buf),
         register fragments, barrier_count, coherence fences, async DMA / collective transfers
       - Single source of truth for: sram_bytes(), physical_mma_ops(), barrier_count(),
         dram_bytes(), unpack_ops(), fold_ops()
  -> Thin Target ISA Syntax Emitters (ZERO optimization decisions, ZERO private SRAM/MMA formulas):
       - AIR / Metal (AS4, AS5, AS6 GPU NAX + SIMT)
       - PTX / SASS (SM120, SM103 TC + SIMT + TMA)
       - ANE / SME2
       - Universal scalar baseline
```

### Immediate Structural Consequences (Why This Subsumes Both Checklists 13 & 14)

1. **Exact `physical_mma_ops()` everywhere (`Z1` / `W4`):** Both `tile_monoid_ir.py` and `bin/mesh_pareto_stats.py` read `ScheduledTileProgram.physical_mma_ops()` directly — so SM120's `ceil(32 / k_window)` masked carry-window MMAs (`sm120_tc_jit.py:988-1004`), Apple NAX's multi-stratum products, and `ATOM_ZERO`'s `0` products are counted identically by the solver, emitter, and certificate.
2. **Joint `(BM, BN, K_chunk)` SRAM staging (`Z4` / `J04`):** Sub-byte strata (`int4_bk512`, `int2_bk512`, `lut*`, `rvq*`) unpack one `k_chunk` (`bn * chunk_k`, e.g. `128 * 64 = 8 KiB`) per MMA accumulation inside the shared `scale_block_k = 512` loop instead of `bn * block` (`64 KiB`), restoring `BN = 128` (`64×128` / `128×128`) without changing scale-fold frequency.
3. **Exact barrier & epilogue pricing (`Z4` / `J02`):** `tile_monoid_ir.py` prices per-K-block barriers and cooperative-tensor scale folds directly from `ScheduledTileProgram.barrier_count()` and `fold_ops()`, eliminating mispriced narrow-block selections (`fp16_bk128` vs `fp16_row`) without empirical multipliers.
4. **No circular feature deletion (`E1`–`E3`):** New codecs, zero-support maps, outlier streams, and phaseic rings lower ONCE into `ScheduledTileProgram` and automatically inherit accurate SRAM sizing, cost pricing, physical MMA accounting, and target emission across every backend.
