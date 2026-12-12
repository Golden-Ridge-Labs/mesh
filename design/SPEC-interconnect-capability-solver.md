# Specification: Unified Capability-Driven Interconnect & Streaming-Tile Solver

Date: 2026-12-05
Status: Active (supersedes bespoke `solve_tp4_hierarchical_plan`, `use_hier`, Step 3b2/3c Python chunking, static `consensus_caps()` clamps, and C++ local EWMA transport re-solving)

## 1. Contract & Design Invariants

Per `AGENTS.md` and `design/SPEC-parametric-aot-solver-closure.md`:

1. **One interconnect optimization & lowering pipeline.** There is zero room for 3–4 alternate lowering paths where legacy fallbacks hardcode constants (`4.74 GB/s`, `20.0 GB/s`, `0.88`, `M5_ULTRA_NODE`, `world_size == 4`) that describe none of our machines and cause low-level GPU kernels (`mesh_poll_land`) to spin/wait on mismatched epochs, rings, or chunk counts.
2. **No boolean mode flags (`use_hier`), no topology-size special cases (`world_size == 4`).** A flat depth-1 collective, a 2-level Reduce-Scatter → Cut-Exchange → All-Gather, and a general $d$-level recursive min-cut factorization are all points in **one** feasible polytope evaluated under **one** makespan objective.
3. **Deterministic hardware & transport capability inputs, 100% rank-invariant.** Every rank must derive the exact same problem instance $(\{ \text{NodeArch}_v \}_{v \in V},\; \{ \text{LinkCap}_e \}_{e \in E},\; \text{DmaDriverCaps})$ from `/mesh0` topology state—without injecting noisy local per-port EWMA counters (`rate_gbs`, `hop_alpha_us`) and without clamping away the distinction between `{TB4, TB5} × {ibv, direct-nhi}`.
4. **AOT plan is authoritative; runtime verifies invariants only.** Python AOT compiles the exact stage DAG, `route_edges`, `peer_mask`, `transport_mode`, and `strip_count`. C++ (`libmesh-graph.dylib`) verifies structural ring-slot / alignment invariants and executes the AOT plan verbatim—never re-solving locally from per-node EWMA counters.

---

## 2. Redactions (Code Deleted Outright — No Fallbacks, No Branches)

The following redundant and factually incorrect code paths are deleted, not preserved behind environment flags or fallback branches:

| Component | Files & Symbols Deleted | Defect Eliminated |
|---|---|---|
| Bespoke TP4 hierarchical planner & flag | `fabric_flow_ir.py`: `solve_tp4_hierarchical_plan`; `tile_monoid_ir.py` re-export; `fx_metal.py`: Step 3b2 (`MESH_TP4_HIER`, `use_hier`, `_tp4_hier_*`, `world_size == 4` rewrite) | Hardcoded `W == 4`, hardcoded `M5_ULTRA_NODE`, boolean mode flag bypassing general graph solver |
| Competing Python row-chunker & duplicate diagonal TP4 pipeline | `fabric_flow_ir.py`: `solve_dependent_flow_chunks`, `_chunk_gpu_cost_us`, `solve_joint_wave_chunk_count`; `fx_metal.py`: Step 3c (`MESH_STREAM_ALLREDUCE`, `MESH_STREAM_CHUNKS`, `tp4_hier_pipe_chunks`, `20.0`/`0.88`/`M5_ULTRA_NODE`) | Split a single crossing into competing Python chunks vs GPU `DIRECT_RING` row strips; caused cross-rank chunk divergence |
| Hardcoded fake fabric/node fallbacks | `fabric_flow_ir.py`: `build_tb5_fabric`, `_link_node_arch` (`M5_ULTRA_NODE`), `4.74`/`2.90` fake default link; `fx_metal.py`: `_solve_and_set_crossing_transport` (`4.74`/`M5_ULTRA_NODE`), `4.74` fallbacks, stamping local `node_arch` onto all peers in `_cluster_graph_from_interconnect_fabric` | Factually false bandwidth/silicon constants that mis-size tiles and rings on TB5, TB4, M4 Pro, and M6 |
| Static transport-blinding clamp | `hardware_model.py`: `DmaDriverCaps.consensus_caps()` static worst-case clamp | Erased `{ibv, direct-nhi}` differences so compiler emitted identical strip plans for `15 ns` Direct-NHI and `190 ns` `ibv` |
| C++ local EWMA transport re-solver | `rdma/mesh-graph.mm`: local `mesh_caps_solve_graph_transport` re-solve overriding AOT plans on local EWMA `mesh_switch_query_link_summary` | Could silently demote one rank or alter `strip_count` relative to peers, stranding `mesh_poll_land` |

---

## 3. Ground-Truth Capability Propagation (`/mesh0` → Compiler)

### 3.1 Bridge Gossip ABI (Zero `/mesh0` Layout Breakage)

`struct mesh_reach` (`rdma/mesh-view.h`) is unchanged in size (16 bytes):

```c
#define MESH_REACH_FLAG_PRESENT    (1u << 0)
#define MESH_REACH_FLAG_DIRECT_NHI (1u << 1)
struct mesh_reach { uint32_t node, padding; uint64_t bandwidth; };
```

- `record_reach()` (`rdma/mesh-link.c`) sets `padding = MESH_REACH_FLAG_PRESENT | (ports[p].use_nhi ? MESH_REACH_FLAG_DIRECT_NHI : 0u)`.
- `struct mesh_link_map` (`rdma/mesh-view.h`) adds an optional trailing pointer `uint32_t *transport_flags;` (NULL-safe for existing callers). `mesh_map()` (`rdma/mesh-dataflow.c`) populates `transport_flags[l]` with `MESH_CABLE_DIRECT_NHI` iff both endpoints report `MESH_REACH_FLAG_DIRECT_NHI` for that link, else `0`.
- `mesh-stat` (`rdma/mesh-stat.c`) emits each `map.links` entry as `[u, v, bandwidth_bps, "direct-nhi" | "ibv"]` (4th element deterministic across all nodes in the fabric view).

### 3.2 Deterministic Capability Tables (`compiler/mesh_compiler/hardware_model.py`)

Two pure, rank-invariant lookup APIs replace all hardcoded constants and EWMA overlays:

1. **Per-node silicon capability:**
   ```python
   resolve_node_arch_from_model(model: str) -> NodeArch
   ```
   Maps Apple hardware model identifiers from `/mesh0` `nodes[].model` to exact `NodeArch` descriptors:
   - `Mac17,15` (M5 Ultra) → `M5_ULTRA_NODE`
   - `Mac17,5` / `Mac17,6` / `Mac17,7` (M5 Max / Pro) → `M5_MAX_NODE`
   - `Mac16,11` / `Mac16,10` (M4 Pro Mini) → `M4_PRO_NODE`
   - `Mac18,5` / `Mac18,*` (M6) → `M6_NODE`
   - Unknown models raise or fall back only to the local queried Metal GPU capability descriptor (never blindly stamping `M5_ULTRA_NODE` onto peers).

2. **Per-edge transport capability (`{TB4, TB5} × {ibv, direct-nhi}`):**
   ```python
   @dataclass(frozen=True)
   class LinkTransportProfile:
       link_gen: str           # "tb4" | "tb5" | "eth"
       transport: str          # "direct-nhi" | "ibv"
       bandwidth_bps: int      # 40_000_000_000 or 80_000_000_000
       effective_bw_gbs: float # nominal unidirectional capacity in decimal GB/s
       hop_alpha_us: float     # modeled one-hop lower bound (µs)
       post_alpha_us: float    # modeled post lower bound (µs)
       lane_wr_depth: int      # hardware/driver WR ring depth
       db_gather_alpha_us: float

   resolve_link_transport_profile(bandwidth_bps: int, transport: str) -> LinkTransportProfile
   ```
   The 2026-12-12 [evidence rule](SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12)
   supersedes the measured profile table. Use negotiated bits per second,
   transport kind and queue resources. TB4 and TB5 nominal 40 and 80 Gbit/s
   yield 5 and 10 decimal GB/s of wire capacity. A missing startup bound
   contributes zero to the lower bound. Actual startup remains unknown.
   Per-port timing observations remain available to external reporting.

3. **Rank-invariant `DmaDriverCaps`:**
   ```python
   DmaDriverCaps.from_link_profiles(
       profiles: Sequence[LinkTransportProfile],
       *,
       structural: Optional[DmaDriverCaps] = None,
   ) -> DmaDriverCaps
   ```
   Preserves structural `/mesh0` constants (`page_bytes`, `bulk_stride_pages`, `direct_ring_slots`, `gpu_ring_slots`, `gen_slots`, `desc_flush_entries`, `max_wrs_per_desc`, `max_row_strips`) and computes deterministic `(lane_wr_depth = min, hop_alpha_us = max, doorbell_alpha_us = max, db_gather_alpha_us = max)` over the fabric's global `LinkTransportProfile` set. Zero EWMA jitter, 100% faithful to `{ibv, direct-nhi}` and `{TB4, TB5}`.

---

## 4. Unified AOT Collective & Streaming-Tile Polytope Solver

Implemented in `compiler/mesh_compiler/fabric_flow_ir.py` as `solve_collective_execution_plan(...)` and consumed by a single generic lowering loop in `compiler/mesh_compiler/fx_metal.py`.

### 4.1 Data Model

```python
@dataclass(frozen=True)
class CollectiveStagePlan:
    stage_idx: int
    role: str                    # "flat" | "reduce_scatter" | "cut_exchange" | "all_gather"
    peer_mask: int               # bitmask over ranks [0..W-1] participating with `rank`
    row_offset: int              # row slice offset within M (0 for full tensor)
    row_count: int               # row slice height within M (M for full tensor)
    skip_own_add: int            # 0 for sum/RS/cut, 2 for AG copy-only overwrite
    strip_count: int             # GPU DIRECT_RING streaming strips (1..max_row_strips)
    transport_mode: int          # TRANSPORT_DIRECT_RING (2) or TRANSPORT_DB_GATHER (1)
    multipath: int               # 0 or 1
    route_edges: tuple[dict[str, int], ...]
    est_us: float

@dataclass(frozen=True)
class CollectiveExecutionPlan:
    stages: tuple[CollectiveStagePlan, ...]
    est_us: float
    bottleneck_node_id: int
    strip_count: int
```

### 4.2 Unified Feasible Space & Objective (Zero Mode Flags)

Given:
- `rows` ($M$), `cols` ($N$), `elem_bytes`, `wire_ratio`, `is_packed_wire`,
- `grid_row` (producer AIR GEMM row-tile grid $G_M$) and `producer_compute_us` (computed on the true bottleneck participant $\max_{r} T_{\text{compute}}(\text{NodeArch}_r)$),
- `fabric: InterconnectFabric` (built strictly from deterministic `map.links` + `LinkTransportProfile`),
- `participants: Sequence[Placement]` and `node_arches: Mapping[int, NodeArch]`,
- `dma_caps: DmaDriverCaps` (from `DmaDriverCaps.from_link_profiles`),
- `remaining_ring_slots: int` (global `DIRECT_RING` credit budget across all crossings in the graph).

The solver enumerates all structurally valid points in the **single** joint space $(\mathcal{T}, S_{\text{strips}})$:

1. **Candidate factorization trees $\mathcal{T}$ derived purely from weighted graph cuts of `fabric` (arbitrary $W \ge 2$, including non-power-of-2 topologies like 12× M6):**
   - **Depth-1 (trivial tree, 1 stage):** all $W$ participants exchange in one collective crossing over max-flow paths (direct + relay nodes).
   - **General $k$-way recursive cut factorizations ($2d - 1$ stages: RS → Cut → AG, recursively):** for **any** proper divisor $g \ge 2$ of $W$ (e.g., for $W = 12$: $g \in \{2, 3, 4, 6\}$, covering $2 \times 6$, $3 \times 4$, $4 \times 3$, $2 \times 2 \times 3$, etc.), partition $V$ into $W/g$ balanced groups of size $g$ maximizing intra-group bandwidth, match cut partners across groups to maximize min-cut max-flow over direct + relay links, and check `(M % g) == 0` with page-aligned slice bytes `(M // g) * N * elem_bytes % page_bytes == 0`.
   - No `use_hier` flag, no `W == 4` check, and no power-of-2 assumption: every candidate tree $\mathcal{T}$ competes purely on predicted makespan `est_us` and lowers through the **exact same** stage-list dataflow on all graphs (2× M6, 12× M6, 4× M5 Ultra, 5-node M5+M4, or arbitrary heterogeneous clusters).
   - `rdma/mesh-graph.mm` raises `kMaxRanks` from `8` to `32` (with `boot_base` slot stride `kMaxRanks`, 128 boot indices) and uses 32-bit `peer_mask` so 12-node M6 and larger graphs execute through the exact same runtime path with zero rank-count ceilings.

2. **Candidate streaming strip counts $S_{\text{strips}}$ per stage (coupled to transport capability):**
   - Feasible set:
     $$\mathcal{S} = \{1\} \cup \left\{ s \in [2, S_{\max}] \;\middle|\; s \mid G_M,\; s \mid P_{\text{frame}},\; G_{\text{slots}} \cdot s \le R_{\text{avail}},\; \text{WRs/strip} \le D_{\text{wr}} \right\}$$
   - For a stage overlapped with a producer GEMM (`producer_compute_us` $> 0$), streaming $S$ strips achieves pipelined makespan:
     $$T_{\text{stage}}(S) = \max\!\left(T_{\text{comp}} + \frac{T_{\text{wire}}}{S},\; \frac{T_{\text{comp}}}{S} + T_{\text{wire}}\right) + \alpha_{\text{hop}} + S \cdot \alpha_{\text{post}} + \delta_{\text{fence}}(S)$$
     where $T_{\text{wire}} = \frac{V_{\text{stage}}}{\text{BW}_{\text{cut}}}$ uses the stage's exact max-flow bandwidth from `LinkTransportProfile`.
   - **Key physical consequence:** Because `direct-nhi` has $\alpha_{\text{post}} = 0.015\,\mu\text{s}$ (12.6× lower than `ibv`'s $0.190\,\mu\text{s}$) and $\alpha_{\text{hop}} = 2.35\,\mu\text{s}$ (vs $4.40\,\mu\text{s}$), finer $S_{\text{strips}}$ strictly improves $T_{\text{stage}}(S)$ under `direct-nhi` while coarsening automatically under `ibv`.

3. **Lowering in `fx_metal.py` (one generic loop):**
   - For each collective IR node, `plan = solve_collective_execution_plan(...)`.
   - If `len(plan.stages) == 1`: attach `stage.peer_mask`, `stage.route_edges`, and `CrossingTransportPlan(stage.transport_mode, stage.strip_count, stage.multipath)` directly onto the existing node (enabling fused `GENERIC_AIR_PUB` `abi=23` strip publishing).
   - If `len(plan.stages) > 1`: lower each stage in `plan.stages` identically via `MG_BUF_VIEW` row slices and `MG_OP_ALLREDUCE` with each stage's `peer_mask`, `route_edges`, `skip_own_add`, and `CrossingTransportPlan`.

---

## 5. C++ Runtime Contract (`rdma/mesh-graph.mm` & `rdma/mesh-caps.h`)

1. **No local EWMA re-solving.** When `c.pinned_transport_mode != MG_TRANSPORT_AUTO`, `mesh_graph_compile` verifies structural invariants (`mesh_caps_verify_crossing_plan` + exact tile/page divisibility + global ring-slot conservation) and uses the AOT-pinned `(transport_mode, strip_count, multipath)` verbatim.
2. **No silent per-rank divergence.** If any rank cannot satisfy a pinned `DIRECT_RING` invariant (e.g., unavailable GPU ring), the existing `mesh0_allgather` consensus cleanly synchronizes all ranks so no rank ever polls a ring slot or epoch that a peer did not emit.
3. **Zero unbounded waits on mismatched states.** Because all ranks run the exact same deterministic capability table and execute the verified AOT plan verbatim, every crossing has identical `(crossing_count, peer_mask, strip_count, transport_mode)` on every rank.

---

## 6. End-to-End Verification Matrix (`{TB4, TB5} × {ibv, direct-nhi}`)

Proof of end-to-end gain uses a compiled multi-layer dependency-guarded transformer graph (16–32 layers inside a single `mesh_graph`, amortizing CB submit overhead to $<2\,\mu\text{s/layer}$) across all 4 hardware×transport cells:

- **TB4 (`m6v3 + m6v5`, 2× M6):** `ibv` vs `direct-nhi`
- **TB5 2-node (`studio-2 + studio-3`, 4×80 Gbps):** `ibv` vs `direct-nhi`
- **TB5 4-node (`studio-1/2/3 + m5ult2`, 12×80 Gbps + M4 Pro relay):** `ibv` vs `direct-nhi`
- **TB5 Heterogeneous (`studio-2` M5 Ultra + `m4-mini` M4 Pro):** `ibv` vs `direct-nhi`

Reported per cell:
1. **Reducible overhead:** `T_multi_layer - T_single_node_compute` (µs/layer and %) + bridge `post_call_ns`, `post_wait_ns`, `send_ns`.
2. **Streaming-tiling goodput & overlap:** effective bidirectional GB/s, overlap ratio $1 - T_{\text{exposed}}/T_{\text{wire}}$, and solver-chosen $S_{\text{strips}}$.
3. **End-to-end dependency-guarded latency & ridgeline FLOP/s:** decode ($B \in \{1, 16\}$), streaming prefill ($B \in \{256, 1024\}$), and realized TFLOP/s vs theoretical cluster ridgeline peak.
