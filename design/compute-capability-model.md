# Compute Capability Model, Structural Codec Factorization, and Graph-Cut Selection

## 1. Core Principle

See the [schema 3 inventory and execution evidence](../docs/joint-coverage/capability-evidence.md#constant-inventory-and-correction-2026-12-12) for the current fields and unresolved provenance.

[Direction of evidence](SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12) governs every field below. Capacity is specified in physical units such as bytes per cycle, operations per cycle and nominal or negotiated bits per second. A runtime sample remains inadmissible after conversion to bandwidth, cycles, a dimensionless efficiency or a ranking. Derive predicted durations from work and resources. Keep execution reports outside the compiler. The historical registry examples below supply no authority for fitting parameters.

**Tables describe physical hardware (nodes and links), never algorithms.**
**Algorithms (codecs, tilings, split-K schedules, 1-push/2-push choices, TP/EP/CP cuts) are pure functions taking hardware capabilities and tensor/workload structure as operands.**

Hardcoding per-algorithm timing tables inside a compiler (`M5_CODEC_TABLE`, `AS5_*_REGISTRY`, `SM120_KERNEL_REGISTRY`, `IMPLEMENTATION_PROFILES.cost`, `HardwareProfile`) fails on three axes simultaneously:

1. **Algorithmic staleness:** Every IR-to-IR optimization (such as hoisting `FWHT64` out of matmul loops or coalescing Block-64 loads) invalidates every baked-in per-codec throughput entry.
2. **Invalid linear scaling:** Scaling one chip's algorithm table (`_scale_registry(compute_scale, codec_scale)`) mispredicts cross-generation and cross-SKU hardware where matrix ISA support, register files, SRAM capacity, CU counts, and die topology differ qualitatively (e.g., M4 Pro has 20 cores and no NAX `I8`, M5 Max has 1×40 cores with NAX `I8`, M5 Ultra has 2×40 cores across an UltraFusion die seam, RTX 5090 has 170 SMs across 11 GPCs / 2 L2 partitions with native `FP4` Tensor Cores).
3. **Homogeneity blindness:** Scalar per-mesh node fields (`DeviceMesh.vram_bytes_per_rank`, `hbm_bw_gBps`, `peak_tflops`) and bottleneck-collapsed 1D axes (`DeviceMesh.from_topology`) cannot represent heterogeneous desk clusters (`M5 Ultra + M5 Max + M4 Pro`), asymmetric multi-cable TB5 topologies (`4x / 3x / 2x / 1x` cables), or multi-tier PCIe + Ethernet/USB4 clusters (`ws-1` / `ws-2`) under one uniform mathematical rule.

---

## 2. Static Hardware Nodes vs. Runtime-Evaluable Links

We intentionally separate **what is declarative/static** from **what is runtime-evaluable**:

- **Node capabilities (`NodeArch`) are a finite, compact declarative registry (tabular / JSON-serializable).** The set of accelerator SKUs racked in a fleet grows slowly (`M4_PRO`, `M5_MAX`, `M5_ULTRA`, `RTX_5090`, and trivially future accelerators such as AMD Instinct MI3xx or NVIDIA Blackwell B200). Supplying a compact declarative JSON/dataclass struct per SKU avoids the unbounded tech debt of writing and maintaining dynamic SDK capability-extraction parsers across every vendor runtime (Metal, CUDA, ROCm, etc.).
- **Fabric links (`ClusterGraph.links`) are runtime-evaluable between calls** (e.g. from the live RDMA bridge `mesh_map`, PCIe/NVLink/IB topology snapshot, or explicit offline topology file).
- **No dynamic control/data flow inside a single function execution:** A compiled kernel or graph execution assumes a fixed topology snapshot for its duration. If a cable fails mid-execution, the call returns an error; the *next* call re-evaluates the functional against the updated `ClusterGraph` and compiles/selects a valid plan if the remaining graph still terminates the same operand and parameter shapes.

---

## 3. Four-Level Physical Hierarchy (`CU → Die → Node → ClusterGraph`)

Every physical property needed by register-spill algebras, SRAM/cache bin-packing, occupancy/split-K solvers, weight streaming, and graph-cut placement lives in one recursive hierarchy in `compiler/mesh_compiler/hardware_model.py`:

### Level 0: `ComputeUnitArch` (1 GPU Core / 1 SM / 1 CU)
- **Register file:** `reg_file_bytes`, `reg_word_bytes` (4 B), `max_regs_per_thread`, `reg_alloc_granularity` (regs/thread quantum), `uniform_reg_count`
- **On-chip scratchpad (SRAM / SMEM / TG mem):** `sram_bytes`, `reserved_sram_bytes` (e.g., `1024 B` on SM120, `0` on Metal), `sram_banks`, `sram_bank_width_bytes`, `sram_bw_bytes_per_cycle`
- **L1 & cacheline geometry:** `l1_bytes`, `cacheline_bytes` (128 B), `sector_bytes` (32 B on NVIDIA, 64/128 B on Apple Silicon)
- **Execution concurrency:** `warp_size` (32 on Metal/NVIDIA, 64 on AMD CDNA), `warp_schedulers`, `max_warps_per_cu`, `max_threads_per_tg`, `max_resident_tgs_per_cu`
- **Native datapaths (per CU, per cycle):**
  - `alu_f32_ops_per_cycle`, `alu_int_ops_per_cycle`, `sfu_ops_per_cycle`
  - `mma_units: Mapping[HwOperand, MmaUnitSpec]` where `HwOperand ∈ {F32, F16, BF16, I8, FP8, FP4}` and `MmaUnitSpec = (tile_m, tile_n, tile_k, ops_per_cycle, accum_dtype)` — an operand absent from `mma_units` has **zero** native MMA throughput and must unpack into a supported operand.

### Level 1: `DieArch` (One Silicon Die)
- `cus_per_die`: active compute units on this die
- `subdivisions`: shader core clusters / GPCs / XCDs per die (e.g., 11 GPCs on GB202, 4 clusters on M5 Max)
- `l2_partitions`: L2 / SLC cache slices per die (e.g., 2 L2 halves on GB202)
- `l2_or_slc_bytes`, `l2_bw_gbs`, `coherence_line_bytes`
- `dram_bytes`, `dram_bw_gbs`, `clock_ghz`
- `memory_model`: `"unified_zero_copy"` (Apple Silicon) vs. `"discrete_dma"` (PCIe/SXM GPUs) + `host_dma_bw_gbs`

Peak compute for native operand $d$ on a die is **derived**, never stored:
$$\text{PeakTFLOPs}_{\text{die}}(d) = \text{cus\_per\_die} \cdot \text{mma\_units}[d].\text{ops\_per\_cycle} \cdot \text{clock\_ghz} \cdot 10^{-3}$$

### Level 2: `NodeArch` (One Physical Accelerator / Package)
- `sku_id`, `backend` (`"as5_metal4"`, `"cuda_sm120"`, `"rocm_cdna"`, …)
- `dies: tuple[DieArch, ...]` (`len=1` for M4 Pro, M5 Max, RTX 5090; **`len=2` for M5 Ultra**)
- `inter_die_links` provides directional capacity. The device synchronization primitive supplies any declared dependency cycles.
- `dispatch_cycles` and `max_grid_dims`. Derive launch time using the primary die clock.

### Level 3: `ClusterGraph` ($G = (V, E)$)
- `nodes: Mapping[NodeId, NodeArch]` — **heterogeneous per-rank** (e.g. `{A: M5_ULTRA, B: M5_ULTRA, C: M5_ULTRA, D: M5_ULTRA, M: M4_PRO}`, or `{0: M5_ULTRA, 1: M5_MAX, 2: M4_PRO}`, or `{0..3: RTX_5090}`)
- `links: tuple[DirectedLink, ...]` — **runtime-evaluable** directed multi-cable graph (`src, dst, cables, rate_gbs, latency_us, domain, in_switch_ops`)

---

## 4. Reference Hardware Registry (`NODE_REGISTRY`)

| Field | `m4_pro` | `m5_max` | `m5_ultra` | `sm120_rtx5090` |
|---|---|---|---|---|
| Dies × CUs/die | `1 × 20` (`20` CUs) | `1 × 40` (`40` CUs) | **`2 × 40` (`80` CUs)** | `1 × 170` (`170` SMs) |
| Subdivisions / L2 slices | `2` clusters / `2` SLC | `4` clusters / `4` SLC | `2 × (4 clusters, 4 SLC)` + **UltraFusion (`1250 GB/s` dir)** | `11` GPCs / `2` L2 partitions |
| Reg file / CU & max regs/thr | `256 KB` / `256` | `256 KB` / `256` | `256 KB` / `256` | `256 KB` (`65536 × 4B`) / `255` |
| SRAM (TG/SMEM) / CU (reserved) | `32 KB` (`0 B`) | `32 KB` (`0 B`) | `32 KB` (`0 B`) | `100 KB` (`1024 B`) |
| L2 / SLC total | `24 MB` | `48 MB` | `2 × 48 MB = 96 MB` | `96 MB` |
| DRAM / die & aggregate BW | `48–64 GB` / `273 GB/s` | `128 GB` / `546 GB/s` | `2 × (128–256 GB, 400 GB/s)` = `800 GB/s` | `32 GB` / `1792 GB/s` |
| Memory model | `unified_zero_copy` | `unified_zero_copy` | `unified_zero_copy` | `discrete_dma` (`50 GB/s` PCIe5) |
| Native MMA (`BF16 / I8 / FP8 / FP4`) | `BF16` only (`~18T`; **no NAX I8/FP4**) | `BF16` (`54T`), `I8` (`92T`) | `BF16` (`108T`), `I8` (`184T`) | `BF16` (`209T`), `I8` (`419T`), `FP8` (`419T`), `FP4` (`1040T`) |
| Vector ALU FP32 peak | `~9.2T` | `~21.5T` | `~43.0T` | `104.8T` |

---

## 5. Structural Codec Model (`CodecStructure`) — Zero Hardware Numbers

Every `CodecDefinition` and composable `CodecExpr` carries **hardware-independent structure only**:

- `bpe_payload`: exact storage bits/element (including block scales, outlier headers, low-rank residual factors)
- `block_elems`, `k_align`, `header_bytes_fixed`
- `basis_ops_per_elem`: ALU + shuffle work for orthogonal basis rotation (e.g., `RAD_FWHT64` = `12` FMA/add + `6` warp shuffles; **zeroed** when hoisted by `PassHoistOrthoBasisTransforms` or cancelled by `PassCancelOrthogonalTransforms`)
- `unpack_ops_to: Mapping[HwOperand, float]`: register/SRAM bit-unpack ALU ops per element to materialize native hardware operand $d$ (e.g. `NVFP4 → FP4 = 0`, `NVFP4 → BF16 = 4.5`, `HAD_INT4 → I8 = 2.0`, `HAD_INT6 → BF16 = 5.5`, `SEL2_HAD_INT4 → BF16 = 7.0`)
- `pack_ops_from_f32`: encode ALU ops per element (e.g. `Decay-ΣΔ` carry, `router_subspace` projection)
- `requires_aot`, `in_switch_op`, `supports_had_passthrough`
- Distortion/quality: data- and depth-dependent `(KLD(T), SNR, Lyapunov shift)` via Theorem 2/3 `OperatorMoments` — strictly independent of silicon.

---

## 6. Closed-Form Functionals (Replacing All Algorithm Tables & Lowerer Guesses)

### 6.1 Active-Die Bandwidth & Inter-Die Seam Penalty
For a kernel launch of $G_{\text{tg}}$ threadgroups on a $D$-die `NodeArch` with $C_{\text{die}}$ CUs/die:
- Active die fraction: $f_{\text{die}}(G_{\text{tg}}) = \min\!\big(D,\; G_{\text{tg}} / \max(1, \lceil 0.5\,C_{\text{die}}\rceil)\big) / D$.
- Effective DRAM bandwidth: $\text{BW}_{\text{eff}} = \eta_{\text{mem}} \cdot f_{\text{die}}(G_{\text{tg}}) \cdot \sum_{i=1}^D \text{die}_i.\text{dram\_bw\_gbs}$.
- Cross-die traffic: if $D > 1$ and shared operands (e.g., activation matrix $X$, shared KV pages, or split-K partials) span dies without die-local replication, add $\frac{\text{cross\_die\_bytes}}{\text{inter\_die\_bw}} + \alpha_{\text{inter\_die}}$.

### 6.2 Local Kernel Roofline (`derive_local_kernel_cost`)
For node $v$, codec $C$, native MMA operand $d$, shape $(M, N, K)$, and basis-hoist flag $h \in \{0, 1\}$:
$$T_{\text{local}}(v, C \to d;\, M, N, K) = \alpha_v + \max\!\left(
  \frac{\text{bytes}_{\text{mem}}(C; M, N, K)}{\text{BW}_{\text{eff}}(v, G_{\text{tg}})},\;
  \frac{\text{ops}_{\text{unpack}}(C \to d)\cdot NK}{\text{ALU}(v)},\;
  \frac{2 \cdot \lceil M / m_d \rceil m_d \cdot N K}{\text{MMA}(v, d)}
\right) + (1 - h)\,T_{\text{basis}}(v, C;\, M, K)$$

Notice the $\lceil M / m_d \rceil m_d$ tile-padding factor: it **analytically derives the exact SIMD-GEMV vs. Matrix-Unit crossover $M^*$** per `(NodeArch, Codec)` — eliminating the three contradictory hardcoded `M <= 4` vs `M <= 8` checks across `mesh-wcodec.h`, `mesh-graph.mm`, and `fx_metal.py`.

### 6.3 Derived Encoder / Decoder Throughput (`derive_codec_bw`)
$$\text{BW}_{\text{enc}}(v, C) = \min\!\left(\frac{\text{BW}_{\text{dram}}(v)}{1 + \text{bpe}(C)/16},\; \frac{\text{ALU}(v)}{\text{pack\_ops}(C) + \text{basis\_ops}(C)}\right)$$
$$\text{BW}_{\text{dec}}(v, C) = \min\!\left(\frac{\text{BW}_{\text{dram}}(v)}{1 + \text{bpe}(C)/16},\; \frac{\text{ALU}(v)}{\min_d \text{unpack\_ops}(C \to d) + \text{basis\_ops}(C)}\right)$$

### 6.4 Register-File & SRAM Occupancy Feasibility (`derive_tiling_and_occupancy`)
Replaces hardcoded `BLOCK_SPLIT_SASS_MAX_K = 4096`, `MOE_SASS_MAX_DIM = 4096`, `GLUE_MAX_H = 8192`, `tg_rot[4096]`, `m_unroll`, `sg_tg`, and `select_keqv_num_splits`:
- **Usable SRAM per CTA** at target residency $w_{\text{cta}}$ CTAs/CU:
  $$S_{\text{cta}}(v, w_{\text{cta}}) = \left\lfloor \frac{\text{cu.sram\_bytes} - \text{cu.reserved\_sram\_bytes}}{w_{\text{cta}}} \right\rfloor$$
- **Max resident registers per thread** for `warps` warps/CTA:
  $$R_{\max}(v, \text{warps}, w_{\text{cta}}) = \min\!\left(\text{cu.max\_regs\_per\_thread},\; \left\lfloor \frac{\text{cu.reg\_file\_words}}{\text{warps}\cdot\text{cu.warp\_size}\cdot w_{\text{cta}}} \right\rfloor_{\text{gran}}\right)$$
- **Occupancy-driven split-K (`derive_split_k`):**
  $$k_{\text{splits}} = \operatorname{clamp}_{\text{pow2}}\!\left(\left\lceil \frac{\text{target\_waves} \cdot v.\text{total\_cus}}{\text{base\_ctas}} \right\rceil,\; 1,\; \min\!\left(\left\lfloor\frac{\text{seq\_len}}{\text{tile\_k}}\right\rfloor, \text{max\_splits}\right)\right)$$
  A request for three waves on 170 SMs gives 510 CTAs before clamping. This arithmetic gives no evidence that three waves is optimal. The standalone helper defaults to one wave to cover the available compute units. The joint tile solver enumerates its own split choices.

### 6.5 Graph-Cut Collectives & Heterogeneous Shares (`derive_cut_comm_cost`)
On a heterogeneous `ClusterGraph` $G = (V, E)$ with per-rank share vector $p \in \Delta^{|V|-1}$:
- Every subgroup $U \subseteq V$ is evaluated on its **true induced subgraph** $G|_U$: exact min-bisection / Edmonds-Karp `max_flow`, graph diameter latency, and endpoint `BW_enc(u, C_wire)` / `BW_dec(v, C_wire)` on the actual nodes $u, v \in U$.
- Step latency is $\max_{v \in U} T_{\text{local}}(v, C_v;\, p_v \cdot \text{Work}) + T_{\text{comm}}(G|_U, p, C_{\text{wire}})$ subject to per-node memory cap `v.total_dram_bytes` (R9 in `design/heterogeneity.md`).
- **One functional** handles `[M5_ULTRA, M5_MAX, M4_PRO]`, 5-node asymmetric TB5 (`A,B,C,D,M`), `ws-1`/`ws-2` (`2×2` RTX 5090), and runtime link-loss re-planning with zero special cases.

---

## 7. Eliminated Implicit Invariants & Refactoring Map

| Module | Previously Hardcoded | Replaced With |
|---|---|---|
| `hardware_model.py` (new) | Scattered across 5 files | Canonical `ComputeUnitArch`, `DieArch`, `NodeArch`, `ClusterGraph`, `NODE_REGISTRY` (JSON-serializable), and closed-form functionals |
| `codec_registry.py` | `IMPLEMENTATION_PROFILES.cost` magic numbers | Hardware-independent `CodecStructure` per codec + derived `cost_on(node)` |
| `numerics_ir.py` | `AS5_M5_MAX/ULTRA/M4_PRO_REGISTRY`, `_scale_registry`, `SM120_RTX5090_REGISTRY` | Derived via `build_node_kernel_specs(node_arch)` (zero `_scale_registry`) |
| `sm120_pareto_registry.py` | 35-entry hardcoded `SM120_KERNEL_REGISTRY` | Derived from `RTX_5090` `NodeArch` × `CodecStructure` |
| `codec.py` | Hardcoded M5 Max `M5_CODEC_TABLE` | `build_wire_codec_table(node_arch)` derived from `NodeArch` |
| `push_mode_solver.py` | Incompatible `HardwareProfile`, scalar `hop_us` | `NodeArch` + `ClusterGraph` cut latency & per-node shares |
| `placement_ir.py` & `cluster_solver.py` | Scalar `DeviceMesh`, bottleneck-collapsed 1D axis | Heterogeneous `node_archs: tuple[NodeArch, ...]`, per-rank VRAM/compute, graph-cut subgroup factorization |
| `sm120_keqv_attn_sass.py`, `sm120_block_split_sass.py`, `sm120_moe_sass.py`, `sm120_glue_sass.py`, `fx_metal.py`, `fx_cuda_sass.py` | `170`-SM split ladder, `MAX_K=4096`, `GLUE_MAX_H=8192`, `M <= 4` vs `M <= 8` | Derived from `NodeArch` / `ComputeUnitArch` feasibility & crossover functionals |
