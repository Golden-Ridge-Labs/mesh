# Heterogeneous M6 (`Mac18,5`) Multi-Transport Capability File & Primal-Dual Polytope Case Study

Date: 2026-12-04  
Fleet: 12× Mac mini (`Mac18,5`, Apple M6, `applegpu_g18g`, 12 GPU cores, 16 GiB RAM, `142 GB/s` DRAM, macOS `27.2.1` / `26B131`, `xnu-13432.41.4~25/RELEASE_ARM64_T8152`).  
Explicit capability file: [`etc/m6-fleet-capabilities.json`](../etc/m6-fleet-capabilities.json).

## 1. Live Fleet Audit & SSH-Coverable Actions Completed

The 12-node M6 pool is intentionally **non-uniform across two independent axes** — proving that explicit capability files and primal-dual polytopic LP/DP optimization achieve provable optimality *without* first forcing hardware or software uniformity:

1. **Axis 1 — Security/RDMA driver capability (`9` Permissive vs `3` Degraded):**
   - **`m6v3`, `m6v5`–`m6v12` (9 nodes):** Recovery-OS prerequisites complete (`rdma_ctl=enabled`, `bputil` Permissive `smb0 && smb1`, `3pKext smb2=1`, `SIP` customized `sip0=19` Kext Signing + KIP disabled, `Kernel CTRR` disabled `sip2=1`).  
     *SSH-coverable actions completed (2026-12-04):* Extracted `AppleThunderboltRDMA.kext` and `IORDMAFamily.kext` from exact-build `KDK_27.2.1_26B131.dmg` (marked `OSBundleRequired=Auxiliary`, ad-hoc signed), cross-compiled `arm64e` `RDMAEnabler.kext` (`zhaofengli/tb4-rdma-enabler`, setting `Supported Link Speed |= SPEED_GEN4` (`12 -> 14`) on every `IOThunderboltPort`), staged all three kexts into `/Library/Extensions/`, and submitted them via `sudo kmutil load` (queued for one-time System Settings AuxKC approval + reboot).
   - **`m6v1`, `m6v2`, `m6v4` (3 degraded nodes):** `rdma_ctl=enabled` and `smb2=1` only; still at `Security Mode: Reduced (smb0)`, `SIP: Enabled`, `Kernel CTRR: Enabled (sip2)`. Promoting these 3 to AuxKC requires 1 physical Recovery-OS (1TR) visit.  
     *SSH-coverable actions completed:* Bootstrapped `~/.venv-mesh-uv` (Python 3.12 + PyTorch + MPS), installed `mesh_no_numpy.pth` across all 12 nodes, destroyed `bridge0` broadcast-storm loops (`m6v1`, `m6v9`), brought up all 36 point-to-point `AppleThunderboltIP` interfaces with EUI-64 IPv6 link-locals at **MTU 9000**.
2. **Axis 2 — Non-uniform Switched Ethernet (`en0`, `1000baseT`):**
   - Only **5 nodes** (`m6v2`, `m6v3`, `m6v4`, `m6v5`, `m6v6`) have active wired `en0` switched Ethernet (`10.103.0.x`), including 2 of the 3 degraded nodes (`m6v2`, `m6v4`) and 3 RDMA nodes (`m6v3`, `m6v5`, `m6v6`). The remaining 7 nodes (`m6v1`, `m6v7`–`m6v12`) have `en0` inactive (Wi-Fi `en1` only for LAN).

## 2. Exact Physical Graph & Live Measured Multi-Transport Profiles

Probing `IOThunderboltLocalNode` / `IOThunderboltXDomainLink` across all 12 nodes yields an exact **3-regular 18-cable graph**:
- **10 `TB4_RDMA`-eligible edges** over `{m6v3, m6v5..m6v12}`, which form a **9-node Hamiltonian cycle (`m6v3–m6v5–m6v11–m6v10–m6v12–m6v6–m6v8–m6v7–m6v9–m6v3`) plus chord `m6v9–m6v11`**.
- **8 degraded `TB4_IP` edges** touching `{m6v1, m6v2, m6v4}`: `(v1–v5, v1–v6, v1–v10)`, `(v2–v4, v2–v8, v2–v12)`, `(v4–v3, v4–v7)`.
- **1 non-uniform 5-port switched Ethernet domain (`sw_eth_en0_10_103`)** over `{m6v2, m6v3, m6v4, m6v5, m6v6}`.

The following table records historical observations. The [2026-12-12 rule](SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12) excludes these measured values from capability files, objective coefficients and solver inputs.

| Transport Profile | Measured BW (`GB/s` / `Gb/s`) | One-Way Latency `α` (`µs`) | RTT (`µs`) | Zero-Copy / GPU Ring | DRAM Amp | Source |
|---|---:|---:|---:|---|---:|---|
| `tb4_rdma` | `4.680` / `37.44` | `3.0` | `6.0` | Yes / Yes | `1.0×` | `tb4-rdma-enabler` 40G |
| `tb4_ip_mtu9000` | **`4.514` / `36.11`** | **`44.3`** | **`88.5`** | No / No | `2.0×` | Live `m6v1↔m6v5` `en3` MTU 9000 (2026-12-04) |
| `eth_1g_switch` | **`0.118` / `0.94`** | **`294.0`** | **`588.0`** | No / No | `2.0×` | Live `m6v2↔m6v3` `en0` 1000baseT (2026-12-04) |
| `wifi_en1` | `0.009` / `0.08` | `5619.0` | `11238.0` | No / No | `2.0×` | Live `m6v1↔m6v7` `en1` (2026-12-04) |
| `tb4_nhi_el1_target` | `4.720` / `37.76` | `1.2` | `2.4` | Yes / EL1 `MTLSharedEvent` | `1.0×` | Direct `AppleThunderboltNHIType7` AuxKC target |

## 3. Exact Primal-Dual Multi-Transport LP Formulation

Implemented in [`compiler/mesh_compiler/hardware_model.py`](../compiler/mesh_compiler/hardware_model.py) (`HeterogeneousFabricGraph`, `solve_multitransport_flow_lp`, `solve_heterogeneous_stratum_partition`) with zero heuristics and zero `numpy` dependency:

- Dedicated TB4 edges are directed arcs `(u, v)` with capacity $c_e \cdot \max(0, T - \alpha_e)$ bytes over makespan $T$.
- Each non-uniform switched Ethernet domain $S$ is modeled **exactly** as a port-capacitated virtual switch vertex $s_S$ with directed arcs $(m, s_S)$ and $(s_S, m)$ of capacity $c_{\text{port}} \cdot \max(0, T - \alpha_S)$ for each $m \in \text{members}(S)$.
- Solving $\min T \text{ s.t. } \operatorname{MaxFlow}_G(e \mapsto c_e \max(0, T - \alpha_e)) \ge B$ via monotone root-finding + Edmonds-Karp yields both the **primal multi-transport byte split** and the **saturated dual min-cut certificate** (`duality_gap_bytes = 0.00e+00`).

### Certified Results on the Live Non-Uniform 12-Node M6 Fleet

1. **Degraded Cut (`{m6v1, m6v2, m6v4} → 9 RDMA nodes`, `duality_gap = 0.00e+00`):**
   - `B ≤ 1 MiB`: LP assigns `0.000 GB/s` to `en0` (`T = 44.82–77.48 µs < 294 µs`, `sw_used=False`).
   - `B = 8 MiB`: `en0` auto-activates (`+0.010 GB/s`, `T = 309.78 → 309.66 µs`).
   - `B = 32 MiB`: `en0` carries `0.173 GB/s` across `m6v2` and `m6v4` in parallel with `TB4_IP` (`30.333 → 30.499 GB/s`, `T = 1106.22 → 1100.19 µs`).
2. **Stratum Crossover (Zero Magic Byte Cutoffs):**
   - **Latency-bound (`16 KiB`, `comp=28 µs`):** `RDMA9 = 57.4 µs` vs `ALL12 = 90.8 µs` (degraded `2×44.3 µs` round-trip floor) → LP proves **`split_tp_rdma_pp_degraded`**.
   - **Compute/BW-bound (`≥ 64 KiB` or SwiGLU `284 µs`):** Enrolling the 3 degraded nodes restores all 18 3-regular cables (`2.1×` bisection bandwidth over the 10-edge 9-node subgraph!), cutting AllReduce makespan at `256 KiB` from `209.0 µs` (`RDMA9`) to `124.1 µs` (`ALL12`), and at `16 MiB` from `11,678 µs` (`RDMA9`) to `5,432 µs` (`ALL12 + en0`, `-1.20%` from the non-uniform `en0` switch alone) → LP proves **`joint_12node_multitransport`**.
3. **Continuous Heterogeneous Compute Shares (at `16 MiB`):**
   - Pure-RDMA degree-3 chord nodes (`m6v9`, `m6v11`): **`0.0888`**
   - RDMA + `en0` bridgehead nodes (`m6v3`, `m6v5`, `m6v6`): **`0.0852`**
   - RDMA without `en0` (`m6v7`, `m6v8`, `m6v10`, `m6v12`): **`0.0849`**
   - Degraded + `en0` (`m6v2`, `m6v4`): **`0.0758`**
   - Degraded without `en0` (`m6v1`): **`0.0756`**

## 4. Live M6 Single-Node Roofline & Tri-Engine Ridgeline (`m6v3`, 2026-12-04)

Measured directly on `m6v3` (`Mac18,5`, `applegpu_g18g`, 12 GPU cores, `1` SME2, `16` ANE, 16 GiB RAM):

| Engine / Subsystem | Measured Peak | Shared Memory / Cache | Ridge Point `I_ridge` | Notes |
|---|---:|---:|---:|---|
| **GPU DRAM Copy (R+W)** | **`137.4 GB/s`** (`32–256 MiB`) | Read `142–148 GB/s`; AIR `i8` `121 GB/s` (`85%`) | — | `1–2 MiB` L2/SLC copy hits **`177.5 GB/s`** |
| **GPU BF16 / FP16 MMA (12 CUs)** | **`20.04 TFLOP/s`** (`1.670 TFLOP/s/CU`) | `142 GB/s` DRAM | **`141.1 F/B`** (`M_ridge ≈ 141`) | `+24%` higher per-CU MMA than M5 (`1.35 TFLOP/s/CU`); hits `17.85 TFLOP/s` (`89%`) at `M=256` |
| **GPU W8A8 NAX (`nax_i8_2x`)** | **`~34.15 TOPS`** (`2.846 TOPS/CU`) | `121 GB/s` eff. DRAM | **`282.2 OP/B`** (`M_ridge ≈ 141`) | Direct-AIR streams `121 GB/s` vs MLX `W8A16` `51 GB/s` (`2.37×` faster at `M=1`) |
| **CPU SME2 (`1` unit)** | **`2.25 TFLOP/s` FP32** (`~4.5` BF16 / `~9.0` I8) | `142 GB/s` shared DRAM | — | `+22.5%` on top of M6's 12-core GPU |
| **ANE (`16` cores)** | **`~38.0 TOPS` W8A8** (`~19` FP16) | `142 GB/s` shared DRAM | — | `~1.1×` of the entire 12-core M6 GPU; tri-engine `I8 ≈ 81.2 TOPS` (`M_ridge ≈ 286`) |

**Key M6 architectural ratio:**
- **Fabric-to-DRAM balance:** `3 × 4.72 = 14.16 GB/s` uni (`28.3 GB/s` bidir) vs `142 GB/s` DRAM = **`10 : 1`** (tighter than M5 Ultra's `13.3 : 1`), meaning M6 scales cleanly to high TP **if** latency (`α`) and bounce-copy DRAM amplification (`2×` = `14–28 GB/s` stolen from `142 GB/s`) are eliminated.
- **ALU-to-DRAM balance:** Only 12 GPU cores of unpack ALU (`47 ops/B` vs `65 ops/B` on M5 Max), explaining why sub-8-bit bit-unpack stalls earlier on M6 (`50 GB/s` at `4.4 bpe` vs `121 GB/s` at `8 bpe`).

## 5. Darwin/XNU Kernel Pareto Frontier & `snwy` EL1 XNU-Linked Unikernel (`mesh-uk.kext`)

### Verified KDK `26B131` EL1 Call Surface (No `AppleThunderboltRDMA` Required!)
Inspecting `AppleThunderboltRDMA.kext` undefined imports (`nm -u`) from `KDK_27.2.1_26B131.dmg` proves that **`com.apple.iokit.IOThunderboltFamily` (already linked inside the stock M6 `BootKC`)** directly exports every primitive required by an EL1 XNU-linked unikernel (`AuxKC` `mesh-uk.kext`) without `AppleThunderboltRDMA.kext`, `IORDMAFamily.kext`, or `RDMAEnabler.kext`:
- `IOThunderboltTransmitQueue::withController(IOThunderboltController*)` (direct NHI TX DMA ring)
- `IOThunderboltReceiveQueue::withController(IOThunderboltController*)` (direct NHI RX DMA ring)
- `IOThunderboltPath::withController(IOThunderboltController*)` + `setSourceInitialCredits` / `setDestinationInitialCredits`
- `IOThunderboltProtocolListener::withController(IOThunderboltController*)` + `IOThunderboltXDomainLink`
- `IODMACommand::withSpecification(..., IOMapper*, ...)` + `IOMemoryDescriptor::withAddressRange(..., task*)` (static 64-bit `AppleGen3DART` IOVA pinning)
- `IOThunderboltDispatchQueue::withGate(IOThunderboltCommandGate*)` (EL1 completion ISR)

Because `m6v3`, `m6v5`–`m6v12` already have `Permissive Security` + `Kext Signing: disabled` + `Kernel CTRR: Disabled`, an `AuxKC` EL1 module prelinked against XNU uses XNU as a library OS (keeping SSH/APFS/Tailscale/Metal alive per `AGENTS.md`), bypasses `max_qp=11`, `lane_wr_depth=64`, the `tbt_post_recv` 32-bit SGE wrap bug, and the `deallocPD ↔ IOServiceTerminateThread` gate deadlock ([RDMA-KERNEL-RECOVERY.md](RDMA-KERNEL-RECOVERY.md)), eliminates the `mesh-flow` daemon hop + `/mesh0` `2 GiB` staging arena (`+15.7%` GPU working set on 16 GiB RAM: `12.71 → 14.71 GiB`), and connects `IOGPU` `MTLSharedEvent` completions directly to NHI TX/RX rings in EL1 (`α: 6.5 → 1.2 µs`, `doorbell: 1.2 → 0.25 µs`).

### Effect on M6 Ridgeline Across Tensor Parallelism Scales (`TP = 1, 2, 4, 6, 9, 12`)

1 Transformer layer (`D=4096, FFN=11008`, W8A8 NAX, `INT8` wire, 2 AllReduces/layer) on the live 12-node M6 3-regular physical graph:

| Batch `M` (Crossing) | `TP` | `TB4_IP` (`µs`, eff) | `RDMA_BRIDGE` (`µs`, eff) | `SNWY_EL1_9` (`µs`, eff) | `SNWY_EL1_12` (`µs`, eff) | `EL1_12` vs `RDMA` | `EL1_12` vs `IP` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`M=1`** (`4 KiB`) | 2 | 1363 (62%) | 907 (93%) | 861 (98%) | **861 (98%)** | 1.05× | 1.58× |
| | 4 | 891 (47%) | 489 (86%) | 443 (95%) | **443 (95%)** | 1.10× | 2.01× |
| | 9 | 987 (19%) | 310 (60%) | **221 (85%)** | **221 (85%)** | **1.40×** | **4.46×** |
| | 12 | 753 (19%) | 584 (24%) | 561 (25%) | **169 (83%)** | **3.46×** | **4.46×** |
| **`M=16`** (`64 KiB`) | 4 | 934 (45%) | 502 (84%) | 456 (93%) | **456 (93%)** | 1.10× | 2.05× |
| | 9 | 1086 (17%) | 338 (56%) | **249 (75%)** | **249 (75%)** | **1.36×** | **4.36×** |
| | 12 | 793 (18%) | 610 (23%) | 587 (24%) | **181 (78%)** | **3.38×** | **4.38×** |
| **`M=64`** (`256 KiB`) | 4 | 1073 (39%) | 544 (78%) | 497 (85%) | **497 (85%)** | 1.09× | 2.16× |
| | 9 | 1403 (13%) | 565 (33%) | 473 (40%) | 473 (40%) | 1.19× | 2.96× |
| | 12 | 920 (15%) | 694 (20%) | 670 (21%) | **219 (64%)** | **3.16×** | **4.19×** |
| **`M=256`** (`1 MiB`) | 4 | 1871 (41%) | 1017 (75%) | 969 (79%) | **969 (79%)** | 1.05× | 1.93× |
| | 12 | 1485 (17%) | 1212 (21%) | 1186 (21%) | **701 (36%)** | **1.73×** | **2.12×** |
| **`M=1024`** (`4 MiB`) | 4 | 6237 (49%) | 3857 (79%) | 3804 (80%) | **3804 (80%)** | 1.01× | 1.64× |
| | 12 | 4159 (24%) | 3587 (28%) | 3552 (29%) | **2746 (37%)** | **1.31×** | **1.51×** |

### Takeaways by Regime
1. **`TP = 2, 4`:** Already high efficiency (`75–93%`) under `RDMA_BRIDGE`; `snwy EL1` adds a clean **`+5–10%`** at small `M` (pushing `TP=4` to `93–95%` efficiency) and frees `2 GiB`/node of RAM.
2. **`TP = 6, 9` (the 9-node Permissive RDMA subgraph):** At `M ≤ 16`, `snwy EL1` cuts userspace `mesh-flow` multi-hop tax for a **`1.36×–1.40×`** speedup over `RDMA_BRIDGE` (`85%` efficiency at `TP=9, M=1`!). At `M ≥ 64`, `TP=9` becomes bisection-limited (`10` edges, 7 degree-2 nodes → `9.4 GB/s` bisection).
3. **`TP = 12` (full 3-regular 18-cable graph):** Restores `2.5×` bisection bandwidth (`23.6–28.3 GB/s`), making `TP=12` strictly faster than every smaller `TP` across **all `M = 1..1024`** once all 12 nodes run `snwy EL1` (**`83%` efficiency at `M=1`**, **`78%` at `M=16`**, **`64%` at `M=64`**, **`3.16×–3.46×`** faster than degraded-straggler `RDMA_BRIDGE`!). At `M ≥ 256`, pairing `snwy EL1` (`lane_wr_depth=512`) with wire compression (`LUT2b/4b` / `HAD_INT4`, `2×–4×` fewer wire bytes) lifts `TP=12` efficiency from `37%` toward `70–80%`.

