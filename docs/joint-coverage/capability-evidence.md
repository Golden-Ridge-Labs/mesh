# Evidence flows out of the solver

[Operator rule and algebra](../../design/SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12) · [Joint checklist](../checklists/14-joint-compiler-closure.md)

An execution report can contradict a performance prediction. A correction must identify a missing physical operation, dependency or constraint. Historical throughput, duration, rank order, fitted coefficients and performance penalties cannot supply the correction. This includes constants copied from a report. Previous wording in SPEC-13 incorrectly directed feedback into the cost model.

## Decisions and evidence

| Path | Change | Evidence and scope |
|---|---|---|
| Tile pricing and terminal selection | 9fb19a74e and dc6e5eea3 removed the NAX slowdown multiplier, timing callbacks and repricing during lowering. Occupancy, work and waves remain inputs. | For M of 16, 64 and 256 at N = K = 256, the model estimate survived pricing and emission on M5 Max and Ultra target descriptions. These are compilation results. |
| Architecture and rank allocation | 3af2fbc71 deleted the public fit of memory efficiency from time samples. Callers of the removed observation-based API can use rebalance_cluster with the cluster, codec and dimensions. | The same typed mapping connects execution domains to MMA hardware for graph, tile and TP planning. String lookup had emptied TP eligibility. |
| Link model | 3af2fbc71, 682663c94 and 5875e897b removed per-port timing, ping-derived weights and static time tables. The 20 transport profiles use nominal bits/s. DMA timing slots remain reserved for ABI compatibility. | All 20 profiles roundtrip from bits/s to decimal GB/s. Negotiated values override nominal values. The link model gives an optimistic serialization floor. Missing startup, doorbell and gather bounds stay unknown, so these terms contribute zero. |
| Discovery | 841cf576a reads endpoint and per-pair topology instead of a GPU topology legend. Ping establishes connectivity only. | Live probes found 18 TB links and 10 Ethernet paths in the M6 pool. PHB links were identified on both workstations. Their idle PCIe line rates may change with power state. The 10 and 40 Gb/s rails supply an equal share of 25 Gb/s to each of two GPU pairs. Dynamic borrowing is open. |
| Switch | d0b7e1459 uses current queue occupancy and declared port capacity. | The bridge, status clients and shared library built locally. No fleet services were installed or restarted. Older peers may still send time-derived gossip. |
| C09 | 6ef0ae853 streams program records to a separate directory per invocation and starts pool measurements as host prerequisites complete. | In the run at 3af2fbc71 both SM120 host results and three distributed outcomes were on disk while Apple hosts were still processing individual programs. A journal records progress. Only the final ledger is consumed by the comparison command. No journal supplies compiler input. |
| BND115 | 628457518 propagates uncertainty through RMS using integer energy bounds. | Local two-program OOD run with rolling seed 123 and two trials recovered ood_00 at 31.6 dB. The down_proj feasibility failure on ood_01 remained. See the [independent enclosure review](boundary-checklist.md). |

## Reproduction and remaining scope

With PYTHONPATH set to compiler:bin, construct two Mac17,15 nodes using InterconnectFabric.from_live_cluster_stats. Supply one 40 or 80 Gbit/s link and vary peer rate_gbs, hop_alpha_us, post_alpha_us and the three DMA timing fields independently of the link. Values 0, 1, 10¹² and nonnumeric text produced identical links, DMA capabilities and rank candidates at each capacity. The direct-NHI solver returned a candidate for the BF16 64 × 512 × 512 contraction and the FP8 128 × 3840 × 2048 TP case. The IBV transport produced links but the direct-NHI communicator does not realize IBV. A peer-only IBV record with 64 credits retained 64 and produced both directions. A 20 Gbit/s PCIe link priced at 2.5 GB/s and a 25 Gbit/s NIC share at 3.125 GB/s.

This evidence covers specific paths. The provenance of remaining node-level launch, efficiency and handoff constants still needs review. A nominal capacity does not establish attainable bandwidth. Keep tests of model quality external and track omitted packet work, shared-port contention and startup resources under D07 and C06. The local build used the available principles and measurement documents. The referenced metal-microbench standards file was absent.

The fleet run began at 3af2fbc71. Subsequent topology, transport and kernel changes cannot be credited to it. The [high-activation follow-up](sm120-high-activation.md) records a separate low-SNR launch on both hosts.

## Progress review

Codex boundary reviewer, 2026-12-12, 6ef0ae853 and 163c8749e, C09.1–3. Run 707ad598a6794a7e985c3fa9e0c94a6d at 3af2fbc71 had 314 program records across five gap-free prefixes at review. All 217 normalized records from three completed hosts matched. Both SM120 hosts finished by +140 s and three distributed results arrived at +146–151 s. Studio finished at +265 s with two other hosts still incomplete. These times describe controller progress only.

Each completed line survives ordinary controller interruption. A partial last line can be lost. The review covered the isolated staging paths in source. The run predates isolation. There was no forced interruption or power-loss experiment. Suite exceptions can wait for other futures and remote cleanup precedes host publication. Retry reconciliation remains open under C09.4.

## Adjoint observations

69a355d51 corrects affine pullbacks for slice and transpose on both terminals. The M5 Max run gave about 51 dB. In 2320e84ef the weight gradient follows the physical activation representation and preserves the Hadamard frame. Two-trial local M5 Max backward runs gave 50.33 dB for BF16 linear, 49.59 dB for coded linear and about 44.04 dB for both SwiGLU variants. These observations establish execution on this host only.

## Constant inventory and correction, 2026-12-12

Revision ca8a68062 moves [node capabilities](../../etc/node-capabilities.json) from schema 2 to 3. The count is by serialized scalar occurrence, including repeated values and zeroes. An entry here is a location to audit. Its name alone cannot establish empirical origin.

| Schema 2 path under six nodes | Occurrences | Schema 3 treatment |
|---|---:|---|
| launch_alpha_us, os_dispatch_trap_us | 12 | Removed both fields. Optional dispatch cycles are in the primary die clock domain. |
| mem_bw_efficiency, inter_die_bw_efficiency | 12 | Removed both multipliers. Apply grid and memory concurrency to capacities. |
| inter_die_coherence_penalty_us, die_fabric.cross_die_fence_us | 12 | One synchronization dependency per scope. |
| die_fabric.sync_primitives[].latency_us, host_alpha_us | 60 | Keep the scope, coherence semantics and backend recipe. Optional dependency cycles. |
| inter_die_links[].latency_us | 4 | Serialization from bytes and capacity. No recorded startup. |
| die_fabric.access_paths[].latency_ns | 12 | Retained for physical path analysis. |
| Eight dies × CPU L1D, CPU L2, DRAM, L2 and SLC latency in ns | 40 | Retained for dependency analysis. |
| Eight CUs described by those dies × L1 ns, SRAM cycles, MMA cycles and barrier cycles | 32 | Retained for occupancy and dependency analysis. |

The first five rows account for 100 removed entries across nine field paths. The last three account for 84 retained entries across ten paths. All six engine and handoff arrays were empty. Their effective defaults lived in Python. Separate from those 184 entries, the M6 DRAM and host DMA capacity fields now carry null. An earlier local measurement script explicitly stored an achieved 142 GB/s as both capacities. The IODeviceTree on m6v1 showed eight enabled DCS channels and LPDDR5. That establishes neither the data rate nor the nominal bandwidth. Until supplied, the memory model uses the declared shared cache ceiling for a single local path. This is optimistic and can bias the ranking. It does not establish 600 GB/s DRAM throughput.

### Where the other defaults lived

A Python AST inventory over compiler/mesh_compiler counts annotated field defaults and function parameter defaults with nonzero numeric literals and names ending in _us, _ns, _ms, _efficiency, _gbs, _waves or _cycles. After the correction there are 14. Nine are hardware latency defaults. One requests one wave in the standalone split-K helper. Two describe page retirement and two are operational timeouts. The scan excludes expressions inside functions, native code and capacities in other units. It cannot count every heuristic or certify provenance.

There was no single runtime configuration layer. The paths included the following.

* Three constructors in topology.py had six rate and latency defaults plus 14 directed rate/latency pairs in cluster_5node. They now derive rates from profiles and cable multiplicity. The synthetic RTX topology assumes a shared nominal 50 Gbit/s across matching GPU pairs. A topology or allocation supplied for a specific run remains preferable.
* LayerCodecSpec had 10 GB/s and 1.5 µs defaults. ClusterCollectiveSpec carried unused 56 GB/s and 2.5 µs fields. The PCIe example used 56 GB/s writes, 22 GB/s reads and 2.5 µs startup. An unspecified read was discounted to 40%. The nominal PCIe profile now supplies 64 GB/s before protocol overhead. Directional resource declarations remain possible.
* E-graph extraction substituted node DRAM for a missing link. Graph and mixed-stratum TP pricing averaged links. The shared envelope adds parallel capacities per directed pair and takes the bottleneck across pairs. A scalar envelope still cannot express simultaneous traffic on a shared cut. No topology means only a local path or declared inter-die resource.
* The codec DP and graph transfer planner used different bandwidth floors and a synthetic billion-GB/s link to get codec-only cost. Both now use wire_codec_times_us. Wire serialization charges physical bytes. The page model still matters when an encoded transfer occupies a whole page.
* The 35% occupancy floor, two 5% scheduling floors, fixed strip surcharge, Hadamard score credit, trigger durations, ANE and SME2 launch and bandwidth discounts, and per-codec load/store penalties were embedded in code. Grid waves and active die bandwidth now share functions. Persistent lowering carries the selected synchronization cost. A physical handoff entry contributes dependency cycles and transferred bytes divided by capacity.
* The dense radix generator formerly discarded candidates below 89% container utilization, above 7.5 bits/value or behind a single winner per one-eighth-bit bucket. The efficiency request is now optional. Container width, lane count and signed digit range constrain the generator. It still enumerates a limited family of alphabets. Generation alone does not establish terminal coverage.

Runtime bindings may describe a current resource, layout, operand, topology or requested objective. A prior duration transformed into a cycle count or a bandwidth remains inadmissible. Unknown startup contributes no time to the optimistic estimate. Schema 3 never converts old runtime fields to cycles. Python callers using deleted constructor keywords need to update their arguments. The reference Python execution estimate assumes scalar issue at one operation per CPU cycle and one memory dependency per synchronization. That estimate omits interpreter overhead.

### Execution evidence

* Reloading all six node records with extreme legacy timing and efficiency fields yielded identical typed nodes and identical costs for 36 BF16 and INT8 contractions. At 10 GB/s a 10,000-byte increase cost 1 µs for each explicit handoff.
* Parallel links of 0.01 and 0.02 GB/s opposite a 4 GB/s link gave 0.03 GB/s. At that capacity 128 raw bytes cost 4.2667 µs and a 4096-byte encoded page cost 136.5338 µs including codec work. These are analytical values.
* Removing the offload discounts exposed a silent zero gradient. ANE created its plan from a dynamic right operand before its producer ran. SME2 also packs its right operand at construction. The joint tile program now carries rhs_is_parameter through pricing and checks the layout the prepacking ABI actually reads. Runtime operands still compile through live-input kernels. Offloading a dynamic RHS would require a corresponding packing or binding operation in the lowered program.
* Local two-trial M5 Max execution through the certification driver's ordinary compiler gave 50.82 dB for the M16 linear anchor, 50.33 and 49.58 dB for linear backward, and 44.04 and 44.03 dB for SwiGLU backward. The last pair had reached 0 dB before the binding correction. No observed duration was used to select an engine.

The 84 retained latency entries, other capacity declarations, instruction counts, remaining candidate bounds and terminal equivalence still require independent review. Fleet measurement 991c5536a3a9460c92f9c1ee22d372ec began on ca8a68062. It overlaps an older M6 run. Avoid attributing a timing change to these edits from those runs alone.

### Terminal follow-up on aa101a9fc

In fleet run 991c5536a3a9460c92f9c1ee22d372ec, four additional mismatches surfaced. The two-trial reruns below used the committed main branch through the same single-program driver with the fleet rank counts. They are separate observations and do not replace the original ledger outcomes.

| Program | Mismatch and correction | Rerun |
|---|---|---|
| ref_slice_linear | A scalar address calculation inherited a packed INT4 outlier representation with independent index, value and scale streams. The materialized pullback now requests a scalar port. A full packed pullback needs a coordinate map for each stream. | 51.04 dB on both SM120 hosts, Studio and M6. 50.95 dB on M4. |
| rand_00 | A conversion selected a Python callable where CUDA source was required. Conversion selection carries the target engine. | Both SM120 hosts executed at 14.77 dB. Numerical quality remains open. |
| ref_ridge_autosynth_4096 | Direct NAX pricing admitted FP32 operands that its emitter could not bind. Pricing and emission now share the direct operand map. | M4 executed at **−3.94 dB**. This is a numerical failure. The default auto path uses a 0.05 relative RMSE objective, but the driver only collects operand-specific contraction moments and records budget satisfaction for explicit per-case requests. The cause of the discrepancy still needs isolation. |
| ref_lin_bf16_m16 | The ANE call returned −2. Its model omitted two serial IOSurface transposes. Their resource estimate now counts vector loads, three transpose stages, stores, worker counts and memory traffic, assuming one vector issue per worker cycle. | M6 executed at 50.82 dB. The updated plan uses NAX. The ANE evaluation failure itself remains unresolved. |

The seven local M5 Max executions include slice at 51.04 dB and transpose at 51.00 dB. Whole-fleet statistics for the follow-up revision are pending. No timed result from these executions enters pricing.

## Rate and rounding in finite binary tiles

The rate budget counts bytes actually emitted. A tile has an 18-byte little-endian header (log2 lane width, exponent delta width, signed block exponent and lane count), followed by byte-rounded packed lanes. A lane has a sign, an unsigned exponent delta and an explicit magnitude. Its value is the signed magnitude times two to the block exponent minus the delta. The format family spans 2 through 2^64 bits per lane symbolically. A 2^64-bit lane alone requires 2^61 bytes. The native encoders address 32-bit pages. This family describes a finite lattice with a shared exponent and does not imply IEEE behavior.

The offline input to BinaryTable.solve is a sequence of integer blocks in a caller-specified dyadic unit. TileStats collects the peak, energy, and counts and first two absolute moments grouped by occupied high bit h (exclusive) and trailing zero count t. No candidate payload or reference output is needed. For p magnitude bits the encoder chooses a rounded peak scale allowing carry. The lane drops s bits, the larger of h−p and the minimum shift allowed by the tile's exponent delta.

* For s ≤ t the error is zero. For s > h all such lanes vanish. For s = h the squared error sums to Σ(2^h−|x|)², including halfway ties.
* For t < s < h the discarded integer after removing t zero bits is odd modulo 2^(s−t). Put d = 2^(s−t−1). The maximum squared distance to a multiple of 2d is max(1,d−1)². Under the **explicit model** of uniform odd residues the mean squared distance is max(1,(d²−1)/3), by summing odd squares. Multiply both by 4^t and the bin population. Conditioning on the tile peak or correlated data can invalidate uniformity. The allocator uses the bound. The conditional mean appears only in the rate report.
* Saved bits equal the supplied source extent minus eight times the packed byte extent. Divide total expected squared error by positive savings for distortion per saved bit. Scale squared quantities by 2^(2 unit). Marginal comparisons between two allocations use the difference of their distortions divided by their difference in rate.

The same native frontier allocator takes rate, bounded squared error and the requested objective. A lower integer grid relaxes the tensor budget and an upper grid tightens it. The selected bound is accumulated as an integer. The minimum-rate flag concerns the submitted discrete formats under this certificate. It does not establish optimality over all possible numerical functions. If the grids cannot resolve feasibility the solver reports that ambiguity.

For live finite binary32 activations, BinaryTable.compile_activation produces a lookup table before seeing values. The CPU and Metal implementations share csrc/binary_tiles.h. A SIMD group reduces active bit spans, peak bin and count H of magnitudes in that bin over n lanes. Peak bit length B gives signal energy at least H·4^(B−1). Nearest rounding including a possible scale carry costs at most n·4^(B−p). The ratio is bounded by (n/H)·4^(1−p). The table rounds n/H up to a power of two. It also accounts for exact fits from occupied bits. Metal computes compact ordered offsets and writes only the selected payload. Working capacity, input staging and statistics pages are separate from wire rate. The public encoder takes a host tensor and returns a host byte tensor.

The tensor-wide allocator and the per-vector lookup solve different constraints. The first can exchange error across blocks. The second gives every block the requested local bound. Neither consults previous timings. The binary encoder is a standalone compiler entry point. Ordinary solved graph operations still select a fixed allocation index. Metal and SM120 expose run_online_waterfilling as a separate request. Consuming adaptive binary pages throughout a graph, placing their workspace and compiling a CUDA terminal for them remain open.

### Worked allocations

With 256 blocks of 64 lanes in units of 2^-40000, 255 repeating (0,1,−3,7,−6,5,1,2) and one containing (−1)^i·(2^40000+2i+1), a 250000 dB tensor budget chose 255 four-bit blocks and one 65536-bit block. The source comparison uses a uniform 65536-bit payload. CPU and Metal emitted 537056 bytes including all headers, or 262.234375 bits per value. The integer SSE bound is zero.

For 504 signed 16-bit source values split into eight 63-lane blocks, the 30 dB plan used widths 2,2,2,2,4,8,8,8. The 429-byte image saves 4632 bits. Signal energy 29092499714 and bounded SSE 22938314 give a 31.032 dB floor. The uniform-odd model gives 11974854 squared units, or 1995809/772 per saved bit. The input used Python Random(7) successive randrange(−k,k) draws with k in (6,128,479,1200,4567,8910,16555,31000). Both allocations offered power-of-two widths and exponent fields of 0, 2 or 5 bits wherever they fit.

### Scope of the Ozaki calculation

For K terms, C active coordinates and product M, 2KCQ² < M suffices to keep the signed integer coefficient in the centered reconstruction interval. The lattice relative squared rounding bound uses (KC−1)/(4Q²) capped at one. At least one coordinate is exactly at the peak and centering contracts the norm. The scalar example with moduli (251,243,241) and K=128 has Q=239. This calculation precedes metadata rounding, reconstruction arithmetic and epilogue operations.

OzakiLayout.lattice_image records exact integer numerators and a common denominator for a selected block. For operands a+u and b+v where u and v are the discarded parts, LatticeImage.contract carries av+ub+uv in the coefficient ring modulo X^C+1. It computes a bilinear product without conjugation. Squared residuals are rational in product lattice units. Cancellation can make the relative output error undefined even when the absolute residual is known. At C>2 the coefficient norm and the norm of a particular complex embedding require distinct accounting. The planning path uses the analytic operand bound without constructing lattice images.

The certification driver reports requested and effective thresholds separately. The automatic 4096 anchor supplies no RMSE threshold itself. Its driver supplies 5%. The dyadic final-output comparison, including coordinate scope and refinement radius, is an external execution diagnostic. It does not define any of the codec laws above.

## Sparse phase pages and the page 9 square

![Complex step and real step through a square](complex-step.svg)

BinaryFormat takes three explicit fields in order, the base-two logarithm of total width, exponent delta bits and phase bits. One phase bit is the real sign. A PhaseBlock of degree parameter p stores each lane as m X^j for 0 ≤ j < 2^p, with X^(2^(p−1)) = −1. An arbitrary complex sum requires multiple terms. The ring supports exact phase composition without evaluating sine or cosine. The projection to a particular complex embedding is a separate operation.

A nonreal domain sets the top bit in the log-width tag and adds two header bytes for the ambient and stored phase counts. Reduction from p bits to q bits is admissible exactly when all supplied powers are divisible by 2^(p−q). On read the inverse embedding restores the original powers. The selector considers the declared formats satisfying this relation. It never discards a nonzero angular residual. With 255 ambient bits, ten eight-lane blocks used 1, 2, 3, 4, 8, 16, 32, 64, 128 and 255 stored phase bits in order. The selected widths were 8, 8, 16, 16, 32, 64, 128, 2048, 65536 and 65536. Their wire cost was 133592 bytes. This is a sparse phase representation, independent of the much smaller set of phase degrees with native byte CRT roots.

BinaryTable.solve_product prices both operand pages and the product page together. The exact product layout reserves the sum of magnitude precisions, the bits needed for the sum of exponent deltas and the larger phase field, rounded up to a power-of-two byte-addressable lane. For input squared error bounds U and V and magnitude peaks A and B, a bound on the product vector's error norm is A√V + B√U + √(UV). Integer square roots are rounded upward. This does not bound relative error after cancellation in a sum. A zero bound survives exact summation.

The CPU and Metal terminals in csrc/binary_tiles.h multiply base-256 digits with carry, add exponent deltas and add phase indices modulo the larger phase order after embedding. The largest inner sum is 255² + 255 + 255 = 65535. Both encodes and the product share one Metal command buffer. PhaseBlock.sum collects signed terms by sparse power on the host. No complex library, floating reference, or expansion into 2^(p−1) channels is needed.

For the illustrated derivative take n = 40000, unit = −n, x = 3·2^n and h = 2^−n. The phase blocks are (x,x,1,1) with powers (0,0,1,1) and (x,1,x,1) with powers (0,1,0,1), both in the p=2 domain. The declared domain offered lane widths 2^1 through 2^64, exponent fields 0,5,10,16 and phase fields 1,2,4,8 where they fit. A 250000 dB product target and 65536-byte cap yielded two 36-byte inputs with 14 magnitude, 16 exponent and 2 phase bits per lane. The 52-byte result used 45 magnitude, 17 exponent and 2 phase bits. The two coefficients in product units are 9·2^(2n)−1 and 6·2^n. Dividing the imaginary coefficient in physical units by h yields 6. No runtime speed comparison follows from this calculation.

The ordinary Ozaki micro-IR now carries one OzakiCrtCode through encode and decode. Its layout supplies compact payload sizes, scale extents, coefficient widths, CRT bounds and modulus plans to both emitters. Unbound phase graph weights enter the candidate domain without a synthesized default codec. The graph still materializes FP32 coefficient coordinates at its legacy phase boundary. Arbitrary sparse phase pages are available through the binary allocator and terminals above. Their incorporation into general FX graphs, distributed scheduling, AIR and SM120 still requires work.

## Mixed pages and product composition

The tile_codec.py module owns phase support, integer scale, wire extent, error bounds and command arguments. Its native counterpart csrc/tile_codec.h supplies the lane operations shared by CPU and Metal. The allocator compares the priced choices. The graph's separate dense coefficient ABI lives in phase_codec.py. Both the physical IR value and executor use the solved PhasePort. That ABI still selects FP32.

PhaseRadix(e,o) stores one implicit magnitude at a shared dyadic scale and alternates e-bit and o-bit phase indices from lane zero of each tile. The tag 0x80 identifies the 20-byte header with e in byte 1, ambient order in bits in byte 18 and o in byte 19. A tile qualifies when every magnitude equals the same positive power of two in lattice units and the powers embed exactly at their respective parities. Multiplication adds scales and adds phase indices modulo each output group after embedding into the larger group at each parity. Addition can leave this alphabet.

On CPU and Metal, 8193 unit magnitudes with alternating sign and fourth-root support occupied 1537 payload bytes plus 20 header bytes. A second tile held two 1024-bit monomials with magnitudes 2^1019+1 and 2^1018+3 and powers 0 and 1. With PhaseRadix(1,2) and binary widths 4 through 4096 in powers of two, zero exponent bits and two phase bits, a 6500 dB target and 65536-byte cap selected 1833 bytes per input and 2089 for the product. The product bound was zero. For bound = plan.bind(), bound.product(bound) emitted two packs and two products. The final page occupied 2601 bytes. Only the wide lanes grew to 2048 then 4096 bits. Metal kept the intermediate encoded page in the command buffer. This second multiplication applies exact closure to the chosen representations. The initial allocation priced only the first product.

For a complex square with two 512-bit terms, a = 2^507+1 and b = 2^506+3, the four distributive input terms (a,a,b,b) and (a,b,a,b) used powers (0,0,1,1) and (0,1,0,1). With the same compact tile, the product again occupied 2089 bytes. Host reduction of the four 1024-bit product terms gave a²−b² and 2ab with bit lengths 1014 and 1015 and low bytes 248 and 6. Replicating the input terms for this expansion is included in the byte totals.

## Ordinary FX phase execution before the shared phase program

[Checklist 14](../checklists/14-joint-compiler-closure.md) W3 depends first on S03.3, N01, N10 and N12. The shared dense PhasePort exposes an existing loss of information. For a complex128 input 1 + i·2⁻²⁰⁰, the host support scan reports a nonzero imaginary component. Encoding through the ordinary two-channel port produces [1, 0]. Both the Metal and SM120 executors use PhaseExecution. The observation concerns their common input boundary, before either terminal computes a product.

IRValue.phase_dtype currently derives phase presence from source_dtype. In graph_lowering_dp.py, _solve_specializations assigns a common degree and the same dense FP32 coordinate ABI to the scalar and full variants. Then _phase_graph materializes those choices before _compile_physical_graph can price alternatives. Preserve the declared logical domain and observable across this step. Carry support, scale and compatible physical codecs as per-edge and per-tile alternatives into allocation. Bind the selected encoders, coordinate changes and readout in the solved program. A real-only collapse changes support and need not narrow the real coordinate.

J04.1 and N05.1 apply to the frontier itself. In an ambient three-bit phase domain consider four unit lanes with powers (0,2,4,6). Both PhaseRadix(1,3) and PhaseRadix(2,2) cost 21 bytes and encode the lanes exactly. Multiplication by a PhaseRadix(2,2) page produces 22 and 21 bytes respectively. The first output needs ten payload bits and the second eight. Keep the observable output layout in the dominance key until its last consumer. A frontier indexed only by byte count and error is insufficient for this chain.

## Shared phase program and codec allocation

The preceding observation describes the earlier port. FX now records PhaseDomain at ingress. Source precision, active support, physical carriers and the output observable have distinct roles. A source value without a physical codec stays unbound. The tensor carrier in contract_ir describes the execution operand. The codec expression owns the payload. BufferDtype and BUFFER_ABI describe the bytes consumed by the generated kernels. The previous tables disagreed about FP16 versus BF16 and assigned INT4 and INT8 to the same unknown leaf in different paths.

For a linear map the digit expansion commutes with the operation. A contraction uses one scale across a reduction row. For products this interchange would omit the cross terms. ProductLayout assigns each source a radix position for its imaginary exponent. For source degrees d₁,…,dₘ, consecutive strides are products of the preceding (dⱼ+1). A coefficient indexed by powers pⱼ carries phase i raised to the sum of pⱼ. Its binary exponent is the sum of (dⱼ−pⱼ) times the real exponent plus pⱼ times the imaginary exponent. This lets the final readout apply the scales after the polynomial runs.

For even power-of-two width n, phase_algebra evaluates a scalar expression in each conjugate pair of odd roots of Xⁿ+1 and interpolates the real coefficients. AIR and CUDA consume the same instruction sequence. This construction requires a definition at every image of the operand. Division requires an invertible denominator. Logarithms, roots and general powers need a branch convention. A zero imaginary input alone cannot authorize scalar collapse when the operation can leave the real line. Ordering, comparisons and piecewise functions require an explicit law on the chosen domain.

### Operational observations on M5 Max

- Ordinary exported (x+x)×2 at x = 1+i·2⁻²⁰⁰ returned 4+i·2⁻¹⁹⁸. The 17 by 131 run consumed a packed INT4 intermediate directly with a partial final page.
- The three-input phase product under a 105-byte cap retained the (2,2) continuation and returned powers (2,6,6,2) on CPU and Metal.
- Squaring 1+2i gave −3+4i. Real replay of the integer power at −1 gave 1. The selected BF16 representation returned i for sqrt(−1) and approximately 3.140625i for log(−1).
- For x = 1+i·2⁻²⁰⁰ the square retained the imaginary term 2⁻¹⁹⁹. With no error budget, x×x×x used an INT4 intermediate and returned approximately 1.140625+1.9544·10⁻⁶⁰i. The first budgeted run omitted the intermediate from allocation and discovered a modeled relative RMSE of 0.07256 after lowering. With the output codec charged during allocation, a 0.01 budget selected BF16 and produced 1+1.8669·10⁻⁶⁰i. These observations do not enter compiler costs.

### Remaining scope

The error account prices codec events. It does not bound the amplification of every error by nonlinear functions or the distance to their singularities. The scaled polynomial layout currently spans one 64-coefficient SIMD group and requires multihomogeneous pointwise operations. General nonlinear graphs still use finite coordinate carriers and can lose small terms. The boundary uses a common carrier and Torch executes the binding and readout. Packed pointwise pages and the binary product allocator have separate search domains. CUDA generation ran locally, without SM120 execution. A real FP32 identity linear graph with pinned FP32 ports and no error budget still lacks an eligible direct Apple tile. The run with an explicit ErrorBudget and free ports succeeded.
