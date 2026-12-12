# Joint compiler coverage audit · 12 December 2026

Scope is the compiler, its numerical and distributed runtimes, and the comparison paths discussed in [SPEC-13](../../design/SPEC-13-annotated-program-and-joint-allocation.md) and [the allocation notes](../prolegomena-allocation.txt). Snapshot of main after the checklist 12 S3 review, recorded revision `65d3d7b34`. The only tracked working-tree difference at inspection was the certificate ledger. Untracked local binaries and measurements are outside the source inventory. No intent is inferred from a defect.

**Every feature is in scope during comparisons.** For a joint result, identify the source operation, independent annotations, alternatives and exclusions, global resource and error constraints, selected physical representation, actual launch and buffer bindings, and measured output. A missing link leaves the feature open. A pinned variant can establish a kernel measurement. Report it separately from automatic discovery. Retain failed, unavailable, narrowed, spilled, overspent and slower cases in the coverage denominator. Keep each original request alongside what ran. These are criteria for interpreting results. The current reporter does not enforce them throughout.

## Reading the 72 findings

| Classification | Count | What to look for |
|---|---:|---|
| Gap | 14 | A missing link in the current implementation |
| Partial | 27 | A feature limited to specific expressions, shapes, targets or entry points |
| Risk | 5 | A potential loss of correctness or feasible choices |
| Evidence | 17 | Missing or adverse observations, including review work |
| Research | 9 | An outstanding numerical or interpretability claim |

Start with J01, J05 and J07 for accuracy under composition, N04 and N06 for
which arithmetic executes, D01 and D05 for placement, and C09 and C10 for
how the reported denominator can hide the requested execution. These are
navigation aids. The same coverage rule applies to every row.

## Evidence indexes

* [Requirements](requirements.tsv) records 165 checkbox entries from all 13 checklist files and the phase-and-sign research notes, including nested entries. 33 open, 38 pending, 94 reviewed. Records include historical updates, duplicates, administrative work and superseded instructions. They are not 165 independent features. Follow the file and line for surrounding qualifications. Historical test requests do not reinstate removed harnesses.
* [Source boundaries](boundaries.tsv) indexes 12 explicit NotImplementedError sites, 238 other conditional diagnostics and one text hit. The scan covered 59 tracked compiler and Pareto driver files. Python raises were selected by exception or message about unsupported, unavailable, missing, infeasible, unrepresentable, required or restricted behavior. Native files also received a text search. Each row gives the source location and enclosing definition where applicable. Some sites enforce legitimate algebra, resource or ABI conditions. A default arm can be unreachable. Neither absence of a diagnostic nor removing one proves coverage.
* [Observed programs](observations.tsv) contains all 364 rows from the last appended record for each of five fleet targets, including successes, failures and unavailable measurements. Revision and domain identifiers are provenance. These records span different revisions and domains. Missing fields and null budgets are distinguished. Error excerpts are abbreviated. The ledger remains authoritative.

The inventory below tracks failures that counting exceptions misses. **Gap** means a particular connection or choice is absent in the path inspected. **Partial** means a restricted implementation exists. **Risk** identifies a possible loss for which the audit has no failing device trace. **Evidence** means a measurement or review is missing or adverse. **Research** identifies an agenda claim without an established general implementation. Source paths below are relative to [the compiler](../../compiler/mesh_compiler/) unless otherwise specified. These findings do not change independent review marks.

## Capture, semantics and transformations

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| S01 | Partial | Native execution of unmatched functions, methods, modules, overloads and exotic tensor operations. Capture, source replay and explicit decomposition survive. The physical compiler stops at unresolved calls and source types. | fx_lower.py 880–989, graph_lowering_dp.py 5251–5254 |
| S02 | Evidence | Source-to-IR provenance for expansions, multiple results, aliases, mutation, random state, effects, control flow, dynamic shape families, symbolic strides, sparse and custom tensor values. Show equivalent externally visible state as well as outputs. | fx_lower.py 147–188, 945–989, checklist 10 annotated program |
| S03 | Partial | Audit cast erasure through decomposition, constants, type promotion, aliases and both terminals. Preserve logical range and indexing semantics independently of physical encoding. Input dtype metadata and a physical allocation need separate evidence. | fx_lower.py _numerical_projection, torch_to_mg_dtype, _default_codec_for_torch_dtype |
| S04 | Gap | Preserve alternatives for graph rewrites, fusion, reassociation, sharing, layout and rematerialization until their numerical, communication and page costs can be compared. Canonicalization and epilogue fusion precede graph allocation. | graph_lowering_dp.py 5317–5323, bisim_rewrites.py 1807, 2018 |
| S05 | Evidence | Exercise nested bases, adjoints, gauges, permutations, noncontiguous layouts, shared weights with multiple consumer frames and repeated conversions in the same optimized graph. Existing reviewed laws apply to their stated cases. | checklists 02 and 12, basis_gauge_types.py, node_annotations.py |
| S06 | Partial | Complete VJP coverage for all captured index maps and active operations. Include state, reductions, complex conjugation conventions, rematerialization and higher derivatives where required. | tile_graph_ad.py 752–804, 1029–1061, differentiate_mesh_ir_graph |
| S07 | Risk | Verify each ledger property changes a concrete plan, artifact or verification result. A consumption receipt alone cannot show that the requested effect occurred. | solver_ledger.py 427–465, solved_graph_executor.py, checklist 01 |

## Joint optimization and distortion

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| J01 | Gap | Keep the remaining global error budget visible when pruning local measured alternatives. Graph candidate generation explicitly asks for time and bpe only once a local cap passes. | graph_lowering_dp.py 2318–2335, codec_algebra.py 2833–2861, 3124–3132 |
| J02 | Partial | Reconcile analytical, measured, network, operand-pair and online objectives. Preserve joint activation/weight pairing and costs through graph enumeration. The generic path separates candidate sets. The measured NAX path returns weights with an empty paired activation list and later derives activation encoders. | graph_lowering_dp.py _weight_codec_candidates_for_node and solve_graph_lowering_plan, codec_optimizer.py optimize_network_codecs |
| J03 | Partial | Jointly enumerate short K, irregular tails, alignment and packing choices. The generic contract search returns its effective codec for K below 64 or K not divisible by 64. | graph_lowering_dp.py 2333–2336, codec_algebra.py _solve_joint_bilinear_blocksplit |
| J04 | Risk | Preserve shape, tile geometry, layout, reuse, scratch, concurrency, communication and downstream fusion interactions in dominance. One locally cheapest option survives each interface, with tile dimensions included only for an immediate transfer consumer. | graph_lowering_dp.py 2660–2675 |
| J05 | Gap | Reconcile activation conversion, shared-weight reuse, correlated residual, output rounding, collective and reduction costs before choosing the path. Measured pairs carry joint errors. Ordinary unmeasured contract options principally charge weights. | graph_lowering_dp.py 2680–2700, _aggregate_error_certificate |
| J06 | Risk | Distinguish fixed boundary error from discretionary error. Pinned names can be excluded from the certificate verified against the cap. Report both totals against the same readout, particularly on pinned comparisons. | graph_lowering_dp.py 6151–6188 |
| J07 | Gap | Reprice downstream changes and numerical constraint violations within the current solve. A final verification exception or exhausted finite pool gives no global infeasibility proof. | graph_lowering_dp.py 6187–6209, codec_algebra.py solve_compositional_codec_dp |
| J08 | Partial | Make modeled duration, storage, total bandwidth, energy, physical matrix work, scratch, error and tail risk explicit selectable objectives across the graph. Price a chain through all relevant consumers. Graph lookahead is currently installed for TransferOp. | graph_lowering_dp.py 2525–2535, _select_allocation, codec_algebra.py price_chain_homomorphic_flow |
| J09 | Partial | Keep unsupported discrete frontier points. Two-stratum cuts are enumerated within the aligned grammar. Longer runs come from scalar waterfilling sweeps and do not exhaust partitions, permutations or correlated choices. | codec_algebra.py _waterfilling_assignments, 3223–3346 |
| J10 | Gap | Compose errors at user-selected outputs with cross-terms, shared inputs, branch gains, fan-out, recurrent depth and nonlinear sensitivity. A scalar curvature times local MSE does not compute full J Σ Jᵀ or actual logit KL. | codec_optimizer.py compute_depthwise_sensitivity, graph_lowering_dp.py _compute_jacobian_contract_allocations, basis_gauge_types.py ErrorCertificate |
| J11 | Partial | Account consistently for actual rounding, saturation, cancellation, zero signals, accumulation order and output conversion on both calibration paths. Calibrated residuals depend on the retained data and available replay. | codec_optimizer.py measure_nax_contraction_moments, codec_algebra.py evaluate_operator_moments |
| J12 | Risk | Tie engine-specific opportunity sets to capabilities and derived costs. Additional ANE/SME candidates in the measured path are selected by an explicit BF16 or row-INT8 condition. Check other feasible formats per engine. | graph_lowering_dp.py 2325–2334 |

**Why J01 matters.** Suppose independent errors add in squared units, with a total cap of 10. At equal storage, one operation can cost 1 with error 9 or cost 2 with error 2. The second operation incurs error 3. Both first-operation options pass a local cap of 10. Time and storage alone discard the second option. The surviving completion costs 12 error units, while the discarded one costs 5. This is an algebraic counterexample to the pruning rule. It is not a measured model failure. The cache already distinguishes frontiers that retain error from those that drop it.

## Representations, operators and persistent arithmetic

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| N01 | Partial | Make each numerical family available from the same feasible-set definition on every capable engine. Generic composition and native measured enumeration differ in scale formats, residuals, bases and admissible strata. | codec_algebra.py _enumerate_single_stratum_polycodecs, native_nax_codec_pool |
| N02 | Gap | Search radix pack factors, K windows, unequal digit maxima, scale and offset choices jointly with measured error. The native pool requests pack (1,2), groups by digit bounds and prunes by window and a symmetric half-step surrogate before calibration. | codec_algebra.py 3051–3095 |
| N03 | Partial | Explore occupied levels, asymmetric and sign-skewed blocks, anisotropic and correlated operands, independent phase scales, gauge inverses, outlier indices, noncontiguous support, block order and tails together. | codec_optimizer.py operand_factors, codec_algebra.py solve_blocksplit_waterfilling, phase-and-sign notes 242–269 |
| N04 | Partial | Generalize the product set beyond the implemented residual law. Select individual base, cross, residual-residual and higher terms by their marginal distortion and work. No downstream direct read of BilinearPairSpec.active_pairs was found outside codec_algebra.py. Compare it with the actual transducer product list. | codec_algebra.py 2127–2217, codec_micro_ir.py enumerate_bilinear_products |
| N05 | Partial | Carry encoded sums, scales, signs, residue planes, basis and correction state through successive compatible operators. Inspect real conversions and accumulators at incompatible boundaries. A priced chain or shared activation buffer alone does not demonstrate arithmetic closure. | codec_algebra.py price_chain_homomorphic_flow, graph_lowering_dp.py activation seams, checklist 03 |
| N06 | Gap | Make online waterfilling an ordinary execution policy with input statistics, achieved error, per-block assignment, infeasibility and replanning. Both executors expose explicit methods. The table can be synthesized on demand outside graph allocation. No ordinary compiler caller of run_online_waterfilling was found. | solved_graph_executor.py 806–822, metal_solved_exec.py 2631, sm120_backend.py 1753 |
| N07 | Partial | Reconcile logical bits with actual allocation, alignment, tails, page padding, permutation and offset tables, alternate layouts, coexisting packs, activation sidebands, scratch and bytes moved. Preserve storage, residency and traffic as separate measures. | codec_algebra.py effective_bpe, codec_optimizer.py pack_codec_streams_for_micro_ir, metal_solved_exec.py, allocation notes §7 |
| N08 | Partial | Give wide exponent tiles ordinary graph arithmetic for addition, contraction, reduction, renormalization, transitions and both terminals. ScaledTiles exposes packing, parts, multiplication and comparison, with a narrow norm-measurement use. Demonstrate wide dynamic range independently of significand precision and runtime cost. | scaled_tiles.py, codec_optimizer.py 1544–1576 |
| N09 | Evidence | Establish common CRT capacity, unsigned corrections, overflow windows, multiword reconstruction, full and smaller digit ranges and rate accounting for every emitted product, phase degree and target. Q239 and individual Garner results are particular witnesses. | ozaki_cyclotomic.py, air_garner.py, sm120_tc_jit.py, checklists 08 and 11 |
| N10 | Gap | Independently select coefficient support per tile, operand and subgraph, including persistent state changes and ring-degree conversion. Current specializations are scalar and full graph variants. | graph_lowering_dp.py 5264–5284 |
| N11 | Partial | Propagate complex coordinates through general contraction orientations, nonlinear functions, complex products, reductions and adjoints. The current phase graph handles a particular contraction orientation and linear scalar expressions. | graph_lowering_dp.py 5196–5220 |
| N12 | Gap | Schedule on-device support decisions, scans, coordinate copies, synchronization and both retained variants against shared residency. Confirm zero-imaginary equivalence and small nonzero components through stateful chains. | phase_execution.py 15–103, SPEC-13 |
| N13 | Research | Preserve imaginary or tangent information as the step shrinks. Compare complex-step, dual, VJP and real differences at a matched observable. Distinguish analytic continuations from nonanalytic functions. No general page-9 Jacobian sweep was located. | [Page 9 sources](../prolegomena-page-9-sources.txt) |
| N14 | Research | Verify accuracy for iterated approximations, quadrature and continuous readouts under refinement of grid, ring, digit, perturbation and accumulator independently. Separate discretization, conditioning, quantization and truncation. | [Phase and sign](../prolegomena-phase-and-sign.txt), dyadic_refinement.py |

## Physical scheduling, paging and distributed execution

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| D01 | Gap | Reprice graph decisions when exact link, page, compute, queue, synchronization and overlap costs change the critical path. The compiler selects a graph allocation, packs pages, verifies error, solves collectives, repacks and schedules. There is no general return to the joint allocation at the end. | graph_lowering_dp.py 2878, 6053–6081, 6187–6209 |
| D02 | Partial | Price memory against all live versions of a value including conversion images, mutable state, packed weights and sidebands, checkpoint recreation, transport generations and scratch. Reconsider representation and placement alongside lower split factors when memory is tight. | graph_lowering_dp.py 5718–5719, 6058–6078, page_table_ir.py 307–547 |
| D03 | Risk | Preserve producer tile, fused epilogue, scratch, scheduled time and certificate as one choice. A collective can change the producer plan after graph allocation. Inserted seam programs also call a local solver. | graph_lowering_dp.py 5506, 5548, 5757, _solve_collective_plans_into_ledger |
| D04 | Partial | Carry one selected reduction and both stage contracts through all emitters. The solved-graph entry uses its selected plan. The separate solve_and_lower entry can reselect and some emitters derive stage programs. Trace which API every comparison uses. | solver_dispatch.py 479, 717–801, tile_monoid_ir.py pass_split_reduction_axis |
| D05 | Gap | Bind disjoint K ownership to physical activation gathers, packed weight slices, local products and ranks before choosing the collective. The graph passes a bound collective. The subgroup alternative is then retained as a model only. No compiler call site of rank_columns was found. | fabric_flow_ir.py StratumPlacementPlan and solve_mixed_stratum_tp_plan, graph_lowering_dp.py 3738 |
| D06 | Gap | Complete subgroup reduction, leader merge, distribution back to all required consumers and final visibility for singleton, uneven and heterogeneous groups. Validate exact contributors and output on every rank. A filtered leader flow list cannot alone establish this. | solved_graph_executor.py apply_discharged_transfer_plans, checklist 01 |
| D07 | Partial | Solve group placement and routing beyond contiguous slices of one ordered ring. Include topology-dependent merge, relay and return traffic, real link contention, startup latency, unequal devices and independent row/K ownership. | fabric_flow_ir.py solve_mixed_stratum_tp_plan, solve_stage_participant_subset |
| D08 | Research | Co-optimize reduction topology, wire codec and re-encoding, fan-in, accumulation precision, ordering, accumulated error and tail latency. Demonstrate on a common readout across devices. | fabric_flow_ir.py solve_collective_execution_plan, graph_lowering_dp.py collective ledger |
| D09 | Evidence | Verify multidimensional quotient traversal, outer fission, CTA swizzles, arbitrary row/column strips, edge tiles and exact readiness counters, fences and publication. Include partial groups, independently paced producers and multiple streams on both terminals. | checklist 01 lines 26–36, tile_morphism_ir.py, metal_direct_ring.py, sm120_backend.py |
| D10 | Evidence | Confirm packed page lifetimes match actual peer, generation, rematerialization, queue, DMA and persistent bindings under concurrency. Include retirement and reuse across repeated stateful calls. Typed slot role fixes are recorded in checklist 12. | checklists 01, 06, 12, page_table_ir.py |
| D11 | Evidence | Reconcile directional NHI and DART extent deduplication, on-demand UMA paging, live pool expansion, deployment and independent review. A source audit cannot establish installed kernel or fleet state. | checklist 06 N1–N6 |
| D12 | Evidence | Verify host-free steady state for each actual path including submission, support decisions, relay, direct publication, mixed collectives, retries and graph replay. Report launch gaps and CPU work separately from device time. | checklist 07, metal_direct_ring.py, csrc/metal_graph_exec.mm, csrc/sm120_graph_exec.cu |
| D13 | Evidence | Recheck narrow-dtype collective arithmetic and live verification. R4 remains open in checklist 09. In rdma/nccl-mesh.c 163–165 and 1842 the visible double operations serve explicit Float64 branches. Their existence does not establish a narrow-dtype defect. | checklist 09 R4–R5 |

## Terminal and backend coverage

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| B01 | Partial | Codec micro-IR support for multi-tile scale reductions, residual radix base-scale dependencies and all typed operations. Verify that each unsupported combination has an executable equivalent lowering or an actual algebraic restriction. | codec_micro_ir.py 1030–1040 |
| B02 | Partial | AIR visitor coverage for dequantization atoms, global scale modes, transforms in integer codomains, transform families and non-additive combinations. Exact integer transforms need a valid range and scale proof. | codec_micro_ir.py 1589, 1806, 1915–1916, 2041 |
| B03 | Partial | Apple codebook split-K and two-contract streaming with KV codecs, indirect and dual-view programs. Track the engine and representation actually selected if another path handles the operation. | solver_dispatch.py 239, 390 |
| B04 | Partial | General AIR reduction combine laws, both split stages, indirect domains, grouped experts, scans, arbitrary tails and staged activation/epilogue combinations. Exercise actual artifact and launch contracts. | tile_air_lowering.py 913, 2768–2812 and boundaries.tsv |
| B05 | Evidence | Verify argument limits with independently transformed buffers, publication arguments and long mixtures. Four and eight strata were exercised. The canonical weight table and packed activation image do not establish arbitrary width or equivalent storage costs on CUDA. | air_stratum_gemm.py, nax_activation.py, metal_solved_exec.py, allocation notes §7 |
| B06 | Partial | SM120 mixed-radix strata with different row or column packing, mixed MR and non-MR support in one program, and native matrix image restrictions for float formats, orientation and K tiling. | sm120_tc_jit.py around 930–936 and 1284 |
| B07 | Evidence | Reproduce or retire NVRTC residual-kernel identifier failures and shared-memory launch failures on each device. Confirm generated declarations dominate their uses and launch resource requests fit the selected target. | observations.tsv, sm120_tc_jit.py, sm120_backend.py |
| B08 | Evidence | Match ABI, pointer roles, active lanes, strides, scales, stream lengths and readout across Metal, SM120 and native auxiliary engines. Verify simultaneous state, scratch aliases and indirect dispatch after role changes. | checklist 12, abi_schema.py, solver_dispatch.py, csrc |
| B09 | Research | Verify compound NVFP4, INT8, sub-byte, residue and correction paths with actual instruction mix, utilization, padding, integer carry/extraction work, resident bytes and distortion on matched shapes. Compare GPU and end-to-end costs. | SPEC-10, tile_monoid_ir.py nax_mac_counts, checklists 08 and 11 |

## Compilation performance and comparative evidence

| ID | Status | What remains to be covered | Evidence or point of inspection |
|---|---|---|---|
| C01 | Gap | Distribute ordinary compiler work across CPU, GPU, dies and nodes. The frontier implementation has distributed support. Its ordinary survivor_indices entry builds a default single-rank FrontierProgram. No independent proof of fleet-wide calibration, graph synthesis or emission was found. | native_frontier.py 86–225 |
| C02 | Partial | Keep calibration, graph state, semiring or monoid folds, dominance masks and replay data in reusable contiguous storage. Python still constructs cost arrays, candidates, tuples, mappings and backpointers in ordinary solve paths. Measure each phase before deciding the implementation language. | native_frontier.py 209–225, graph_lowering_dp.py solve_graph_lowering_plan |
| C03 | Partial | Demonstrate warm replay at bandwidth cost. solve_resident snapshots inputs and forks mutable containers on a hit. A dynamic key can miss. Distinguish an identical graph, equivalent fresh graph, changed operands, changed budget, pipeline cache and exact device page reuse. | plan_residency.py 34–98, artifact_cache.py |
| C04 | Partial | Bound total calibration cost, host memory, wired pages, device scratch, mapped storage, temporary disk growth and simultaneous workloads. A mapping-count limit alone does not bound bytes. Current code includes newer panel and Gram changes than the active fleet run. | codec_optimizer.py 1894 onward, checklist 10 subsecond F1 |
| C05 | Evidence | Meet the requested one-forward latency at matched shape and hardware. Record source capture, analysis, synthesis, allocation, emitter, toolchain, packing and execution separately. A 129 µs tighter-frontier query exercises only one part. | checklist 10 subsecond F1–F3, allocation notes §7 |
| C06 | Evidence | Show placement against measured shared cache and local SRAM capacities, channel queues, bandwidth, cross-die traffic and microsecond inter-node costs. Distinguish modeled resources from observed parallel work and occupancy. | hardware_model.py, tile_morphism_ir.py price_quotient_epoch_makespan, topology.py |
| C07 | Partial | Compare fixed codec, automatic codec, fixed interior, unpinned interior, source replay and real device execution separately. The driver can pin BF16 interiors. Keep the same mathematical source, readout, input distribution and error contract. | bin/mesh-pareto-certify.py 336–339, 466, 697–748, 1515–1569 |
| C08 | Evidence | Extend independent numerical refinement to every operator and layout used by a comparison. Check adjacent refinements, coordinate survival, rounding reversals and rare events. Retain distinct states for unknown error, failed budget and failed execution. | dyadic_refinement.py 212–255, checklist 09, bin/mesh-pareto-certify.py 1871–1999 |
| C09 | Gap | Preserve per-host and per-program progress before the slowest host returns. The driver holds futures, then runs distributed follow-up, then appends certificates. A prolonged worker delays the whole comparison and leaves intermediate results outside the ledger. | bin/mesh-pareto-certify.py 2530–2651 |
| C10 | Evidence | Show full requested TP widths for the exact linear programs. Report intentional smaller selections separately from forced narrower execution, transport-only successes, skipped cases and missing launchers. | observations.tsv, bin/mesh_pareto_dist.py |
| C11 | Evidence | Close independent review and same-domain measurements for pending checklist items. Historical review of a component is useful but cannot establish every cross-product of features introduced later. | requirements.tsv, especially checklists 01, 04–06, 08–12 |
| C12 | Evidence | Demonstrate simultaneous accuracy, storage, throughput and latency wins under the same constraints, with variability. Include flat and heavy distributions, small and cube shapes, real network data, complex mixtures, backward graphs and unseen programs. | checklists 08 and 11, allocation notes §7 |

## Notebook applications beyond the compiler

The [notebook](../prolegomena.txt) describes additional programs. I found no general end-to-end execution evidence for the following in the audited compiler. Treat them as research obligations, separate from kernel coverage.

| ID | Status | Observable still needed |
|---|---|---|
| A01 | Research | Sparse attention read, write and erase traces over residuals, including cross-layer QK, VO and FFN relationships with source provenance. |
| A02 | Research | Paged capture over shared and varied prefixes with live allocation and traffic costs, plus explicit dependence on sequence length, model width and sample count. |
| A03 | Research | Cross-sequence covariance estimates with explicit estimands, uncertainty, comparison sets and retained information. Establish the claimed space and work scaling separately. |
| A04 | Research | Interventions and counterfactual rollouts on the same observable. Covariance alone cannot distinguish a direct effect from common causes. |
| A05 | Research | Comparisons across steering, feature dictionaries, lenses and adapter interventions, including distortion and information retained by sparse summaries. |

## What the evidence actually establishes

The latest appended records by host contain 341 OK rows and 23 errors. Only seven rows have an explicit true budget field. Missing or null fields supply no budget verdict. The error rows include seven requests for a live TP launcher and sixteen SM120 compilation or launch failures across two hosts. The latter include an undefined fast_a and a request for 116736 shared-memory bytes. These are historical observations, with no claim that every failure persists on current main.

| Host | OK / recorded | Linear TP observation | Other coverage |
|---|---:|---|---|
| m4-mini and studio-1 | 74/74 each | Both ref_tp_w5 rows recorded 5 requested and 4 realized | Five-rank relay and variable collectives ran |
| m6v1 | 72/75 | Width 2 succeeded. Widths 4, 6 and 12 report launcher errors | Twelve-rank relay and variable collectives ran |
| ws-1 | 62/72 | Widths 2 and 4 report launcher errors | Four-rank relay and variable collectives ran |
| ws-2 | 59/69 | Widths 2 and 4 report launcher errors | No corresponding four-rank distributed success in this record |

A separate earlier fleet invocation at recorded revision `2465a611c9` was still waiting on studio-1 after 10 h 55 min. The worker showed about 98% CPU and an open temporary file with logical size 79,454,601,216 bytes. The file size is neither measured resident memory nor a current-main benchmark. The other hosts' preliminary results preceded the multi-rank phase. They are excluded from the ledger snapshot above.

Recent local measurements already constrain claims. The last F1 table in checklist 10 subsecond reports 62.877 s wall including 49.981 s calibration for a flat 2048 × 4096 × 4096 case. The last B2 table in checklist 11 reports flat Auto54 at 54.816 dB, 14.898 weight bpe and 119.875 µs GPU against block-512 FP16 at 55.428 dB, 16.031 bpe and 53.875 µs. Storage improved while latency worsened. On the smaller Gemma slice in section 7, the best generated all-INT8 result within 1.5 modeled matrix products achieved 50.362 dB. These observations neither prove an impossibility nor establish a general speedup.

## Interpreting a future comparison

For each requested feature or combination, retain the source and observable, feasible candidate identities, reason for each omission, objective and budgets, selected plan and actual artifact, packed and live bytes, actual ranks and communication, instruction work, error and time distribution. Compare automatically selected and explicitly constrained executions on identical inputs. Keep a negative result visible when any stage fails. No item above has a comparison-only exemption. This audit adds documentation and evidence indexes. It does not implement a coverage gate, sign off pending work or prove the absence of other defects.

## Working checklists

[Checklist 14](../checklists/14-joint-compiler-closure.md) breaks down all 72 findings and the four subsequent checklist 13 commitments. Its six joint scenarios share evidence across individual tasks. The [requirements](requirement-checklist.md), [diagnostic sites](boundary-checklist.md) and [fleet observations](comparison-checklist.md) each have one reconciliation box per archived row. Counts measure coverage work, including previously reviewed evidence and successful runs. They do not estimate the number of bugs.
