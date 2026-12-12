# 14 · Joint compiler closure

Use the [coverage audit](../joint-coverage/README.md) for the 72 original findings and [checklist 13](13-true-compression-dead-zero-and-native-mma-flops.md) for the four subsequent commitments. Heading labels describe their state at inventory time. Each box below tracks a separate obligation in the integrated pipeline. A risk calls for investigation, an evidence gap for measurement, and a research claim for a discriminating comparison. A negative result can resolve a question while leaving a performance target open.

[Timing evidence rule](../../design/SPEC-13-annotated-program-and-joint-allocation.md#direction-of-evidence--2026-12-12) · [Implementation and review record](../joint-coverage/capability-evidence.md)

All solver time objectives are analytical. Calibration below concerns numerical error on present operands. Elapsed times belong to external reports only.

Prioritize [tile-to-tile coverage](16-tile-operation-coverage.md) for the shared representation, numerical and lowering obligations across all eight operation families.

## Work together

Run these combinations through the ordinary compiler. Use the same annotated program, inputs, target resources and observable for automatic and explicitly constrained comparisons. Keep every feature available in both runs except the stated experimental constraint. A hand-selected kernel only establishes an isolated reference. Every detailed box and linked record remains in scope even if these examples pass.

- [ ] **W1** Trace an exotic multi-output FX graph with casts, views, dynamic shapes and gradients through rewrite, layout, allocation, execution and replay. Compare primal and adjoint outputs across both terminals. Covers S01–S07, J02, B01–B08 and C03.
- [ ] **W2** Reproduce the 46 dB allocation with three moduli at limits 127 and 239 and with four moduli. Hold the input and accumulation windows fixed. Compare the generated feasible sets, achieved SNR, resident bytes and elapsed time against the reported 48.55 dB, 393216-byte and roughly 48 µs differences. Covers J01–J12, N01–N09 and C07–C08.
- [ ] **W3** Carry a chain from real inputs through mixed phases and sparse imaginary support to a complex-step derivative. Vary scale extremes, cancellation and nonanalytic operations. Account for real-only work, residual lifetime, partial products and derivative error. Covers S06, N05–N14, B05–B09 and C12.
- [ ] **W4** Jointly vary dead lanes, bulk width, outliers, block splits, rank ownership and split reductions on flat, heavy-tailed and checkpoint data. Reconcile physical bytes and issued instructions with the selected rate and topology. Covers N01–N07, D01–D13, B01–B09 and Z1–Z4.
- [ ] **W5** Replay the same workload cold, warm, after a changed binding and after a changed topology. Compare synthesis, solve, lowering, page reuse and full wall time with one forward pass. Include full-width and interrupted runs. Covers D01–D13 and C01–C12.
- [ ] **W6** Compare attention capture on shared and varied prefixes with and without an intervention. Track paging, statistic error, causal effect and end-to-end overhead on the same rollouts. Covers A01–A05, D10–D12 and J10–J11.

## Evidence shared across boxes

- [ ] **E1** Reconcile every [earlier requirement](../joint-coverage/requirement-checklist.md) with its current producer and consumer.
- [ ] **E2** Resolve every [diagnostic site](../joint-coverage/boundary-checklist.md) against a reachable program or a documented invariant.
- [ ] **E3** Account for every [recorded observation](../joint-coverage/comparison-checklist.md) in the comparison, including missing results.

Record one evidence entry per shared change or measurement and list all applicable IDs. Include the source occurrence, independent annotations, feasible alternatives and exclusions, joint objective, selected plan, terminal artifact, bound pages, actual dispatches and observed outputs. Retain failures and omitted alternatives in the denominator. Explain infeasibility with the violated constraint and its operands. Report unknown fields explicitly. Keep separate the best results achieved by different plans.

Use [ ] for open work, [\] after implementation, commit and programmatic verification, and [X] only after independent review. Record the revision, commands, evidence location and reviewer with each transition. Existing review records remain authoritative for their original scope.

| IDs | Revision and commands | Program, demand and comparison | Plan, launch and measurement records | Remaining gaps | Reviewer and date |
|---|---|---|---|---|---|

B07.1–B07.3 and 16 OBS records have [independent review at the named anchor scope](../joint-coverage/sm120-resolution.md#independent-review). The 2,048-row residual regression stays open under B09 and C12.

## Detailed obligations

[Source semantics and annotations](#source-semantics-and-annotations) · [Joint optimization](#joint-optimization) · [Numerical representations](#numerical-representations) · [Distributed execution and paging](#distributed-execution-and-paging) · [Terminal lowering](#terminal-lowering) · [Compilation and measurement](#compilation-and-measurement) · [Interpretability](#interpretability) · [Compression and utilization](#compression-and-utilization)

## Source semantics and annotations

### [S01](../joint-coverage/README.md#L34) Native FX coverage · Partial

- [ ] **S01.1** Inventory unmatched function overloads, methods and modules with their schemas.
- [ ] **S01.2** Preserve all arguments, constants and result identities through decomposition.
- [ ] **S01.3** Give every remaining source call a physical lowering or a semantics-preserving expansion.
- [ ] **S01.4** Demonstrate actual device execution separately from source replay.

### [S02](../joint-coverage/README.md#L35) Effects and shape families · Evidence

- [ ] **S02.1** Carry symbolic extents, stride constraints and dynamic tails through allocation.
- [ ] **S02.2** Track views, alias identity, mutation order and externally visible state.
- [ ] **S02.3** Preserve random state and control-flow semantics across branches and repeated calls.
- [ ] **S02.4** Trace multiple outputs, sparse tensors and custom tensor values back to their source operations.

### [S03](../joint-coverage/README.md#L36) Source casts · Partial

- [ ] **S03.1** Erase source conversion decisions before numerical search, including nested decompositions.
- [ ] **S03.2** Trace constants, promotion and aliases for leaked cast constraints.
- [ ] **S03.3** Preserve logical range, index semantics and input precision independently of storage.
- [ ] **S03.4** Compare the feasible sets and emitted conversions on AIR and SM120 for equivalent source variants.

### [S04](../joint-coverage/README.md#L37) Rewrite alternatives · Gap

- [ ] **S04.1** Retain alternative DAGs for reassociation and shared subexpressions.
- [ ] **S04.2** Price fused and unfused epilogues and transfers with their layout choices.
- [ ] **S04.3** Charge recomputation, changed rounding and extra live buffers before extraction.
- [ ] **S04.4** Show which global costs selected the emitted rewrite.

### [S05](../joint-coverage/README.md#L38) Frames in composition · Evidence

- [ ] **S05.1** Compose non-self-adjoint bases with their actual inverses and adjoints.
- [ ] **S05.2** Propagate gauges and permutations through strided consumers.
- [ ] **S05.3** Account for incompatible frames sharing one weight and the lifetime of each pack.
- [ ] **S05.4** Reconcile repeated conversion cost and error in a common optimized graph.

### [S06](../joint-coverage/README.md#L39) Differentiation · Partial

- [ ] **S06.1** Cover active index maps and inverse scatter or reduction laws.
- [ ] **S06.2** Supply missing primitive VJPs including state and collective operations.
- [ ] **S06.3** Verify complex conjugation and derivative coordinate conventions.
- [ ] **S06.4** Preserve derivative values across checkpoint recreation and higher-order differentiation.

### [S07](../joint-coverage/README.md#L40) Property consumption · Risk

- [ ] **S07.1** Trace each annotation from producer to selected decision.
- [ ] **S07.2** Trace each selected decision into a physical binding or named verification result.
- [ ] **S07.3** Identify consumed properties that leave no effect and document equivalent representations.
- [ ] **S07.4** Preserve independent annotations through renaming, merging and rewriting.

## Joint optimization

### [J01](../joint-coverage/README.md#L46) Global error frontier · Gap

- [ ] **J01.1** Retain remaining error as a dominance dimension when downstream operations can spend it.
- [ ] **J01.2** Preserve the locally slower option with error 2 in the audit’s cap-10 example.
- [ ] **J01.3** Compare the composed result with exhaustive small discrete allocations.
- [ ] **J01.4** Check that tighter-budget reuse never projects away required error information.

### [J02](../joint-coverage/README.md#L47) Common feasible set · Partial

- [ ] **J02.1** Align analytical, calibrated, pair, network and online eligibility at equal capabilities.
- [ ] **J02.2** Carry each activation and weight pair together with its compatible encoder.
- [ ] **J02.3** Retain calibrated and uncalibrated alternatives with their uncertainty and provenance.
- [ ] **J02.4** Remove private objectives from engine-specific enumeration.

### [J03](../joint-coverage/README.md#L48) Irregular domains · Partial

- [ ] **J03.1** Enumerate short K and nonmultiples of 64.
- [ ] **J03.2** Price padded storage, valid lanes and alignment independently.
- [ ] **J03.3** Allow different local group widths and edge tails within one plan.

### [J04](../joint-coverage/README.md#L49) Safe dominance · Risk

- [ ] **J04.1** Preserve tile geometry whenever any downstream choice can observe it.
- [ ] **J04.2** Distinguish workspace, layout, reuse, concurrency and fusion opportunities.
- [ ] **J04.3** Check indirect consumers beyond the immediate transfer edge.
- [ ] **J04.4** Require one feasible dominating witness across all affected objectives.

### [J05](../joint-coverage/README.md#L50) Complete error composition · Gap

- [ ] **J05.1** Charge activation images and weight reuse with correct multiplicity.
- [ ] **J05.2** Count measured conversions and final split rounding exactly once.
- [ ] **J05.3** Compose correlated residual, accumulator, collective and output errors.
- [ ] **J05.4** Reconcile the search error with the final graph certificate per source.

### [J06](../joint-coverage/README.md#L51) Fixed boundary costs · Risk

- [ ] **J06.1** Identify every excluded pinned edge and why it is fixed.
- [ ] **J06.2** Report discretionary and full error against the same observable.
- [ ] **J06.3** Expose any full-budget miss on a pinned comparison.

### [J07](../joint-coverage/README.md#L52) Feedback after failure · Gap

- [ ] **J07.1** Return numerical and resource constraint witnesses from the current problem to allocation.
- [ ] **J07.2** Reprice affected dependencies and search remaining alternatives.
- [ ] **J07.3** Distinguish an exhausted candidate set from proven global infeasibility.
- [ ] **J07.4** Record the unresolved search space and bound when available.

### [J08](../joint-coverage/README.md#L53) Objective fidelity · Partial

- [ ] **J08.1** Carry predicted duration, resident bytes, traffic and physical work independently.
- [ ] **J08.2** Include scratch, energy and tail risk where requested and expose missing measurements.
- [ ] **J08.3** Propagate downstream costs through every consumer and branch.
- [ ] **J08.4** Show the influence of the requested objective on the terminal witness.

### [J09](../joint-coverage/README.md#L54) Discrete coverage · Partial

- [ ] **J09.1** Retain unsupported discrete Pareto points between hull events.
- [ ] **J09.2** Cover aligned partitions of three or more strata beyond scalar price sweeps.
- [ ] **J09.3** Explore support order and permutations with correlated errors.
- [ ] **J09.4** Quantify omissions against exhaustive small cases and preserve nondominated ties.

### [J10](../joint-coverage/README.md#L55) Observable sensitivity · Gap

- [ ] **J10.1** Carry explicit output selectors and their derivative scales.
- [ ] **J10.2** Propagate covariance across shared inputs, fan-out and recurrent depth.
- [ ] **J10.3** Include nonlinear sensitivity and cross-terms in the selected readout.
- [ ] **J10.4** Compare scalar curvature estimates with propagated variance and observed logit KL.

### [J11](../joint-coverage/README.md#L56) Numerical calibration · Partial

- [ ] **J11.1** Account for zero signal and scale underflow or saturation.
- [ ] **J11.2** Evaluate cancellation and accumulation order over composed block products.
- [ ] **J11.3** Reconcile primal estimates and retained-panel rounding at the final output.
- [ ] **J11.4** Record error envelopes and calls where replay is unavailable.

### [J12](../joint-coverage/README.md#L57) Engine opportunities · Risk

- [ ] **J12.1** Derive ANE and SME eligibility from operation and hardware capabilities.
- [ ] **J12.2** Expose feasible formats beyond BF16 and row INT8 when supported.
- [ ] **J12.3** Charge conversions, staging and contention for every candidate engine.

## Numerical representations

### [N01](../joint-coverage/README.md#L65) Shared codec grammar · Partial

- [ ] **N01.1** Map analytical and measured candidate constructors to one typed domain.
- [ ] **N01.2** Carry the same scale, basis, support, residual and radix annotations to both terminals.
- [ ] **N01.3** List capability exclusions with the violated constraint and its operands.

### [N02](../joint-coverage/README.md#L66) Mixed radix · Gap

- [ ] **N02.1** Vary row and column packs and safe accumulation windows together.
- [ ] **N02.2** Enumerate unequal activation and weight digit ranges and submaximal peaks.
- [ ] **N02.3** Keep competing signed, offset and block-scale laws until measuring their distortion.
- [ ] **N02.4** Check early digit grouping and symmetric step pruning against the full feasible set.

### [N03](../joint-coverage/README.md#L67) Block and outlier allocation · Partial

- [ ] **N03.1** Search occupied levels, skewed signs and one-sided distributions.
- [ ] **N03.2** Measure correlated and anisotropic blocks with independent phase scales.
- [ ] **N03.3** Include reciprocal gauges, outlier support, permutation, tails and metadata price.
- [ ] **N03.4** Allow noncontiguous support and block-specific orderings.

### [N04](../joint-coverage/README.md#L68) Product allocation · Partial

- [ ] **N04.1** Represent base, each cross product, residual-residual and higher terms independently.
- [ ] **N04.2** Price omission error and physical work per product.
- [ ] **N04.3** Carry selected active pairs into transducer products and recovery laws.
- [ ] **N04.4** Match the product list to emitted passes including radix windows and padding.

### [N05](../joint-coverage/README.md#L69) Encoded chains · Partial

- [ ] **N05.1** Retain scales, signs, bases, residue and correction planes across compatible consumers.
- [ ] **N05.2** Preserve accumulators through reductions and recurrent updates.
- [ ] **N05.3** Materialize an explicit conversion at each algebraically incompatible boundary.
- [ ] **N05.4** Compare unpinned chains against decoded chains at matched error and length.

### [N06](../joint-coverage/README.md#L70) Online waterfilling · Gap

- [ ] **N06.1** Derive online choices from the graph allocation and live input statistics.
- [ ] **N06.2** Bind the policy in ordinary dispatch on Metal and CUDA.
- [ ] **N06.3** Report realized block assignments, achieved distortion and infeasibility.
- [ ] **N06.4** Feed changed distributions back into allocation and reconcile table residency.

### [N07](../joint-coverage/README.md#L71) Physical rate · Partial

- [ ] **N07.1** Reconcile logical bits with payloads, alignment, tails and padding.
- [ ] **N07.2** Charge permutation, scale, index and offset tables.
- [ ] **N07.3** Count shared, transformed and coexisting packs by lifetime.
- [ ] **N07.4** Separate resident bytes, peak workspace and traffic in objective and reports.

### [N08](../joint-coverage/README.md#L72) Wide exponents · Partial

- [ ] **N08.1** Represent exponent support independently of significand precision per tile.
- [ ] **N08.2** Lower addition, contraction, reduction and renormalization on scaled tiles.
- [ ] **N08.3** Preserve tiny values through comparisons, conversions and state transitions.
- [ ] **N08.4** Demonstrate FP256-equivalent exponent range with measured bounded work on both targets.

### [N09](../joint-coverage/README.md#L73) CRT recovery · Evidence

- [ ] **N09.1** Reconcile full and smaller legal peaks including the 46 dB Q239 case.
- [ ] **N09.2** Prove range for signed and unsigned corrections and each accumulation window.
- [ ] **N09.3** Check single-word and multiword Garner at modulus and degree boundaries.
- [ ] **N09.4** Reconcile active coefficients, packed bytes and integer work on both targets.

### [N10](../joint-coverage/README.md#L74) Coefficient support · Gap

- [ ] **N10.1** Select support independently per operand, tile and subgraph.
- [ ] **N10.2** Propagate support changes through persistent state and reuse.
- [ ] **N10.3** Lower degree changes with explicit coordinate maps.
- [ ] **N10.4** Compare scalar, partial and full specialization under shared resources.

### [N11](../joint-coverage/README.md#L75) Complex operations · Partial

- [ ] **N11.1** Cover contraction orientations and complex convolution signs.
- [ ] **N11.2** Lower pointwise nonlinearities with explicit complex semantics.
- [ ] **N11.3** Propagate complex reductions and adjoints.
- [ ] **N11.4** Preserve the real-only collapse without a caller shim.

### [N12](../joint-coverage/README.md#L76) Device support selection · Gap

- [ ] **N12.1** Schedule support detection before precision loss.
- [ ] **N12.2** Eliminate mandatory host synchronization where device selection is feasible.
- [ ] **N12.3** Charge scans, coordinate copies, synchronization and simultaneous cached variants.
- [ ] **N12.4** Check signed zero and tiny imaginary perturbations across repeated execution.

### [N13](../joint-coverage/README.md#L77) Jacobian observable · Research

- [ ] **N13.1** Expose the step, perturbation direction and derivative readout to allocation.
- [ ] **N13.2** Preserve the imaginary or tangent coordinate as the step shrinks.
- [ ] **N13.3** Identify analytic continuations and nonanalytic operations separately.
- [ ] **N13.4** Measure complex-step, dual, VJP and real differences on matched derivatives.

### [N14](../joint-coverage/README.md#L78) Continuous approximation · Research

- [ ] **N14.1** Refine grid spacing and quadrature independently of digit precision.
- [ ] **N14.2** Refine ring degree, perturbation and accumulation width independently.
- [ ] **N14.3** Separate discretization, conditioning, quantization and truncation errors.
- [ ] **N14.4** Measure drift over iteration counts and detect shared coordinate loss.

## Distributed execution and paging

### [D01](../joint-coverage/README.md#L84) Schedule feedback · Gap

- [ ] **D01.1** Expose compute, page, queue, link and synchronization costs before selection.
- [ ] **D01.2** Use exact overlap and critical-path feedback to reprice alternatives.
- [ ] **D01.3** Reconcile final schedule and page plan with the selected graph allocation.

### [D02](../joint-coverage/README.md#L85) Memory constraints · Partial

- [ ] **D02.1** Account for mutable state, sidebands, shared packs, checkpoints and transport generations together.
- [ ] **D02.2** Compare rematerialization and smaller splits with changed placement and representation.
- [ ] **D02.3** Verify residency and peak liveness after packing and again after transport allocation.

### [D03](../joint-coverage/README.md#L86) Producer consistency · Risk

- [ ] **D03.1** Bind tile, scratch, fused epilogue, timing and certificate as one witness.
- [ ] **D03.2** Include inserted seams in the joint choice.
- [ ] **D03.3** Prevent later collective selection from invalidating the selected producer.

### [D04](../joint-coverage/README.md#L87) Split reductions · Partial

- [ ] **D04.1** Pass both stage programs, accumulator law and plan identity through lowering.
- [ ] **D04.2** Separate explicit replanning APIs from ordinary emission.
- [ ] **D04.3** Trace production and comparison entry points for hidden plan selection.
- [ ] **D04.4** Verify the emitted stages and final rounding on both terminals.

### [D05](../joint-coverage/README.md#L88) K ownership · Gap

- [ ] **D05.1** Choose disjoint rank columns before producer selection.
- [ ] **D05.2** Bind permuted source columns to rank-local activation gathers and weight slices.
- [ ] **D05.3** Emit local products only over assigned support.
- [ ] **D05.4** Verify exact coverage including a rank crossing the 8192-column example’s stratum boundary.

### [D06](../joint-coverage/README.md#L89) Subgroup execution · Gap

- [ ] **D06.1** Lower reductions inside singleton and uneven subgroups.
- [ ] **D06.2** Merge subgroup partials across leaders using compatible representations.
- [ ] **D06.3** Distribute complete results to every required consumer.
- [ ] **D06.4** Verify contributor multiplicity and final visibility on every rank.

### [D07](../joint-coverage/README.md#L90) Routing · Partial

- [ ] **D07.1** Explore placements beyond contiguous cuts of one ring.
- [ ] **D07.2** Derive routing from link capacities, structural startup bounds, queue occupancy and contention.
- [ ] **D07.3** Charge relay, merge and return traffic for each feasible placement.
- [ ] **D07.4** Preserve independent K, M and output ownership.

### [D08](../joint-coverage/README.md#L91) Reduction numerics · Research

- [ ] **D08.1** Jointly vary tree, fan-in, wire format and re-encoding frequency.
- [ ] **D08.2** Select accumulator width and order under the readout error bound.
- [ ] **D08.3** Measure accumulated error and tail latency under different topologies.

### [D09](../joint-coverage/README.md#L92) Tile scheduling · Evidence

- [ ] **D09.1** Exercise multidimensional quotient traversal and cache-bounded outer fission.
- [ ] **D09.2** Verify CTA swizzles and nonuniform row and column strips.
- [ ] **D09.3** Check edge group counts, publication fences and doorbells.
- [ ] **D09.4** Observe independent producer pacing and multiple streams on both targets.

### [D10](../joint-coverage/README.md#L93) Page lifetimes · Evidence

- [ ] **D10.1** Match actual buffer roles and offsets to scheduled liveness.
- [ ] **D10.2** Verify peer, relay, DMA and generation intervals under overlap.
- [ ] **D10.3** Check retirement before reuse during rematerialization and repeated stateful calls.

### [D11](../joint-coverage/README.md#L94) Directional paging · Evidence

- [ ] **D11.1** Reconcile NHI and DART directional extent ownership and deduplication.
- [ ] **D11.2** Verify on-demand UMA allocation and pool expansion on installed systems.
- [ ] **D11.3** Record deployment coverage, remaining gaps and independent review under checklist 06.

### [D12](../joint-coverage/README.md#L95) Host overhead · Evidence

- [ ] **D12.1** Measure steady-state submission, readiness, publication and relay work.
- [ ] **D12.2** Separate support decisions, retries and host copies from device time.
- [ ] **D12.3** Verify replay across concurrent mixed collectives and persistent execution.

### [D13](../joint-coverage/README.md#L96) Collective arithmetic · Evidence

- [ ] **D13.1** Trace narrow combine, scaling and average intermediates by source dtype.
- [ ] **D13.2** Distinguish explicit Float64 input cases from widened narrow arithmetic.
- [ ] **D13.3** Record live TB5 results and R4 and R5 review evidence.

## Terminal lowering

### [B01](../joint-coverage/README.md#L102) Micro-IR · Partial

- [ ] **B01.1** Lower scale reductions crossing micro-tile boundaries.
- [ ] **B01.2** Supply per-stratum base scales to residual radix encoders.
- [ ] **B01.3** Reconcile every micro-op with a terminal implementation or a concrete algebraic constraint.

### [B02](../joint-coverage/README.md#L103) AIR codec visitor · Partial

- [ ] **B02.1** Cover dequantization atoms and global scale modes.
- [ ] **B02.2** Prove scale and range for integer transforms and their inverses.
- [ ] **B02.3** Implement supported transform families and non-additive combination laws.

### [B03](../joint-coverage/README.md#L104) Apple specializations · Partial

- [ ] **B03.1** Expose split-K choices for codebook operations.
- [ ] **B03.2** Cover two-contract streams with KV codecs, indirect programs and dual views.
- [ ] **B03.3** Report alternate engines and the conversion path that actually executed.

### [B04](../joint-coverage/README.md#L105) AIR operators · Partial

- [ ] **B04.1** Lower general combine laws in both split stages.
- [ ] **B04.2** Cover indirect domains, expert grouping and scans.
- [ ] **B04.3** Check arbitrary tails with staged activation and fused epilogues.

### [B05](../joint-coverage/README.md#L106) Buffer ABI · Evidence

- [ ] **B05.1** Account for independently transformed inputs and publication buffers.
- [ ] **B05.2** Verify the packed activation image and weight-offset table across the 31-binding limit.
- [ ] **B05.3** Compare four, eight and longer mixtures including physical residency and CUDA bindings.

### [B06](../joint-coverage/README.md#L107) SM120 mixed formats · Partial

- [ ] **B06.1** Allow heterogeneous row and column pack factors across strata.
- [ ] **B06.2** Lower mixtures of packed and ordinary strata in one program.
- [ ] **B06.3** Cover native float matrix orientations and irregular K with explicit capability constraints.

### [B07](../joint-coverage/README.md#L108) SM120 failures · Evidence

- [X] **B07.1** Reproduce the recorded residual NVRTC failures and resolve each undefined identifier.
- [X] **B07.2** Reconcile the 116736-byte shared-memory request with per-device launch capacity.
- [X] **B07.3** Record corrected compile, launch, readout and budget for each affected host and shape.

### [B08](../joint-coverage/README.md#L109) Binding parity · Evidence

- [ ] **B08.1** Compare pointer roles, active lanes, strides, scales and stream lengths.
- [ ] **B08.2** Exercise simultaneous state, scratch aliases and indirect dispatch after role changes.
- [ ] **B08.3** Check logical output parity across Metal, SM120 and auxiliary engines.

### [B09](../joint-coverage/README.md#L110) Matrix efficiency · Research

- [ ] **B09.1** Count compound NVFP4, INT8, sub-byte, CRT and correction products separately.
- [ ] **B09.2** Include padding, carry, extraction and conversion instructions.
- [ ] **B09.3** Compare physical utilization, useful throughput, residency and distortion on matched shapes.

## Compilation and measurement

### [C01](../joint-coverage/README.md#L116) Distributed compilation · Gap

- [ ] **C01.1** Route ordinary compiler work to eligible CPU, GPU, die and mesh workers.
- [ ] **C01.2** Shard calibration, dominance, synthesis and emission where profitable.
- [ ] **C01.3** Measure work per participant, coordination, critical path and actual speedup.

### [C02](../joint-coverage/README.md#L117) Compiler data structures · Partial

- [ ] **C02.1** Represent repeated calibration and graph decisions in reusable contiguous buffers.
- [ ] **C02.2** Measure allocation, object construction and destruction in hot loops.
- [ ] **C02.3** Preserve associative folds and typed backpointers across parallel partitions.
- [ ] **C02.4** Compare resident replay with rebuilt cost arrays and masks.

### [C03](../joint-coverage/README.md#L118) Warm reuse · Partial

- [ ] **C03.1** Measure identical graph and equivalent fresh graph separately.
- [ ] **C03.2** Trace dynamic key misses and changed operand or budget invalidation.
- [ ] **C03.3** Separate cached plans, code, pipelines, packed operands and device pages.
- [ ] **C03.4** Compare bytes copied and wall time with restoring exact resident state.

### [C04](../joint-coverage/README.md#L119) Resource bounds · Partial

- [ ] **C04.1** Measure host, wired, mapped, device and temporary storage peaks separately.
- [ ] **C04.2** Bound retained panels and cross tables under simultaneous workloads.
- [ ] **C04.3** Check eviction, backing-file growth and repeated calibration lifetime.
- [ ] **C04.4** Account for the historical Studio worker’s 79,454,601,216-byte logical file without treating it as RAM.

### [C05](../joint-coverage/README.md#L120) Compile latency · Evidence

- [ ] **C05.1** Time capture, calibration, synthesis, allocation, emission, toolchain and packing separately.
- [ ] **C05.2** Compare cold and warm end-to-end latency to one matched forward pass.
- [ ] **C05.3** Reconcile the 129 µs frontier query and the 62.877 s flat solve with their actual scopes.
- [ ] **C05.4** Report distribution and tail behavior by shape and device.

### [C06](../joint-coverage/README.md#L121) Resource placement · Evidence

- [ ] **C06.1** Bind actual shared cache, local SRAM and queue capacity to compute units.
- [ ] **C06.2** Derive cross-die and link costs from declared hardware and traffic, then compare independently.
- [ ] **C06.3** Compare modeled occupancy and traffic with concurrent physical work.

### [C07](../joint-coverage/README.md#L122) Fair comparisons · Partial

- [ ] **C07.1** Run constrained and automatic allocations through the same annotated graph.
- [ ] **C07.2** Separate fixed and free interiors, replay and emitted execution.
- [ ] **C07.3** Preserve mathematical inputs, observable, error contract and distribution across variants.

### [C08](../joint-coverage/README.md#L123) Numerical evidence · Evidence

- [ ] **C08.1** Cover independent refinement for each operator and layout.
- [ ] **C08.2** Record adjacent refinement changes, reversals and missing coordinates.
- [ ] **C08.3** Distinguish unknown error, budget failure, execution failure and a validated pass.

### [C09](../joint-coverage/README.md#L124) Progress and interruption · Gap

[Independent review of completed records and scheduling](../joint-coverage/capability-evidence.md#progress-review)

- [X] **C09.1** Persist each host and program outcome as it completes.
- [X] **C09.2** Preserve partial coverage during slow workers and controller interruption.
- [X] **C09.3** Start independent distributed measurements when their prerequisites are ready.
- [ ] **C09.4** Reconcile partial records, retries and final ledger entries without double counting.

### [C10](../joint-coverage/README.md#L125) TP coverage · Evidence

- [ ] **C10.1** Report requested, eligible, selected and realized participants for each operation.
- [ ] **C10.2** Explain every shrink and distinguish intentional selection from missing launch support.
- [ ] **C10.3** Reproduce full-width linear operations separately from relay and variable collectives.

### [C11](../joint-coverage/README.md#L126) Independent review · Evidence

- [ ] **C11.1** Reconcile all historical entries with current scope and source ownership.
- [ ] **C11.2** Link each pending review to its implementation and measurement evidence.
- [ ] **C11.3** Record independent decisions and outstanding objections without self-signoff.

### [C12](../joint-coverage/README.md#L127) Simultaneous claims · Evidence

- [ ] **C12.1** Compare flat, heavy, small, cube, checkpoint, complex, backward and unseen cases.
- [ ] **C12.2** Measure the same point for accuracy, storage, throughput and elapsed time.
- [ ] **C12.3** Retain slower points, failed budgets and variance in comparisons.
- [ ] **C12.4** Report the best all-INT8 result at 1.5 matrix products against the requested 54 dB.

## Interpretability

### [A01](../joint-coverage/README.md#L135) Information mixing · Research

- [ ] **A01.1** Capture sparse reads, writes and erasures with source identity.
- [ ] **A01.2** Trace QK, VO, residual and feed-forward relationships across layers.

### [A02](../joint-coverage/README.md#L136) Paged capture · Research

- [ ] **A02.1** Share and vary prefixes across rollouts.
- [ ] **A02.2** Measure live page occupancy and traffic by sequence length, width and sample count.

### [A03](../joint-coverage/README.md#L137) Covariance · Research

- [ ] **A03.1** Specify cross-sequence quantities, uncertainty and comparison sets.
- [ ] **A03.2** Measure retained information and validate work and space scaling independently.

### [A04](../joint-coverage/README.md#L138) Intervention · Research

- [ ] **A04.1** Compare observation, intervention and counterfactual rollouts on the same readout.
- [ ] **A04.2** Separate direct effects, shared causes and uncertainty.

### [A05](../joint-coverage/README.md#L139) Interpretability comparisons · Research

- [ ] **A05.1** Compare steering, feature dictionaries, lenses and adapters under matched interventions.
- [ ] **A05.2** Quantify distortion and information retained by each sparse summary.

## Compression and utilization

### [Z1](13-true-compression-dead-zero-and-native-mma-flops.md#L17) Measurement denominators · Pending review

- [ ] **Z1.1** Reconcile resident weight bits per logical weight with encoded activation, host I/O, output and graph rates.
- [ ] **Z1.2** Report useful FLOPs against native peak separately from physical MMA utilization and legacy BF16 ratios.
- [ ] **Z1.3** Verify the new domain identity and retain incomparable historical measurements separately.
- [ ] **Z1.4** Preserve dead K, dead N, near-dead and outlier inputs as distinct comparison cases.

### [Z2](13-true-compression-dead-zero-and-native-mma-flops.md#L21) Zero support · Pending review

- [ ] **Z2.1** Measure exact-zero and negligible K support with the omitted signal charged to distortion.
- [ ] **Z2.2** Verify zero payload, activation work and matrix products for omitted strata.
- [ ] **Z2.3** Verify dead N row mapping, reduced grids and epilogue fill including all-zero outputs.
- [ ] **Z2.4** Cover 30%, 50% and 70% dead K, half dead N and 1e-5 near-dead energy with 5% outliers.
- [ ] **Z2.5** Retain 192-position permuted support and validate the 64 live positions.
- [ ] **Z2.6** Reconcile initial M5 Max evidence with other targets and independent review.

### [Z3](13-true-compression-dead-zero-and-native-mma-flops.md#L26) Low-bit bulk and exceptions · Open

- [ ] **Z3.1** Expose standalone INT2 and INT4 at block widths 64, 128 and 512.
- [ ] **Z3.2** Expose LUT2, LUT4_16, RVQ2_2b and RVQ2_4b.
- [ ] **Z3.3** Price sparse top-k separation with low-bit bulk including index payload.
- [ ] **Z3.4** Prove carry-free 1×2, 2×2 and 2×3 packs at the selected window.
- [ ] **Z3.5** Compose zero, sub-byte and high-precision outlier strata in one calibrated program.
- [ ] **Z3.6** Check the 2–5.5 resident weight bpe and 54 dB target on heavy, dead and real Gemma and DeepSeek weights.

### [Z4](13-true-compression-dead-zero-and-native-mma-flops.md#L30) Hardware efficiency · Open

- [ ] **Z4.1** Measure activation encoding and contraction separately on M5 Ultra.
- [ ] **Z4.2** Price FP16 block-128 barriers and spills from instructions, dependencies and storage limits.
- [ ] **Z4.3** Compare BK, tile geometry, activation fusion, scale amortization and zero skipping jointly.
- [ ] **Z4.4** Track dense utilization against 54.6% of native peak and sparse useful throughput against 210 TF/s.
- [ ] **Z4.5** Compare flat automatic 54 dB execution with BF16 at the same shape.
- [ ] **Z4.6** Record live five-node comparison and independent Z, B, R and F review outcomes.
