# 16. Tile-to-tile operation coverage

This is the first implementation priority for [joint compiler closure](14-joint-compiler-closure.md) and [the scheduled tile IR](15-shared-tile-trunk-and-z1234-closure.md). The scope is every composition of tiles that can be expressed in the shared IR. A terminal can realize an operation as a sequence of primitives. Any representation changes in that sequence belong in the allocation problem.

All rows are open. Each row concerns the entire path from source semantics through allocation, storage and execution. Existing individual kernels cover parts of these rows. Follow the independent review rules in AGENTS.md.

## First failure to resolve

On M5 Max, ordinary exported pointwise graphs with a 2 by 64 complex128 input x = 1 + i·2⁻²⁰⁰ and an explicit max_rel_rmse of 0.01 selected BF16 carriers. The following observations came from the compiled Metal programs.

| Expression | Imaginary output | Consequence |
| --- | ---: | --- |
| x × x | 1.2446 × 10⁻⁶⁰ | The scaled product retained the cross term. |
| x × x + 1 | 0 | Adding a real constant changed the encoding of x. |
| exp(x) | 0 | The derivative signal vanished. |
| tanh(x) | 0 | The derivative signal vanished. |

The real addition must leave the imaginary coordinate unchanged. At this scale a zero imaginary coordinate can satisfy a whole-value relative RMSE bound while losing the entire complex-step observable. Record the output functional and its budget explicitly. For step h, the derivative error attributable to coding is |Im(δy)| / |h|. Approximation of the derivative by a finite step has a separate error.

[phase_ports and ProductLayout.build](../../compiler/mesh_compiler/phase_codec.py) choose a layout for the graph. The real constant has degree zero and the square has degree two. Their sum has no single multidegree. ProductLayout falls away, and the ordinary port converts the original coordinates to a finite carrier before multiplication. The same dependency applies when one unrelated consumer makes an otherwise separable graph ineligible. Keep these observations out of compiler costs.

## P0. Shared representation and composition

- [ ] **C01** Carry logical domain, observable, live phase support, precision, units, basis, gauge, tile index map and error source identity on each operand and result. Keep these annotations through rewrites, fusion, splitting, replay and adjoints.
- [ ] **C02** Replace graph-wide layout selection with edge and tile alternatives. Preserve distinct source exponents, constant terms and different polynomial degrees through addition. Handle fan-out, partial sharing, repeated operands, joins and multiple results.
- [ ] **C03** Unify the two representation domains. [BinaryTable](../../compiler/mesh_compiler/binary_tiles.py) solves aligned left-associated products of BinaryFormat and PhaseRadix. [The graph allocator](../../compiler/mesh_compiler/graph_lowering_dp.py) uses PhysicalEdgeRepr and CodecExpr. Carry product choices, intermediate formats, units, stage costs and compatible continuations through the graph frontier.
- [ ] **C04** Generalize signed phase products to sums of products. Align units, accumulate signed coefficients and carries, account for cancellation, and retain residuals for later consumers. Include exact zero, sparse phase support, wide exponents and unequal block lengths.
- [ ] **C05** Price a direct operation, a transformed operation, and explicit conversions wherever algebraically valid. Preserve the downstream interface during dominance elimination. Include live storage, padded page bytes, temporaries, reductions and synchronization. Charge shared work and correlated errors once per actual event.
- [ ] **C06** Generate online allocation tables over declared source and destination codecs. ActivationTable currently selects one-phase BinaryFormat candidates using binary32 span buckets and takes CPU float32 input. Carry device-resident scale, support, outlier and range statistics through selection, packing and the next consumer.
- [ ] **C07** Make the degree, precision, transform and page spans independent. ProductLayout currently uses one 64-coefficient group. Schedule cross-group, cross-page and cross-node products without silently losing scale information. Derive capacity and exchange widths from the selected hardware and codec layout.
- [ ] **C08** Bind typed pages to every scheduled input and output before pricing. [PageMap](../../compiler/mesh_compiler/tile_monoid_ir.py) currently covers PointwiseOp and FrameCastOp. Follow the actual producer layout through conversions, branches, aliasing, rematerialization and final readout.
- [ ] **C09** Account for the requested observable through the whole composition. Include quantization, residuals, cross terms, accumulation, root transforms, interpolation, nonlinear amplification, branch distance, reductions and readout. Near cancellation use an absolute bound when no positive relative denominator is available.
- [ ] **C10** Carry a compiled binding and readout program through replay. [PhaseExecution](../../compiler/mesh_compiler/phase_execution.py) and PhaseReadout still use Torch and host control. Include source scales, immutable weights, mutable inputs and outstanding launches in lifetime and placement decisions.

## P0. Every family in the TileOp union

The inventory follows [algebra.py](../../compiler/mesh_compiler/algebra.py). The ordinary phase specialization in _phase_graph currently handles PointwiseOp and ContractOp with trans_a false and trans_b true. Pointwise products, contractions and the other six families all need the same composition rules.

- [ ] **PointwiseOp** Mixed real and phase operands, broadcasts, constants, products, nonlinear compositions, fused expressions, derivatives, packed tails and distinct output domains. Use the scalar inventory below.
- [ ] **ContractOp** All transpose pairs, conjugation and adjoints, activation pairs, parameters, batched, dual, grouped and publishing contractions. Include split K, mixed-scale dot products, carry windows, outlier cross products and epilogues.
- [ ] **Stream2COp** Both contractions, indexed or paged KV, masks, phase-aware score formation, explicit real normalization semantics, weighted values and split partial-state merges.
- [ ] **RowFoldOp** Lift, identity, combine, finalize and post-expression over encoded state. Cover sum, product, extrema, RMS, Welford, online log-sum-exp, online softmax, Gumbel max, affine weights and backward paths.
- [ ] **ScanOp** Scalar, diagonal and matrix gains, affine and matrix composition, interval and single-step carry, forward and reverse order, shared prefixes, recurrent residuals and inter-rank joins.
- [ ] **FrameCastOp** Basis and gauge changes, forward and inverse RoPE, rescaling, reblocking, phase embedding and projection. PageMap currently substitutes an identity pointwise expression for casts. Establish which transforms the bound codecs perform and explicitly schedule the rest.
- [ ] **IndexMapOp** Preserve tile-local scales and payload ownership through transpose, concat, slice, shifts, padding, broadcast, reshape, view, embedding, gathers, scatter, scatter-add and graph outputs. Include the AdamW, Muon NS and top-k CE backward members of IndexMapKind.
- [ ] **TransferOp** Preserve representation across P2P, broadcast, gather, all-to-all, dispatch/combine, local slices, transcodes, cut exchange, reductions, reduce-scatter, distributed folds and scans. Bind fused normalization, split state, ordering and adjoint routes.

For each family cover producer to consumer transitions, including self-composition. Eight families give 64 ordered family pairs before variants. Record the typed domain and codomain needed for a pair, including any required change of representation. A pair that cannot compose directly needs an explicit legal route or a precise account of which mathematical operand is missing.

## Scalar and numerical closure

- [ ] **S01** Carry the 11 unary and five binary laws already present in [phase_algebra.py](../../compiler/mesh_compiler/phase_algebra.py) through range-aware execution. These are neg, reciprocal, exp, exp2, log, log2, sqrt, rsqrt, sigmoid, tanh, SiLU, add, sub, mul, div and pow. Cover positive and negative integer powers, general powers, branch cuts, poles and zero denominators in every active factor.
- [ ] **S02** Complete the three other declared unary operations. Absolute value needs a real result domain. GELU needs an explicit function or approximation. ReLU needs a declared order or projection.
- [ ] **S03** Complete binary min and max and ScalarSelect with all six comparisons. Specify the predicate domain, tie handling, output embedding and derivative convention. A total compiler can preserve a user-specified order without inventing a canonical order on complex numbers.
- [ ] **S04** Keep the complex-step perturbation and its scale through non-polynomial chains. Distinguish holomorphic derivatives from real-linear derivatives, conjugation and non-differentiable points. Carry Jacobian or directional sensitivity and a remainder bound where required.
- [ ] **S05** Remove ordinary scalar epsilon substitutions, saturation and range clamps from paths whose mathematical law does not include them. Price the selected approximation and range reduction. Include finite-coordinate overflow, underflow and cancellation in the witness.

## Codec and terminal closure

- [ ] **R01** Cover all 13 [CodecExpr constructors](../../compiler/mesh_compiler/codec_algebra.py) recursively. Include CodecAtom and its 14 kinds, StreamLutCode, LogRangeCode, MixedRadixPack, OzakiCrtCode, DiagonalGauge, OrthoWrap, SparseOutlierSplit, BlockSplitSum, SubspaceSplitSum, ResidualCode, RecurrentCarryCodec and KVCacheCodec. LogRangeCode has micro-IR handling and lacks a corresponding [codec_carrier](../../compiler/mesh_compiler/contract_ir.py) entry.
- [ ] **R02** Preserve operand asymmetry, digit limits derived from CRT capacity, radix carry windows, modulus products, sparse zero support and reconstruction error. Retain low-bit partial results across operations when the next law consumes them.
- [ ] **R03** Derive execution, side streams, byte extents and work from one schedule. Include LUTs, zero points, outlier indices, row and block scales, residual channels, permutations, DMA ordering and page tails. Include the pinned FP32 Apple contraction gap in [capability evidence](../joint-coverage/capability-evidence.md).
- [ ] **R04** Bind that schedule through [AIR](../../compiler/mesh_compiler/tile_air_lowering.py) and [CUDA](../../compiler/mesh_compiler/sm120_jit_codegen.py), including the standalone binary page commands now dispatched on CPU and Metal. Record source emission, device compilation, device execution and distributed execution separately.
- [ ] **R05** Preserve captured SourceCall and unbound source values through semantic expansion. The current compiled entry point stops on unresolved calls and non-phase SOURCE_DTYPE. Cover reusable FX subgraphs, custom operators and nested programs without assigning a fallback numerical type.
- [ ] **R06** Use the same closed annotations for cold compilation and resident replay. Price placement across actual compute pools, SRAM, page tables, DMA and links from capability units. Keep elapsed times and fleet evidence outside solver inputs.

## Completion evidence

For each item retain the source operation, input and output tile schemas, applicable algebra, alternatives seen by the allocator, selected schedule, actual terminal bindings and accountable error terms. Record hardware execution separately from mathematical justification. Cross-reference [the shared evidence](../joint-coverage/capability-evidence.md) and [the distributed tile checklist](01-distributed-tile-morphism-and-execution.md). No aggregate coverage percentage follows from counting enum names or successful kernel launches.
