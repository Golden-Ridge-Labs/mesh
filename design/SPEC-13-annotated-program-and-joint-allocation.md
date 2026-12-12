# SPEC-13    Annotated programs and joint allocation

Operator direction, 2026-12-11, transcribed from the conversation

> 'lowering (any) function expressible in pytorch to ptx/sass or AIR' through explicit annotation of an AST and explicit optimization of the annotated AST, with some number of joint solvers distinct from one another and distinct from lowering or parsing of programs

This is the compiler's scope. Current operator coverage is incomplete.
The source drawing is [page 8](../docs/prolegomena.txt). The motivating
numerical case is [page 9](../docs/prolegomena-page-9-sources.txt).
[The allocation audit](../docs/prolegomena-allocation.txt) documents
the schedule feedback lost during consolidation and the measured
consequences of choosing digit ranges independently.

## Coverage during development and comparison

The [joint coverage inventory](../docs/joint-coverage/README.md) records
the gaps found on 12 December 2026. Its scope includes every requested
feature, including those discovered after the snapshot. No development,
measurement or comparison path gets an exemption from joint allocation.

A comparison may constrain a codec, placement or schedule to isolate an
effect. Express that constraint on the same annotated program and record
what it fixes. Run the unconstrained problem with the same source,
inputs, observable and resource contract to establish automatic discovery.
A standalone kernel measurement establishes only the behavior it exercised.

Keep missing producers, lost annotations, unsupported compositions,
unrealized participants, fallback conversions, failed budgets and missing
measurements visible. A physical exclusion needs the violated constraint
and its operands. Keep the request open if no execution witness exists.
The selected witness must account for its actual dispatches, buffers,
corrections, conversion work, communication and numerical readout.

## Program and ownership

1. PyTorch capture produces an exported FX graph. The parser preserves
   the program, symbolic constraints, state, aliasing and effect order.
   Shared values remain shared. The graph is the term DAG for the drawn
   AST. Turning it into a tree would duplicate producers.
2. Elaboration annotates terms and edges with algebra, shapes, contraction
   and reduction domains, basis, gauge, numerical support, derivatives,
   data movement, page-table requirements and legal representations.
   Constraints supplied by the caller remain distinguishable from choices
   inferred by a solver. An explicit request for an encoding is a constraint.
   A source tensor's container alone cannot choose an internal bitrate.
3. Joint solvers consume these annotations and capability data. The
   representation solver owns rates and error transport. The tile and
   placement solvers own feasible machine images, layouts and resources.
   The scheduler owns lifetimes, overlap and critical-path marginal costs.
   Exchange feasible plans and prices until the selected representation
   and schedule describe the same execution. Preserve the selected plan,
   alternative costs, constraints and numerical evidence in the IR.
4. Lowering consumes that solved program. AIR and PTX/SASS paths realize
   the chosen operations, communication, precision and packing. Emission
   cannot change a digit range, rerun a tile search or substitute an
   encoding. An unsupported plan is evidence about the upstream feasible
   set. Return that evidence to planning.
5. Attribute measured bytes, error, elapsed time and integer work to the
   actual execution in an external report. Keep verification distinct
   from candidate generation.

### Direction of evidence · 2026-12-12

> empirical recordings of runtimes can never be used inside of a solver or compiler for any reason

The compiler may derive a duration from the program and its declared
capabilities. For example, a payload of B bytes on a link of capacity R
bits per second has a serialization lower bound of 8B/R seconds.
The units on the result alone cannot establish its provenance. Converting
a past elapsed time to cycles, effective bandwidth, a multiplier or a
static profile still carries that measurement into the solve.

Keep physical dimensions, supported instructions, link topology, negotiated
bit rates, outstanding bytes and resource limits. Compute distortion from
the current operands and the algebra of the candidate. Reprice a changed
schedule from its dependencies and resources. Neither a successful run nor
a failed run supplies a time, preference, candidate exclusion, weight,
cache key, tie break or stopping criterion to a later compilation. This
applies within one invocation and across invocations. Replaying a solved
artifact needs its program and capability identity, never its timings.

A report may compare the prediction with observations, including adverse
ones. Investigate discrepancies by tracing omitted work, ownership,
dependencies and constraints. Do not fit the compiler to the report.
See [the evidence record](../docs/joint-coverage/capability-evidence.md).

Current source landmarks are fx_lower.lift_fx_to_mesh_ir,
numerics_ir.MeshIRGraph, graph_lowering_dp.solve_graph_lowering_plan,
compile_to_solved_tile_graph, solver_dispatch.lower_solved_tile_graph,
CompiledMetalSolvedGraph and CompiledSM120MeshGraph. These are landmarks
for recovery. Their existence alone does not establish the boundaries.

## Shared numerical contract

Use one mathematical feasible set across backends. Capability annotations
can remove physically impossible plans with an explicit reason. A kernel,
shape, device name or benchmark cannot supply a private cost objective.
Given an identical block, ring, support and machine range, all consumers
must agree on the representable digit limits and physical storage.

For target S dB on a nonzero signal the normalized squared error budget
is 10^(−S/10). Optimize the requested resource subject to that budget,
memory, legal schedules and any independent KL constraint. Local budgets
and Lagrange prices are tools for exploration. Retain discrete choices
that a convex relaxation cannot realize. A failed final certificate
requires either another feasible allocation or a precise account of the
remaining search gap. Candidate exhaustion alone proves no global bound.

The same rule applies to whole functions, dynamic blocks, individual
contractions and collective edges. Carry the readout and covariance
needed to compose residuals. Count a conversion once when already
included in a measured joint error. For derivative observables preserve
the scale of the derivative coordinate throughout the program.

## Sources and recovery

This extends [SPEC-01](SPEC-01-factored-algebraic-ir-and-parsing.md),
[SPEC-02](SPEC-02-lp-dp-solvers-and-unified-ad.md),
[the schedule fixed point](SPEC-total-closure-extensive-magnitudes.md)
and [SPEC-11](SPEC-11-solver-drop-and-lowering-purity.md).
Track work and evidence in [checklist 10](../docs/checklists/10-annotated-program-and-joint-allocation.md).

## FX source and coefficient support

Capture comes before physical typing. Preserve a PyTorch operation even
when no target currently implements it. Keep a source reference for
every expansion, including calls that become multiple operations. A
missing rule belongs in the physical lowering diagnostics. A source
call never authorizes treating an unknown operation as a copy.

The source entry point is `capture_fx_program` in `fx_lower.py`. Its
`module()` exposes source replay. For an exported program, `decompose`
takes PyTorch decomposition rules and returns a new capture. The original
remains available. For example, a Python expression can supply a missing
operation in terms of ones the compiler already understands.

```python
source = capture_fx_program(exported)
expanded = source.decompose({torch.ops.aten.neg.default: lambda x: x * -1.0})
ir, nodes = lift_fx_to_mesh_ir(expanded)
solved = compile_to_solved_tile_graph(ir, node)
```

A logical complex value has a component dtype, a logical shape and
coefficient support. Within the ring with relation X^C = −1, encode
the real part at 0 and the imaginary part at C/2. Linear maps can be
applied coefficientwise. A product needs convolution with the sign
from that relation. In particular a complex product cannot reuse
coefficientwise scalar multiplication.

The current compiler builds two physical programs for supported complex
graphs. It expands shapes and broadcast strides before solving. At a
specified error budget, unpinned phase contractions get candidates
from the shared CRT generator with the appropriate number of terms in
each coefficient. Explicit codec constraints remain visible. Each
program owns its weight streams, tile choices, arena and seams.

The executors inspect fixed weights when packing and check dynamic
input support on every eligible call. The scan precedes narrowing so
an input below BF16 resolution still selects the complex program.
Both signs of zero are scalar. CUDA currently synchronizes the support
word with the host. Metal checks host input storage. Only the used
executor is instantiated initially. The alternative is retained after
first use. Account for both allocations when caching them.

This implementation specializes the whole supported graph. Independent
subgraphs, per-block support, changes in ring degree, persistent state
that changes support and device-only selection remain open. So do
charging both variants against a shared residency budget and pricing
the scans and coordinate copies. See [measurements](../docs/prolegomena-allocation.txt)
section 6 for the scope of the agreement observations.
