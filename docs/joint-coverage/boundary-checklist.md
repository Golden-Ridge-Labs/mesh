# Diagnostic sites

[Joint compiler closure](../checklists/14-joint-compiler-closure.md) · [Audit](README.md) · 251 records

For each site, locate the owner in current source and record the triggering input, stage and affected alternatives. Resolve a reachable omission through the common pipeline. For a necessary invariant, show why it holds and how valid alternatives continue. For removed or unreachable sites, cite the replacement or proof. A diagnostic alone does not establish a bug.

IDs follow the archived TSV order. Each box tracks reconciliation in the joint compiler. Apply the review rules in checklist 14 and append IDs without renumbering.

## Local evidence for review

These findings apply to the named diagnostic only. A correct ABI check cannot establish complete compiler coverage.

- **BND007**. In [from_samples](../../bin/mesh_pareto_stats.py#L161), the mean uses the first sample or divides a sum by the count. Both need a nonempty sequence. A single sample takes the separate covariance branch. Failure accounting belongs to C08. A placeholder sample cannot establish performance.
- **BND012–015**. Python booleans alias integer keys 0 and 1. The wire row calculator handles RAW_U8, BF16, HAD8 and HAD6_PK after excluding booleans. See BND008 for the separate general codec issue. [RoPE codes and aliases](../../compiler/mesh_compiler/abi_schema.py#L719) cover proportional Neox, contiguous Neox and interleaved. [Normalization](../../compiler/mesh_compiler/abi_schema.py#L767) accepts None, each valid integer and each normalized alias. [Geometry](../../compiler/mesh_compiler/abi_schema.py#L820) indexes the forward table by this canonical result. Unknown codes have no corresponding geometry under that ABI.
- **BND055**. [Solved extents](../../compiler/mesh_compiler/air_stratum_gemm.py#L220) now require only a known M at this check. [Accumulator selection](../../compiler/mesh_compiler/air_stratum_gemm.py#L138) starts with three zero counts. Empty products give no exchanges, fail the three-product residual pattern and [select nonuniform initialization](../../compiler/mesh_compiler/air_stratum_gemm.py#L308). The [zeroing loop](../../compiler/mesh_compiler/air_stratum_gemm.py#L352) runs, [product emission](../../compiler/mesh_compiler/air_stratum_gemm.py#L771) iterates zero times and [publication](../../compiler/mesh_compiler/air_stratum_gemm.py#L847) remains. This resolves the old rejection at this site. Actual dead-lane efficiency belongs to Z2.
- **BND075**. For K integer indices, set equality to range(K) forces uniqueness. The [packer](../../compiler/mesh_compiler/codec_optimizer.py#L1267) treats an empty or identity permutation as contiguous and uses index selection for a reordered panel. The [transducer](../../compiler/mesh_compiler/codec_micro_ir.py#L4220) makes the same distinction and names the permutation stream. Losing or repeating an index breaks the inverse correspondence.
- **BND121**. This [source comment](../../compiler/mesh_compiler/fabric_flow_ir.py#L1670) cannot alter control flow. The enclosing solver builds W−1 reduce-scatter steps followed by W−1 gather steps. Runtime rank participation remains a separate D07 observation.
- **BND250–251**. The [launch contract](../../compiler/mesh_compiler/vreg_verifier.py#L56) compares a specified block tuple with the required tuple. Shared memory must reach the fixed minimum and the shape-dependent requirement when supplied. Equality passes both checks. The [graph builder](../../compiler/mesh_compiler/sm120_backend.py#L1587) passes dimensions and bytes before descriptor construction, and the [runtime](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L327) passes them before launch when a contract is present. Neither check proves device capacity, validates an absent contract or establishes recovery after a failed launch.

### Review record

BND007, BND012–015, BND055, BND075, BND121 and BND250–251 passed independent review by Codex parent on 2026-12-12 for 8abaa91f0 and 71181f35d. I checked the sample denominator, ABI mappings, product loop, permutation predicate, ring iteration count and launch contract against the evidence below. These ten entries concern the local checks and retired diagnostics. They do not certify a backend or a workload.

On 2026-12-12, `python3` with `csv.DictReader`, `ast.parse` and `ast.unparse` matched the 251 archived IDs to their owners and normalized diagnostics on main, including the comment and changed guard above. Rechecking at ff5825b0b found the subsequent BND115 change in 628457518 and 12 shifted line numbers, updated below. With `PYTHONPATH=compiler:bin /Users/mdot/vllm/.venv/bin/python`, direct calls yielded one trial for a singleton sample, the three canonical geometry names from all three codes and eight aliases, and 64, 128, 68 and 52 bytes for 64 columns of wire formats 0–3. Empty and reversed K permutations were preserved. Empty products yielded a BF16 owner, zero exchanges and no residual fusion. A launch specifying (128, 1, 1) and 128 bytes met that block contract and the maximum of 64 static bytes and 4 × 32 shape-dependent bytes.

## How to read the entries

The source pass on main at 6ef0ae853 found 249 matching Python diagnostics with the same enclosing owner and normalized AST, one rewritten condition and one comment. Archived IDs link to original text. Source links below locate the current check at inspection time. A predicate gives the local branch, subject to earlier returns and enclosing dispatch. A textual fallthrough describes the remaining cases. The reference after each category identifies shared work in checklist 14. Multiple sites can be reconciled by one change.

| Category | Sites | Question for review |
|---|---:|---|
| Handoff | 79 | Does the producer supply every required operand to the consumer? |
| Specialization | 72 | Can the solver preserve the operation through another legal geometry or representation? |
| Vocabulary | 67 | Do producers and visitors cover the same constructors? |
| Frame | 14 | Does the operation commute with the selected frame? |
| Invariant | 8 | Does the restriction follow from the stated contract? |
| Feasibility | 5 | Did the solver exhaust the joint alternatives? |
| Comparison | 4 | Did this measurement actually exercise the request? |
| Retired | 2 | Has the rejection disappeared or was the hit only text? |

## bin/mesh-pareto-certify.py (1)

- [ ] [BND001](boundaries.tsv#L2) [L970](../../bin/mesh-pareto-certify.py#L970) `_build_ir` · Comparison · C07
  - No topology builder matched. Build every topology from the common graph domain and retain unsupported requests in the denominator.

## bin/mesh_pareto_dist.py (5)

- [ ] [BND002](boundaries.tsv#L3) [L167](../../bin/mesh_pareto_dist.py#L167) `_compile_metal_tp_shard` · Handoff · B08
  - `dispatch.pipeline is None or dispatch.indirect_buffer is not None or dispatch.const_bindings`. Carry indirect buffers and constant arguments into the distributed stage or schedule a stage with equivalent bindings.
- [ ] [BND003](boundaries.tsv#L4) [L236](../../bin/mesh_pareto_dist.py#L236) `run_metal_dist_worker` · Handoff · D06
  - `(mode == DistMode.VCOLL_ALLGATHERV) and (len(sh_rows) != ws or sum(sh_rows) <= 0)`. Derive gather and scatter counts from the same participating ranks, including uneven and empty local shards.
- [ ] [BND004](boundaries.tsv#L5) [L242](../../bin/mesh_pareto_dist.py#L242) `run_metal_dist_worker` · Handoff · D06
  - `(mode == DistMode.VCOLL_REDUCESCATTERV) and (len(sh_rows) != ws or sum(sh_rows) <= 0)`. Derive gather and scatter counts from the same participating ranks, including uneven and empty local shards.
- [ ] [BND005](boundaries.tsv#L6) [L433](../../bin/mesh_pareto_dist.py#L433) `run_metal_dist_worker` · Comparison · C10
  - `executor.active_transport != TransportKind.PERSISTENT_ICB`. Report the active transport separately and measure actual persistent dispatch alongside fallback costs.
- [ ] [BND006](boundaries.tsv#L7) [L1980](../../bin/mesh_pareto_dist.py#L1980) `_discover_m6_cluster_tcp_nodes` · Comparison · C10
  - `repo_root is None`. Resolve the roster path and retain discovery failures in the requested rank count.

## bin/mesh_pareto_stats.py (1)

- [X] [BND007](boundaries.tsv#L8) [L162](../../bin/mesh_pareto_stats.py#L162) `KVectorMoments.from_samples` · Invariant · C08
  - `not samples`. The mean indexes the first sample or divides by n. One trial already has a separate covariance branch. The distributed and TP [failure paths](../../bin/mesh_pareto_dist.py#L1615) now retain zero trials, including [TP](../../bin/mesh_pareto_dist.py#L1722).

## compiler/mesh_compiler/abi_schema.py (10)

- [ ] [BND008](boundaries.tsv#L9) [L568](../../compiler/mesh_compiler/abi_schema.py#L568) `resolve_tile_wire_codec` · Vocabulary · D13
  - No typed wire atom, wrapped format or compressed encoding matched. Even if accepted, CODEC_EXPR (4) has no [row block entry](../../compiler/mesh_compiler/abi_schema.py#L722), and [row sizing](../../compiler/mesh_compiler/abi_schema.py#L763) indexes that table unless the NVFP4 alias branch applies. Trace typed and named wire codecs through the same enum, page layout, packer and consumer.
- [ ] [BND009](boundaries.tsv#L10) [L574](../../compiler/mesh_compiler/abi_schema.py#L574) `resolve_tile_wire_codec` · Vocabulary · D13
  - Neither a normalized wire alias nor a compressed encoding matched. Trace typed and named wire codecs through the same enum, page layout, packer and consumer.
- [ ] [BND010](boundaries.tsv#L11) [L595](../../compiler/mesh_compiler/abi_schema.py#L595) `resolve_tile_index_mode` · Vocabulary · D07
  - Neither an integer mode nor a normalized index alias matched. Reconcile tile gather, scatter and contiguous encodings with indirect routing modes.
- [ ] [BND011](boundaries.tsv#L12) [L601](../../compiler/mesh_compiler/abi_schema.py#L601) `resolve_tile_monoid_op` · Vocabulary · D13
  - Recognized monoid absent from the wire operation table. Map custom and product reductions through the same wire combine algebra as standard folds.
- [X] [BND012](boundaries.tsv#L13) [L762](../../compiler/mesh_compiler/abi_schema.py#L762) `wire_row_bytes` · Invariant · B05
  - `isinstance(wire_codec, bool)`. Preserve the integer ABI, canonical labels and documented aliases without accepting a boolean as a code.
- [X] [BND013](boundaries.tsv#L14) [L769](../../compiler/mesh_compiler/abi_schema.py#L769) `normalize_rope_layout` · Invariant · B05
  - `isinstance(layout, bool)`. Preserve the integer ABI, canonical labels and documented aliases without accepting a boolean as a code.
- [X] [BND014](boundaries.tsv#L15) [L771](../../compiler/mesh_compiler/abi_schema.py#L771) `normalize_rope_layout` · Invariant · B05
  - `layout not in ROPE_CODE_TO_LAYOUT`. Preserve the integer ABI, canonical labels and documented aliases without accepting a boolean as a code.
- [X] [BND015](boundaries.tsv#L16) [L774](../../compiler/mesh_compiler/abi_schema.py#L774) `normalize_rope_layout` · Invariant · B05
  - String outside normalized layout aliases. Preserve the integer ABI, canonical labels and documented aliases without accepting a boolean as a code.
- [ ] [BND016](boundaries.tsv#L17) [L791](../../compiler/mesh_compiler/abi_schema.py#L791) `kv_half_data_bytes` · Vocabulary · B04
  - `isinstance(bits, bool) or bits not in _SUPPORTED_KV_BITS or quantum * bits % 8 != 0`. Derive KV payload and scale bytes for every generated codec, including tail blocks.
- [ ] [BND017](boundaries.tsv#L18) [L847](../../compiler/mesh_compiler/abi_schema.py#L847) `kv_slot_bytes` · Vocabulary · B04
  - KV codec outside switch, shared-view and direct byte formulas. Derive KV payload and scale bytes for every generated codec, including tail blocks.

## compiler/mesh_compiler/air_emitter.py (37)

- [ ] [BND018](boundaries.tsv#L19) [L353](../../compiler/mesh_compiler/air_emitter.py#L353) `emit_scalar_expr_air_ssa._emit` · Vocabulary · S06
  - Unary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND019](boundaries.tsv#L20) [L391](../../compiler/mesh_compiler/air_emitter.py#L391) `emit_scalar_expr_air_ssa._emit` · Vocabulary · S06
  - Binary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND020](boundaries.tsv#L21) [L398](../../compiler/mesh_compiler/air_emitter.py#L398) `emit_scalar_expr_air_ssa._emit` · Vocabulary · S06
  - Scalar node outside the local visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND021](boundaries.tsv#L22) [L1499](../../compiler/mesh_compiler/air_emitter.py#L1499) `AirModuleBuilder.emit_nax_composed_gemm` · Handoff · B03
  - `(is_sk) and (M_exact is None)`. Carry exact extents, K step and local memory budget from the solved layout into NAX emission.
- [ ] [BND022](boundaries.tsv#L23) [L1511](../../compiler/mesh_compiler/air_emitter.py#L1511) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `(codebook_cfg is not None) and (S not in (16, 32, 64, 128, 256) or G not in (4, 8, 16, 32, 64) or K % G != 0)`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND023](boundaries.tsv#L24) [L1513](../../compiler/mesh_compiler/air_emitter.py#L1513) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `(codebook_cfg is not None) and (BM not in (16, 32, 64) or BN not in (32, 64, 128, 256, 512) or nsg not in (2, 4))`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND024](boundaries.tsv#L25) [L1640](../../compiler/mesh_compiler/air_emitter.py#L1640) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `is_sk and (n_blk < sk or n_blk % sk != 0)`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND025](boundaries.tsv#L26) [L1972](../../compiler/mesh_compiler/air_emitter.py#L1972) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D13
  - `pwc != ATOM_WIRE_BF16 and (not _is_compressed_wire_codec(pwc))`. Model publication format, vector alignment and tail communication in the same candidate.
- [ ] [BND026](boundaries.tsv#L27) [L1975](../../compiler/mesh_compiler/air_emitter.py#L1975) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `row_pack not in (1, 2, 3) or col_pack not in (1, 2, 3)`. Compare legal packing, transpose, gather and ABI alternatives before selecting a direct NAX tile.
- [ ] [BND027](boundaries.tsv#L28) [L1977](../../compiler/mesh_compiler/air_emitter.py#L1977) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `BM not in (16, 32, 64, 128) or BN not in (16, 32, 64, 128) or nsg not in (1, 2, 4)`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND028](boundaries.tsv#L29) [L2003](../../compiler/mesh_compiler/air_emitter.py#L2003) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `is_mr and (has_tg_micro or not is_i8)`. Compare legal packing, transpose, gather and ABI alternatives before selecting a direct NAX tile.
- [ ] [BND029](boundaries.tsv#L30) [L2011](../../compiler/mesh_compiler/air_emitter.py#L2011) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `b_is_i4 and self.cap.abi_version < 2`. Compare legal packing, transpose, gather and ABI alternatives before selecting a direct NAX tile.
- [ ] [BND030](boundaries.tsv#L31) [L2013](../../compiler/mesh_compiler/air_emitter.py#L2013) `AirModuleBuilder.emit_nax_composed_gemm` · Handoff · B03
  - `trans_a and M_exact is None`. Carry exact extents, K step and local memory budget from the solved layout into NAX emission.
- [ ] [BND031](boundaries.tsv#L32) [L2015](../../compiler/mesh_compiler/air_emitter.py#L2015) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `b_is_i4 and (not trans_b) and (N % 2 != 0 or n_col_offset % 2 != 0)`. Compare legal packing, transpose, gather and ABI alternatives before selecting a direct NAX tile.
- [ ] [BND032](boundaries.tsv#L33) [L2036](../../compiler/mesh_compiler/air_emitter.py#L2036) `AirModuleBuilder.emit_nax_composed_gemm` · Handoff · B03
  - Threadgroup codec lacks an explicit step or positive plan BK. Carry exact extents, K step and local memory budget from the solved layout into NAX emission.
- [ ] [BND033](boundaries.tsv#L34) [L2039](../../compiler/mesh_compiler/air_emitter.py#L2039) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `(has_tg_micro) and (eff_bk < 64 or eff_bk & eff_bk - 1 != 0)`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND034](boundaries.tsv#L35) [L2046](../../compiler/mesh_compiler/air_emitter.py#L2046) `AirModuleBuilder.emit_nax_composed_gemm` · Handoff · B03
  - `sparse_gather_a and (not sparse_tiles)`. Bind sparse tile indices to the gathered activation or choose a dense read.
- [ ] [BND035](boundaries.tsv#L36) [L2048](../../compiler/mesh_compiler/air_emitter.py#L2048) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `sparse_tiles and trans_a`. Compare legal packing, transpose, gather and ABI alternatives before selecting a direct NAX tile.
- [ ] [BND036](boundaries.tsv#L37) [L2054](../../compiler/mesh_compiler/air_emitter.py#L2054) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · B03
  - `not has_tg_micro and is_i8 and (not is_mr) and (k_lo % 64 != 0 or (not pred and (N - n_col_offset) % BN != 0))`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND037](boundaries.tsv#L38) [L2084](../../compiler/mesh_compiler/air_emitter.py#L2084) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D13
  - `_is_compressed_wire_codec(pwc) and pub_mode and (not vec_pub or LN % 64 != 0 or N % 64 != 0)`. Model publication format, vector alignment and tail communication in the same candidate.
- [ ] [BND038](boundaries.tsv#L39) [L2086](../../compiler/mesh_compiler/air_emitter.py#L2086) `AirModuleBuilder.emit_nax_composed_gemm` · Handoff · B03
  - `sram_budget_bytes is None and (vec_pub or has_tg_micro)`. Carry exact extents, K step and local memory budget from the solved layout into NAX emission.
- [ ] [BND039](boundaries.tsv#L40) [L2167](../../compiler/mesh_compiler/air_emitter.py#L2167) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `is_sk and smb > 0 and (not has_tg_micro) and (not multi_mr) and (k_lo_slice % smb != 0)`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND040](boundaries.tsv#L41) [L2169](../../compiler/mesh_compiler/air_emitter.py#L2169) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `is_sk and use_direct_tiled and (k_lo_slice % a_bk != 0)`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND041](boundaries.tsv#L42) [L2408](../../compiler/mesh_compiler/air_emitter.py#L2408) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `(multi_mr) and (is_sk and (skl % sk != 0 or skl_s < 16))`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND042](boundaries.tsv#L43) [L2412](../../compiler/mesh_compiler/air_emitter.py#L2412) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `(smb > 0) and (sk0 % smb != 0 or skl_s % smb != 0)`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND043](boundaries.tsv#L44) [L2615](../../compiler/mesh_compiler/air_emitter.py#L2615) `AirModuleBuilder.emit_nax_composed_gemm` · Specialization · D04
  - `(is_sk) and (trans_a or not trans_b)`. Partition stratum and mask windows together, retain uneven splits and price the final merge.
- [ ] [BND044](boundaries.tsv#L45) [L3194](../../compiler/mesh_compiler/air_emitter.py#L3194) `AirModuleBuilder.emit_sparse_gather_rows` · Specialization · B03
  - `row_bytes % 16 != 0`. Include edge masks, residual tiles and padded or narrower loads in tile feasibility and cost.
- [ ] [BND045](boundaries.tsv#L46) [L3245](../../compiler/mesh_compiler/air_emitter.py#L3245) `AirModuleBuilder.emit_streaming_softmax` · Handoff · B04
  - `sched is None`. Propagate the streaming schedule and value tile from the selected attention plan.
- [ ] [BND046](boundaries.tsv#L47) [L3247](../../compiler/mesh_compiler/air_emitter.py#L3247) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `getattr(sc, 'index_gather', None) is not None`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND047](boundaries.tsv#L48) [L3249](../../compiler/mesh_compiler/air_emitter.py#L3249) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `bool(getattr(sc, 'adjoint_scatter', False))`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND048](boundaries.tsv#L49) [L3253](../../compiler/mesh_compiler/air_emitter.py#L3253) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `q_dom is not None and (len(q_dom.strata) != 1 or q_dom.primary_atom != TensorAtom.BF16)`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND049](boundaries.tsv#L50) [L3256](../../compiler/mesh_compiler/air_emitter.py#L3256) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `k_dom is not None and (len(k_dom.strata) != 1 or k_dom.primary_atom != TensorAtom.BF16)`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND050](boundaries.tsv#L51) [L3258](../../compiler/mesh_compiler/air_emitter.py#L3258) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `v_dom is not None and (len(v_dom.strata) != 1 or v_dom.primary_atom != TensorAtom.BF16)`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND051](boundaries.tsv#L52) [L3260](../../compiler/mesh_compiler/air_emitter.py#L3260) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `getattr(sched, 'p_quant_atom', TensorAtom.BF16) != TensorAtom.BF16`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND052](boundaries.tsv#L53) [L3269](../../compiler/mesh_compiler/air_emitter.py#L3269) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `num_warps != 4`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.
- [ ] [BND053](boundaries.tsv#L54) [L3290](../../compiler/mesh_compiler/air_emitter.py#L3290) `AirModuleBuilder.emit_streaming_softmax` · Handoff · B04
  - Neither a value tile nor a usable plan BN supplied. Propagate the streaming schedule and value tile from the selected attention plan.
- [ ] [BND054](boundaries.tsv#L55) [L3292](../../compiler/mesh_compiler/air_emitter.py#L3292) `AirModuleBuilder.emit_streaming_softmax` · Specialization · B04
  - `BV not in (32, 64, 128)`. Preserve indexed reads and adjoint writes while considering multi-stratum Q, K, V, probability formats and subgroup geometry.

## compiler/mesh_compiler/air_stratum_gemm.py (4)

- [X] [BND055](boundaries.tsv#L56) [L221](../../compiler/mesh_compiler/air_stratum_gemm.py#L221) `emit_stratum_gemm` · Retired · Z2
  - `m is None`. The old product-count condition is gone. Only missing m triggers the replacement here. Follow zero initialization through publication below.
- [ ] [BND056](boundaries.tsv#L57) [L223](../../compiler/mesh_compiler/air_stratum_gemm.py#L223) `emit_stratum_gemm` · Handoff · B03
  - `simd_width is None or simd_width <= 0`. Pass the target SIMD width through the solved launch.
- [ ] [BND057](boundaries.tsv#L58) [L226](../../compiler/mesh_compiler/air_stratum_gemm.py#L226) `emit_stratum_gemm` · Specialization · N11
  - `(unsupported := (kinds - {StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI}))`. Carry every selected stratum and its active phase channels through packed inputs and output recomposition.
- [ ] [BND058](boundaries.tsv#L59) [L361](../../compiler/mesh_compiler/air_stratum_gemm.py#L361) `emit_stratum_gemm.emit_product` · Specialization · N11
  - `oz and oz.active_phase_channels != 1`. Carry every selected stratum and its active phase channels through packed inputs and output recomposition.

## compiler/mesh_compiler/algebra.py (6)

- [ ] [BND059](boundaries.tsv#L60) [L217](../../compiler/mesh_compiler/algebra.py#L217) `eval_scalar_expr` · Vocabulary · S06
  - Unary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND060](boundaries.tsv#L61) [L233](../../compiler/mesh_compiler/algebra.py#L233) `eval_scalar_expr` · Vocabulary · S06
  - Binary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND061](boundaries.tsv#L62) [L240](../../compiler/mesh_compiler/algebra.py#L240) `eval_scalar_expr` · Vocabulary · S06
  - Scalar node outside the local visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND062](boundaries.tsv#L63) [L609](../../compiler/mesh_compiler/algebra.py#L609) `scalar_expr_subst` · Vocabulary · S06
  - Scalar node outside the local visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND063](boundaries.tsv#L64) [L697](../../compiler/mesh_compiler/algebra.py#L697) `scalar_expr_diff` · Vocabulary · S06
  - No binary derivative rule matched. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND064](boundaries.tsv#L65) [L749](../../compiler/mesh_compiler/algebra.py#L749) `scalar_expr_diff` · Vocabulary · S06
  - No unary derivative rule matched. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.

## compiler/mesh_compiler/basis_gauge_types.py (7)

- [ ] [BND065](boundaries.tsv#L66) [L325](../../compiler/mesh_compiler/basis_gauge_types.py#L325) `check_c1_monoid` · Frame · S05
  - `monoid == MonoidAlgebraClass.C1_WELFORD and (not x.is_unit_gauge)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND066](boundaries.tsv#L67) [L330](../../compiler/mesh_compiler/basis_gauge_types.py#L330) `check_c2_matrix_scan` · Frame · S05
  - `not b.is_identity_basis or not b.is_unit_gauge`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND067](boundaries.tsv#L68) [L341](../../compiler/mesh_compiler/basis_gauge_types.py#L341) `check_c2_affine_scan` · Frame · S05
  - `(gain_mode == ScanGainMode.DIAG) and (not b.is_identity_basis)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND068](boundaries.tsv#L69) [L347](../../compiler/mesh_compiler/basis_gauge_types.py#L347) `check_c0_order_monoid` · Frame · S05
  - `not x.is_identity_basis or not x.is_positive_gauge`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND069](boundaries.tsv#L70) [L352](../../compiler/mesh_compiler/basis_gauge_types.py#L352) `check_rms_norm` · Frame · S05
  - `not x.is_unit_gauge`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND070](boundaries.tsv#L71) [L377](../../compiler/mesh_compiler/basis_gauge_types.py#L377) `check_monoid_fold` · Frame · S05
  - `not x.is_identity_basis or not x.is_unit_gauge`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND071](boundaries.tsv#L72) [L557](../../compiler/mesh_compiler/basis_gauge_types.py#L557) `type_check_program` · Frame · S05
  - `is_custom_prod and (not active.is_identity_basis or not active.is_unit_gauge)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.

## compiler/mesh_compiler/bisim_rewrites.py (1)

- [ ] [BND072](boundaries.tsv#L73) [L386](../../compiler/mesh_compiler/bisim_rewrites.py#L386) `FabricCodecCostModel._resolve_node_dram_and_launch` · Handoff · C06
  - Neither architecture data nor fallback costs resolved. Supply architecture, launch and DRAM data before comparing rewrite costs.

## compiler/mesh_compiler/codec_algebra.py (12)

- [ ] [BND073](boundaries.tsv#L74) [L67](../../compiler/mesh_compiler/codec_algebra.py#L67) `KVViewSpec.validate` · Handoff · B04
  - `self.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW and (not (self.has_k_norm or self.has_k_rope))`. Bind the actual shared normalized or rotary key view and its consumer.
- [ ] [BND074](boundaries.tsv#L75) [L205](../../compiler/mesh_compiler/codec_algebra.py#L205) `CodecAtom.__post_init__` · Specialization · N01
  - `self.scale_fmt is not None and (self.kind not in (AtomKind.INT8, AtomKind.FP16, AtomKind.INT4, AtomKind.INT2) or self.scale_fmt not in INT8_SCALE_LAYOUTS)`. Preserve scale format and block geometry as a joint choice through packing.
- [X] [BND075](boundaries.tsv#L76) [L347](../../compiler/mesh_compiler/codec_algebra.py#L347) `_checked_k_permutation` · Invariant · N03
  - `perm and (len(perm) != width or set(perm) != set(range(width)))`. A length-K permutation covering K distinct indices is bijective. Empty means implicit identity. Both packing and transduction retain this choice.
- [ ] [BND076](boundaries.tsv#L77) [L1177](../../compiler/mesh_compiler/codec_algebra.py#L1177) `_bpe_of` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND077](boundaries.tsv#L78) [L1396](../../compiler/mesh_compiler/codec_algebra.py#L1396) `_leaf_moments` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND078](boundaries.tsv#L79) [L1507](../../compiler/mesh_compiler/codec_algebra.py#L1507) `codec_roofline_factors` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND079](boundaries.tsv#L80) [L2373](../../compiler/mesh_compiler/codec_algebra.py#L2373) `WaterfillingBreakpointTable.dispatch_blocks_online` · Handoff · N06
  - `nb <= 0 or not self.breakpoints`. Retain a zero-work identity for empty data and prove nonempty legal tables reach both dispatchers.
- [ ] [BND080](boundaries.tsv#L81) [L2515](../../compiler/mesh_compiler/codec_algebra.py#L2515) `_build_breakpoints` · Handoff · N06
  - `not eff_pool`. Retain a zero-work identity for empty data and prove nonempty legal tables reach both dispatchers.
- [ ] [BND081](boundaries.tsv#L82) [L2923](../../compiler/mesh_compiler/codec_algebra.py#L2923) `solve_compositional_codec_dp` · Handoff · J11
  - `require_measured and (tensor_moments is None or not tensor_moments.is_measured)`. Collect actual tensor and channel statistics at the requested widths before pruning measured candidates.
- [ ] [BND082](boundaries.tsv#L83) [L2980](../../compiler/mesh_compiler/codec_algebra.py#L2980) `solve_compositional_codec_dp` · Handoff · J11
  - `require_measured`. Collect actual tensor and channel statistics at the requested widths before pruning measured candidates.
- [ ] [BND083](boundaries.tsv#L84) [L3512](../../compiler/mesh_compiler/codec_algebra.py#L3512) `adjoint_codec_expr` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND084](boundaries.tsv#L85) [L3535](../../compiler/mesh_compiler/codec_algebra.py#L3535) `is_homomorphic_for_monoid` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.

## compiler/mesh_compiler/codec_micro_ir.py (16)

- [ ] [BND085](boundaries.tsv#L86) [L318](../../compiler/mesh_compiler/codec_micro_ir.py#L318) `_LowerBuilder._compact_stratum_specs` · Specialization · N03
  - `(isinstance(op, OrthoTransformOp)) and (op.kind in ('fwht64', 'ifwht64', 'rad_fwht64', 'rad_ifwht64') and 0 < int(w_s) < 64 and (int(w_s) & int(w_s) - 1 != 0 or int(w_s) < 2))`. Align compact and packed inner transforms for singleton, irregular and partial widths.
- [ ] [BND086](boundaries.tsv#L87) [L597](../../compiler/mesh_compiler/codec_micro_ir.py#L597) `_LowerBuilder.lower_decode` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND087](boundaries.tsv#L88) [L829](../../compiler/mesh_compiler/codec_micro_ir.py#L829) `_LowerBuilder.lower_encode` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND088](boundaries.tsv#L89) [L1032](../../compiler/mesh_compiler/codec_micro_ir.py#L1032) `CodecMicroEmitter.emit` · Specialization · B01
  - `(isinstance(op, QuantEncodeOp)) and (op.atom_kind == MicroAtom.INT8 and (op.block_size == 0 or op.block_size > prog.block_size))`. Schedule a cross-tile scale reduction and feed the base scale into residual packing.
- [ ] [BND089](boundaries.tsv#L90) [L1038](../../compiler/mesh_compiler/codec_micro_ir.py#L1038) `CodecMicroEmitter.emit` · Specialization · B01
  - `(isinstance(op, RadixPackOp)) and (op.base_scale_buf is not None)`. Schedule a cross-tile scale reduction and feed the base scale into residual packing.
- [ ] [BND090](boundaries.tsv#L91) [L1042](../../compiler/mesh_compiler/codec_micro_ir.py#L1042) `CodecMicroEmitter.emit` · Vocabulary · B01
  - No micro-op handler matched. Cover every generated micro-operation in the shared emitter and backend methods.
- [ ] [BND091](boundaries.tsv#L92) [L1085](../../compiler/mesh_compiler/codec_micro_ir.py#L1085) `AirSsaBackend.begin` · Specialization · B02
  - `self.codomain == ExecCodomain.I8 and prog.direction != Direction.DECODE`. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND092](boundaries.tsv#L93) [L1591](../../compiler/mesh_compiler/codec_micro_ir.py#L1591) `AirSsaBackend.dequant_atom` · Specialization · B02
  - No atom dequantizer matched. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND093](boundaries.tsv#L94) [L1808](../../compiler/mesh_compiler/codec_micro_ir.py#L1808) `AirSsaBackend.apply_scale` · Specialization · B02
  - `self.codomain == ExecCodomain.I8`. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND094](boundaries.tsv#L95) [L1917](../../compiler/mesh_compiler/codec_micro_ir.py#L1917) `AirSsaBackend.apply_ortho` · Specialization · B02
  - `self.codomain == ExecCodomain.I8`. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND095](boundaries.tsv#L96) [L1918](../../compiler/mesh_compiler/codec_micro_ir.py#L1918) `AirSsaBackend.apply_ortho` · Specialization · B02
  - `op.kind not in ('fwht64', 'ifwht64', 'rad_fwht64', 'rad_ifwht64')`. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND096](boundaries.tsv#L97) [L2033](../../compiler/mesh_compiler/codec_micro_ir.py#L2033) `AirSsaBackend.combine_strata` · Handoff · B02
  - `(op.op == MicroOpKind.FMA) and (not op.residual_scale_buf or len(srcs) < 2)`. Preserve both terms and the residual scale binding through FMA emission.
- [ ] [BND097](boundaries.tsv#L98) [L2043](../../compiler/mesh_compiler/codec_micro_ir.py#L2043) `AirSsaBackend.combine_strata` · Specialization · B02
  - `op.op != MicroOpKind.ADD`. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND098](boundaries.tsv#L99) [L3737](../../compiler/mesh_compiler/codec_micro_ir.py#L3737) `emit_codec_air_ssa` · Specialization · B02
  - No destination atom handler matched. Compare integer and floating codomains for each direction, atom, scale, transform and combine operation.
- [ ] [BND099](boundaries.tsv#L100) [L4635](../../compiler/mesh_compiler/codec_micro_ir.py#L4635) `emit_waterfilling_dispatch_air_ssa` · Handoff · N06
  - `nb == 0`. Retain a zero-work identity for empty data and prove nonempty legal tables reach both dispatchers.
- [ ] [BND100](boundaries.tsv#L101) [L4737](../../compiler/mesh_compiler/codec_micro_ir.py#L4737) `emit_waterfilling_dispatch_cuda` · Handoff · N06
  - `nb == 0`. Retain a zero-work identity for empty data and prove nonempty legal tables reach both dispatchers.

## compiler/mesh_compiler/codec_optimizer.py (10)

- [ ] [BND101](boundaries.tsv#L102) [L137](../../compiler/mesh_compiler/codec_optimizer.py#L137) `_build_layer_frontier` · Handoff · J11
  - `require_measured`. Collect actual tensor and channel statistics at the requested widths before pruning measured candidates.
- [ ] [BND102](boundaries.tsv#L103) [L406](../../compiler/mesh_compiler/codec_optimizer.py#L406) `optimize_network_codecs` · Feasibility · J01
  - `viols`. Attach the rejected network constraints and surviving rate and distortion frontier to the same demand.
- [ ] [BND103](boundaries.tsv#L104) [L646](../../compiler/mesh_compiler/codec_optimizer.py#L646) `quantize_nvfp4_2d` · Specialization · B06
  - `k % 16 != 0`. Price a masked or padded final NVFP4 block.
- [ ] [BND104](boundaries.tsv#L105) [L808](../../compiler/mesh_compiler/codec_optimizer.py#L808) `_quantize_atom_2d` · Vocabulary · N01
  - No atom quantizer matched. Reconcile the online atom set with offline quantization and simulation.
- [ ] [BND105](boundaries.tsv#L106) [L1079](../../compiler/mesh_compiler/codec_optimizer.py#L1079) `_fwht_pow2_torch` · Specialization · N03
  - `w & w - 1 != 0`. Align compact and packed inner transforms for singleton, irregular and partial widths.
- [ ] [BND106](boundaries.tsv#L107) [L1305](../../compiler/mesh_compiler/codec_optimizer.py#L1305) `_pack_streams_recursive` · Specialization · N03
  - `inner_bases and w_s < 64 and (w_s & w_s - 1 != 0 or w_s < 2)`. Align compact and packed inner transforms for singleton, irregular and partial widths.
- [ ] [BND107](boundaries.tsv#L108) [L1460](../../compiler/mesh_compiler/codec_optimizer.py#L1460) `_pack_streams_recursive` · Vocabulary · N01
  - Codec constructor outside this visitor. Reconcile the codec constructor set across rate, moments, roofline, adjoint, homomorphism, encode, decode and stream packing.
- [ ] [BND108](boundaries.tsv#L109) [L1492](../../compiler/mesh_compiler/codec_optimizer.py#L1492) `fwht64_blocks` · Handoff · S05
  - `x.ndim == 0`. Carry explicit transform axes and place normalization on the input side before weight absorption.
- [ ] [BND109](boundaries.tsv#L110) [L1642](../../compiler/mesh_compiler/codec_optimizer.py#L1642) `_quant_sim_2d` · Vocabulary · N01
  - No simulation codec matched. Reconcile the online atom set with offline quantization and simulation.
- [ ] [BND110](boundaries.tsv#L111) [L2473](../../compiler/mesh_compiler/codec_optimizer.py#L2473) `absorb_fwht64_into_linear_weight` · Handoff · S05
  - `norm_weight is not None and side == TransformSide.OUT`. Carry explicit transform axes and place normalization on the input side before weight absorption.

## compiler/mesh_compiler/contract_ir.py (3)

- [ ] [BND111](boundaries.tsv#L112) [L138](../../compiler/mesh_compiler/contract_ir.py#L138) `MixedTensorDomain.to_codec_expr` · Handoff · N03
  - `not self.strata`. Distinguish an empty partition from a legal zero stratum and preserve the zero candidate.
- [ ] [BND112](boundaries.tsv#L113) [L297](../../compiler/mesh_compiler/contract_ir.py#L297) `TensorContract.from_matmul` · Specialization · S01
  - `len(sh_a) < 2 or len(sh_b) < 2`. Promote vector products to explicit matrix axes and restore the source result shape.
- [ ] [BND113](boundaries.tsv#L114) [L378](../../compiler/mesh_compiler/contract_ir.py#L378) `IndexGatherSpec.topology_id` · Vocabulary · D07
  - `t not in tbl`. Carry every generated gather topology through the index ABI.

## compiler/mesh_compiler/dyadic_refinement.py (2)

- [ ] [BND114](boundaries.tsv#L115) [L39](../../compiler/mesh_compiler/dyadic_refinement.py#L39) `_run` · Specialization · N08
  - `any((a.dtype != torch.int64 or a.device.type != 'cpu' for a in args))`. Preserve lattice and radius semantics across carrier placement and RMS refinement.
- [X] [BND115](boundaries.tsv#L116) [L155](../../compiler/mesh_compiler/dyadic_refinement.py#L155) `Ball.rms` · Specialization · N08
  - Independent review by Codex boundary agent, 628457518, 2026-12-12. Positive-epsilon RMS now carries input uncertainty through normalization. For a row of length k, energy E and coordinate radius r, Cauchy–Schwarz bounds the cross term by 2r√(kE). The squared perturbation lies in [0, kr²]. The inverse scale decreases over the resulting energy interval. Rounding the upper endpoint outward and applying the existing product radius encloses each result.
  - Independent arithmetic check with `PYTHONPATH=compiler /Users/mdot/vllm/.venv/bin/python` compared 63,392 coordinates by exact signed integer inequalities after squaring. Widths 1, 2, 3 and 5, radii 0, 1, 17 and 2³⁰, epsilons 1e−5, 1e−6, 1 and 2⁻²⁴, and all combinations of negative, zero and positive endpoint perturbations passed. The implementer's M5 Max run reported that ood_00 went from the archived error to 31.6 dB in three dispatches with rolling seed 123 and two trials. This closes the nonzero-radius rejection for representable scales. Carrier limits remain under N08.

## compiler/mesh_compiler/fabric_flow_ir.py (6)

- [ ] [BND116](boundaries.tsv#L117) [L178](../../compiler/mesh_compiler/fabric_flow_ir.py#L178) `adjoint_collective_op` · Vocabulary · D13
  - No collective adjoint matched. Reconcile forward collective kinds with their adjoints, ownership and plan constructors.
- [ ] [BND117](boundaries.tsv#L118) [L310](../../compiler/mesh_compiler/fabric_flow_ir.py#L310) `InterconnectFabric.from_live_cluster_stats` · Handoff · D07
  - `not stats and (not extra_links)`. Derive live nodes and directed links from measured topology and include the local-only alternative.
- [ ] [BND118](boundaries.tsv#L119) [L1467](../../compiler/mesh_compiler/fabric_flow_ir.py#L1467) `solve_collective_execution_plan` · Vocabulary · D13
  - `(ck != CollectiveAlgebra.ALLREDUCE) and (ck not in _non_ar)`. Reconcile forward collective kinds with their adjoints, ownership and plan constructors.
- [ ] [BND119](boundaries.tsv#L120) [L2091](../../compiler/mesh_compiler/fabric_flow_ir.py#L2091) `solve_mixed_stratum_tp_plan` · Handoff · D07
  - `ref_arch is None`. Derive live nodes and directed links from measured topology and include the local-only alternative.
- [ ] [BND120](boundaries.tsv#L121) [L2094](../../compiler/mesh_compiler/fabric_flow_ir.py#L2094) `solve_mixed_stratum_tp_plan` · Handoff · D07
  - `not inter_lks`. Derive live nodes and directed links from measured topology and include the local-only alternative.
- [X] [BND121](boundaries.tsv#L122) [L1670](../../compiler/mesh_compiler/fabric_flow_ir.py#L1670) `solve_collective_execution_plan` · Retired · D07
  - Comment only. The matched string is a comment inside solve_collective_execution_plan. The adjacent loop constructs actual ring stages.

## compiler/mesh_compiler/fx_lower.py (2)

- [ ] [BND122](boundaries.tsv#L123) [L233](../../compiler/mesh_compiler/fx_lower.py#L233) `parse_draft_mask_mode` · Vocabulary · S01
  - `mask_mode not in (0, 1, 2)`. Carry draft mask semantics from named and numeric forms through the corresponding attention lowering.
- [ ] [BND123](boundaries.tsv#L124) [L235](../../compiler/mesh_compiler/fx_lower.py#L235) `parse_draft_mask_mode` · Vocabulary · S01
  - `(key := str(mask_mode).strip().lower()) not in _DRAFT_MASK_MODE_MAP`. Carry draft mask semantics from named and numeric forms through the corresponding attention lowering.

## compiler/mesh_compiler/graph_lowering_dp.py (14)

- [ ] [BND124](boundaries.tsv#L125) [L320](../../compiler/mesh_compiler/graph_lowering_dp.py#L320) `PhysicalEdgeRepr.__post_init__` · Handoff · S07
  - `not isinstance(self.codec, CodecExpr)`. Ensure rewrites preserve typed operators, physical codecs and index dtypes rather than reconstructing them at execution.
- [ ] [BND125](boundaries.tsv#L126) [L322](../../compiler/mesh_compiler/graph_lowering_dp.py#L322) `PhysicalEdgeRepr.__post_init__` · Handoff · S07
  - `not isinstance(self.index_dtype, IndexDtype)`. Ensure rewrites preserve typed operators, physical codecs and index dtypes rather than reconstructing them at execution.
- [ ] [BND126](boundaries.tsv#L127) [L707](../../compiler/mesh_compiler/graph_lowering_dp.py#L707) `check_op_state_legality` · Frame · S05
  - `(mp.is_nonlinear_coord and mp.is_product) and (not frame.is_identity_basis or not frame.is_unit_gauge)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND127](boundaries.tsv#L128) [L727](../../compiler/mesh_compiler/graph_lowering_dp.py#L727) `check_op_state_legality` · Frame · S05
  - `(top.is_norm) and (not scalar_norm_weight and (not frame.is_identity_basis))`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND128](boundaries.tsv#L129) [L733](../../compiler/mesh_compiler/graph_lowering_dp.py#L733) `check_op_state_legality` · Frame · S05
  - `(top.is_standard_softmax) and (not frame.is_unit_gauge)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND129](boundaries.tsv#L130) [L738](../../compiler/mesh_compiler/graph_lowering_dp.py#L738) `check_op_state_legality` · Frame · S05
  - `(not top.is_linear_in_basis) and (not frame.is_identity_basis or not frame.is_unit_gauge)`. Derive commutation for the particular gauge, basis and operation. Price the required inverse transform when direct composition is illegal.
- [ ] [BND130](boundaries.tsv#L131) [L1591](../../compiler/mesh_compiler/graph_lowering_dp.py#L1591) `_build_tile_program_for_node` · Vocabulary · S01
  - No typed operation builder matched. Replace unexplained source calls with semantic expansion or a typed physical lowering.
- [ ] [BND131](boundaries.tsv#L132) [L2034](../../compiler/mesh_compiler/graph_lowering_dp.py#L2034) `_node_legal_input_states` · Frame · S05
  - `(isinstance(op, ContractOp)) and (spec.w_is_had and (not filt))`. Retain legal input frames, conversion paths and ties when a packed or canonical candidate is missing.
- [ ] [BND132](boundaries.tsv#L133) [L2036](../../compiler/mesh_compiler/graph_lowering_dp.py#L2036) `_node_legal_input_states` · Frame · S05
  - `(isinstance(op, ContractOp)) and ((eff_rp != (1, 1) or eff_qa < 127) and (not filt))`. Retain legal input frames, conversion paths and ties when a packed or canonical candidate is missing.
- [ ] [BND133](boundaries.tsv#L134) [L2047](../../compiler/mesh_compiler/graph_lowering_dp.py#L2047) `_node_legal_input_states` · Frame · S05
  - No identity candidate in either unscaled or general legal inputs. Retain legal input frames, conversion paths and ties when a packed or canonical candidate is missing.
- [ ] [BND134](boundaries.tsv#L135) [L2685](../../compiler/mesh_compiler/graph_lowering_dp.py#L2685) `solve_graph_lowering_plan` · Feasibility · J07
  - `not node_opts[u]`. Attach local failures to the candidate and reconsider the surviving joint plans before concluding infeasibility.
- [ ] [BND135](boundaries.tsv#L136) [L5247](../../compiler/mesh_compiler/graph_lowering_dp.py#L5247) `_phase_graph` · Specialization · N11
  - No applicable phase propagation rule. Derive phase transfer and conversion rules across operation and ring-degree changes.
- [ ] [BND136](boundaries.tsv#L137) [L5281](../../compiler/mesh_compiler/graph_lowering_dp.py#L5281) `compile_to_solved_tile_graph` · Vocabulary · S01
  - `unresolved`. Replace unexplained source calls with semantic expansion or a typed physical lowering.
- [ ] [BND137](boundaries.tsv#L138) [L5302](../../compiler/mesh_compiler/graph_lowering_dp.py#L5302) `_solve_specializations` · Specialization · N11
  - `len(widths) > 1`. Derive phase transfer and conversion rules across operation and ring-degree changes.

## compiler/mesh_compiler/hardware_model.py (2)

- [ ] [BND138](boundaries.tsv#L139) [L598](../../compiler/mesh_compiler/hardware_model.py#L598) `air_capability_for_node` · Handoff · C06
  - `not str(node.backend).strip().lower().startswith(('as', 'metal', 'apple'))`. Bind the matching backend capability and measured fabric profile to the selected target.
- [ ] [BND139](boundaries.tsv#L140) [L1133](../../compiler/mesh_compiler/hardware_model.py#L1133) `extract_fabric_link_envelope` · Handoff · C06
  - No explicit or derived link profile resolved. Bind the matching backend capability and measured fabric profile to the selected target.

## compiler/mesh_compiler/metal_direct_ring.py (20)

- [ ] [BND140](boundaries.tsv#L141) [L321](../../compiler/mesh_compiler/metal_direct_ring.py#L321) `Mesh0AotSession.__init__` · Handoff · D10
  - `device._mesh0 is None or not device._mesh0._attached`. Carry arena attachment and page ownership through allocation, growth and relocation.
- [ ] [BND141](boundaries.tsv#L142) [L525](../../compiler/mesh_compiler/metal_direct_ring.py#L525) `Mesh0AotSession.register_crossing` · Handoff · D07
  - `stage_plan is None or not hasattr(stage_plan, 'flow_slices')`. Bind the selected flow slices to the registered crossing.
- [ ] [BND142](boundaries.tsv#L143) [L535](../../compiler/mesh_compiler/metal_direct_ring.py#L535) `Mesh0AotSession.register_crossing` · Vocabulary · D13
  - `ck not in _VALID_COLLECTIVES`. Reconcile solved collective, wire, monoid and synchronization variants with the emitted transport.
- [ ] [BND143](boundaries.tsv#L144) [L538](../../compiler/mesh_compiler/metal_direct_ring.py#L538) `Mesh0AotSession.register_crossing` · Vocabulary · D13
  - `wc not in (ATOM_WIRE_BF16, ATOM_FP32) and (not is_compressed_wire_codec(wc))`. Reconcile solved collective, wire, monoid and synchronization variants with the emitted transport.
- [ ] [BND144](boundaries.tsv#L145) [L1032](../../compiler/mesh_compiler/metal_direct_ring.py#L1032) `emit_scalar_expr_air` · Vocabulary · S06
  - Unary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND145](boundaries.tsv#L146) [L1050](../../compiler/mesh_compiler/metal_direct_ring.py#L1050) `emit_scalar_expr_air` · Vocabulary · S06
  - Binary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND146](boundaries.tsv#L147) [L1058](../../compiler/mesh_compiler/metal_direct_ring.py#L1058) `emit_scalar_expr_air` · Vocabulary · S06
  - `expr.cmp_op not in pred_map`. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND147](boundaries.tsv#L148) [L1065](../../compiler/mesh_compiler/metal_direct_ring.py#L1065) `emit_scalar_expr_air` · Vocabulary · S06
  - Scalar node outside the local visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND148](boundaries.tsv#L149) [L1643](../../compiler/mesh_compiler/metal_direct_ring.py#L1643) `_emit_pub_had_flush_ir` · Specialization · D13
  - `not is_compressed_wire_codec(wc)`. Price Hadamard publication, partial blocks, threadgroup width, basis preservation and downstream republishing jointly.
- [ ] [BND149](boundaries.tsv#L150) [L1645](../../compiler/mesh_compiler/metal_direct_ring.py#L1645) `_emit_pub_had_flush_ir` · Specialization · D13
  - `BM <= 0 or BN <= 0 or BN % 64 != 0 or (N <= 0) or (N % 64 != 0)`. Price Hadamard publication, partial blocks, threadgroup width, basis preservation and downstream republishing jointly.
- [ ] [BND150](boundaries.tsv#L151) [L1647](../../compiler/mesh_compiler/metal_direct_ring.py#L1647) `_emit_pub_had_flush_ir` · Specialization · D13
  - `max_wg < 32 or max_wg % 32 != 0`. Price Hadamard publication, partial blocks, threadgroup width, basis preservation and downstream republishing jointly.
- [ ] [BND151](boundaries.tsv#L152) [L1821](../../compiler/mesh_compiler/metal_direct_ring.py#L1821) `_emit_coherent_poll_ir` · Handoff · D12
  - `timeout_lbl is None`. Use a distinct timeout continuation and propagate incomplete work to the measurement.
- [ ] [BND152](boundaries.tsv#L153) [L2117](../../compiler/mesh_compiler/metal_direct_ring.py#L2117) `compile_mesh0_aot_collective_metallib` · Handoff · B03
  - `not isinstance(cap, AirCapability)`. Supply the actual architecture capability to the collective emitter.
- [ ] [BND153](boundaries.tsv#L154) [L2129](../../compiler/mesh_compiler/metal_direct_ring.py#L2129) `compile_mesh0_aot_collective_metallib` · Vocabulary · D13
  - `resolved_cir is None`. Reconcile solved collective, wire, monoid and synchronization variants with the emitted transport.
- [ ] [BND154](boundaries.tsv#L155) [L2130](../../compiler/mesh_compiler/metal_direct_ring.py#L2130) `compile_mesh0_aot_collective_metallib` · Vocabulary · D13
  - `await_mode not in (AwaitMode.REDUCE, AwaitMode.REDUCE_RX_ONLY, AwaitMode.GATHER, AwaitMode.COPY_RX, AwaitMode.COPY_LOCAL)`. Reconcile solved collective, wire, monoid and synchronization variants with the emitted transport.
- [ ] [BND155](boundaries.tsv#L156) [L2131](../../compiler/mesh_compiler/metal_direct_ring.py#L2131) `compile_mesh0_aot_collective_metallib` · Vocabulary · D13
  - `wc not in (ATOM_WIRE_BF16, ATOM_FP32) and (not is_compressed_wire_codec(wc))`. Reconcile solved collective, wire, monoid and synchronization variants with the emitted transport.
- [ ] [BND156](boundaries.tsv#L157) [L2132](../../compiler/mesh_compiler/metal_direct_ring.py#L2132) `compile_mesh0_aot_collective_metallib` · Specialization · D13
  - `ob not in ('id', 'fwht64_i8', 'fwht64_bf16')`. Price Hadamard publication, partial blocks, threadgroup width, basis preservation and downstream republishing jointly.
- [ ] [BND157](boundaries.tsv#L158) [L2139](../../compiler/mesh_compiler/metal_direct_ring.py#L2139) `compile_mesh0_aot_collective_metallib` · Specialization · D13
  - `(is_fwht64_i8 or is_fwht64_bf16) and (not is_comp or not has_fwht or chain_pub)`. Price Hadamard publication, partial blocks, threadgroup width, basis preservation and downstream republishing jointly.
- [ ] [BND158](boundaries.tsv#L159) [L2402](../../compiler/mesh_compiler/metal_direct_ring.py#L2402) `NativeMetalCollectiveExecutor.__init__` · Handoff · D12
  - `not stages`. Carry a nonempty stage plan with actual ICB support and account for alternate transport timing.
- [ ] [BND159](boundaries.tsv#L160) [L2416](../../compiler/mesh_compiler/metal_direct_ring.py#L2416) `NativeMetalCollectiveExecutor.__init__` · Handoff · D12
  - `(req == 0 and lib.mesh_metal_graph_available(dev.device_handle) >= 4) and (any((not lib.mesh_metal_pipeline_supports_icb(stage.pso.handle) for stage in stages)))`. Carry a nonempty stage plan with actual ICB support and account for alternate transport timing.

## compiler/mesh_compiler/metal_solved_exec.py (10)

- [ ] [BND160](boundaries.tsv#L161) [L229](../../compiler/mesh_compiler/metal_solved_exec.py#L229) `_Mesh0Allocator.defrag_gather` · Handoff · D10
  - `not (cnt := len(src_pages))`. Retain the no-move case for an empty page set and check the gather source list.
- [ ] [BND161](boundaries.tsv#L162) [L683](../../compiler/mesh_compiler/metal_solved_exec.py#L683) `MetalDevice.ensure_mesh0_extents` · Handoff · D10
  - `self._mesh0 is None`. Carry arena attachment and page ownership through allocation, growth and relocation.
- [ ] [BND162](boundaries.tsv#L163) [L730](../../compiler/mesh_compiler/metal_solved_exec.py#L730) `MetalDevice.defrag_gather_pages` · Handoff · D10
  - `self._mesh0 is None`. Carry arena attachment and page ownership through allocation, growth and relocation.
- [ ] [BND163](boundaries.tsv#L164) [L1003](../../compiler/mesh_compiler/metal_solved_exec.py#L1003) `_DispatchContext.bind_from_arg_schema` · Handoff · B08
  - `in_c >= len(op.in_edges)`. Compare declared and bound argument counts, physical layout and byte ranges before dispatch.
- [ ] [BND164](boundaries.tsv#L165) [L1011](../../compiler/mesh_compiler/metal_solved_exec.py#L1011) `_DispatchContext.bind_from_arg_schema` · Handoff · B08
  - Output cursor exhausted after input handling. Compare declared and bound argument counts, physical layout and byte ranges before dispatch.
- [ ] [BND165](boundaries.tsv#L166) [L1382](../../compiler/mesh_compiler/metal_solved_exec.py#L1382) `CompiledMetalSolvedGraph._compile_runtime` · Handoff · B08
  - `(nm not in edge_b and nm in self.param_tensors and (nm in edges)) and (size != rows * k)`. Compare declared and bound argument counts, physical layout and byte ranges before dispatch.
- [ ] [BND166](boundaries.tsv#L167) [L2084](../../compiler/mesh_compiler/metal_solved_exec.py#L2084) `CompiledMetalSolvedGraph._apply_sync_edges` · Handoff · D01
  - `se.sync_domain is SyncDomainKind.CUDA_IPC_EVENT`. Translate the ordering dependency to target synchronization when placement changes.
- [ ] [BND167](boundaries.tsv#L168) [L2244](../../compiler/mesh_compiler/metal_solved_exec.py#L2244) `CompiledMetalSolvedGraph._compile_transfer_op` · Handoff · D13
  - `not op.in_edges or not op.out_edges`. Bind source, destination and selected codec for every transfer.
- [ ] [BND168](boundaries.tsv#L169) [L2662](../../compiler/mesh_compiler/metal_solved_exec.py#L2662) `CompiledMetalSolvedGraph.run_online_waterfilling` · Specialization · N06
  - `n_el <= 0 or n_el % 64 != 0`. Cover non-aligned dispatch lengths with correct masked updates and a zero-length identity.
- [ ] [BND169](boundaries.tsv#L170) [L2804](../../compiler/mesh_compiler/metal_solved_exec.py#L2804) `CompiledMetalSolvedGraph.slot_timing` · Comparison · D12
  - `self._active_transport is not ExecutionTransport.PERSISTENT_ICB or not self._native_graph`. Separate missing slot instrumentation from measured zero execution time.

## compiler/mesh_compiler/numerics_ir.py (1)

- [ ] [BND170](boundaries.tsv#L171) [L192](../../compiler/mesh_compiler/numerics_ir.py#L192) `IRNode.__post_init__` · Handoff · S07
  - No explicit operation and no operation on the tile program. Ensure rewrites preserve typed operators, physical codecs and index dtypes rather than reconstructing them at execution.

## compiler/mesh_compiler/scaled_tiles.py (1)

- [ ] [BND171](boundaries.tsv#L172) [L38](../../compiler/mesh_compiler/scaled_tiles.py#L38) `ScaledTiles.pack` · Specialization · N08
  - `not bool((torch.isfinite(m) & ((e > -2 ** 30) & (e < 2 ** 30))).all())`. Compare per-tile exponent range, special values and required precision across representations.

## compiler/mesh_compiler/sm120_backend.py (19)

- [ ] [BND172](boundaries.tsv#L173) [L352](../../compiler/mesh_compiler/sm120_backend.py#L352) `_infer_grid_for_kernel` · Handoff · B08
  - No emitter launch grid resolved. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND173](boundaries.tsv#L174) [L407](../../compiler/mesh_compiler/sm120_backend.py#L407) `_infer_kernel_args` · Handoff · B08
  - Scalar unresolved by kernel arguments, attributes or metadata. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND174](boundaries.tsv#L175) [L514](../../compiler/mesh_compiler/sm120_backend.py#L514) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `((pbinds := tuple(getattr(k_src, 'ptr_bindings', ()) or ()))) and (pnm not in pidx_of or (pidx_of[pnm] < len(pctypes) and pctypes[pidx_of[pnm]] != 'ptr'))`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND175](boundaries.tsv#L176) [L518](../../compiler/mesh_compiler/sm120_backend.py#L518) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `(role == BindingRole.IN_EDGE) and (idx >= len(s_in))`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND176](boundaries.tsv#L177) [L522](../../compiler/mesh_compiler/sm120_backend.py#L522) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `(role == BindingRole.OUT_EDGE) and (idx >= len(s_out))`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND177](boundaries.tsv#L178) [L530](../../compiler/mesh_compiler/sm120_backend.py#L530) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - Scratch key absent and no scratch resolver available. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND178](boundaries.tsv#L179) [L541](../../compiler/mesh_compiler/sm120_backend.py#L541) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `(role in (BindingRole.ACT_SCALE, BindingRole.ACT_SIDEBAND)) and (not isinstance(sa_e, str) or not sa_e)`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND179](boundaries.tsv#L180) [L547](../../compiler/mesh_compiler/sm120_backend.py#L547) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `w_edge is None or key not in smap`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND180](boundaries.tsv#L181) [L556](../../compiler/mesh_compiler/sm120_backend.py#L556) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `(ep_in_edges) and (idx >= len(ep_in_edges))`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND181](boundaries.tsv#L182) [L560](../../compiler/mesh_compiler/sm120_backend.py#L560) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - `eff_i >= len(s_in)`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND182](boundaries.tsv#L183) [L569](../../compiler/mesh_compiler/sm120_backend.py#L569) `CompiledSM120MeshGraph._bind_stage_ptr_slots` · Handoff · B08
  - No pointer role matched. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND183](boundaries.tsv#L184) [L615](../../compiler/mesh_compiler/sm120_backend.py#L615) `CompiledSM120MeshGraph._emit_transfer_op` · Handoff · D13
  - `wc is None`. Bind source, destination and selected codec for every transfer.
- [ ] [BND184](boundaries.tsv#L185) [L1528](../../compiler/mesh_compiler/sm120_backend.py#L1528) `CompiledSM120MeshGraph._compile_solved_tile_graph` · Handoff · B07
  - `art is None or not srcs`. Trace the solved operation through the missing artifact and reprice viable emissions.
- [ ] [BND185](boundaries.tsv#L186) [L1531](../../compiler/mesh_compiler/sm120_backend.py#L1531) `CompiledSM120MeshGraph._compile_solved_tile_graph` · Handoff · B08
  - `not (int(getattr(kc, 'function_handle', 0) or 0) or str(getattr(kc, 'cuda_source', '')).strip() or bool(getattr(kc, 'cubin', b'')))`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND186](boundaries.tsv#L187) [L1581](../../compiler/mesh_compiler/sm120_backend.py#L1581) `CompiledSM120MeshGraph._build_cu_func_op_desc` · Handoff · B08
  - No function, source or binary kernel descriptor matched. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND187](boundaries.tsv#L188) [L1583](../../compiler/mesh_compiler/sm120_backend.py#L1583) `CompiledSM120MeshGraph._build_cu_func_op_desc` · Handoff · B08
  - `eff_block is None`. Derive launch, argument and storage bindings directly from each emitted stage and retain its parameter order.
- [ ] [BND188](boundaries.tsv#L189) [L1762](../../compiler/mesh_compiler/sm120_backend.py#L1762) `CompiledSM120MeshGraph.run_online_waterfilling` · Specialization · N06
  - `n_el <= 0 or n_el % 64 != 0`. Cover non-aligned dispatch lengths with correct masked updates and a zero-length identity.
- [ ] [BND189](boundaries.tsv#L190) [L1826](../../compiler/mesh_compiler/sm120_backend.py#L1826) `CompiledSM120MeshGraph._run_physical` · Specialization · B08
  - `dev.type != 'cuda'`. Include staging, strides and device placement in the selected binding and measured traffic.
- [ ] [BND190](boundaries.tsv#L191) [L1856](../../compiler/mesh_compiler/sm120_backend.py#L1856) `CompiledSM120MeshGraph.run_steps` · Specialization · B08
  - `not t.is_contiguous()`. Include staging, strides and device placement in the selected binding and measured traffic.

## compiler/mesh_compiler/sm120_jit_codegen.py (10)

- [ ] [BND191](boundaries.tsv#L192) [L115](../../compiler/mesh_compiler/sm120_jit_codegen.py#L115) `EpilogueOp.resolved_scalar_expr` · Vocabulary · B06
  - `ex == ScalarVar('x') and self.kind not in (PointwiseKind.COPY, PointwiseKind.CAST, PointwiseKind.ELEMENTWISE, PointwiseKind.POINTWISE, PointwiseKind.BIAS_BWD)`. Preserve epilogue semantics and explicit block transforms through normalization.
- [ ] [BND192](boundaries.tsv#L193) [L155](../../compiler/mesh_compiler/sm120_jit_codegen.py#L155) `normalize_epilogue_ops` · Vocabulary · B06
  - No recognized epilogue input form. Preserve epilogue semantics and explicit block transforms through normalization.
- [ ] [BND193](boundaries.tsv#L194) [L206](../../compiler/mesh_compiler/sm120_jit_codegen.py#L206) `_plan_num_warps` · Handoff · D09
  - `plan is None or int(plan.num_subgroups) <= 0`. Supply the priced subgroup, split and swizzle choices to every stage.
- [ ] [BND194](boundaries.tsv#L195) [L854](../../compiler/mesh_compiler/sm120_jit_codegen.py#L854) `_emit_indirect_ragged_ep_kernel` · Vocabulary · D07
  - `direction not in (IndirectDirection.DISPATCH, IndirectDirection.COMBINE)`. Reconcile expert dispatch and combine indices with the selected inverse routing.
- [ ] [BND195](boundaries.tsv#L196) [L1624](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1624) `_emit_scalar_expr_cuda` · Vocabulary · S06
  - Unary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND196](boundaries.tsv#L197) [L1635](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1635) `_emit_scalar_expr_cuda` · Vocabulary · S06
  - Binary operator outside the local scalar visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND197](boundaries.tsv#L198) [L1641](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1641) `_emit_scalar_expr_cuda` · Vocabulary · S06
  - Scalar node outside the local visitor. Compare scalar constructors, substitution, evaluation, derivative, local AIR, collective AIR and CUDA dispatch on the same operators.
- [ ] [BND198](boundaries.tsv#L199) [L1894](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1894) `lower_tile_monoid_to_sm120_cuda` · Vocabulary · D04
  - No C2 interval handler matched. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND199](boundaries.tsv#L200) [L1899](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1899) `lower_tile_monoid_to_sm120_cuda` · Vocabulary · D04
  - No remaining monoid combination matched. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND200](boundaries.tsv#L201) [L1910](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1910) `lower_chunked_c2_affine_scan_to_sm120_cuda` · Handoff · D09
  - `eff_plan is None`. Supply the priced subgroup, split and swizzle choices to every stage.

## compiler/mesh_compiler/sm120_nvrtc_runtime.py (3)

- [ ] [BND201](boundaries.tsv#L202) [L74](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L74) `emit_xor_reduce_stmts` · Vocabulary · D04
  - `tpl is None`. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND202](boundaries.tsv#L203) [L95](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L95) `cuda_codec_spec_type` · Vocabulary · B01
  - `spec.dtype not in _CUDA_CODEC_SPEC_DTYPES`. Use a common storage inventory for generated buffer specs and terminal byte layouts.
- [ ] [BND203](boundaries.tsv#L204) [L438](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L438) `Sm120NvrtcCacheBase.__init__` · Vocabulary · B07
  - `compiler_backend not in ('nvrtc', 'nvcc')`. Trace the requested compiler backend to the actual source compiler and cache entry.

## compiler/mesh_compiler/sm120_tc_jit.py (14)

- [ ] [BND204](boundaries.tsv#L205) [L166](../../compiler/mesh_compiler/sm120_tc_jit.py#L166) `_resolve_act_codomain` · Vocabulary · B06
  - `(prog is not None and prog.inputs) and (pa not in _ACT_ATOM_MAP)`. Resolve activation atoms and typed execution codomains from the same selected operands.
- [ ] [BND205](boundaries.tsv#L206) [L169](../../compiler/mesh_compiler/sm120_tc_jit.py#L169) `_resolve_act_codomain` · Vocabulary · B06
  - Neither explicit activation codomain nor typed input available. Resolve activation atoms and typed execution codomains from the same selected operands.
- [ ] [BND206](boundaries.tsv#L207) [L171](../../compiler/mesh_compiler/sm120_tc_jit.py#L171) `_resolve_act_codomain` · Vocabulary · B06
  - `c not in (ExecCodomain.BF16, ExecCodomain.I8, ExecCodomain.FP8, ExecCodomain.FP4, ExecCodomain.MIXED_BF16_NVFP4)`. Resolve activation atoms and typed execution codomains from the same selected operands.
- [ ] [BND207](boundaries.tsv#L208) [L204](../../compiler/mesh_compiler/sm120_tc_jit.py#L204) `_resolve_plan` · Handoff · D09
  - `eff is None`. Supply the priced subgroup, split and swizzle choices to every stage.
- [ ] [BND208](boundaries.tsv#L209) [L214](../../compiler/mesh_compiler/sm120_tc_jit.py#L214) `_build_smem_layout` · Handoff · D09
  - `plan is None and (swizzle_bits is None or swizzle_base is None or swizzle_shift is None)`. Supply the priced subgroup, split and swizzle choices to every stage.
- [ ] [BND209](boundaries.tsv#L210) [L757](../../compiler/mesh_compiler/sm120_tc_jit.py#L757) `_emit_unified_tc_gemm` · Specialization · B06
  - `(tspec is not None and isinstance(tspec.ozaki_spec, OzakiCrtCode)) and (eff_bk < 32 or eff_bk % 32 != 0)`. Price K steps and pipeline stages with register, shared memory and codec constraints before choosing a tile.
- [ ] [BND210](boundaries.tsv#L211) [L759](../../compiler/mesh_compiler/sm120_tc_jit.py#L759) `_emit_unified_tc_gemm` · Specialization · B06
  - `(tspec is not None and isinstance(tspec.ozaki_spec, OzakiCrtCode)) and (eff_stages < 2)`. Price K steps and pipeline stages with register, shared memory and codec constraints before choosing a tile.
- [ ] [BND211](boundaries.tsv#L212) [L935](../../compiler/mesh_compiler/sm120_tc_jit.py#L935) `_emit_unified_tc_gemm` · Specialization · B06
  - `(mr_entries) and (eff_bk < 32 or eff_bk % 32 != 0)`. Price K steps and pipeline stages with register, shared memory and codec constraints before choosing a tile.
- [ ] [BND212](boundaries.tsv#L213) [L937](../../compiler/mesh_compiler/sm120_tc_jit.py#L937) `_emit_unified_tc_gemm` · Specialization · B06
  - `(mr_entries) and (eff_stages < 2)`. Price K steps and pipeline stages with register, shared memory and codec constraints before choosing a tile.
- [ ] [BND213](boundaries.tsv#L214) [L942](../../compiler/mesh_compiler/sm120_tc_jit.py#L942) `_emit_unified_tc_gemm` · Specialization · B06
  - `(mr_entries) and (any((int(mc.row_pack) != ra or int(mc.col_pack) != rw for _, _, mc in mr_entries)))`. Retain heterogeneous pack factors and compatible matrix instructions or account for the cost of separate stages.
- [ ] [BND214](boundaries.tsv#L215) [L1317](../../compiler/mesh_compiler/sm120_tc_jit.py#L1317) `_emit_unified_tc_gemm` · Specialization · B06
  - `is_w_mxfp8 and (not use_w8a8_mxfp8_tc)`. Retain heterogeneous pack factors and compatible matrix instructions or account for the cost of separate stages.
- [ ] [BND215](boundaries.tsv#L216) [L1369](../../compiler/mesh_compiler/sm120_tc_jit.py#L1369) `_emit_unified_tc_gemm` · Specialization · B06
  - `(weight_micro is not None) and (eff_bk < 64 or eff_bk % 64 != 0)`. Price K steps and pipeline stages with register, shared memory and codec constraints before choosing a tile.
- [ ] [BND216](boundaries.tsv#L217) [L1780](../../compiler/mesh_compiler/sm120_tc_jit.py#L1780) `_resolve_fa_config` · Specialization · B04
  - `require_bkv64 and (bq != 64 or bkv != 64)`. Include forward and backward attention geometries and tail handling in the shared schedule.
- [ ] [BND217](boundaries.tsv#L218) [L1782](../../compiler/mesh_compiler/sm120_tc_jit.py#L1782) `_resolve_fa_config` · Specialization · B04
  - `bq != 64 or bkv not in (32, 64)`. Include forward and backward attention geometries and tail handling in the shared schedule.

## compiler/mesh_compiler/solved_graph_executor.py (2)

- [ ] [BND218](boundaries.tsv#L219) [L782](../../compiler/mesh_compiler/solved_graph_executor.py#L782) `prepare_graph_memory_layout` · Handoff · D02
  - `req_nb > int(e_nb)`. Derive physical output size including packed data, scaling and padding before assigning storage.
- [ ] [BND219](boundaries.tsv#L220) [L837](../../compiler/mesh_compiler/solved_graph_executor.py#L837) `BaseSolvedGraphExecutor._resolve_node_arch` · Handoff · C06
  - No explicit or solved architecture resolved. Bind the selected architecture to execution, AIR lowering and budgeted differentiation.

## compiler/mesh_compiler/solver_dispatch.py (7)

- [ ] [BND220](boundaries.tsv#L221) [L157](../../compiler/mesh_compiler/solver_dispatch.py#L157) `_nax_atom` · Vocabulary · B03
  - `atom not in _NAX_ATOM_STR`. Reconcile selectable NAX and probability atom tables with the emitting paths.
- [ ] [BND221](boundaries.tsv#L222) [L241](../../compiler/mesh_compiler/solver_dispatch.py#L241) `_emit_apple_nax_contract` · Specialization · D04
  - `(not is_sparse_moe and plan.exec_mode == ExecutionMode.CODEBOOK_SPACE and (cb_s > 0)) and (splits > 1)`. Include batched and codebook split alternatives and their actual recombination cost.
- [ ] [BND222](boundaries.tsv#L223) [L353](../../compiler/mesh_compiler/solver_dispatch.py#L353) `_emit_apple_nax_contract` · Specialization · D04
  - `(splits > 1) and (b_dim != 1)`. Include batched and codebook split alternatives and their actual recombination cost.
- [ ] [BND223](boundaries.tsv#L224) [L380](../../compiler/mesh_compiler/solver_dispatch.py#L380) `_parse_p_quant_atom` · Vocabulary · B03
  - No probability atom matched. Reconcile selectable NAX and probability atom tables with the emitting paths.
- [ ] [BND224](boundaries.tsv#L225) [L392](../../compiler/mesh_compiler/solver_dispatch.py#L392) `_emit_apple_nax_2c_stream` · Specialization · B04
  - `prog.kv_codec is not None or prog.indirect_domain is not None or prog.dual_view_kv is not None`. Keep KV, indirect and dual-view semantics when routing two-contract attention to a capable path.
- [ ] [BND225](boundaries.tsv#L226) [L749](../../compiler/mesh_compiler/solver_dispatch.py#L749) `solve_and_lower` · Feasibility · J07
  - `(prog.split_stage is not None and isinstance((orig_prog := prog.split_original_prog), TileMonoidProgram)) and (eff_plan is None)`. Attach local failures to the candidate and reconsider the surviving joint plans before concluding infeasibility.
- [ ] [BND226](boundaries.tsv#L227) [L762](../../compiler/mesh_compiler/solver_dispatch.py#L762) `solve_and_lower` · Feasibility · J07
  - `plan is None`. Attach local failures to the candidate and reconsider the surviving joint plans before concluding infeasibility.

## compiler/mesh_compiler/solver_ledger.py (3)

- [ ] [BND227](boundaries.tsv#L228) [L164](../../compiler/mesh_compiler/solver_ledger.py#L164) `LedgerReceipt.acknowledge` · Handoff · S07
  - `not reason or not isinstance(reason, str)`. Preserve the supplied reason with the consumed obligation. Current acknowledgement only adds the key to the consumed set.
- [ ] [BND228](boundaries.tsv#L229) [L362](../../compiler/mesh_compiler/solver_ledger.py#L362) `SolverLedger.remap_target` · Handoff · S07
  - `not reason`. Verify target remap provenance and actual consumers after sealed-ledger handoff.
- [ ] [BND229](boundaries.tsv#L230) [L481](../../compiler/mesh_compiler/solver_ledger.py#L481) `require_solver_ledger` · Handoff · S07
  - `not isinstance(obj, SolverLedger) or getattr(obj, '_seal', None) is not _LEDGER_SEAL`. Verify target remap provenance and actual consumers after sealed-ledger handoff.

## compiler/mesh_compiler/tile_air_lowering.py (14)

- [ ] [BND230](boundaries.tsv#L231) [L169](../../compiler/mesh_compiler/tile_air_lowering.py#L169) `_air_codec_buf_info` · Vocabulary · B01
  - `spec.dtype not in _CODEC_BUF_TABLE`. Use a common storage inventory for generated buffer specs and terminal byte layouts.
- [ ] [BND231](boundaries.tsv#L232) [L848](../../compiler/mesh_compiler/tile_air_lowering.py#L848) `_resolve_air_cap_for_lowering` · Handoff · C06
  - No capability or target architecture resolved. Bind the selected architecture to execution, AIR lowering and budgeted differentiation.
- [ ] [BND232](boundaries.tsv#L233) [L854](../../compiler/mesh_compiler/tile_air_lowering.py#L854) `_extract_attn_contracts` · Handoff · B04
  - `len(contracts) < 2`. Carry both contractions and the requested view through attention rewrites.
- [ ] [BND233](boundaries.tsv#L234) [L913](../../compiler/mesh_compiler/tile_air_lowering.py#L913) `_lower_c1_row_reduce_kernel` · Vocabulary · D04
  - `cir != WELFORD_COMBINE_IR`. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND234](boundaries.tsv#L235) [L970](../../compiler/mesh_compiler/tile_air_lowering.py#L970) `_init_kv_attn_state` · Specialization · B04
  - `d_k <= 0 or d_k % 64 != 0 or d_v <= 0 or (d_v % 64 != 0)`. Model tails, unequal head sizes and partial rotary blocks without discarding the requested view.
- [ ] [BND235](boundaries.tsv#L236) [L1062](../../compiler/mesh_compiler/tile_air_lowering.py#L1062) `_lower_c1_online_softmax_dual_view_kernel` · Handoff · B04
  - `dv is None`. Carry both contractions and the requested view through attention rewrites.
- [ ] [BND236](boundaries.tsv#L237) [L1066](../../compiler/mesh_compiler/tile_air_lowering.py#L1066) `_lower_c1_online_softmax_dual_view_kernel` · Specialization · B04
  - `D != int(pv_node.n) or D % 2 != 0`. Model tails, unequal head sizes and partial rotary blocks without discarding the requested view.
- [ ] [BND237](boundaries.tsv#L238) [L1533](../../compiler/mesh_compiler/tile_air_lowering.py#L1533) `_rms_norm_common_meta` · Handoff · D09
  - `tile_plan is None or int(tile_plan.num_subgroups) <= 0`. Supply the priced subgroup, split and swizzle choices to every stage.
- [ ] [BND238](boundaries.tsv#L239) [L2768](../../compiler/mesh_compiler/tile_air_lowering.py#L2768) `_lower_program_into_builder` · Vocabulary · D04
  - Unhandled split-stage combination. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND239](boundaries.tsv#L240) [L2775](../../compiler/mesh_compiler/tile_air_lowering.py#L2775) `_lower_program_into_builder` · Vocabulary · D04
  - Unhandled split-stage combination. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND240](boundaries.tsv#L241) [L2782](../../compiler/mesh_compiler/tile_air_lowering.py#L2782) `_lower_program_into_builder` · Vocabulary · D04
  - Neither supported indirect domain matched. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND241](boundaries.tsv#L242) [L2812](../../compiler/mesh_compiler/tile_air_lowering.py#L2812) `_lower_program_into_builder` · Vocabulary · D04
  - No remaining AIR monoid lowering matched. Compare unsplit, split and recomposed monoids and indirect domains across terminals.
- [ ] [BND242](boundaries.tsv#L243) [L2865](../../compiler/mesh_compiler/tile_air_lowering.py#L2865) `compile_tile_monoid_air_metallib` · Handoff · B04
  - `not programs`. Separate a zero-dispatch program from a missing batch of AIR artifacts.
- [ ] [BND243](boundaries.tsv#L244) [L2964](../../compiler/mesh_compiler/tile_air_lowering.py#L2964) `compile_chunked_c2_affine_scan_air_metallib` · Handoff · D09
  - `eff_plan is None`. Supply the priced subgroup, split and swizzle choices to every stage.

## compiler/mesh_compiler/tile_graph_ad.py (3)

- [ ] [BND244](boundaries.tsv#L245) [L804](../../compiler/mesh_compiler/tile_graph_ad.py#L804) `_ReverseModeEmitter._vjp_index_map` · Vocabulary · S06
  - Index map outside VJP rules. Propagate every active index map and operation through its source adjoint and terminal lowering.
- [ ] [BND245](boundaries.tsv#L246) [L1061](../../compiler/mesh_compiler/tile_graph_ad.py#L1061) `_ReverseModeEmitter.emit_vjp` · Vocabulary · S06
  - `any((i in self.needs_grad for i in nd.inputs if i is not None))`. Propagate every active index map and operation through its source adjoint and terminal lowering.
- [ ] [BND246](boundaries.tsv#L247) [L1243](../../compiler/mesh_compiler/tile_graph_ad.py#L1243) `differentiate_mesh_ir_graph` · Handoff · C06
  - `memory_budget_bytes is not None and node_arch is None`. Bind the selected architecture to execution, AIR lowering and budgeted differentiation.

## compiler/mesh_compiler/tile_monoid_ir.py (2)

- [ ] [BND247](boundaries.tsv#L248) [L223](../../compiler/mesh_compiler/tile_monoid_ir.py#L223) `LayoutMorphism.emit_swizzle_expr` · Vocabulary · S05
  - `t not in ('cuda', 'msl', 'air')`. Preserve permutation and alignment when expressing the solved swizzle in each terminal.
- [ ] [BND248](boundaries.tsv#L249) [L2376](../../compiler/mesh_compiler/tile_monoid_ir.py#L2376) `_price_tile_candidates` · Feasibility · J07
  - `not cands`. Attach local failures to the candidate and reconsider the surviving joint plans before concluding infeasibility.

## compiler/mesh_compiler/tile_morphism_ir.py (1)

- [ ] [BND249](boundaries.tsv#L250) [L77](../../compiler/mesh_compiler/tile_morphism_ir.py#L77) `TileIndexSpace.__post_init__` · Handoff · D03
  - `not self.strata_extents`. Represent zero support explicitly and preserve occurrence indexing across partitioning.

## compiler/mesh_compiler/vreg_verifier.py (2)

- [X] [BND250](boundaries.tsv#L251) [L76](../../compiler/mesh_compiler/vreg_verifier.py#L76) `KernelLaunchContract.validate_launch` · Invariant · B07
  - `self.required_block_dim is not None and block_dim is not None and (tuple((int(x) for x in block_dim)) != self.required_block_dim)`. Check the concrete launch against the selected block and memory floor. Distinguish local consistency from device capacity and plan recovery.
- [X] [BND251](boundaries.tsv#L252) [L82](../../compiler/mesh_compiler/vreg_verifier.py#L82) `KernelLaunchContract.validate_launch` · Invariant · B07
  - `int(smem_bytes) < need`. Check the concrete launch against the selected block and memory floor. Distinguish local consistency from device capacity and plan recovery.
