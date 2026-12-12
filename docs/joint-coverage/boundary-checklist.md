# Diagnostic sites

[Joint compiler closure](../checklists/14-joint-compiler-closure.md) · [Audit](README.md) · 251 records

For each site, locate the owner in current source and record the triggering input, stage and affected alternatives. Resolve a reachable omission through the common pipeline. For a necessary invariant, show why it holds and how valid alternatives continue. For removed or unreachable sites, cite the replacement or proof. A diagnostic alone does not establish a bug.

IDs follow the archived TSV order. Source lines refer to the audit snapshot and may move. Each box tracks reconciliation in the joint compiler. Apply the review rules in checklist 14. Append new IDs without renumbering existing entries.

## bin/mesh-pareto-certify.py (1)

- [ ] [BND001](boundaries.tsv#L2) [L945](../../bin/mesh-pareto-certify.py#L945) ` _build_ir ` · conditional · ` ValueError(f'Unsupported topology {spec.topology!r}') `

## bin/mesh_pareto_dist.py (5)

- [ ] [BND002](boundaries.tsv#L3) [L167](../../bin/mesh_pareto_dist.py#L167) ` _compile_metal_tp_shard ` · conditional · ` RuntimeError(f'TP shard dispatch {dispatch.op_id} requires bindings outside MetalCollectiveStage') `
- [ ] [BND003](boundaries.tsv#L4) [L236](../../bin/mesh_pareto_dist.py#L236) ` run_metal_dist_worker ` · conditional · ` ValueError(f'vcoll_allgatherv requires len(shard_rows)=={ws}, got {sh_rows}') `
- [ ] [BND004](boundaries.tsv#L5) [L242](../../bin/mesh_pareto_dist.py#L242) ` run_metal_dist_worker ` · conditional · ` ValueError(f'vcoll_reducescatterv requires len(shard_rows)=={ws}, got {sh_rows}') `
- [ ] [BND005](boundaries.tsv#L6) [L433](../../bin/mesh_pareto_dist.py#L433) ` run_metal_dist_worker ` · conditional · ` RuntimeError(f'{mode} measurement requires persistent_icb, got {executor.active_transport}') `
- [ ] [BND006](boundaries.tsv#L7) [L1966](../../bin/mesh_pareto_dist.py#L1966) ` _discover_m6_cluster_tcp_nodes ` · conditional · ` RuntimeError('M6 cluster discovery requires repo_root pointing to etc/fleet-ops-roster.json') `

## bin/mesh_pareto_stats.py (1)

- [ ] [BND007](boundaries.tsv#L8) [L103](../../bin/mesh_pareto_stats.py#L103) ` KVectorMoments.from_samples ` · conditional · ` ValueError('KVectorMoments.from_samples requires at least 1 sample') `

## compiler/mesh_compiler/abi_schema.py (10)

- [ ] [BND008](boundaries.tsv#L9) [L568](../../compiler/mesh_compiler/abi_schema.py#L568) ` resolve_tile_wire_codec ` · conditional · ` ValueError(f'Unsupported wire_codec={codec!r}') `
- [ ] [BND009](boundaries.tsv#L10) [L574](../../compiler/mesh_compiler/abi_schema.py#L574) ` resolve_tile_wire_codec ` · conditional · ` ValueError(f'Unsupported wire_codec={codec!r}') `
- [ ] [BND010](boundaries.tsv#L11) [L595](../../compiler/mesh_compiler/abi_schema.py#L595) ` resolve_tile_index_mode ` · conditional · ` ValueError(f'Unsupported index_mode={mode!r}') `
- [ ] [BND011](boundaries.tsv#L12) [L601](../../compiler/mesh_compiler/abi_schema.py#L601) ` resolve_tile_monoid_op ` · conditional · ` ValueError(f'Unsupported monoid_op={monoid!r}') `
- [ ] [BND012](boundaries.tsv#L13) [L762](../../compiler/mesh_compiler/abi_schema.py#L762) ` wire_row_bytes ` · conditional · ` ValueError(f'Unsupported wire_codec={wire_codec!r}') `
- [ ] [BND013](boundaries.tsv#L14) [L769](../../compiler/mesh_compiler/abi_schema.py#L769) ` normalize_rope_layout ` · conditional · ` ValueError(f'Unsupported rope_layout={layout!r}') `
- [ ] [BND014](boundaries.tsv#L15) [L771](../../compiler/mesh_compiler/abi_schema.py#L771) ` normalize_rope_layout ` · conditional · ` ValueError(f'Unsupported rope_layout code={layout!r}') `
- [ ] [BND015](boundaries.tsv#L16) [L774](../../compiler/mesh_compiler/abi_schema.py#L774) ` normalize_rope_layout ` · conditional · ` ValueError(f'Unsupported rope_layout={layout!r}') `
- [ ] [BND016](boundaries.tsv#L17) [L791](../../compiler/mesh_compiler/abi_schema.py#L791) ` kv_half_data_bytes ` · conditional · ` ValueError(f'Unsupported KV bits={bits!r} for quantum={quantum}') `
- [ ] [BND017](boundaries.tsv#L18) [L847](../../compiler/mesh_compiler/abi_schema.py#L847) ` kv_slot_bytes ` · conditional · ` ValueError(f'Unsupported KV codec_id={codec_id!r}') `

## compiler/mesh_compiler/air_emitter.py (37)

- [ ] [BND018](boundaries.tsv#L19) [L353](../../compiler/mesh_compiler/air_emitter.py#L353) ` emit_scalar_expr_air_ssa._emit ` · conditional · ` ValueError(f'Unsupported AIR ScalarUnary op={op!r}') `
- [ ] [BND019](boundaries.tsv#L20) [L391](../../compiler/mesh_compiler/air_emitter.py#L391) ` emit_scalar_expr_air_ssa._emit ` · conditional · ` ValueError(f'Unsupported AIR ScalarBinary op={bop!r}') `
- [ ] [BND020](boundaries.tsv#L21) [L398](../../compiler/mesh_compiler/air_emitter.py#L398) ` emit_scalar_expr_air_ssa._emit ` · conditional · ` TypeError(f'Unsupported AIR ScalarExpr: {type(e)!r}') `
- [ ] [BND021](boundaries.tsv#L22) [L1499](../../compiler/mesh_compiler/air_emitter.py#L1499) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}): split_k={sk} requires M_exact') `
- [ ] [BND022](boundaries.tsv#L23) [L1511](../../compiler/mesh_compiler/air_emitter.py#L1511) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Unsupported codebook geometry K={K}, S={S}, G={G}') `
- [ ] [BND023](boundaries.tsv#L24) [L1513](../../compiler/mesh_compiler/air_emitter.py#L1513) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Unsupported codebook tile BM={BM}, BN={BN}, nsg={nsg}') `
- [ ] [BND024](boundaries.tsv#L25) [L1640](../../compiler/mesh_compiler/air_emitter.py#L1640) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Ozaki-III split_k={sk} requires n_blk={n_blk} divisible by split_k') `
- [ ] [BND025](boundaries.tsv#L26) [L1972](../../compiler/mesh_compiler/air_emitter.py#L1972) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f"Unsupported publish_wire_codec={publish_wire_codec!r}; expected 'bf16' or a compressed CodecExpr wire codec") `
- [ ] [BND026](boundaries.tsv#L27) [L1975](../../compiler/mesh_compiler/air_emitter.py#L1975) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Unsupported pack_mode={pack_mode!r}; expected row_pack, col_pack in (1, 2, 3)') `
- [ ] [BND027](boundaries.tsv#L28) [L1977](../../compiler/mesh_compiler/air_emitter.py#L1977) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Unsupported NAX tile BM={BM}, BN={BN}, nsg={nsg}') `
- [ ] [BND028](boundaries.tsv#L29) [L2003](../../compiler/mesh_compiler/air_emitter.py#L2003) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Mixed-radix pack_mode={pack_mode!r} requires direct i8 mode, got atom_a={atom_a!r}, has_tg_micro={has_tg_micro}') `
- [ ] [BND029](boundaries.tsv#L30) [L2011](../../compiler/mesh_compiler/air_emitter.py#L2011) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'NAX i8@i4 direct requires TensorOps ABI v2, got abi_version={self.cap.abi_version}') `
- [ ] [BND030](boundaries.tsv#L31) [L2013](../../compiler/mesh_compiler/air_emitter.py#L2013) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError('emit_nax_composed_gemm with trans_a=True requires M_exact') `
- [ ] [BND031](boundaries.tsv#L32) [L2015](../../compiler/mesh_compiler/air_emitter.py#L2015) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'NAX i8@i4 with trans_b=False requires even N={N} and n_col_offset={n_col_offset}') `
- [ ] [BND032](boundaries.tsv#L33) [L2036](../../compiler/mesh_compiler/air_emitter.py#L2036) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}) requires explicit bk_step or plan.bk for TG CodecMicroIR decode') `
- [ ] [BND033](boundaries.tsv#L34) [L2039](../../compiler/mesh_compiler/air_emitter.py#L2039) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'NAX pipelined TG GEMM requires power-of-two bk_step>=64, got {eff_bk}') `
- [ ] [BND034](boundaries.tsv#L35) [L2046](../../compiler/mesh_compiler/air_emitter.py#L2046) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError('sparse_gather_a=True requires sparse_tiles=True') `
- [ ] [BND035](boundaries.tsv#L36) [L2048](../../compiler/mesh_compiler/air_emitter.py#L2048) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError('sparse_tiles=True does not support trans_a=True') `
- [ ] [BND036](boundaries.tsv#L37) [L2054](../../compiler/mesh_compiler/air_emitter.py#L2054) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'Unsupported shape K={K}, N={N} off={n_col_offset} for BN={BN}') `
- [ ] [BND037](boundaries.tsv#L38) [L2084](../../compiler/mesh_compiler/air_emitter.py#L2084) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'publish_wire_codec={pwc!r} requires pub_mode with 64-aligned LN={LN} and N={N}') `
- [ ] [BND038](boundaries.tsv#L39) [L2086](../../compiler/mesh_compiler/air_emitter.py#L2086) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}) requires explicit sram_budget_bytes operand for TG-SRAM budgeting; refusing magic default') `
- [ ] [BND039](boundaries.tsv#L40) [L2167](../../compiler/mesh_compiler/air_emitter.py#L2167) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}): split_k={sk} with skip_mask_block={smb} requires k_lo_slice={k_lo_slice} divisible by skip_mask_block') `
- [ ] [BND040](boundaries.tsv#L41) [L2169](../../compiler/mesh_compiler/air_emitter.py#L2169) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}): direct tiled split_k={sk} requires k_lo_slice={k_lo_slice} divisible by a_bk={a_bk}') `
- [ ] [BND041](boundaries.tsv#L42) [L2408](../../compiler/mesh_compiler/air_emitter.py#L2408) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'multi_mr split_k={sk} requires stratum skl={skl} divisible by split_k') `
- [ ] [BND042](boundaries.tsv#L43) [L2412](../../compiler/mesh_compiler/air_emitter.py#L2412) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'multi_mr skip_mask_block={smb} requires sk0={sk0} and skl_s={skl_s} divisible by skip_mask_block') `
- [ ] [BND043](boundaries.tsv#L44) [L2615](../../compiler/mesh_compiler/air_emitter.py#L2615) ` AirModuleBuilder.emit_nax_composed_gemm ` · conditional · ` ValueError(f'emit_nax_composed_gemm({name!r}): direct split_k={sk} requires trans_a=False, trans_b=True') `
- [ ] [BND044](boundaries.tsv#L45) [L3194](../../compiler/mesh_compiler/air_emitter.py#L3194) ` AirModuleBuilder.emit_sparse_gather_rows ` · conditional · ` ValueError(f'emit_sparse_gather_rows requires 16-byte aligned row_bytes={row_bytes}') `
- [ ] [BND045](boundaries.tsv#L46) [L3245](../../compiler/mesh_compiler/air_emitter.py#L3245) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) requires sc.schedule (solved StreamingSoftmaxSchedule)') `
- [ ] [BND046](boundaries.tsv#L47) [L3247](../../compiler/mesh_compiler/air_emitter.py#L3247) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) does not support index_gather; refusing to silently drop it') `
- [ ] [BND047](boundaries.tsv#L48) [L3249](../../compiler/mesh_compiler/air_emitter.py#L3249) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) does not support adjoint_scatter; refusing to silently drop it') `
- [ ] [BND048](boundaries.tsv#L49) [L3253](../../compiler/mesh_compiler/air_emitter.py#L3253) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) unsupported q_domain={q_dom!r}; dense INT8_SYM materialization is forbidden') `
- [ ] [BND049](boundaries.tsv#L50) [L3256](../../compiler/mesh_compiler/air_emitter.py#L3256) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) unsupported k_domain={k_dom!r}; expected single-stratum {TensorAtom.BF16!r}') `
- [ ] [BND050](boundaries.tsv#L51) [L3258](../../compiler/mesh_compiler/air_emitter.py#L3258) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) unsupported v_domain={v_dom!r}; PV cooperative matmul requires single-stratum BF16') `
- [ ] [BND051](boundaries.tsv#L52) [L3260](../../compiler/mesh_compiler/air_emitter.py#L3260) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f"emit_streaming_softmax({name!r}) unsupported p_quant_atom={getattr(sched, 'p_quant_atom', None)!r}; PV cooperative matmul requires BF16") `
- [ ] [BND052](boundaries.tsv#L53) [L3269](../../compiler/mesh_compiler/air_emitter.py#L3269) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) requires num_warps/num_subgroups==4 for 4-SG NAX kernel, got {num_warps}') `
- [ ] [BND053](boundaries.tsv#L54) [L3290](../../compiler/mesh_compiler/air_emitter.py#L3290) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax({name!r}) requires explicit bv_tile or plan.bn; refusing heuristic BV fallback') `
- [ ] [BND054](boundaries.tsv#L55) [L3292](../../compiler/mesh_compiler/air_emitter.py#L3292) ` AirModuleBuilder.emit_streaming_softmax ` · conditional · ` ValueError(f'emit_streaming_softmax requires BV in (32, 64, 128), got BV={BV}') `

## compiler/mesh_compiler/air_stratum_gemm.py (4)

- [ ] [BND055](boundaries.tsv#L56) [L221](../../compiler/mesh_compiler/air_stratum_gemm.py#L221) ` emit_stratum_gemm ` · conditional · ` ValueError('Per-stratum contraction requires solved extents and bilinear products') `
- [ ] [BND056](boundaries.tsv#L57) [L223](../../compiler/mesh_compiler/air_stratum_gemm.py#L223) ` emit_stratum_gemm ` · conditional · ` ValueError('Per-stratum contraction requires the target SIMD width') `
- [ ] [BND057](boundaries.tsv#L58) [L226](../../compiler/mesh_compiler/air_stratum_gemm.py#L226) ` emit_stratum_gemm ` · conditional · ` ValueError(f'No packed NAX operands for strata {sorted(unsupported)}') `
- [ ] [BND058](boundaries.tsv#L59) [L361](../../compiler/mesh_compiler/air_stratum_gemm.py#L361) ` emit_stratum_gemm.emit_product ` · conditional · ` ValueError('Scalar-output stratum requires real Ozaki channels') `

## compiler/mesh_compiler/algebra.py (6)

- [ ] [BND059](boundaries.tsv#L60) [L217](../../compiler/mesh_compiler/algebra.py#L217) ` eval_scalar_expr ` · conditional · ` ValueError(f'Unsupported ScalarUnary op={uop!r}') `
- [ ] [BND060](boundaries.tsv#L61) [L233](../../compiler/mesh_compiler/algebra.py#L233) ` eval_scalar_expr ` · conditional · ` ValueError(f'Unsupported ScalarBinary op={bop!r}') `
- [ ] [BND061](boundaries.tsv#L62) [L240](../../compiler/mesh_compiler/algebra.py#L240) ` eval_scalar_expr ` · conditional · ` TypeError(f'Unsupported ScalarExpr: {type(expr)!r}') `
- [ ] [BND062](boundaries.tsv#L63) [L609](../../compiler/mesh_compiler/algebra.py#L609) ` scalar_expr_subst ` · conditional · ` TypeError(f'Unsupported ScalarExpr: {type(expr)!r}') `
- [ ] [BND063](boundaries.tsv#L64) [L697](../../compiler/mesh_compiler/algebra.py#L697) ` scalar_expr_diff ` · conditional · ` ValueError(f'Unsupported symbolic derivative for binary op={op!r}') `
- [ ] [BND064](boundaries.tsv#L65) [L749](../../compiler/mesh_compiler/algebra.py#L749) ` scalar_expr_diff ` · conditional · ` ValueError(f'Unsupported symbolic derivative for unary op={uop!r}') `

## compiler/mesh_compiler/basis_gauge_types.py (7)

- [ ] [BND065](boundaries.tsv#L66) [L325](../../compiler/mesh_compiler/basis_gauge_types.py#L325) ` check_c1_monoid ` · conditional · ` _fail(f'C1_WELFORD requires Unit gauge, got {x.pretty()}', monoid.value, '(Identity|FWHT64, Unit)', x.pretty()) `
- [ ] [BND066](boundaries.tsv#L67) [L330](../../compiler/mesh_compiler/basis_gauge_types.py#L330) ` check_c2_matrix_scan ` · conditional · ` _fail(f'C2_MATRIX_SCAN requires (Identity, Unit), got {b.pretty()}', MonoidAlgebraClass.C2_MATRIX_SCAN.value, '(Identity, Unit)', b.pretty()) `
- [ ] [BND067](boundaries.tsv#L68) [L341](../../compiler/mesh_compiler/basis_gauge_types.py#L341) ` check_c2_affine_scan ` · conditional · ` _fail(f'C2_AFFINE_SCAN(diag) requires Identity basis, got {b.pretty()}', 'c2_affine_scan[diag]', '(Identity, AnyGauge)', b.pretty()) `
- [ ] [BND068](boundaries.tsv#L69) [L347](../../compiler/mesh_compiler/basis_gauge_types.py#L347) ` check_c0_order_monoid ` · conditional · ` _fail(f'{monoid.value} requires (Identity, Unit | PositiveDiag), got {x.pretty()}', monoid.value, '(Identity, Unit | PositiveDiag)', x.pretty()) `
- [ ] [BND069](boundaries.tsv#L70) [L352](../../compiler/mesh_compiler/basis_gauge_types.py#L352) ` check_rms_norm ` · conditional · ` _fail(f'RMSNorm requires Unit gauge, got {x.pretty()}', 'rms_norm', '(Identity|FWHT64|RoPE, Unit)', x.pretty()) `
- [ ] [BND070](boundaries.tsv#L71) [L377](../../compiler/mesh_compiler/basis_gauge_types.py#L377) ` check_monoid_fold ` · conditional · ` _fail(f'{monoid} requires a canonical frame', monoid.value, '(Identity, Unit)', x.pretty()) `
- [ ] [BND071](boundaries.tsv#L72) [L557](../../compiler/mesh_compiler/basis_gauge_types.py#L557) ` type_check_program ` · conditional · ` _fail(f'Product monoid {raw_mk!r} requires (Identity, Unit), got {active.pretty()}', 'c0_prod', '(Identity, Unit)', active.pretty()) `

## compiler/mesh_compiler/bisim_rewrites.py (1)

- [ ] [BND072](boundaries.tsv#L73) [L386](../../compiler/mesh_compiler/bisim_rewrites.py#L386) ` FabricCodecCostModel._resolve_node_dram_and_launch ` · conditional · ` ValueError('FabricCodecCostModel requires explicit node_arch, fabric with node_arches, or (default_dram_bw_gbs, default_launch_us)') `

## compiler/mesh_compiler/codec_algebra.py (12)

- [ ] [BND073](boundaries.tsv#L74) [L67](../../compiler/mesh_compiler/codec_algebra.py#L67) ` KVViewSpec.validate ` · conditional · ` NoFeasiblePlanError('SHARED_PAYLOAD_DUAL_VIEW requires has_k_norm or has_k_rope') `
- [ ] [BND074](boundaries.tsv#L75) [L205](../../compiler/mesh_compiler/codec_algebra.py#L205) ` CodecAtom.__post_init__ ` · conditional · ` ValueError('Explicit scale formats on CodecAtom require a supported block layout') `
- [ ] [BND075](boundaries.tsv#L76) [L335](../../compiler/mesh_compiler/codec_algebra.py#L335) ` _checked_k_permutation ` · conditional · ` ValueError(f'BlockSplitSum requires a permutation of all {width} K coordinates') `
- [ ] [BND076](boundaries.tsv#L77) [L1122](../../compiler/mesh_compiler/codec_algebra.py#L1122) ` _bpe_of ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND077](boundaries.tsv#L78) [L1341](../../compiler/mesh_compiler/codec_algebra.py#L1341) ` _leaf_moments ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND078](boundaries.tsv#L79) [L1450](../../compiler/mesh_compiler/codec_algebra.py#L1450) ` codec_roofline_factors ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND079](boundaries.tsv#L80) [L2313](../../compiler/mesh_compiler/codec_algebra.py#L2313) ` WaterfillingBreakpointTable.dispatch_blocks_online ` · conditional · ` NoFeasiblePlanError('dispatch_blocks_online requires non-empty block_energies and breakpoints') `
- [ ] [BND080](boundaries.tsv#L81) [L2455](../../compiler/mesh_compiler/codec_algebra.py#L2455) ` _build_breakpoints ` · conditional · ` NoFeasiblePlanError('synthesize_waterfilling_breakpoint_table requires non-empty codec_pool') `
- [ ] [BND081](boundaries.tsv#L82) [L2863](../../compiler/mesh_compiler/codec_algebra.py#L2863) ` solve_compositional_codec_dp ` · conditional · ` NoFeasiblePlanError('solve_compositional_codec_dp requires measured TensorMoments (is_measured=True)') `
- [ ] [BND082](boundaries.tsv#L83) [L2920](../../compiler/mesh_compiler/codec_algebra.py#L2920) ` solve_compositional_codec_dp ` · conditional · ` NoFeasiblePlanError(f'solve_compositional_codec_dp(require_measured=True) requires measured channel_energies of length {kt}') `
- [ ] [BND083](boundaries.tsv#L84) [L3430](../../compiler/mesh_compiler/codec_algebra.py#L3430) ` adjoint_codec_expr ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND084](boundaries.tsv#L85) [L3453](../../compiler/mesh_compiler/codec_algebra.py#L3453) ` is_homomorphic_for_monoid ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `

## compiler/mesh_compiler/codec_micro_ir.py (16)

- [ ] [BND085](boundaries.tsv#L86) [L318](../../compiler/mesh_compiler/codec_micro_ir.py#L318) ` _LowerBuilder._compact_stratum_specs ` · conditional · ` ValueError(f'BlockSplitSum inner Hadamard OrthoWrap requires power-of-two stratum width >= 2, got width={w_s}') `
- [ ] [BND086](boundaries.tsv#L87) [L595](../../compiler/mesh_compiler/codec_micro_ir.py#L595) ` _LowerBuilder.lower_decode ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND087](boundaries.tsv#L88) [L827](../../compiler/mesh_compiler/codec_micro_ir.py#L827) ` _LowerBuilder.lower_encode ` · conditional · ` TypeError(f'Unsupported CodecExpr: {type(expr)}') `
- [ ] [BND088](boundaries.tsv#L89) [L1030](../../compiler/mesh_compiler/codec_micro_ir.py#L1030) ` CodecMicroEmitter.emit ` · explicit · ` NotImplementedError('INT8 scale reduction spans more than one codec micro-tile') `
- [ ] [BND089](boundaries.tsv#L90) [L1036](../../compiler/mesh_compiler/codec_micro_ir.py#L1036) ` CodecMicroEmitter.emit ` · explicit · ` NotImplementedError('Residual radix encoding requires the per-stratum base scale') `
- [ ] [BND090](boundaries.tsv#L91) [L1040](../../compiler/mesh_compiler/codec_micro_ir.py#L1040) ` CodecMicroEmitter.emit ` · explicit · ` NotImplementedError(f'Unsupported CodecMicroOp {type(op).__name__} in {type(be).__name__}') `
- [ ] [BND091](boundaries.tsv#L92) [L1083](../../compiler/mesh_compiler/codec_micro_ir.py#L1083) ` AirSsaBackend.begin ` · conditional · ` ValueError("emit_codec_air_ssa_i8 requires direction='decode'") `
- [ ] [BND092](boundaries.tsv#L93) [L1589](../../compiler/mesh_compiler/codec_micro_ir.py#L1589) ` AirSsaBackend.dequant_atom ` · explicit · ` NotImplementedError(f"DequantAtomOp(atom_kind={ak!r}) cannot be lowered in CodecAirVisitor(codomain='i8')") `
- [ ] [BND093](boundaries.tsv#L94) [L1806](../../compiler/mesh_compiler/codec_micro_ir.py#L1806) ` AirSsaBackend.apply_scale ` · explicit · ` NotImplementedError(f"ScaleApplyOp(scale_fmt={op.scale_fmt!r}, global_scale_mode={op.global_scale_mode!r}) cannot be lowered in CodecAirVisitor(codomain='i8')") `
- [ ] [BND094](boundaries.tsv#L95) [L1915](../../compiler/mesh_compiler/codec_micro_ir.py#L1915) ` AirSsaBackend.apply_ortho ` · explicit · ` NotImplementedError(f"OrthoTransformOp(kind={op.kind!r}) cannot be lowered in CodecAirVisitor(codomain='i8')") `
- [ ] [BND095](boundaries.tsv#L96) [L1916](../../compiler/mesh_compiler/codec_micro_ir.py#L1916) ` AirSsaBackend.apply_ortho ` · explicit · ` NotImplementedError(f'Unsupported OrthoTransformOp(kind={op.kind!r}) in CodecAirVisitor') `
- [ ] [BND096](boundaries.tsv#L97) [L2031](../../compiler/mesh_compiler/codec_micro_ir.py#L2031) ` AirSsaBackend.combine_strata ` · conditional · ` ValueError("CombineStrataOp(op='fma') requires residual_scale_buf and >=2 sources") `
- [ ] [BND097](boundaries.tsv#L98) [L2041](../../compiler/mesh_compiler/codec_micro_ir.py#L2041) ` AirSsaBackend.combine_strata ` · explicit · ` NotImplementedError(f'Unsupported CombineStrataOp(op={op.op!r}) in CodecAirVisitor') `
- [ ] [BND098](boundaries.tsv#L99) [L3735](../../compiler/mesh_compiler/codec_micro_ir.py#L3735) ` emit_codec_air_ssa ` · conditional · ` ValueError(f"Unsupported target_atom={target_atom!r}; expected 'bf16', 'f32', or 'i8'") `
- [ ] [BND099](boundaries.tsv#L100) [L4573](../../compiler/mesh_compiler/codec_micro_ir.py#L4573) ` emit_waterfilling_dispatch_air_ssa ` · conditional · ` ValueError('Cannot emit AIR waterfilling dispatch for empty WaterfillingBreakpointTable') `
- [ ] [BND100](boundaries.tsv#L101) [L4675](../../compiler/mesh_compiler/codec_micro_ir.py#L4675) ` emit_waterfilling_dispatch_cuda ` · conditional · ` ValueError('Cannot emit CUDA waterfilling dispatch for empty WaterfillingBreakpointTable') `

## compiler/mesh_compiler/codec_optimizer.py (10)

- [ ] [BND101](boundaries.tsv#L102) [L137](../../compiler/mesh_compiler/codec_optimizer.py#L137) ` _build_layer_frontier ` · conditional · ` NoFeasiblePlanError(f'Layer {spec.name!r} requires measured channel_norms of length {kt} when require_measured=True') `
- [ ] [BND102](boundaries.tsv#L103) [L406](../../compiler/mesh_compiler/codec_optimizer.py#L406) ` optimize_network_codecs ` · conditional · ` NoFeasiblePlanError('No feasible network codec plan: ' + '; '.join(viols)) `
- [ ] [BND103](boundaries.tsv#L104) [L646](../../compiler/mesh_compiler/codec_optimizer.py#L646) ` quantize_nvfp4_2d ` · conditional · ` ValueError(f'NVFP4 requires K % 16 == 0, got {k}') `
- [ ] [BND104](boundaries.tsv#L105) [L798](../../compiler/mesh_compiler/codec_optimizer.py#L798) ` _quantize_atom_2d ` · conditional · ` ValueError(f'Unsupported atom: {atom_id.name}') `
- [ ] [BND105](boundaries.tsv#L106) [L1073](../../compiler/mesh_compiler/codec_optimizer.py#L1073) ` _fwht_pow2_torch ` · conditional · ` ValueError(f'_fwht_pow2_torch requires power-of-2 width, got {w}') `
- [ ] [BND106](boundaries.tsv#L107) [L1290](../../compiler/mesh_compiler/codec_optimizer.py#L1290) ` _pack_streams_recursive ` · conditional · ` ValueError(f'BlockSplitSum inner Hadamard OrthoWrap requires power-of-two stratum width >= 2, got width={w_s}') `
- [ ] [BND107](boundaries.tsv#L108) [L1445](../../compiler/mesh_compiler/codec_optimizer.py#L1445) ` _pack_streams_recursive ` · conditional · ` ValueError(f'pack_codec_streams_for_micro_ir: unsupported CodecExpr {expr!r}') `
- [ ] [BND108](boundaries.tsv#L109) [L1477](../../compiler/mesh_compiler/codec_optimizer.py#L1477) ` fwht64_blocks ` · conditional · ` ValueError('fwht64_blocks requires ndim >= 1') `
- [ ] [BND109](boundaries.tsv#L110) [L1627](../../compiler/mesh_compiler/codec_optimizer.py#L1627) ` _quant_sim_2d ` · conditional · ` ValueError(f'Unsupported simulation codec: {codec!r}') `
- [ ] [BND110](boundaries.tsv#L111) [L2423](../../compiler/mesh_compiler/codec_optimizer.py#L2423) ` absorb_fwht64_into_linear_weight ` · conditional · ` ValueError("norm_weight requires side in ('in', 'both')") `

## compiler/mesh_compiler/contract_ir.py (3)

- [ ] [BND111](boundaries.tsv#L112) [L138](../../compiler/mesh_compiler/contract_ir.py#L138) ` MixedTensorDomain.to_codec_expr ` · conditional · ` ValueError('MixedTensorDomain.to_codec_expr requires at least one stratum') `
- [ ] [BND112](boundaries.tsv#L113) [L297](../../compiler/mesh_compiler/contract_ir.py#L297) ` TensorContract.from_matmul ` · conditional · ` ValueError(f'TensorContract.from_matmul requires rank >= 2, got {sh_a} x {sh_b}') `
- [ ] [BND113](boundaries.tsv#L114) [L378](../../compiler/mesh_compiler/contract_ir.py#L378) ` IndexGatherSpec.topology_id ` · conditional · ` ValueError(f'Unsupported IndexGatherSpec topology: {self.topology!r}') `

## compiler/mesh_compiler/dyadic_refinement.py (2)

- [ ] [BND114](boundaries.tsv#L115) [L39](../../compiler/mesh_compiler/dyadic_refinement.py#L39) ` _run ` · conditional · ` TypeError('native dyadic kernels require CPU integer carriers') `
- [ ] [BND115](boundaries.tsv#L116) [L155](../../compiler/mesh_compiler/dyadic_refinement.py#L155) ` Ball.rms ` · conditional · ` ArithmeticError('RMS requires an exact input lattice') `

## compiler/mesh_compiler/fabric_flow_ir.py (6)

- [ ] [BND116](boundaries.tsv#L117) [L178](../../compiler/mesh_compiler/fabric_flow_ir.py#L178) ` adjoint_collective_op ` · conditional · ` ValueError(f'Unsupported collective op kind for adjoint: {op_kind!r}') `
- [ ] [BND117](boundaries.tsv#L118) [L310](../../compiler/mesh_compiler/fabric_flow_ir.py#L310) ` InterconnectFabric.from_live_cluster_stats ` · conditional · ` ValueError('InterconnectFabric.from_live_cluster_stats requires at least one live mesh-stat record or live link') `
- [ ] [BND118](boundaries.tsv#L119) [L1467](../../compiler/mesh_compiler/fabric_flow_ir.py#L1467) ` solve_collective_execution_plan ` · conditional · ` ValueError(f'Unsupported collective_kind={collective_kind!r}') `
- [ ] [BND119](boundaries.tsv#L120) [L2091](../../compiler/mesh_compiler/fabric_flow_ir.py#L2091) ` solve_mixed_stratum_tp_plan ` · conditional · ` ValueError(f'solve_mixed_stratum_tp_plan requires NodeArch in fabric.node_arches or node_arches for participants={pn!r}') `
- [ ] [BND120](boundaries.tsv#L121) [L2094](../../compiler/mesh_compiler/fabric_flow_ir.py#L2094) ` solve_mixed_stratum_tp_plan ` · conditional · ` ValueError(f'solve_mixed_stratum_tp_plan requires at least one link in InterconnectFabric {fabric.fabric_id!r}') `
- [ ] [BND121](boundaries.tsv#L122) [L1670](../../compiler/mesh_compiler/fabric_flow_ir.py#L1670) ` - ` · text · ` # so every rank propagates & receives all W shards around the ring (never a 1-stage 2-neighbor stub!). `

## compiler/mesh_compiler/fx_lower.py (2)

- [ ] [BND122](boundaries.tsv#L123) [L233](../../compiler/mesh_compiler/fx_lower.py#L233) ` parse_draft_mask_mode ` · conditional · ` ValueError(f'Unsupported draft mask_mode int: {mask_mode}') `
- [ ] [BND123](boundaries.tsv#L124) [L235](../../compiler/mesh_compiler/fx_lower.py#L235) ` parse_draft_mask_mode ` · conditional · ` ValueError(f'Unsupported draft mask_mode={mask_mode!r}') `

## compiler/mesh_compiler/graph_lowering_dp.py (14)

- [ ] [BND124](boundaries.tsv#L125) [L320](../../compiler/mesh_compiler/graph_lowering_dp.py#L320) ` PhysicalEdgeRepr.__post_init__ ` · conditional · ` TypeError('PhysicalEdgeRepr requires a CodecExpr') `
- [ ] [BND125](boundaries.tsv#L126) [L322](../../compiler/mesh_compiler/graph_lowering_dp.py#L322) ` PhysicalEdgeRepr.__post_init__ ` · conditional · ` TypeError('PhysicalEdgeRepr requires an IndexDtype') `
- [ ] [BND126](boundaries.tsv#L127) [L706](../../compiler/mesh_compiler/graph_lowering_dp.py#L706) ` check_op_state_legality ` · conditional · ` BasisGaugeTypeError(f'Non-linear custom C0 monoid {eff_cir.scalar_carriers!r} requires (Identity, Unit), got {frame.pretty()}', op=kind, expected='(Identity, Unit)', actual=frame.pretty()) `
- [ ] [BND127](boundaries.tsv#L128) [L726](../../compiler/mesh_compiler/graph_lowering_dp.py#L726) ` check_op_state_legality ` · conditional · ` BasisGaugeTypeError(f'{kind} with affine weight requires Identity basis, got {frame.pretty()}', op=kind, expected='(Identity, Unit)', actual=frame.pretty()) `
- [ ] [BND128](boundaries.tsv#L129) [L732](../../compiler/mesh_compiler/graph_lowering_dp.py#L732) ` check_op_state_legality ` · conditional · ` BasisGaugeTypeError(f'{kind} requires Unit gauge, got {frame.pretty()}', op=kind, expected='(Identity|FWHT64, Unit)', actual=frame.pretty()) `
- [ ] [BND129](boundaries.tsv#L130) [L737](../../compiler/mesh_compiler/graph_lowering_dp.py#L737) ` check_op_state_legality ` · conditional · ` BasisGaugeTypeError(f'Nonlinear op {kind!r} requires (Identity, Unit), got {frame.pretty()}', op=kind, expected='(Identity, Unit)', actual=frame.pretty()) `
- [ ] [BND130](boundaries.tsv#L131) [L1590](../../compiler/mesh_compiler/graph_lowering_dp.py#L1590) ` _build_tile_program_for_node ` · conditional · ` ValueError(f'Unsupported op {op!r} ({kind!r}) for node {spec.node_id!r} (refusing silent vector identity fallback)') `
- [ ] [BND131](boundaries.tsv#L132) [L2033](../../compiler/mesh_compiler/graph_lowering_dp.py#L2033) ` _node_legal_input_states ` · conditional · ` BasisGaugeTypeError(f'{spec.node_id} ({kind}) Hadamard weight requires FWHT64 input', op=kind, expected='(FWHT64, Unit)', actual=', '.join((s.pretty() for s in legal))) `
- [ ] [BND132](boundaries.tsv#L133) [L2035](../../compiler/mesh_compiler/graph_lowering_dp.py#L2035) ` _node_legal_input_states ` · conditional · ` BasisGaugeTypeError(f'{spec.node_id} ({kind}) mixed-radix/quant weight requires matching radix_pack={eff_rp}, q_a_max={eff_qa} input', op=kind, expected=f'(i8, radix_pack={eff_rp}, q_a_max={eff_qa})', actual=', '.join((s.pretty() for s in legal))) `
- [ ] [BND133](boundaries.tsv#L134) [L2046](../../compiler/mesh_compiler/graph_lowering_dp.py#L2046) ` _node_legal_input_states ` · conditional · ` BasisGaugeTypeError(f'{spec.node_id} ({kind}) requires identity-basis input representation', op=kind, expected='IdentityBasis', actual=', '.join((s.pretty() for s in legal))) `
- [ ] [BND134](boundaries.tsv#L135) [L2673](../../compiler/mesh_compiler/graph_lowering_dp.py#L2673) ` solve_graph_lowering_plan ` · conditional · ` ValueError(f'No feasible lowering option for node {sp.node_id!r} ({sp.op_kind}) on {node.sku_id!r}') `
- [ ] [BND135](boundaries.tsv#L136) [L5220](../../compiler/mesh_compiler/graph_lowering_dp.py#L5220) ` _phase_graph ` · explicit · ` NotImplementedError(f'Missing phase propagation rule for {nd.op}') `
- [ ] [BND136](boundaries.tsv#L137) [L5254](../../compiler/mesh_compiler/graph_lowering_dp.py#L5254) ` compile_to_solved_tile_graph ` · explicit · ` NotImplementedError('Missing physical lowering for captured expressions ' + ', '.join(unresolved)) `
- [ ] [BND137](boundaries.tsv#L138) [L5275](../../compiler/mesh_compiler/graph_lowering_dp.py#L5275) ` _solve_specializations ` · conditional · ` ValueError('A change of complex ring degree requires a coordinate conversion') `

## compiler/mesh_compiler/hardware_model.py (2)

- [ ] [BND138](boundaries.tsv#L139) [L586](../../compiler/mesh_compiler/hardware_model.py#L586) ` air_capability_for_node ` · conditional · ` ValueError(f'air_capability_for_node requires an Apple Silicon NodeArch, got backend={node.backend!r} sku_id={node.sku_id!r}') `
- [ ] [BND139](boundaries.tsv#L140) [L1121](../../compiler/mesh_compiler/hardware_model.py#L1121) ` extract_fabric_link_envelope ` · conditional · ` ValueError(f'{context} requires explicit cluster/fabric/transport_profile/link_bw_hint_gbs or positive node host_dma_bw_gbs') `

## compiler/mesh_compiler/metal_direct_ring.py (20)

- [ ] [BND140](boundaries.tsv#L141) [L321](../../compiler/mesh_compiler/metal_direct_ring.py#L321) ` Mesh0AotSession.__init__ ` · conditional · ` RuntimeError('Mesh0AotSession requires an attached /mesh0 MetalDevice') `
- [ ] [BND141](boundaries.tsv#L142) [L525](../../compiler/mesh_compiler/metal_direct_ring.py#L525) ` Mesh0AotSession.register_crossing ` · conditional · ` TypeError(f'Mesh0AotSession.register_crossing({op_id!r}) requires an upstream-solved CollectiveStagePlan; got {type(stage_plan).__name__}') `
- [ ] [BND142](boundaries.tsv#L143) [L535](../../compiler/mesh_compiler/metal_direct_ring.py#L535) ` Mesh0AotSession.register_crossing ` · conditional · ` ValueError(f'Unsupported collective_kind={ck!r}') `
- [ ] [BND143](boundaries.tsv#L144) [L538](../../compiler/mesh_compiler/metal_direct_ring.py#L538) ` Mesh0AotSession.register_crossing ` · conditional · ` ValueError(f'Unsupported solved wire_codec={wc!r} for {op_id!r}') `
- [ ] [BND144](boundaries.tsv#L145) [L1032](../../compiler/mesh_compiler/metal_direct_ring.py#L1032) ` emit_scalar_expr_air ` · conditional · ` ValueError(f'emit_scalar_expr_air: unsupported ScalarUnary op {op!r}') `
- [ ] [BND145](boundaries.tsv#L146) [L1050](../../compiler/mesh_compiler/metal_direct_ring.py#L1050) ` emit_scalar_expr_air ` · conditional · ` ValueError(f'emit_scalar_expr_air: unsupported ScalarBinary op {bop!r}') `
- [ ] [BND146](boundaries.tsv#L147) [L1058](../../compiler/mesh_compiler/metal_direct_ring.py#L1058) ` emit_scalar_expr_air ` · conditional · ` ValueError(f'emit_scalar_expr_air: unsupported ScalarSelect cmp_op {expr.cmp_op!r}') `
- [ ] [BND147](boundaries.tsv#L148) [L1065](../../compiler/mesh_compiler/metal_direct_ring.py#L1065) ` emit_scalar_expr_air ` · conditional · ` TypeError(f'emit_scalar_expr_air: unsupported node {type(expr).__name__}') `
- [ ] [BND148](boundaries.tsv#L149) [L1643](../../compiler/mesh_compiler/metal_direct_ring.py#L1643) ` _emit_pub_had_flush_ir ` · conditional · ` ValueError(f'_emit_pub_had_flush_ir requires a compressed wire_codec, got {wire_codec!r}') `
- [ ] [BND149](boundaries.tsv#L150) [L1645](../../compiler/mesh_compiler/metal_direct_ring.py#L1645) ` _emit_pub_had_flush_ir ` · conditional · ` ValueError(f'_emit_pub_had_flush_ir requires BM>0, BN%64==0, N%64==0; got BM={BM}, BN={BN}, N={N}') `
- [ ] [BND150](boundaries.tsv#L151) [L1647](../../compiler/mesh_compiler/metal_direct_ring.py#L1647) ` _emit_pub_had_flush_ir ` · conditional · ` ValueError(f'_emit_pub_had_flush_ir requires max_wg to be a positive multiple of 32, got {max_wg}') `
- [ ] [BND151](boundaries.tsv#L152) [L1821](../../compiler/mesh_compiler/metal_direct_ring.py#L1821) ` _emit_coherent_poll_ir ` · conditional · ` ValueError('_emit_coherent_poll_ir requires explicit timeout_lbl (silent fallthrough to done_lbl is forbidden)') `
- [ ] [BND152](boundaries.tsv#L153) [L2117](../../compiler/mesh_compiler/metal_direct_ring.py#L2117) ` compile_mesh0_aot_collective_metallib ` · conditional · ` TypeError(f'compile_mesh0_aot_collective_metallib requires an explicit AirCapability operand; got {type(cap).__name__}') `
- [ ] [BND153](boundaries.tsv#L154) [L2129](../../compiler/mesh_compiler/metal_direct_ring.py#L2129) ` compile_mesh0_aot_collective_metallib ` · conditional · ` ValueError(f'Unsupported AOT monoid_kind={monoid_kind!r}') `
- [ ] [BND154](boundaries.tsv#L155) [L2130](../../compiler/mesh_compiler/metal_direct_ring.py#L2130) ` compile_mesh0_aot_collective_metallib ` · conditional · ` ValueError(f'Unsupported AOT await_mode={await_mode!r}') `
- [ ] [BND155](boundaries.tsv#L156) [L2131](../../compiler/mesh_compiler/metal_direct_ring.py#L2131) ` compile_mesh0_aot_collective_metallib ` · conditional · ` ValueError(f'Unsupported AOT wire_codec={wire_codec!r}') `
- [ ] [BND156](boundaries.tsv#L157) [L2132](../../compiler/mesh_compiler/metal_direct_ring.py#L2132) ` compile_mesh0_aot_collective_metallib ` · conditional · ` ValueError(f"Unsupported AOT out_basis={out_basis!r}; expected 'id', 'fwht64_i8', or 'fwht64_bf16'") `
- [ ] [BND157](boundaries.tsv#L158) [L2139](../../compiler/mesh_compiler/metal_direct_ring.py#L2139) ` compile_mesh0_aot_collective_metallib ` · conditional · ` ValueError(f'AOT out_basis={ob!r} requires Hadamard compressed wire_codec and chain_pub=False; got wire_codec={wc!r}, chain_pub={chain_pub}') `
- [ ] [BND158](boundaries.tsv#L159) [L2402](../../compiler/mesh_compiler/metal_direct_ring.py#L2402) ` NativeMetalCollectiveExecutor.__init__ ` · conditional · ` ValueError('NativeMetalCollectiveExecutor requires at least one stage') `
- [ ] [BND159](boundaries.tsv#L160) [L2416](../../compiler/mesh_compiler/metal_direct_ring.py#L2416) ` NativeMetalCollectiveExecutor.__init__ ` · conditional · ` ValueError('Persistent ICB stages require ICB-capable Metal pipelines') `

## compiler/mesh_compiler/metal_solved_exec.py (10)

- [ ] [BND160](boundaries.tsv#L161) [L229](../../compiler/mesh_compiler/metal_solved_exec.py#L229) ` _Mesh0Allocator.defrag_gather ` · conditional · ` ValueError('defrag_gather requires at least one source page') `
- [ ] [BND161](boundaries.tsv#L162) [L683](../../compiler/mesh_compiler/metal_solved_exec.py#L683) ` MetalDevice.ensure_mesh0_extents ` · conditional · ` RuntimeError('ensure_mesh0_extents requires an attached /mesh0 arena') `
- [ ] [BND162](boundaries.tsv#L163) [L730](../../compiler/mesh_compiler/metal_solved_exec.py#L730) ` MetalDevice.defrag_gather_pages ` · conditional · ` RuntimeError('defrag_gather_pages requires an attached /mesh0 arena') `
- [ ] [BND163](boundaries.tsv#L164) [L1003](../../compiler/mesh_compiler/metal_solved_exec.py#L1003) ` _DispatchContext.bind_from_arg_schema ` · conditional · ` ValueError(f'Op {op.op_id!r} arg {anm!r} needs input #{in_c}, only {len(op.in_edges)} present') `
- [ ] [BND164](boundaries.tsv#L165) [L1011](../../compiler/mesh_compiler/metal_solved_exec.py#L1011) ` _DispatchContext.bind_from_arg_schema ` · conditional · ` ValueError(f'Op {op.op_id!r} arg {anm!r} needs output #{out_c}, only {len(op.out_edges)} declared in SolvedTileGraph (private output allocation forbidden)') `
- [ ] [BND165](boundaries.tsv#L166) [L1373](../../compiler/mesh_compiler/metal_solved_exec.py#L1373) ` CompiledMetalSolvedGraph._compile_runtime ` · conditional · ` ValueError(f'Block-major layout {name} requires {rows * k} bytes, got {size}') `
- [ ] [BND166](boundaries.tsv#L167) [L2073](../../compiler/mesh_compiler/metal_solved_exec.py#L2073) ` CompiledMetalSolvedGraph._apply_sync_edges ` · conditional · ` SyncTypestateError(f'CUDA-only SyncEdge domain {se.sync_domain.value!r} cannot execute on Metal runtime ({se.src_op_id!r} -> {se.dst_op_id!r})') `
- [ ] [BND167](boundaries.tsv#L168) [L2233](../../compiler/mesh_compiler/metal_solved_exec.py#L2233) ` CompiledMetalSolvedGraph._compile_transfer_op ` · conditional · ` ValueError(f'Transfer op {op.op_id!r} requires input and output edges') `
- [ ] [BND168](boundaries.tsv#L169) [L2651](../../compiler/mesh_compiler/metal_solved_exec.py#L2651) ` CompiledMetalSolvedGraph.run_online_waterfilling ` · conditional · ` ValueError(f'run_online_waterfilling requires positive multiple-of-64 elements, got {n_el}') `
- [ ] [BND169](boundaries.tsv#L170) [L2793](../../compiler/mesh_compiler/metal_solved_exec.py#L2793) ` CompiledMetalSolvedGraph.slot_timing ` · conditional · ` RuntimeError('slot_timing requires an open persistent ICB graph') `

## compiler/mesh_compiler/numerics_ir.py (1)

- [ ] [BND170](boundaries.tsv#L171) [L192](../../compiler/mesh_compiler/numerics_ir.py#L192) ` IRNode.__post_init__ ` · conditional · ` TypeError(f'IRNode(kind={self.kind}) requires an explicit typed op: TileOp (or attrs.tile_program); unlifted IRNodes are forbidden') `

## compiler/mesh_compiler/scaled_tiles.py (1)

- [ ] [BND171](boundaries.tsv#L172) [L38](../../compiler/mesh_compiler/scaled_tiles.py#L38) ` ScaledTiles.pack ` · conditional · ` ValueError('ScaledTiles requires finite values and signed 31-bit normalized exponents') `

## compiler/mesh_compiler/sm120_backend.py (19)

- [ ] [BND172](boundaries.tsv#L173) [L352](../../compiler/mesh_compiler/sm120_backend.py#L352) ` _infer_grid_for_kernel ` · conditional · ` UnsupportedMeshIROpError(f"SM120 kernel {getattr(src, 'kernel_name', '?')!r} missing emitter-owned launch_grid in KernelLaunchContract") `
- [ ] [BND173](boundaries.tsv#L174) [L407](../../compiler/mesh_compiler/sm120_backend.py#L407) ` _infer_kernel_args ` · conditional · ` UnsupportedMeshIROpError(f"Unknown SM120 scalar kernel parameter {raw_nm!r} (ctype={ct!r}) for op {getattr(sop, 'op_id', '?')!r} ({role!r})") `
- [ ] [BND174](boundaries.tsv#L175) [L514](../../compiler/mesh_compiler/sm120_backend.py#L514) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f"Op {getattr(sop, 'op_id', '?')!r} explicit ptr_binding ({pnm!r}, {role!r}, {key!r}) not a ptr param in {pnames!r}") `
- [ ] [BND175](boundaries.tsv#L176) [L518](../../compiler/mesh_compiler/sm120_backend.py#L518) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} needs in_edge[{idx}], only {len(s_in)} present') `
- [ ] [BND176](boundaries.tsv#L177) [L522](../../compiler/mesh_compiler/sm120_backend.py#L522) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} needs out_edge[{idx}], only {len(s_out)} present') `
- [ ] [BND177](boundaries.tsv#L178) [L530](../../compiler/mesh_compiler/sm120_backend.py#L530) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} needs scratch {key!r} but no resolve_scratch provided') `
- [ ] [BND178](boundaries.tsv#L179) [L541](../../compiler/mesh_compiler/sm120_backend.py#L541) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} missing required sideband {key!r}') `
- [ ] [BND179](boundaries.tsv#L180) [L547](../../compiler/mesh_compiler/sm120_backend.py#L547) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} missing packed weight stream {key!r} (available={sorted(smap)})') `
- [ ] [BND180](boundaries.tsv#L181) [L556](../../compiler/mesh_compiler/sm120_backend.py#L556) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} needs ep_in[{idx}], only {len(ep_in_edges)} present') `
- [ ] [BND181](boundaries.tsv#L182) [L560](../../compiler/mesh_compiler/sm120_backend.py#L560) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} ptr_binding {pnm!r} needs ep_in[{idx}] (in_edge[{eff_i}]), only {len(s_in)} present') `
- [ ] [BND182](boundaries.tsv#L183) [L569](../../compiler/mesh_compiler/sm120_backend.py#L569) ` CompiledSM120MeshGraph._bind_stage_ptr_slots ` · conditional · ` UnsupportedMeshIROpError(f'Op {sop.op_id!r} unsupported ptr_binding role={role!r}') `
- [ ] [BND183](boundaries.tsv#L184) [L615](../../compiler/mesh_compiler/sm120_backend.py#L615) ` CompiledSM120MeshGraph._emit_transfer_op ` · conditional · ` UnsupportedMeshIROpError(f'Transfer op {sop.op_id!r} missing solved wire_codec (got {wc!r}; silent bf16 fallback forbidden)') `
- [ ] [BND184](boundaries.tsv#L185) [L1528](../../compiler/mesh_compiler/sm120_backend.py#L1528) ` CompiledSM120MeshGraph._compile_solved_tile_graph ` · conditional · ` UnsupportedMeshIROpError(f"SolvedTileOp {sop.op_id!r} ({sop.op_kind!r}, isa={isa_lbl!r}, aot_symbol={getattr(art, 'aot_symbol', None)!r}) produced empty cuda_sources; fail-closed (no cubin/source available)") `
- [ ] [BND185](boundaries.tsv#L186) [L1531](../../compiler/mesh_compiler/sm120_backend.py#L1531) ` CompiledSM120MeshGraph._compile_solved_tile_graph ` · conditional · ` UnsupportedMeshIROpError(f'SolvedTileOp {sop.op_id!r} stage {k_idx} has empty CUDA source/cubin payload') `
- [ ] [BND186](boundaries.tsv#L187) [L1581](../../compiler/mesh_compiler/sm120_backend.py#L1581) ` CompiledSM120MeshGraph._build_cu_func_op_desc ` · conditional · ` TypeError(f'Unsupported kernel object for CUfunction op: {type(kernel).__name__}') `
- [ ] [BND187](boundaries.tsv#L188) [L1583](../../compiler/mesh_compiler/sm120_backend.py#L1583) ` CompiledSM120MeshGraph._build_cu_func_op_desc ` · conditional · ` ValueError(f'Kernel {kname!r} requires explicit block_dim') `
- [ ] [BND188](boundaries.tsv#L189) [L1762](../../compiler/mesh_compiler/sm120_backend.py#L1762) ` CompiledSM120MeshGraph.run_online_waterfilling ` · conditional · ` ValueError(f'run_online_waterfilling requires positive multiple-of-64 elements, got {n_el}') `
- [ ] [BND189](boundaries.tsv#L190) [L1826](../../compiler/mesh_compiler/sm120_backend.py#L1826) ` CompiledSM120MeshGraph._run_physical ` · conditional · ` RuntimeError(f'CompiledSM120MeshGraph requires CUDA tensors; got {dev}') `
- [ ] [BND190](boundaries.tsv#L191) [L1856](../../compiler/mesh_compiler/sm120_backend.py#L1856) ` CompiledSM120MeshGraph.run_steps ` · conditional · ` RuntimeError('run_steps requires contiguous CUDA tensors') `

## compiler/mesh_compiler/sm120_jit_codegen.py (10)

- [ ] [BND191](boundaries.tsv#L192) [L115](../../compiler/mesh_compiler/sm120_jit_codegen.py#L115) ` EpilogueOp.resolved_scalar_expr ` · conditional · ` ValueError(f'EpilogueOp kind={self.kind!r} does not lower to a ScalarExpr, block transform, or quantizer') `
- [ ] [BND192](boundaries.tsv#L193) [L155](../../compiler/mesh_compiler/sm120_jit_codegen.py#L155) ` normalize_epilogue_ops ` · conditional · ` TypeError(f'Unsupported epilogue op spec: {item!r}') `
- [ ] [BND193](boundaries.tsv#L194) [L206](../../compiler/mesh_compiler/sm120_jit_codegen.py#L206) ` _plan_num_warps ` · conditional · ` ValueError('SM120 SIMT lowering requires a solved ParetoTilePlan with num_subgroups > 0') `
- [ ] [BND194](boundaries.tsv#L195) [L854](../../compiler/mesh_compiler/sm120_jit_codegen.py#L854) ` _emit_indirect_ragged_ep_kernel ` · conditional · ` ValueError(f'Unsupported ragged_ep direction: {direction!r}') `
- [ ] [BND195](boundaries.tsv#L196) [L1624](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1624) ` _emit_scalar_expr_cuda ` · conditional · ` ValueError(f'Unsupported CUDA ScalarUnary op={op!r}') `
- [ ] [BND196](boundaries.tsv#L197) [L1635](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1635) ` _emit_scalar_expr_cuda ` · conditional · ` ValueError(f'Unsupported CUDA ScalarBinary op={bop!r}') `
- [ ] [BND197](boundaries.tsv#L198) [L1641](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1641) ` _emit_scalar_expr_cuda ` · conditional · ` TypeError(f'Unsupported CUDA ScalarExpr: {type(expr)!r}') `
- [ ] [BND198](boundaries.tsv#L199) [L1894](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1894) ` lower_tile_monoid_to_sm120_cuda ` · conditional · ` ValueError(f'Unsupported C2 interval monoid {cir!r} in program {prog.name!r}') `
- [ ] [BND199](boundaries.tsv#L200) [L1899](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1899) ` lower_tile_monoid_to_sm120_cuda ` · conditional · ` ValueError(f'Unsupported TileMonoidProgram monoid combine_ir={cir!r} in program {prog.name!r}') `
- [ ] [BND200](boundaries.tsv#L201) [L1910](../../compiler/mesh_compiler/sm120_jit_codegen.py#L1910) ` lower_chunked_c2_affine_scan_to_sm120_cuda ` · conditional · ` ValueError(f'lower_chunked_c2_affine_scan_to_sm120_cuda({prog.name!r}) requires an explicit splits or solved ParetoTilePlan operand') `

## compiler/mesh_compiler/sm120_nvrtc_runtime.py (3)

- [ ] [BND201](boundaries.tsv#L202) [L74](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L74) ` emit_xor_reduce_stmts ` · conditional · ` ValueError(f'Unsupported XOR reduce op: {op!r}') `
- [ ] [BND202](boundaries.tsv#L203) [L95](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L95) ` cuda_codec_spec_type ` · conditional · ` ValueError(f'Unsupported BufferSpec dtype: {spec.dtype!r}') `
- [ ] [BND203](boundaries.tsv#L204) [L438](../../compiler/mesh_compiler/sm120_nvrtc_runtime.py#L438) ` Sm120NvrtcCacheBase.__init__ ` · conditional · ` ValueError(f"Unsupported SM120 compiler_backend={compiler_backend!r}; expected 'nvrtc' or 'nvcc'") `

## compiler/mesh_compiler/sm120_tc_jit.py (14)

- [ ] [BND204](boundaries.tsv#L205) [L166](../../compiler/mesh_compiler/sm120_tc_jit.py#L166) ` _resolve_act_codomain ` · conditional · ` ValueError(f'Unsupported activation TensorAtom for SM120 TC lowering: {pa!r}') `
- [ ] [BND205](boundaries.tsv#L206) [L169](../../compiler/mesh_compiler/sm120_tc_jit.py#L169) ` _resolve_act_codomain ` · conditional · ` ValueError('SM120 TC lowering requires explicit act_codomain or typed prog.inputs[0]') `
- [ ] [BND206](boundaries.tsv#L207) [L171](../../compiler/mesh_compiler/sm120_tc_jit.py#L171) ` _resolve_act_codomain ` · conditional · ` ValueError(f'Unsupported act_codomain={c!r}') `
- [ ] [BND207](boundaries.tsv#L208) [L204](../../compiler/mesh_compiler/sm120_tc_jit.py#L204) ` _resolve_plan ` · conditional · ` ValueError('SM120 TC lowering requires a solved ParetoTilePlan operand; refusing silent default synthesis') `
- [ ] [BND208](boundaries.tsv#L209) [L214](../../compiler/mesh_compiler/sm120_tc_jit.py#L214) ` _build_smem_layout ` · conditional · ` ValueError('_build_smem_layout requires a solved ParetoTilePlan or explicit (swizzle_bits, swizzle_base, swizzle_shift) operands') `
- [ ] [BND209](boundaries.tsv#L210) [L736](../../compiler/mesh_compiler/sm120_tc_jit.py#L736) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 Ozaki CRT lowering requires plan.bk to be a positive multiple of 32, got {eff_bk}') `
- [ ] [BND210](boundaries.tsv#L211) [L738](../../compiler/mesh_compiler/sm120_tc_jit.py#L738) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 Ozaki CRT lowering requires plan.stages >= 2, got {eff_stages}') `
- [ ] [BND211](boundaries.tsv#L212) [L914](../../compiler/mesh_compiler/sm120_tc_jit.py#L914) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 mixed-radix TC lowering requires plan.bk to be a positive multiple of 32 (mma_s8_m16n8k32), got {eff_bk}') `
- [ ] [BND212](boundaries.tsv#L213) [L916](../../compiler/mesh_compiler/sm120_tc_jit.py#L916) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 pipelined mixed-radix TC lowering requires plan.stages >= 2, got {eff_stages}') `
- [ ] [BND213](boundaries.tsv#L214) [L921](../../compiler/mesh_compiler/sm120_tc_jit.py#L921) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'Multi-stratum SM120 MR composition requires uniform (row_pack, col_pack), got {[(int(mc.row_pack), int(mc.col_pack)) for _, _, mc in mr_entries]}') `
- [ ] [BND214](boundaries.tsv#L215) [L1284](../../compiler/mesh_compiler/sm120_tc_jit.py#L1284) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 OCP MXFP8 weight requires native mma_mxf8_e4m3_m16n8k32 (eff_act={eff_act!r}, trans_a={trans_a}, bk={eff_bk}); BF16 software-unpack fallback is forbidden') `
- [ ] [BND215](boundaries.tsv#L216) [L1334](../../compiler/mesh_compiler/sm120_tc_jit.py#L1334) ` _emit_unified_tc_gemm ` · conditional · ` ValueError(f'SM120 codec weight_micro requires bk to be a positive multiple of 64, got bk={eff_bk}') `
- [ ] [BND216](boundaries.tsv#L217) [L1729](../../compiler/mesh_compiler/sm120_tc_jit.py#L1729) ` _resolve_fa_config ` · conditional · ` ValueError(f'TC FlashAttention backward requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}') `
- [ ] [BND217](boundaries.tsv#L218) [L1731](../../compiler/mesh_compiler/sm120_tc_jit.py#L1731) ` _resolve_fa_config ` · conditional · ` ValueError(f'TC FlashAttention requires bq=64 and bkv in {{32, 64}}, got bq={bq}, bkv={bkv}') `

## compiler/mesh_compiler/solved_graph_executor.py (2)

- [ ] [BND218](boundaries.tsv#L219) [L782](../../compiler/mesh_compiler/solved_graph_executor.py#L782) ` prepare_graph_memory_layout ` · conditional · ` ValueError(f'Output edge {nm!r} shape={out_sh} dtype={dt} requires {req_nb} bytes but solved edge nbytes={e_nb} (codomain={cod_l!r})') `
- [ ] [BND219](boundaries.tsv#L220) [L837](../../compiler/mesh_compiler/solved_graph_executor.py#L837) ` BaseSolvedGraphExecutor._resolve_node_arch ` · conditional · ` ValueError(f'{label} requires an explicit node_arch operand (or SolvedTileGraph.node_sku)') `

## compiler/mesh_compiler/solver_dispatch.py (7)

- [ ] [BND220](boundaries.tsv#L221) [L157](../../compiler/mesh_compiler/solver_dispatch.py#L157) ` _nax_atom ` · conditional · ` ValueError(f'Unsupported TensorAtom for NAX lowering: {atom!r}') `
- [ ] [BND221](boundaries.tsv#L222) [L239](../../compiler/mesh_compiler/solver_dispatch.py#L239) ` _emit_apple_nax_contract ` · conditional · ` ValueError(f'APPLE_NAX codebook_space does not support split_factor={splits}') `
- [ ] [BND222](boundaries.tsv#L223) [L351](../../compiler/mesh_compiler/solver_dispatch.py#L351) ` _emit_apple_nax_contract ` · conditional · ` ValueError(f'APPLE_NAX split_k={splits} requires batch=1, got batch={b_dim}') `
- [ ] [BND223](boundaries.tsv#L224) [L378](../../compiler/mesh_compiler/solver_dispatch.py#L378) ` _parse_p_quant_atom ` · conditional · ` ValueError(f'Unsupported p_quant_atom={raw!r}') `
- [ ] [BND224](boundaries.tsv#L225) [L390](../../compiler/mesh_compiler/solver_dispatch.py#L390) ` _emit_apple_nax_2c_stream ` · conditional · ` ValueError(f'APPLE_NAX 2-contract stream cannot emit kv_codec/indirect/dual_view program {prog.name!r}; AOT solver must route to APPLE_SIMT') `
- [ ] [BND225](boundaries.tsv#L226) [L747](../../compiler/mesh_compiler/solver_dispatch.py#L747) ` solve_and_lower ` · conditional · ` RuntimeError(f'No feasible lowering plan for split stage of {prog.name!r} on {node.sku_id!r}') `
- [ ] [BND226](boundaries.tsv#L227) [L760](../../compiler/mesh_compiler/solver_dispatch.py#L760) ` solve_and_lower ` · conditional · ` RuntimeError(f'No feasible lowering plan for {prog.name!r} on {node.sku_id!r}') `

## compiler/mesh_compiler/solver_ledger.py (3)

- [ ] [BND227](boundaries.tsv#L228) [L164](../../compiler/mesh_compiler/solver_ledger.py#L164) ` LedgerReceipt.acknowledge ` · conditional · ` ValueError('acknowledge() requires a non-empty reason') `
- [ ] [BND228](boundaries.tsv#L229) [L362](../../compiler/mesh_compiler/solver_ledger.py#L362) ` SolverLedger.remap_target ` · conditional · ` ValueError('remap_target requires a non-empty reason') `
- [ ] [BND229](boundaries.tsv#L230) [L481](../../compiler/mesh_compiler/solver_ledger.py#L481) ` require_solver_ledger ` · conditional · ` PermissionError(f"{context or 'IR boundary'} requires a sealed SolverLedger, got {type(obj).__name__}") `

## compiler/mesh_compiler/tile_air_lowering.py (14)

- [ ] [BND230](boundaries.tsv#L231) [L169](../../compiler/mesh_compiler/tile_air_lowering.py#L169) ` _air_codec_buf_info ` · conditional · ` ValueError(f'Unsupported CodecMicroIR BufferSpec dtype for AIR: {spec.dtype!r}') `
- [ ] [BND231](boundaries.tsv#L232) [L848](../../compiler/mesh_compiler/tile_air_lowering.py#L848) ` _resolve_air_cap_for_lowering ` · conditional · ` ValueError('AIR lowering requires an explicit AirCapability (cap=) or NodeArch (node=) operand; refusing host probing') `
- [ ] [BND232](boundaries.tsv#L233) [L854](../../compiler/mesh_compiler/tile_air_lowering.py#L854) ` _extract_attn_contracts ` · conditional · ` ValueError(f'{label} program {prog.name!r} requires QK and PV ContractNodes') `
- [ ] [BND233](boundaries.tsv#L234) [L913](../../compiler/mesh_compiler/tile_air_lowering.py#L913) ` _lower_c1_row_reduce_kernel ` · conditional · ` ValueError(f'Unsupported C1 row-reduce combine_ir: {cir!r}') `
- [ ] [BND234](boundaries.tsv#L235) [L970](../../compiler/mesh_compiler/tile_air_lowering.py#L970) ` _init_kv_attn_state ` · conditional · ` ValueError(f'Codec-fused attention requires D_k and D_v multiples of 64, got D_k={d_k}, D_v={d_v}') `
- [ ] [BND235](boundaries.tsv#L236) [L1062](../../compiler/mesh_compiler/tile_air_lowering.py#L1062) ` _lower_c1_online_softmax_dual_view_kernel ` · conditional · ` ValueError(f'Dual-view lowerer requires prog.dual_view_kv, got None on {prog.name!r}') `
- [ ] [BND236](boundaries.tsv#L237) [L1066](../../compiler/mesh_compiler/tile_air_lowering.py#L1066) ` _lower_c1_online_softmax_dual_view_kernel ` · conditional · ` ValueError(f'Dual-view attention requires even D_k == D_v, got D_k={D}, D_v={pv_node.n}') `
- [ ] [BND237](boundaries.tsv#L238) [L1533](../../compiler/mesh_compiler/tile_air_lowering.py#L1533) ` _rms_norm_common_meta ` · conditional · ` ValueError(f'{label} kernel ({prog.name!r}) requires a solved ParetoTilePlan with num_subgroups > 0') `
- [ ] [BND238](boundaries.tsv#L239) [L2768](../../compiler/mesh_compiler/tile_air_lowering.py#L2768) ` _lower_program_into_builder ` · conditional · ` ValueError(f'Unsupported SplitReduction Stage 1 monoid: alg_class={alg_cls}, combine_ir={cir!r}') `
- [ ] [BND239](boundaries.tsv#L240) [L2775](../../compiler/mesh_compiler/tile_air_lowering.py#L2775) ` _lower_program_into_builder ` · conditional · ` ValueError(f'Unsupported SplitReduction Stage 2 monoid: alg_class={alg_cls}, combine_ir={cir!r}') `
- [ ] [BND240](boundaries.tsv#L241) [L2782](../../compiler/mesh_compiler/tile_air_lowering.py#L2782) ` _lower_program_into_builder ` · conditional · ` ValueError(f'Unsupported SIMT IndirectTileDomain mode {ind.mode!r}; grouped_moe lowers exclusively via APPLE_NAX') `
- [ ] [BND241](boundaries.tsv#L242) [L2812](../../compiler/mesh_compiler/tile_air_lowering.py#L2812) ` _lower_program_into_builder ` · conditional · ` ValueError(f'Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_ir={cir!r}') `
- [ ] [BND242](boundaries.tsv#L243) [L2865](../../compiler/mesh_compiler/tile_air_lowering.py#L2865) ` compile_tile_monoid_air_metallib ` · conditional · ` ValueError('compile_tile_monoid_air_metallib requires at least one program') `
- [ ] [BND243](boundaries.tsv#L244) [L2964](../../compiler/mesh_compiler/tile_air_lowering.py#L2964) ` compile_chunked_c2_affine_scan_air_metallib ` · conditional · ` ValueError(f'compile_chunked_c2_affine_scan_air_metallib({prog.name!r}) requires an explicit splits or solved ParetoTilePlan operand') `

## compiler/mesh_compiler/tile_graph_ad.py (3)

- [ ] [BND244](boundaries.tsv#L245) [L804](../../compiler/mesh_compiler/tile_graph_ad.py#L804) ` _ReverseModeEmitter._vjp_index_map ` · explicit · ` NotImplementedError(f'Unsupported IndexMapOp kind={kind!r} in VJP for node_id={nd.attrs.node_id!r}') `
- [ ] [BND245](boundaries.tsv#L246) [L1061](../../compiler/mesh_compiler/tile_graph_ad.py#L1061) ` _ReverseModeEmitter.emit_vjp ` · explicit · ` NotImplementedError(f'Missing VJP rule for active op kind={nd.kind} op={type(op_any).__name__}({tile_op_label(op_any)!r}) node_id={nd.attrs.node_id!r}') `
- [ ] [BND246](boundaries.tsv#L247) [L1243](../../compiler/mesh_compiler/tile_graph_ad.py#L1243) ` differentiate_mesh_ir_graph ` · conditional · ` ValueError('differentiate_mesh_ir_graph requires node_arch when memory_budget_bytes is specified') `

## compiler/mesh_compiler/tile_monoid_ir.py (2)

- [ ] [BND247](boundaries.tsv#L248) [L223](../../compiler/mesh_compiler/tile_monoid_ir.py#L223) ` LayoutMorphism.emit_swizzle_expr ` · conditional · ` ValueError(f'Unsupported swizzle lang {lang!r}') `
- [ ] [BND248](boundaries.tsv#L249) [L2339](../../compiler/mesh_compiler/tile_monoid_ir.py#L2339) ` _price_tile_candidates ` · conditional · ` ValueError(f'No feasible ParetoTilePlan for {prog.name!r} ({prog.kind}, {prog.m}x{prog.n}x{prog.k}, engine={req_eng!r}, codomain={exec_codomain!r}) on {node.sku_id!r}') `

## compiler/mesh_compiler/tile_morphism_ir.py (1)

- [ ] [BND249](boundaries.tsv#L250) [L77](../../compiler/mesh_compiler/tile_morphism_ir.py#L77) ` TileIndexSpace.__post_init__ ` · conditional · ` TileMorphismError('TileIndexSpace requires at least one stratum') `

## compiler/mesh_compiler/vreg_verifier.py (2)

- [ ] [BND250](boundaries.tsv#L251) [L76](../../compiler/mesh_compiler/vreg_verifier.py#L76) ` KernelLaunchContract.validate_launch ` · conditional · ` KernelLaunchContractError(f'Kernel {self.kernel_name!r} requires block_dim={self.required_block_dim}, got {block_dim}') `
- [ ] [BND251](boundaries.tsv#L252) [L82](../../compiler/mesh_compiler/vreg_verifier.py#L82) ` KernelLaunchContract.validate_launch ` · conditional · ` KernelLaunchContractError(f'Kernel {self.kernel_name!r} requires smem_bytes >= {need}, got {smem_bytes}') `
