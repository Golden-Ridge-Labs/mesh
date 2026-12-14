"""Immutable annotations carried from graph construction through physical lowering."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

from .operation_types import ActivationKind, CollectiveAlgebra, GainMode, IndexMapKind, MonoidKind, PointwiseKind, RewriteOp, ScanDirection, TransportKind

if TYPE_CHECKING:
    import torch
    from .abi_schema import CodecDescriptor
    from .algebra import MonoidCombineIR, ScalarExpr
    from .codec_algebra import BilinearPairSpec, CodecExpr, OrthoBasis
    from .codec_micro_ir import CodecTransducerSpec
    from .codec_types import ExecCodomain
    from .contract_ir import IndexGatherSpec, StreamingSoftmaxContract, TensorAtom
    from .graph_lowering_dp import PhysicalEdgeRepr
    from .fabric_flow_ir import CollectiveExecutionPlan, ClusterCollectiveSpec, Placement, TileTransferEdge
    from .tile_monoid_ir import DualViewPayloadMorphism, IndirectTileDomain, ParetoTilePlan
    from .tile_morphism_ir import RoutingHypergraph
    from .contract_ir import MixedTensorDomain, TensorContract
    from .solver_dispatch import IndirectGridSpec
    from .tile_monoid_ir import EpilogueNode, SplitReductionPlan, TileMonoidProgram
    from .tile_morphism_ir import CtaTraversalSpec


@dataclass(frozen=True, slots=True)
class RopeSpec:
    position: int = 0
    angle_rad: float | None = None
    base: float = 10000.0


class ADPhase(StrEnum):
    FORWARD = "fwd"
    BACKWARD = "bwd"
    REMATERIALIZE = "remat"


class SplitStage(IntEnum):
    PARTIAL = 1
    FINAL = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class NodeAnnotations:
    gate_up_n: int | None = None
    num_experts: int | None = None
    num_ranks: int | None = None
    sf_expert_stride: int | None = None
    slot_div_magic: int | None = None
    rank_row_counts: tuple[int, ...] | None = None
    is_linear_homomorphic: bool | None = None
    scale_a: float | None = None
    scale_b: float | None = None
    a_scale: float | None = None
    b_scale: float | None = None
    src_fwht64: bool | None = None
    dst_fwht64: bool | None = None
    base: float | None = None
    ops: tuple[PointwiseKind, ...] | None = None
    reason: str | None = None
    source_edge: str | None = None
    debias_scheme: str | None = None
    compute_us: float | None = None
    ad_phase: ADPhase | None = None
    codec_expr: CodecExpr | None = None
    dp_wire_codec: CodecExpr | None = None
    gate_weight_codec: CodecExpr | None = None
    kv_codec: CodecExpr | None = None
    up_weight_codec: CodecExpr | None = None
    weight_codec: CodecExpr | None = None
    wire_codec: CodecExpr | None = None
    wire_codec_expr: CodecExpr | None = None
    collective_kind: CollectiveAlgebra | None = None
    cta_traversal: CtaTraversalSpec | None = None
    gain_mode: GainMode | None = None
    scan_gain_mode: GainMode | None = None
    indirect_grid_spec: IndirectGridSpec | None = None
    a_domain: MixedTensorDomain | None = None
    b_domain: MixedTensorDomain | None = None
    gate_b_domain: MixedTensorDomain | None = None
    k_domain: MixedTensorDomain | None = None
    out_domain: MixedTensorDomain | None = None
    q_domain: MixedTensorDomain | None = None
    up_b_domain: MixedTensorDomain | None = None
    v_domain: MixedTensorDomain | None = None
    monoid_kind: MonoidKind | None = None
    rewrite_op: RewriteOp | None = None
    scan_direction: ScanDirection | None = None
    split_plan: SplitReductionPlan | None = None
    split_stage: SplitStage | None = None
    contract: TensorContract | None = None
    nax_activation_producer: TileMonoidProgram | None = None
    tile_program: TileMonoidProgram | None = None
    transport: TransportKind | None = None
    causal: bool | None = None
    decay_aware: bool | None = None
    egraph_wire_hadamard_legal: bool | None = None
    emit_fwht64: bool | None = None
    explicit_tp2_p2p: bool | None = None
    gemma_offset: bool | None = None
    has_accum: bool | None = None
    has_bias: bool | None = None
    has_nonuniform_gamma: bool | None = None
    in_hadamard_basis: bool | None = None
    index_gather: bool | IndexGatherSpec | None = None
    inv_rms_only: bool | None = None
    inverse: bool | None = None
    is_bias_add: bool | None = None
    is_block_scalar_gain: bool | None = None
    is_causal: bool | None = None
    is_graph_output: bool | None = None
    is_grouped: bool | None = None
    is_qk_dot: bool | None = None
    is_scalar_broadcast: bool | None = None
    need_ctx_grad: bool | None = None
    one_minus_decay: bool | None = None
    p2p_retire: bool | None = None
    relative_rope: bool | None = None
    replicated: bool | None = None
    replicated_input: bool | None = None
    retire: bool | None = None
    rope_inverse: bool | None = None
    rope_relative: bool | None = None
    save_lse: bool | None = None
    skip_decode_fwht: bool | None = None
    skip_encode_fwht: bool | None = None
    skip_fwht: bool | None = None
    standalone_rope: bool | None = None
    transition_transpose: bool | None = None
    unfolded_diag: bool | None = None
    via_mm_t: bool | None = None
    active_block_frac: float | None = None
    alpha: float | None = None
    angle: float | None = None
    beta: float | None = None
    bpe: float | None = None
    cap: float | None = None
    const_val: float | None = None
    eps: float | None = None
    freq_base: float | None = None
    lr: float | None = None
    max_wire_kl: float | None = None
    rel_angle_rad: float | None = None
    rmsnorm_eps: float | None = None
    rope_angle_rad: float | None = None
    rope_base: float | None = None
    scale: float | None = None
    softcap: float | None = None
    theta_base: float | None = None
    B: int | None = None
    D: int | None = None
    D_k: int | None = None
    D_v: int | None = None
    K: int | None = None
    KV_len: int | None = None
    L: int | None = None
    M: int | None = None
    N: int | None = None
    antithetic_depth_idx: int | None = None
    batch: int | None = None
    batch_seqs: int | None = None
    block_size: int | None = None
    carrier_vec_len: int | None = None
    cols: int | None = None
    concat_dim: int | None = None
    d: int | None = None
    d_k: int | None = None
    d_state: int | None = None
    d_v: int | None = None
    dim: int | None = None
    dim0: int | None = None
    dim1: int | None = None
    dst_rank: int | None = None
    end: int | None = None
    flags: int | None = None
    global_k: int | None = None
    head_dim: int | None = None
    indirect_offset_bytes: int | None = None
    kv_len: int | None = None
    layer_idx: int | None = None
    mask_mode: int | None = None
    mat_k: int | None = None
    max_pages: int | None = None
    max_seq_len: int | None = None
    n_k_aux: int | None = None
    n_q_aux: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    num_q_heads: int | None = None
    num_stages: int | None = None
    offset: int | None = None
    offset_bytes: int | None = None
    page_size: int | None = None
    payload_count: int | None = None
    pos: int | None = None
    q_len: int | None = None
    rad_sign_mask: int | None = None
    rank: int | None = None
    red_op: int | None = None
    rel_pos: int | None = None
    residual_rank: int | None = None
    root_rank: int | None = None
    rope_pos: int | None = None
    rows: int | None = None
    scratch_bytes: int | None = None
    seq_len: int | None = None
    size: int | None = None
    skip_mask_block: int | None = None
    slice_dim: int | None = None
    slice_end: int | None = None
    slice_offset: int | None = None
    slice_size: int | None = None
    slice_start: int | None = None
    slice_step: int | None = None
    sliding_window: int | None = None
    split_factor: int | None = None
    split_k: int | None = None
    splits: int | None = None
    src_rank: int | None = None
    start: int | None = None
    state_bytes: int | None = None
    step: int | None = None
    steps: int | None = None
    stream_id: int | None = None
    sub_block_size: int | None = None
    top_k: int | None = None
    total_routed: int | None = None
    tp_rank: int | None = None
    tp_size: int | None = None
    walsh_row: int | None = None
    window_size: int | None = None
    world_size: int | None = None
    wy_rank: int | None = None
    act_codomain: ExecCodomain | None = None
    ad_accum_for: str | None = None
    adjoint_of: str | None = None
    adjoint_of_transfer: bool | None = None
    adjoint_product_arity: int | None = None
    adjoint_product_idx: int | None = None
    adjoint_scatter: bool | None = None
    affine_scan: bool | None = None
    antithetic_basis: OrthoBasis | None = None
    atom: TensorAtom | None = None
    axis: int | None = None
    bias_add: bool | None = None
    bilinear_pair: BilinearPairSpec | None = None
    bwd_of: PointwiseKind | IndexMapKind | None = None
    bwd_scalar_expr: ScalarExpr | None = None
    lift_diffs: tuple[ScalarExpr, ...] | None = None
    finalize_diffs: tuple[ScalarExpr, ...] | None = None
    carrier_shapes: tuple[tuple[int, ...], ...] | None = None
    causal_diag: int | None = None
    channel_energies: tuple[float, ...] | None = None
    codec: str | None = None
    codec_desc: CodecDescriptor | None = None
    codec_descriptor: CodecDescriptor | None = None
    coded_in_rep: PhysicalEdgeRepr | None = None
    coded_out_rep: PhysicalEdgeRepr | None = None
    coded_weight_rep: PhysicalEdgeRepr | None = None
    collective: bool | None = None
    collective_spec: ClusterCollectiveSpec | None = None
    combine_ir: MonoidCombineIR | None = None
    comm_cut_left: tuple[int | str, ...] | None = None
    comm_cut_right: tuple[int | str, ...] | None = None
    crossing_plan: CollectiveExecutionPlan | None = None
    device: torch.device | None = None
    direct_ring_publish: bool | None = None
    direction: ScanDirection | None = None
    dst: int | None = None
    dst_codomain: ExecCodomain | None = None
    dual_contract_act: bool | None = None
    dual_view_kv: DualViewPayloadMorphism | None = None
    dual_view_morphism: DualViewPayloadMorphism | None = None
    egraph_uniform_factor_commutable: tuple[str, ...] | None = None
    epilogue: EpilogueNode | None = None
    epilogue_expr: ScalarExpr | None = None
    fp8_scales: tuple[float, ...] | None = None
    fwd_collective_kind: CollectiveAlgebra | None = None
    indirect_domain: IndirectTileDomain | None = None
    k_invariant: bool | None = None
    k_theta_id: str | None = None
    kv_atom: TensorAtom | None = None
    kv_view_mode: str | None = None
    lse_base_e: bool | None = None
    m: int | None = None
    matrix_scan: bool | None = None
    mode: str | None = None
    monoid: MonoidKind | None = None
    monoid_combine_ir: MonoidCombineIR | None = None
    nax_activation_source_layout: tuple[int, int, int] | None = None
    nax_activation_transducer: CodecTransducerSpec | None = None
    operand_order: str | None = None
    ortho_transform: OrthoBasis | None = None
    outlier_split_k: int | None = None
    participants: tuple[Placement, ...] | None = None
    positive: bool | None = None
    producer_supports_fused_epilogue: bool | None = None
    publish: bool | None = None
    publish_mode: str | None = None
    q_theta_id: str | None = None
    radix_pack: tuple[int, int] | None = None
    reduce_rows: int | None = None
    rms_norm_bwd: bool | None = None
    root: int | None = None
    routing_hypergraph: RoutingHypergraph | None = None
    same_pos_cancelled: bool | None = None
    scalar_norm_weight: bool | None = None
    scale_id: str | None = None
    scale_mode: str | None = None
    scan_shift: int | None = None
    selected_plan: ParetoTilePlan | None = None
    solver_plan: ParetoTilePlan | None = None
    src: int | None = None
    src_codomain: ExecCodomain | None = None
    src_scale_mode: str | None = None
    streaming_softmax: StreamingSoftmaxContract | None = None
    theta_id: str | None = None
    tile_plan: ParetoTilePlan | None = None
    torch_dtype: torch.dtype | None = None
    transfer_edge: TileTransferEdge | None = None
    transfer_edges: tuple[TileTransferEdge, ...] | None = None
    transfer_mode: str | None = None
    transport_kind: TransportKind | None = None
    vc_id: int | None = None
    weight_dtype: torch.dtype | None = None
    wire_mode: CodecExpr | None = None
    act: ActivationKind | None = None
    act_hi_edge: str | None = None
    act_kind: ActivationKind | None = None
    act_scale_edge: str | None = None
    activation: ActivationKind | None = None
    attention_kind: str | None = None
    counts_buf: str | None = None
    dst_basis: str | None = None
    dst_gauge: str | None = None
    fx_node: str | None = None
    group: str | None = None
    group_name: str | None = None
    indirect_edge: str | None = None
    indirect_grid_edge: str | None = None
    name: str | None = None
    nax_activation_source_dtype: str | None = None
    node_id: str | None = None
    offsets_buf: str | None = None
    op_kind: str | None = None
    page_table_buf: str | None = None
    permutation_weight_edge: str | None = None
    predicate_edge: str | None = None
    ragged_offsets_edge: str | None = None
    remat_of: str | None = None
    saved_gate: str | None = None
    saved_up: str | None = None
    skip_mask_edge: str | None = None
    slab_id: str | None = None
    split_parent_op_id: str | None = None
    src_basis: str | None = None
    src_gauge: str | None = None
    sync_mode: str | None = None
    tile_op_family: str | None = None
    weight_key: str | None = None
    epilogue_ops: tuple[EpilogueNode | PointwiseKind, ...] | None = None
    epilogue_op_kinds: tuple[PointwiseKind, ...] | None = None
    group_ranks: tuple[int, ...] | None = None
    indirect_max_grid: tuple[int, ...] | None = None
    max_grid: tuple[int, ...] | None = None
    perm: tuple[int, ...] | None = None
    permute: tuple[int, ...] | None = None
    shape: tuple[int, ...] | None = None
    strided_view_strides: tuple[int, ...] | None = None
    target_shape: tuple[int, ...] | None = None
    egraph_shared_gauge_group: tuple[str, ...] | None = None
    epilogue_in_edges: tuple[str, ...] | None = None
    nax_activation_input_dtypes: tuple[str, ...] | None = None
    split_final_out_edges: tuple[str, ...] | None = None
    act_sideband_edges: tuple[tuple[str, str], ...] | None = None
    split_partial_edge_map: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        if self.act is not None:
            object.__setattr__(self, "act", ActivationKind(self.act))
        if self.activation is not None:
            object.__setattr__(self, "activation", ActivationKind(self.activation))
        if self.act_kind is not None:
            object.__setattr__(self, "act_kind", ActivationKind(self.act_kind))
        if self.epilogue_ops:
            object.__setattr__(self, "epilogue_ops", tuple(PointwiseKind(e) if isinstance(e, str) else e for e in self.epilogue_ops))
        if self.epilogue_op_kinds:
            object.__setattr__(self, "epilogue_op_kinds", tuple(map(PointwiseKind, self.epilogue_op_kinds)))
        if self.ad_phase is not None:
            object.__setattr__(self, "ad_phase", ADPhase(self.ad_phase))
        if self.split_stage is not None:
            object.__setattr__(self, "split_stage", SplitStage(self.split_stage))

    def resolve_activation(self, default: ActivationKind = ActivationKind.NONE) -> ActivationKind:
        return next((a for a in (self.act, self.act_kind, self.activation) if a is not None), default)

    def present_fields(self) -> Iterator[tuple[str, object]]:
        for key in self.__slots__:
            if (value := getattr(self, key)) is not None:
                yield key, value

    def updated(self, **changes) -> NodeAnnotations:
        return replace(self, **changes)

    @classmethod
    def ingest(cls, raw) -> NodeAnnotations:
        return raw if isinstance(raw, cls) else cls(**dict(raw or ()))
