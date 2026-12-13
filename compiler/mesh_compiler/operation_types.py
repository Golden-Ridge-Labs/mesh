"""Closed operation vocabulary shared by graph IR, solvers and target emitters."""
from dataclasses import dataclass
from enum import StrEnum
import math


class ScalarUnaryOp(StrEnum):
    EXP = "exp"
    EXP2 = "exp2"
    LOG = "log"
    LOG2 = "log2"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    ABS = "abs"
    NEG = "neg"
    TANH = "tanh"
    SILU = "silu"
    GELU = "gelu"
    RELU = "relu"
    SIGMOID = "sigmoid"
    RECIP = "recip"


class ScalarBinaryOp(StrEnum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    MAX = "max"
    MIN = "min"
    POW = "pow"
    COPYSIGN = "copysign"


class ScalarCmpOp(StrEnum):
    GT = "gt"
    GE = "ge"
    LT = "lt"
    LE = "le"
    EQ = "eq"
    NE = "ne"


class ActivationKind(StrEnum):
    NONE = ""
    EXP = "exp"
    EXP2 = "exp2"
    LOG = "log"
    LOG2 = "log2"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    ABS = "abs"
    NEG = "neg"
    TANH = "tanh"
    SILU = "silu"
    GELU = "gelu"
    RELU = "relu"
    SIGMOID = "sigmoid"
    RECIP = "recip"
    SWIGLU = "swiglu"
    GEGLU = "geglu"
    IDENTITY = "identity"
    NONE_ACT = "none_act"
    SOFTCAP = "softcap"


class PointwiseKind(StrEnum):
    SOURCE = "source"
    PACK = "pack"
    ORTHO = "ortho"
    ROW_OP = "row_op"
    MONOID_FOLD = "monoid_fold"
    WIRE_ENCODE = "wire_encode"
    WIRE_DECODE = "wire_decode"
    SKIP_FWHT = "skip_fwht"
    ACT = "act"
    ACTIVATION = "activation"
    ADD_BIAS = "add_bias"
    RESIDUAL = "residual"
    ADD_RESIDUAL = "add_residual"
    SCALAR_EXPR = "scalar_expr"
    FWHT64 = "fwht64"
    IFWHT64 = "ifwht64"
    QUANT_FP4 = "quant_fp4"
    QUANT_FP8 = "quant_fp8"
    QUANT_I8 = "quant_i8"
    DEQUANT_F32 = "dequant_f32"
    DEQUANT_BF16 = "dequant_bf16"
    DIAG_SCALE = "diag_scale"
    DIAG_UNSCALE = "diag_unscale"
    BASIS_CAST = "basis_cast"
    CAST_BF16 = "cast_bf16"
    CAST_F32 = "cast_f32"
    LINEAR_EPILOGUE = "linear_epilogue"

    EXP = "exp"
    EXP2 = "exp2"
    LOG = "log"
    LOG2 = "log2"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    ABS = "abs"
    NEG = "neg"
    TANH = "tanh"
    SILU = "silu"
    GELU = "gelu"
    RELU = "relu"
    SIGMOID = "sigmoid"
    RECIP = "recip"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    MAX = "max"
    MIN = "min"
    POW = "pow"
    COPYSIGN = "copysign"
    C0_ADD = "c0_add"
    RESIDUAL_ADD = "residual_add"
    ELEMWISE_ADD = "elemwise_add"
    BIAS_ADD = "bias_add"
    MUL_SLICE = "mul_slice"
    COPY = "copy"
    CAST = "cast"
    ELEMENTWISE = "elementwise"
    POINTWISE = "pointwise"
    BIAS_BWD = "bias_bwd"
    ZERO = "zero"
    ZERO_F32 = "zero_f32"
    SCALE = "scale"
    ADD_SCALE = "add_scale"
    RES_SCALE = "res_scale"
    ADD_CONST = "add_const"
    RSUB_CONST = "rsub_const"
    SOFTCAP = "softcap"
    SWIGLU = "swiglu"
    GEGLU = "geglu"
    ELEMENTWISE_NONLIN = "elementwise_nonlin"
    BIAS = "bias"
    TRANSPOSE = "transpose"
    SLICE = "slice"
    SHIFT_PREV = "shift_prev"
    SHIFT_NEXT = "shift_next"
    BROADCAST = "broadcast"
    RESHAPE = "reshape"
    PAD_SLICE = "pad_slice"
    POINTWISE_BWD = "pointwise_bwd"


class IndexMapKind(StrEnum):
    TRANSPOSE = "transpose"
    CONCAT = "concat"
    SLICE = "slice"
    SHIFT_PREV = "shift_prev"
    SHIFT_NEXT = "shift_next"
    PAD_SLICE = "pad_slice"
    BROADCAST = "broadcast"
    EMBEDDING = "embedding"
    GATHER = "gather"
    GATHER_ROWS = "gather_rows"
    SCATTER = "scatter"
    SCATTER_ADD = "scatter_add"
    RESHAPE = "reshape"
    VIEW = "view"
    GRAPH_OUTPUT = "graph_output"
    OPT_ADAMW = "opt_adamw"
    OPT_MUON_NS = "opt_muon_ns"
    LM_HEAD_TOPK_CE_BWD = "lm_head_topk_ce_bwd"


class DebiasScheme(StrEnum):
    NONE = "none"
    ANTITHETIC = "antithetic"
    WALSH = "walsh"


class IndirectDirection(StrEnum):
    FORWARD = "forward"
    BACKWARD = "backward"
    DISPATCH = "dispatch"
    COMBINE = "combine"


class TokenOp(StrEnum):
    PUBLISH_TILE = "publish_tile"
    AWAIT_COLLECTIVE = "await_collective"
    ASYNC_LOAD = "async_load"
    AWAIT_TOKEN = "await_token"


class ScanDirection(StrEnum):
    FORWARD = "forward"
    REVERSE = "reverse"


class GainMode(StrEnum):
    SCALAR = "scalar"
    DIAG = "diag"
    MATRIX_WY = "matrix_wy"


class StageRole(StrEnum):
    NONE = ""
    C2_AFFINE_SCAN = "c2_affine_scan"
    C2_AFFINE_SCAN_SPLIT_S1 = "c2_affine_scan_split_s1"
    C2_AFFINE_SCAN_SPLIT_S2 = "c2_affine_scan_split_s2"
    C2_CHUNKED_S1 = "c2_chunked_s1"
    C2_CHUNKED_S2 = "c2_chunked_s2"
    C2_MATRIX_SCAN = "c2_matrix_scan"
    GROUPED_MOE = "grouped_moe"
    POINTWISE = "pointwise"
    RAGGED_EP = "ragged_ep"
    RECURRENT_CARRY = "recurrent_carry"
    REPR_CONVERT = "repr_convert"
    WIRE_UNPACK = "wire_unpack"
    COPY_AUX_LOCAL = "copy_aux_local"
    MONOID_FOLD = "monoid_fold"
    ONLINE_LSE = "online_lse"
    RMS_NORM = "rms_norm"
    ROPE = "rope"
    ROW_REDUCE = "row_reduce"
    SIMT_SOFTMAX = "simt_softmax"
    STRIDED_2D_PACK = "strided_2d_pack"
    STRIDED_2D_UNPACK = "strided_2d_unpack"
    TC_FA_BWD = "tc_fa_bwd"
    TC_OZAKI3_S8_GEMM = "tc_ozaki3_s8_gemm"
    TC_SPLITK_S1 = "tc_splitk_s1"
    TC_SPLITK_S2 = "tc_splitk_s2"
    TC_SPLITKV_FA_S1 = "tc_splitkv_fa_s1"
    TC_SPLITKV_FA_S2 = "tc_splitkv_fa_s2"
    VC_SEQ_BUMP = "vc_seq_bump"
    WELFORD = "welford"
    TC_GEMM = "tc_gemm"
    TC_MIXED_RADIX_S8_GEMM = "tc_mixed_radix_s8_gemm"
    TC_FA = "tc_fa"
    WIRE_PACK = "wire_pack"

    STRATUM_LEADER_MERGE = "stratum_leader_merge"
    FLAT = "flat"
    V_RAGGED = "v_ragged"
    CUT_EXCHANGE = "cut_exchange"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_GATHER = "all_gather"
    PACKED_TREE_ALLREDUCE = "packed_tree_allreduce"
    PACKED_TREE_BCAST = "packed_tree_bcast"
    STREAMING_REDUCE_RELAY = "streaming_reduce_relay"
    RING_ALLREDUCE = "ring_allreduce"
    RING2D_ALLREDUCE = "ring2d_allreduce"


class AwaitMode(StrEnum):
    NOOP = "noop"
    REDUCE = "reduce"
    REDUCE_RX_ONLY = "reduce_rx_only"
    COPY_RX = "copy_rx"
    COPY_LOCAL = "copy_local"
    GATHER = "gather"


class BarrierOrder(StrEnum):
    WG_THEN_FENCE = "wg_then_fence"
    FENCE_THEN_WG = "fence_then_wg"


class TransportKind(StrEnum):
    DIRECT_CB = "direct_cb"
    TB5_RDMA = "tb5_rdma"
    TB4_RDMA = "tb4_rdma"
    RDMA_ROCE = "rdma_roce"
    ROCE = "roce"
    NIC_RAIL = "nic_rail"
    OTHER = "other"

    @classmethod
    def _missing_(cls, value):
        return cls.OTHER

    ROCE_RDMA = "roce_rdma"
    ROCE_RDMA_STAGED = "roce_rdma_staged"
    INFINIBAND_RDMA = "infiniband_rdma"
    INFINIBAND_RDMA_STAGED = "infiniband_rdma_staged"
    POINT_TO_POINT_RDMA = "point_to_point_rdma"
    POINT_TO_POINT_EL0_NHI = "point_to_point_el0_nhi"
    POINT_TO_POINT_IP = "point_to_point_ip"
    PORT_CAPACITATED_SWITCH = "port_capacitated_switch"
    SHARED_WIRELESS_MEDIUM = "shared_wireless_medium"
    NHI_ALIAS = "direct_nhi"
    TB5 = "tb5"
    TB4 = "tb4"
    MESH0_RDMA = "mesh0_rdma"
    CUDA_IPC = "cuda_ipc"
    P2P = "p2p"
    IP = "ip"
    TCP_IP = "tcp_ip"
    DIRECT_NHI = "direct-nhi"
    PCIE_P2P = "pcie_p2p"
    INTER_DIE_COHERENT = "inter_die_coherent"
    IBV = "ibv"
    TB4_IP = "tb4_ip"
    TB5_IP = "tb5_ip"
    RDMA = "rdma"
    MESH0 = "mesh0"
    TCP = "tcp"
    NVLINK = "nvlink"
    IPC = "ipc"
    HOST = "host"
    PERSISTENT_ICB = "persistent_icb"


class MonoidKind(StrEnum):
    NONE = "none"
    OVERWRITE = "overwrite"
    SUM = C0_ADD = "c0_sum"
    MAX = C0_MAX = "c0_max"
    MIN = C0_MIN = "c0_min"
    PROD = "c0_prod"
    ONLINE_SOFTMAX = C1_ONLINE_SOFTMAX = "c1_online_softmax"
    WELFORD = C1_WELFORD = "c1_welford"
    ONLINE_LSE = C1_ONLINE_LSE = "c1_online_lse"
    GUMBEL_MAX = C1_GUMBEL_MAX = "c1_gumbel_max"
    AFFINE_SCAN = C2_AFFINE_SCAN = "c2_affine_scan"
    MATRIX_SCAN = C2_MATRIX_SCAN = "c2_matrix_scan"
    RMS_SQ_SUM = "rms_sq_sum"
    CUSTOM = "custom"

    @classmethod
    def _missing_(cls, value):
        return MONOID_ALIASES.get(value)


MonoidOp = MonoidKind
MONOID_ALIASES = {
    "overwrite": MonoidKind.OVERWRITE,
    "sum": MonoidKind.SUM,
    "add": MonoidKind.SUM,
    "c0_add": MonoidKind.SUM,
    "c0_sum": MonoidKind.SUM,
    "prod": MonoidKind.PROD,
    "c0_prod": MonoidKind.PROD,
    "mul": MonoidKind.PROD,
    "c0_mul": MonoidKind.PROD,
    "max": MonoidKind.MAX,
    "c0_max": MonoidKind.MAX,
    "min": MonoidKind.MIN,
    "c0_min": MonoidKind.MIN,
    "online_softmax": MonoidKind.ONLINE_SOFTMAX,
    "c1_online_softmax": MonoidKind.ONLINE_SOFTMAX,
    "online_softmax_cp": MonoidKind.ONLINE_SOFTMAX,
    "online_lse": MonoidKind.ONLINE_LSE,
    "c1_online_lse": MonoidKind.ONLINE_LSE,
    "welford": MonoidKind.WELFORD,
    "c1_welford": MonoidKind.WELFORD,
    "gumbel_max": MonoidKind.GUMBEL_MAX,
    "c1_gumbel_max": MonoidKind.GUMBEL_MAX,
    "affine_scan": MonoidKind.AFFINE_SCAN,
    "c2_affine_scan": MonoidKind.AFFINE_SCAN,
    "affine_scan_fwd": MonoidKind.AFFINE_SCAN,
    "affine_scan_rev": MonoidKind.AFFINE_SCAN,
    "prefix_scan": MonoidKind.AFFINE_SCAN,
    "suffix_scan": MonoidKind.AFFINE_SCAN,
    "c2_scan": MonoidKind.AFFINE_SCAN,
    "c2_prefix_scan": MonoidKind.AFFINE_SCAN,
    "matrix_scan": MonoidKind.MATRIX_SCAN,
    "c2_matrix_scan": MonoidKind.MATRIX_SCAN,
    "rms_sq_sum": MonoidKind.RMS_SQ_SUM,
    "copy": MonoidKind.OVERWRITE,
    "matrix_wy": MonoidKind.MATRIX_SCAN,
}


ALG_NONE = 0
ALG_C0_COMM = 1
ALG_C1_LIFTED = 2
ALG_C2_INTERVAL = 3


@dataclass(frozen=True)
class PureMonoid:
    """Representation-opaque algebraic monoid."""

    kind: MonoidKind
    alg_class: int
    identity: tuple[float, ...]
    wire_amp_ideal: float = 1.0


PURE_MONOIDS: dict[MonoidKind, PureMonoid] = {
    MonoidKind.NONE: PureMonoid(MonoidKind.NONE, ALG_NONE, ()),
    MonoidKind.OVERWRITE: PureMonoid(MonoidKind.OVERWRITE, ALG_C0_COMM, (0.0,)),
    MonoidKind.PROD: PureMonoid(MonoidKind.PROD, ALG_C0_COMM, (1.0,)),
    MonoidKind.RMS_SQ_SUM: PureMonoid(MonoidKind.RMS_SQ_SUM, ALG_C0_COMM, (0.0,)),
    MonoidKind.SUM: PureMonoid(MonoidKind.SUM, ALG_C0_COMM, (0.0,), 1.0),
    MonoidKind.MAX: PureMonoid(MonoidKind.MAX, ALG_C0_COMM, (-math.inf,), 1.0),
    MonoidKind.MIN: PureMonoid(MonoidKind.MIN, ALG_C0_COMM, (math.inf,), 1.0),
    MonoidKind.ONLINE_SOFTMAX: PureMonoid(MonoidKind.ONLINE_SOFTMAX, ALG_C1_LIFTED, (-math.inf, 0.0, 0.0), 1.0),
    MonoidKind.WELFORD: PureMonoid(MonoidKind.WELFORD, ALG_C1_LIFTED, (0.0, 0.0, 0.0), 1.0),
    MonoidKind.ONLINE_LSE: PureMonoid(MonoidKind.ONLINE_LSE, ALG_C1_LIFTED, (-math.inf, 0.0), 1.0),
    MonoidKind.GUMBEL_MAX: PureMonoid(MonoidKind.GUMBEL_MAX, ALG_C1_LIFTED, (-math.inf, -1.0, -math.inf), 1.0),
    MonoidKind.AFFINE_SCAN: PureMonoid(MonoidKind.AFFINE_SCAN, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
    MonoidKind.MATRIX_SCAN: PureMonoid(MonoidKind.MATRIX_SCAN, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
}


class CollectiveAlgebra(StrEnum):
    LOCAL_SLICE = "local_slice"
    ALL_TO_ALL_DISPATCH = "all_to_all_dispatch"
    ALL_TO_ALL_COMBINE = "all_to_all_combine"
    BASIS_TRANSFORM = "basis_transform"
    CODEC_TRANSCODE = "codec_transcode"
    ROOTED_REDUCE = "rooted_reduce"
    NONE = ""
    ALL_REDUCE = "all_reduce"
    ALLREDUCE = "allreduce"
    ALLREDUCE_SUM = "allreduce_sum"
    REDUCE = "reduce"
    SUM = "sum"
    REDUCE_SCATTER = "reduce_scatter"
    REDUCESCATTER = "reducescatter"
    REDUCESCATTER_SUM = "reducescatter_sum"
    EP_COMBINE = "ep_combine"
    ALL_GATHER = "all_gather"
    ALLGATHER = "allgather"
    ALL_TO_ALL = "all_to_all"
    ALLTOALL = "alltoall"
    ALL2ALL = "all2all"
    EP_DISPATCH = "ep_dispatch"
    BROADCAST = "broadcast"
    BCAST = "bcast"
    P2P = "p2p"
    SEND = "send"
    RECV = "recv"
    SEND_RECV = "send_recv"
    RECV_SEND = "recv_send"
    SENDRECV = "sendrecv"
    ONLINE_SOFTMAX = "online_softmax"
    C1_ONLINE_SOFTMAX = "c1_online_softmax"
    ONLINE_SOFTMAX_CP = "online_softmax_cp"
    HIER_SOFTMAX_REDUCE = "hier_softmax_reduce"
    ONLINE_LSE = "online_lse"
    C1_ONLINE_LSE = "c1_online_lse"
    WELFORD = "welford"
    C1_WELFORD = "c1_welford"
    GUMBEL_MAX = "gumbel_max"
    C1_GUMBEL_MAX = "c1_gumbel_max"
    AFFINE_SCAN = "affine_scan"
    C2_AFFINE_SCAN = "c2_affine_scan"
    AFFINE_SCAN_FWD = "affine_scan_fwd"
    AFFINE_SCAN_REV = "affine_scan_rev"
    PREFIX_SCAN = "prefix_scan"
    C2_SCAN = "c2_scan"
    C2_PREFIX_SCAN = "c2_prefix_scan"
    SUFFIX_SCAN = "suffix_scan"
    MATRIX_SCAN = "matrix_scan"
    C2_MATRIX_SCAN = "c2_matrix_scan"
    MATRIX_SCAN_FWD = "matrix_scan_fwd"
    MATRIX_SCAN_REV = "matrix_scan_rev"
    CUT_EXCHANGE = "cut_exchange"
    ALLTOALL_T = "alltoall_t"
    C0_SUM_DQ_RS_DKV = "c0_sum_dq_rs_dkv"

    @classmethod
    def _missing_(cls, value):
        return COLLECTIVE_SHORTHANDS.get(value)

    @property
    def canonical(self) -> "CollectiveAlgebra":
        return COLLECTIVE_ALIASES.get(self, (self, self))[1]

    def is_reverse(self, direction: ScanDirection) -> bool:
        if self in (self.SUFFIX_SCAN, self.AFFINE_SCAN_REV, self.MATRIX_SCAN_REV):
            return True
        return self not in (self.AFFINE_SCAN_FWD, self.MATRIX_SCAN_FWD) and direction is ScanDirection.REVERSE

    @property
    def default_monoid(self) -> MonoidKind:
        return _DEFAULT_MONOIDS.get(self.canonical, MonoidKind.OVERWRITE)


COLLECTIVE_SHORTHANDS = {
    "ar": CollectiveAlgebra.ALLREDUCE, "ag": CollectiveAlgebra.ALLGATHER,
    "rs": CollectiveAlgebra.REDUCESCATTER, "a2a": CollectiveAlgebra.ALL_TO_ALL,
    "ring_fetch": CollectiveAlgebra.P2P, "weight_ring_fetch": CollectiveAlgebra.P2P,
}


_DEFAULT_MONOIDS = {
    CollectiveAlgebra.ALLREDUCE: MonoidKind.SUM,
    CollectiveAlgebra.REDUCESCATTER: MonoidKind.SUM,
    CollectiveAlgebra.ONLINE_SOFTMAX: MonoidKind.ONLINE_SOFTMAX,
    CollectiveAlgebra.ONLINE_LSE: MonoidKind.ONLINE_LSE,
    CollectiveAlgebra.GUMBEL_MAX: MonoidKind.GUMBEL_MAX,
    CollectiveAlgebra.WELFORD: MonoidKind.WELFORD,
    CollectiveAlgebra.AFFINE_SCAN: MonoidKind.AFFINE_SCAN,
    CollectiveAlgebra.AFFINE_SCAN_FWD: MonoidKind.AFFINE_SCAN,
    CollectiveAlgebra.AFFINE_SCAN_REV: MonoidKind.AFFINE_SCAN,
    CollectiveAlgebra.PREFIX_SCAN: MonoidKind.AFFINE_SCAN,
    CollectiveAlgebra.SUFFIX_SCAN: MonoidKind.AFFINE_SCAN,
    CollectiveAlgebra.MATRIX_SCAN: MonoidKind.MATRIX_SCAN,
    CollectiveAlgebra.MATRIX_SCAN_FWD: MonoidKind.MATRIX_SCAN,
    CollectiveAlgebra.MATRIX_SCAN_REV: MonoidKind.MATRIX_SCAN,
}

COLLECTIVE_ALIASES = {
    CollectiveAlgebra.ALL_REDUCE: (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE),
    CollectiveAlgebra.ALLREDUCE: (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE),
    CollectiveAlgebra.ALLREDUCE_SUM: (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE),
    CollectiveAlgebra.REDUCE: (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE),
    CollectiveAlgebra.SUM: (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE),
    CollectiveAlgebra.REDUCE_SCATTER: (CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.REDUCESCATTER),
    CollectiveAlgebra.REDUCESCATTER: (CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.REDUCESCATTER),
    CollectiveAlgebra.REDUCESCATTER_SUM: (CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.REDUCESCATTER),
    CollectiveAlgebra.EP_COMBINE: (CollectiveAlgebra.REDUCE_SCATTER, CollectiveAlgebra.REDUCESCATTER),
    CollectiveAlgebra.ALL_GATHER: (CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.ALLGATHER),
    CollectiveAlgebra.ALLGATHER: (CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.ALLGATHER),
    CollectiveAlgebra.ALL_TO_ALL: (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALL_TO_ALL),
    CollectiveAlgebra.ALLTOALL: (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALL_TO_ALL),
    CollectiveAlgebra.ALL2ALL: (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALL_TO_ALL),
    CollectiveAlgebra.EP_DISPATCH: (CollectiveAlgebra.ALL_TO_ALL, CollectiveAlgebra.ALL_TO_ALL),
    CollectiveAlgebra.BROADCAST: (CollectiveAlgebra.BROADCAST, CollectiveAlgebra.BROADCAST),
    CollectiveAlgebra.BCAST: (CollectiveAlgebra.BROADCAST, CollectiveAlgebra.BROADCAST),
    CollectiveAlgebra.P2P: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.SEND: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.RECV: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.SEND_RECV: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.RECV_SEND: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.SENDRECV: (CollectiveAlgebra.P2P, CollectiveAlgebra.P2P),
    CollectiveAlgebra.ONLINE_SOFTMAX: (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX),
    CollectiveAlgebra.C1_ONLINE_SOFTMAX: (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX),
    CollectiveAlgebra.ONLINE_SOFTMAX_CP: (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX),
    CollectiveAlgebra.HIER_SOFTMAX_REDUCE: (CollectiveAlgebra.ONLINE_SOFTMAX, CollectiveAlgebra.ONLINE_SOFTMAX),
    CollectiveAlgebra.ONLINE_LSE: (CollectiveAlgebra.ONLINE_LSE, CollectiveAlgebra.ONLINE_LSE),
    CollectiveAlgebra.C1_ONLINE_LSE: (CollectiveAlgebra.ONLINE_LSE, CollectiveAlgebra.ONLINE_LSE),
    CollectiveAlgebra.WELFORD: (CollectiveAlgebra.WELFORD, CollectiveAlgebra.WELFORD),
    CollectiveAlgebra.C1_WELFORD: (CollectiveAlgebra.WELFORD, CollectiveAlgebra.WELFORD),
    CollectiveAlgebra.GUMBEL_MAX: (CollectiveAlgebra.GUMBEL_MAX, CollectiveAlgebra.GUMBEL_MAX),
    CollectiveAlgebra.C1_GUMBEL_MAX: (CollectiveAlgebra.GUMBEL_MAX, CollectiveAlgebra.GUMBEL_MAX),
    CollectiveAlgebra.AFFINE_SCAN: (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN),
    CollectiveAlgebra.C2_AFFINE_SCAN: (CollectiveAlgebra.AFFINE_SCAN, CollectiveAlgebra.AFFINE_SCAN),
    CollectiveAlgebra.AFFINE_SCAN_FWD: (CollectiveAlgebra.AFFINE_SCAN_FWD, CollectiveAlgebra.AFFINE_SCAN_FWD),
    CollectiveAlgebra.AFFINE_SCAN_REV: (CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.AFFINE_SCAN_REV),
    CollectiveAlgebra.PREFIX_SCAN: (CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.PREFIX_SCAN),
    CollectiveAlgebra.C2_SCAN: (CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.PREFIX_SCAN),
    CollectiveAlgebra.C2_PREFIX_SCAN: (CollectiveAlgebra.PREFIX_SCAN, CollectiveAlgebra.PREFIX_SCAN),
    CollectiveAlgebra.SUFFIX_SCAN: (CollectiveAlgebra.SUFFIX_SCAN, CollectiveAlgebra.SUFFIX_SCAN),
    CollectiveAlgebra.MATRIX_SCAN: (CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.MATRIX_SCAN),
    CollectiveAlgebra.C2_MATRIX_SCAN: (CollectiveAlgebra.MATRIX_SCAN, CollectiveAlgebra.MATRIX_SCAN),
}


class RewriteOp(StrEnum):
    ABSORB_DIAG_GAUGE = "absorb_diag_gauge"
    ABSORB_DIAG_GAUGE_INV = "absorb_diag_gauge_inv"
    ABSORB_FWHT64 = "absorb_fwht64"
    ADD = "add"
    ADJOINT = "adjoint"
    AFFINE_SCAN = "affine_scan"
    AFFINE_SCAN_FWD = "affine_scan_fwd"
    AFFINE_SCAN_REV = "affine_scan_rev"
    ALLGATHER = "allgather"
    ALLREDUCE = "allreduce"
    ALLREDUCE_SUM = "allreduce_sum"
    ALLTOALL = "alltoall"
    ALLTOALL_T = "alltoall_t"
    BROADCAST = "broadcast"
    C0_SUM_DQ_RS_DKV = "c0_sum_dq_rs_dkv"
    CODEC = "codec"
    COMPOSE = "compose"
    CONTRACT = "contract"
    DIAG_GAUGE = "diag_gauge"
    DIAG_GAUGE_INV = "diag_gauge_inv"
    DIAGONAL_GAUGE = "diagonal_gauge"
    DOT = "dot"
    DOT_QK = "dot_qk"
    DOT_REL_ROPE = "dot_rel_rope"
    EP_DISPATCH = "ep_dispatch"
    FOLD_MONOID = "fold_monoid"
    FRAME_CAST = "frame_cast"
    FUSED_GATHER_RES_NORM = "fused_gather_res_norm"
    FWHT = "fwht"
    FWHT64 = "fwht64"
    GATHER = "gather"
    GEMM = "gemm"
    GUMBEL_MAX = "gumbel_max"
    ID = "id"
    IFWHT64 = "ifwht64"
    INPUT = "input"
    INV_FWHT = "inv_fwht"
    INV_NORM = "inv_norm"
    L2_NORM = "l2_norm"
    L2NORM = "l2norm"
    LIFTED_NORM = "lifted_norm"
    LINEAR = "linear"
    LINEAR_LAYOUT = "linear_layout"
    MATMUL = "matmul"
    MATRIX_SCAN = "matrix_scan"
    MATRIX_SCAN_FWD = "matrix_scan_fwd"
    MATRIX_SCAN_REV = "matrix_scan_rev"
    MONOID_FOLD = "monoid_fold"
    ONLINE_LSE = "online_lse"
    ONLINE_SOFTMAX_CP = "online_softmax_cp"
    OPAQUE = "opaque"
    ORTHO_FWHT64 = "ortho_fwht64"
    P2P = "p2p"
    P2P_RECV = "p2p_recv"
    P2P_SEND = "p2p_send"
    PAR = "par"
    PREFIX_SCAN = "prefix_scan"
    PROJ = "proj"
    QK_DOT = "qk_dot"
    QUANT = "quant"
    QUANT_NVFP4 = "quant_nvfp4"
    REDUCE_SCATTER = "reduce_scatter"
    REDUCESCATTER = "reducescatter"
    REDUCESCATTER_SUM = "reducescatter_sum"
    REPLICATED_SUBGRAPH = "replicated_subgraph"
    RMS_NORM = "rms_norm"
    RMSNORM = "rmsnorm"
    ROPE = "rope"
    ROPE_INV = "rope_inv"
    SCALE_FACTOR = "scale_factor"
    SEQ_BARRIER = "seq_barrier"
    SHARDED_SUBGRAPH = "sharded_subgraph"
    SOFTCAP = "softcap"
    SOFTMAX_QK = "softmax_qk"
    SUFFIX_SCAN = "suffix_scan"
    T = "t"
    TILE_FOLD = "tile_fold"
    TRANSPOSE = "transpose"
    WELFORD = "welford"
    WIRE_CODEC = "wire_codec"
    WIRE_ENCODE = "wire_encode"


class FrameKind(StrEnum):
    IDENTITY = "identity"
    FWHT64 = "fwht64"
    ROPE = "rope"
    GENERAL_ORTHO = "general_ortho"
    UNIT = "unit"
    DIAG = "diag"
    DIAG_INV = "diag_inv"


class GuardKind(StrEnum):
    ALWAYS_TRUE = "always_true"
    AND = "and"
    BOUNDS = "bounds"
    CAUSAL = "causal"
    WINDOW = "window"


class BindingRole(StrEnum):
    ACT_SCALE = "act_scale"
    ACT_SIDEBAND = "act_sideband"
    EP_IN = "ep_in"
    IN_EDGE = "in_edge"
    OUT_EDGE = "out_edge"
    PUB_DOORBELL = "pub_doorbell"
    PUB_GROUP_DONE = "pub_group_done"
    SCRATCH_IN = "scratch_in"
    SCRATCH_OUT = "scratch_out"
    WEIGHT_STREAM = "weight_stream"
