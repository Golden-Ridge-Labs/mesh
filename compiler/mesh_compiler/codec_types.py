"""Closed domains shared by physical representations, micro-IR and target lowerings."""

from enum import Enum, StrEnum
from typing import NamedTuple


class _Token(Enum):
    def __str__(self) -> str:
        return self.value


class ExecCodomain(_Token):
    ZERO = "zero"
    BF16 = "bf16"
    F16 = "f16"
    F32 = "f32"
    I8 = "i8"
    I4 = "i4"
    I6 = "i6"
    FP8 = "fp8"
    FP4 = "fp4"
    MIXED_BF16_NVFP4 = "mixed_bf16_nvfp4"
    I32 = "i32"
    U32 = "u32"
    I64 = "i64"


class IndexDtype(Enum):
    NONE = None
    I32 = ExecCodomain.I32
    U32 = ExecCodomain.U32
    I64 = ExecCodomain.I64

    @property
    def byte_width(self) -> int:
        return 0 if self is IndexDtype.NONE else 8 if self is IndexDtype.I64 else 4


class StratumKind(_Token):
    ZERO = "zero"
    BF16 = "bf16"
    FP16 = "fp16"
    DIRECT_I8 = "direct_i8"
    MR = "mr"
    OZAKI = "ozaki"
    PIPE_I8 = "pipe_i8"
    PIPE_BF16 = "pipe_bf16"
    FP8 = "fp8"
    FP4 = "fp4"
    MIXED_BF16_NVFP4 = "mixed_bf16_nvfp4"


class ExecutionMode(_Token):
    MMA = "mma"
    VECTOR = "vector"
    PER_STRATUM_NAX = "per_stratum_nax"
    CODEBOOK_SPACE = "codebook_space"
    DIRECT = "direct"
    OZAKI_CRT = "ozaki_crt"
    PYTHON_REF = "python_ref"


class StreamRole(_Token):
    DATA = "data"
    HI_DATA = "hi_data"
    NV4_DATA = "act_nv4_data"
    NV4_SCALE = "act_nv4_scale"
    BLK64_SCALE = "blk64_scale"
    ROW_SCALE = "row_scale"
    SCALE = "scale"
    PAYLOAD = "payload"
    OUTPUT = "output"
    LUT = "lut"
    GLOBAL_SCALE = "global_scale"
    SPARSE_IDX = "sparse_idx"
    SPARSE_VAL = "sparse_val"
    DIAG = "diag"
    SELECTOR = "selector"
    CODEBOOK = "codebook"
    COSET = "coset"
    RANS_STATE = "rans_state"
    RANS_COUNT = "rans_count"
    RANS_LUT = "rans_lut"


class Direction(_Token):
    ENCODE = "encode"
    DECODE = "decode"


class Packing(_Token):
    ZERO = "zero"
    BYTE = "byte"
    NIBBLE = "nibble"
    PACKED_B1 = "packed_b1"
    PACKED_B2 = "packed_b2"
    PACKED_B3 = "packed_b3"
    PACKED6_3W8L = "packed6_3w8l"
    U16 = "u16"
    U32 = "u32"
    RANS = "rans"
    MEALY_RANS = "mealy_rans"


class ScaleEncoding(_Token):
    NONE = "none"
    FP16 = "fp16"
    FP16_ZP = "fp16_zp"
    E4M3 = "e4m3"
    E8M0 = "e8m0"
    F32 = "f32"
    ROW_F32 = "row_f32"


class GlobalScaleMode(_Token):
    NONE = "none"
    ROW_F32 = "row_f32"
    GLOBAL_F32 = "global_f32"


class KernelExecutionMode(_Token):
    SINGLE_DOMAIN = "single_domain"
    DIE_PARTITIONED = "die_partitioned"
    MULTI_DISPATCH_DOMAIN = "multi_dispatch_domain"


class MicroAtom(_Token):
    BF16 = "BF16"
    FP16 = "FP16"
    FP32 = "FP32"
    INT2 = "INT2"
    INT4 = "INT4"
    INT4_ASYM = "INT4_ASYM"
    INT6 = "INT6"
    INT8 = "INT8"
    LATTICE_D4_I8 = "LATTICE_D4_I8"
    LATTICE_E8_I8 = "LATTICE_E8_I8"
    LOG_RANGE = "LOG_RANGE"
    LUT16 = "LUT16"
    LUT_I8 = "LUT_I8"
    MEALY_RANS_I8 = "MEALY_RANS_I8"
    MIXED_RADIX_I8 = "MIXED_RADIX_I8"
    MXFP8 = "MXFP8"
    NVFP4 = "NVFP4"
    OZAKI_CRT_I8 = "OZAKI_CRT_I8"
    QJL1 = "QJL1"
    RANS_I8 = "RANS_I8"
    ZERO = "ZERO"


class ScaleGranularity(_Token):
    NONE = "none"
    PER_ROW = "per_row"
    BLOCK64 = "block64"
    PER_TENSOR = "per_tensor"


class BufferDtype(StrEnum):
    U8 = "u8"
    I8 = "i8"
    U16 = "u16"
    U32 = "u32"
    I32 = "i32"
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    FP8 = "fp8"
    U32_SCALAR = "u32_scalar"

    @property
    def byte_width(self) -> int:
        return BUFFER_ABI[self].width


class BufferABI(NamedTuple):
    width: int
    llvm: str
    cuda_type: str
    air: str
    air_cast: str | None = None

    @property
    def cuda(self) -> str:
        return self.cuda_type

    @property
    def air_binding(self):
        return self.air, self.air if self.air_cast else self.llvm, self.width, self.air_cast


BUFFER_ABI = {
    BufferDtype.U8: BufferABI(1, "i8", "uint8_t", "u8"),
    BufferDtype.I8: BufferABI(1, "i8", "int8_t", "i8"),
    BufferDtype.FP8: BufferABI(1, "i8", "uint8_t", "i8"),
    BufferDtype.U16: BufferABI(2, "i16", "uint16_t", "half", "i16"),
    BufferDtype.F16: BufferABI(2, "half", "uint16_t", "half"),
    BufferDtype.BF16: BufferABI(2, "bfloat", "uint16_t", "bfloat", "i16"),
    BufferDtype.F32: BufferABI(4, "float", "float", "float"),
    BufferDtype.I32: BufferABI(4, "i32", "int32_t", "i32"),
    BufferDtype.U32: BufferABI(4, "i32", "uint32_t", "i32"),
    BufferDtype.U32_SCALAR: BufferABI(4, "i32", "uint32_t", "i32"),
}


class SparseValDtype(StrEnum):
    BF16 = "bf16"
    FP8 = "fp8"
    F32 = "f32"
    I8 = "i8"


class MicroOpKind(StrEnum):
    ADD = "add"
    SELECT = "select"
    FMA = "fma"


class CombineKind(StrEnum):
    GENERIC = "generic"
    RVQ = "rvq"
    DUAL_RVQ = "dual_rvq"
    BLOCK_SPLIT = "block_split"
    SPARSE_OUTLIER = "sparse_outlier"
    RESIDUAL = "residual"
    KV_CACHE = "kv_cache"
    RECURRENT_CARRY = "recurrent_carry"
    SUBSPACE_SPLIT = "subspace_split"
