// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
// Canonical source of truth: compiler/mesh_compiler/abi_schema.py
#pragma once

#include <stddef.h>
#include <stdint.h>

enum Sm120TileWireCodec : int32_t {
    SM120_TILE_CODEC_RAW_U8 = 0,
    SM120_TILE_CODEC_BF16 = 1,
    SM120_TILE_CODEC_HAD8 = 2,
    SM120_TILE_CODEC_HAD6_PK = 3,
    SM120_TILE_CODEC_CODEC_EXPR = 4,
};

enum Sm120TileIndexMode : int32_t {
    SM120_TILE_IDX_CONTIG = 0,
    SM120_TILE_IDX_GATHER = 1,
    SM120_TILE_IDX_SCATTER = 2,
};

enum Sm120TileMonoidOp : int32_t {
    SM120_TILE_MONOID_OVERWRITE = 0,
    SM120_TILE_MONOID_C0_ADD = 1,
    SM120_TILE_MONOID_C1_ONLINE_SOFTMAX = 2,
    SM120_TILE_MONOID_C2_AFFINE_SCAN = 3,
    SM120_TILE_MONOID_C0_MAX = 4,
    SM120_TILE_MONOID_C0_MIN = 5,
    SM120_TILE_MONOID_C1_WELFORD = 6,
    SM120_TILE_MONOID_C1_ONLINE_LSE = 7,
};

enum Sm120TileFlags : int32_t {
    SM120_TILE_FLAG_LSE_BASE_E = 1 << 0,
    SM120_TILE_FLAG_SKIP_FWHT = 1 << 1,
    SM120_TILE_FLAG_C2_LOCAL_LEFT = 1 << 2,
    SM120_TILE_FLAG_C2_DIAG_GAIN = 1 << 3,
};

enum Sm120GraphOpKind : int32_t {
    SM120_GRAPH_OP_TILE_PUBLISH = 22,
    SM120_GRAPH_OP_TILE_AWAIT_FOLD = 23,
    SM120_GRAPH_OP_STREAM_JOIN = 24,
    SM120_GRAPH_OP_NIC_PUBLISH = 25,
    SM120_GRAPH_OP_NIC_AWAIT_FOLD = 26,
    SM120_GRAPH_OP_CU_FUNCTION = 27,
};

constexpr int32_t SM120_TILE_PUB_FLAG_WIRE_CODEC_SHIFT = 0;
constexpr int32_t SM120_TILE_PUB_FLAG_WIRE_CODEC_MASK = 0xF;
constexpr int32_t SM120_TILE_PUB_FLAG_INDEX_MODE_SHIFT = 4;
constexpr int32_t SM120_TILE_PUB_FLAG_INDEX_MODE_MASK = 0xF;
constexpr int32_t SM120_TILE_PUB_FLAG_VC_ID_SHIFT = 8;
constexpr int32_t SM120_TILE_PUB_FLAG_VC_ID_MASK = 0xFF;
constexpr int32_t SM120_TILE_PUB_FLAG_TILE_FLAGS_SHIFT = 16;
constexpr int32_t SM120_TILE_PUB_FLAG_TILE_FLAGS_MASK = 0xF;
constexpr int32_t SM120_TILE_PUB_FLAG_STREAM_LANE_SHIFT = 24;
constexpr int32_t SM120_TILE_PUB_FLAG_STREAM_LANE_MASK = 0x7;
constexpr int32_t SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_SHIFT = 27;
constexpr int32_t SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_MASK = 0x1;

constexpr int32_t SM120_TILE_FOLD_FLAG_WIRE_CODEC_SHIFT = 0;
constexpr int32_t SM120_TILE_FOLD_FLAG_WIRE_CODEC_MASK = 0xF;
constexpr int32_t SM120_TILE_FOLD_FLAG_INDEX_MODE_SHIFT = 4;
constexpr int32_t SM120_TILE_FOLD_FLAG_INDEX_MODE_MASK = 0xF;
constexpr int32_t SM120_TILE_FOLD_FLAG_MONOID_OP_SHIFT = 8;
constexpr int32_t SM120_TILE_FOLD_FLAG_MONOID_OP_MASK = 0xF;
constexpr int32_t SM120_TILE_FOLD_FLAG_VC_ID_SHIFT = 12;
constexpr int32_t SM120_TILE_FOLD_FLAG_VC_ID_MASK = 0xFF;
constexpr int32_t SM120_TILE_FOLD_FLAG_TILE_FLAGS_SHIFT = 20;
constexpr int32_t SM120_TILE_FOLD_FLAG_TILE_FLAGS_MASK = 0xF;
constexpr int32_t SM120_TILE_FOLD_FLAG_STREAM_LANE_SHIFT = 24;
constexpr int32_t SM120_TILE_FOLD_FLAG_STREAM_LANE_MASK = 0x7;
constexpr int32_t SM120_TILE_FOLD_FLAG_EXPLICIT_JOIN_SHIFT = 27;
constexpr int32_t SM120_TILE_FOLD_FLAG_EXPLICIT_JOIN_MASK = 0x1;

constexpr int32_t SM120_GRAPH_NON_TILE_JOIN_BIT = 30;
constexpr int32_t SM120_GRAPH_MAX_AUX_STREAMS = 7;
constexpr int32_t SM120_CU_FUNC_FLAG_BIND_SLOTS = 1;
constexpr int32_t SM120_CU_FUNC_FLAG_INDIRECT_GRID = 2;
constexpr int32_t SM120_CU_FUNC_MAX_PARAMS = 64;

struct Sm120UnpackedTilePubFlags {
    int32_t wire_codec;
    int32_t index_mode;
    int32_t vc_id;
    int32_t tile_flags;
    int32_t stream_lane;
    bool explicit_join;
};

struct Sm120UnpackedTileFoldFlags {
    int32_t wire_codec;
    int32_t index_mode;
    int32_t monoid_op;
    int32_t vc_id;
    int32_t tile_flags;
    int32_t stream_lane;
    bool explicit_join;
};

static inline int32_t sm120_unpack_tile_stream_lane(int32_t flags) {
    return (flags >> SM120_TILE_PUB_FLAG_STREAM_LANE_SHIFT) & SM120_TILE_PUB_FLAG_STREAM_LANE_MASK;
}

static inline bool sm120_unpack_tile_explicit_join(int32_t flags) {
    return ((flags >> SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_SHIFT) & SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_MASK) != 0;
}

static inline Sm120UnpackedTilePubFlags sm120_unpack_tile_pub_flags(int32_t flags) {
    Sm120UnpackedTilePubFlags out{};
    out.wire_codec = (flags >> SM120_TILE_PUB_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_PUB_FLAG_WIRE_CODEC_MASK;
    out.index_mode = (flags >> SM120_TILE_PUB_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_PUB_FLAG_INDEX_MODE_MASK;
    out.vc_id = (flags >> SM120_TILE_PUB_FLAG_VC_ID_SHIFT) & SM120_TILE_PUB_FLAG_VC_ID_MASK;
    out.tile_flags = (flags >> SM120_TILE_PUB_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_PUB_FLAG_TILE_FLAGS_MASK;
    out.stream_lane = sm120_unpack_tile_stream_lane(flags);
    out.explicit_join = sm120_unpack_tile_explicit_join(flags);
    return out;
}

static inline Sm120UnpackedTileFoldFlags sm120_unpack_tile_fold_flags(int32_t flags) {
    Sm120UnpackedTileFoldFlags out{};
    out.wire_codec = (flags >> SM120_TILE_FOLD_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_FOLD_FLAG_WIRE_CODEC_MASK;
    out.index_mode = (flags >> SM120_TILE_FOLD_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_FOLD_FLAG_INDEX_MODE_MASK;
    out.monoid_op = (flags >> SM120_TILE_FOLD_FLAG_MONOID_OP_SHIFT) & SM120_TILE_FOLD_FLAG_MONOID_OP_MASK;
    out.vc_id = (flags >> SM120_TILE_FOLD_FLAG_VC_ID_SHIFT) & SM120_TILE_FOLD_FLAG_VC_ID_MASK;
    out.tile_flags = (flags >> SM120_TILE_FOLD_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_FOLD_FLAG_TILE_FLAGS_MASK;
    out.stream_lane = sm120_unpack_tile_stream_lane(flags);
    out.explicit_join = sm120_unpack_tile_explicit_join(flags);
    return out;
}

struct Sm120TilePublishDesc {
    const void* src;
    void* local_dst;
    void* peer_dst;
    int64_t num_rows;
    int64_t row_elems;
    int32_t wire_codec;
    int32_t index_mode;
    const void* row_indices;
    const void* dev_row_count;
    void* peer_count_dst;
    int64_t src_row_limit;
    int32_t num_aux;
    const void* aux_src[3];
    void* aux_local_dst[3];
    void* aux_peer_dst[3];
    int64_t aux_row_bytes[3];
    int32_t vc_id;
    int32_t flags;
    const void* dev_seq;
    void* dev_done;
    void* peer_flag;
};
static_assert(sizeof(Sm120TilePublishDesc) == 216, "Sm120TilePublishDesc ABI sizeof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, src) == 0, "Sm120TilePublishDesc.src ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, local_dst) == 8, "Sm120TilePublishDesc.local_dst ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, peer_dst) == 16, "Sm120TilePublishDesc.peer_dst ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, num_rows) == 24, "Sm120TilePublishDesc.num_rows ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, row_elems) == 32, "Sm120TilePublishDesc.row_elems ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, wire_codec) == 40, "Sm120TilePublishDesc.wire_codec ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, index_mode) == 44, "Sm120TilePublishDesc.index_mode ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, row_indices) == 48, "Sm120TilePublishDesc.row_indices ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, dev_row_count) == 56, "Sm120TilePublishDesc.dev_row_count ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, peer_count_dst) == 64, "Sm120TilePublishDesc.peer_count_dst ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, src_row_limit) == 72, "Sm120TilePublishDesc.src_row_limit ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, num_aux) == 80, "Sm120TilePublishDesc.num_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, aux_src) == 88, "Sm120TilePublishDesc.aux_src ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, aux_local_dst) == 112, "Sm120TilePublishDesc.aux_local_dst ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, aux_peer_dst) == 136, "Sm120TilePublishDesc.aux_peer_dst ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, aux_row_bytes) == 160, "Sm120TilePublishDesc.aux_row_bytes ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, vc_id) == 184, "Sm120TilePublishDesc.vc_id ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, flags) == 188, "Sm120TilePublishDesc.flags ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, dev_seq) == 192, "Sm120TilePublishDesc.dev_seq ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, dev_done) == 200, "Sm120TilePublishDesc.dev_done ABI offsetof mismatch");
static_assert(offsetof(Sm120TilePublishDesc, peer_flag) == 208, "Sm120TilePublishDesc.peer_flag ABI offsetof mismatch");

struct Sm120TileAwaitFoldDesc {
    void* out;
    const void* local_src;
    const void* peer_src;
    const void* local_aux;
    const void* peer_aux;
    void* out_aux;
    const void* row_indices;
    int64_t num_rows;
    int64_t row_elems;
    int32_t wire_codec;
    int32_t index_mode;
    int32_t monoid_op;
    int32_t flags;
    int32_t vc_id;
    const void* local_flag;
    void* dev_seq;
};
static_assert(sizeof(Sm120TileAwaitFoldDesc) == 112, "Sm120TileAwaitFoldDesc ABI sizeof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, out) == 0, "Sm120TileAwaitFoldDesc.out ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, local_src) == 8, "Sm120TileAwaitFoldDesc.local_src ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, peer_src) == 16, "Sm120TileAwaitFoldDesc.peer_src ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, local_aux) == 24, "Sm120TileAwaitFoldDesc.local_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, peer_aux) == 32, "Sm120TileAwaitFoldDesc.peer_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, out_aux) == 40, "Sm120TileAwaitFoldDesc.out_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, row_indices) == 48, "Sm120TileAwaitFoldDesc.row_indices ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, num_rows) == 56, "Sm120TileAwaitFoldDesc.num_rows ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, row_elems) == 64, "Sm120TileAwaitFoldDesc.row_elems ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, wire_codec) == 72, "Sm120TileAwaitFoldDesc.wire_codec ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, index_mode) == 76, "Sm120TileAwaitFoldDesc.index_mode ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, monoid_op) == 80, "Sm120TileAwaitFoldDesc.monoid_op ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, flags) == 84, "Sm120TileAwaitFoldDesc.flags ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, vc_id) == 88, "Sm120TileAwaitFoldDesc.vc_id ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, local_flag) == 96, "Sm120TileAwaitFoldDesc.local_flag ABI offsetof mismatch");
static_assert(offsetof(Sm120TileAwaitFoldDesc, dev_seq) == 104, "Sm120TileAwaitFoldDesc.dev_seq ABI offsetof mismatch");

struct Sm120NicRailGraphOpDesc {
    void* nic_handle;
    void* out;
    const void* local_src;
    const void* local_aux;
    void* out_aux;
    const void* row_indices;
    int64_t num_rows;
    int64_t row_elems;
    int64_t aux_row_bytes;
    int32_t wire_codec;
    int32_t index_mode;
    int32_t monoid_op;
    int32_t flags;
    int32_t vc_id;
    int32_t rail_idx;
};
static_assert(sizeof(Sm120NicRailGraphOpDesc) == 96, "Sm120NicRailGraphOpDesc ABI sizeof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, nic_handle) == 0, "Sm120NicRailGraphOpDesc.nic_handle ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, out) == 8, "Sm120NicRailGraphOpDesc.out ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, local_src) == 16, "Sm120NicRailGraphOpDesc.local_src ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, local_aux) == 24, "Sm120NicRailGraphOpDesc.local_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, out_aux) == 32, "Sm120NicRailGraphOpDesc.out_aux ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, row_indices) == 40, "Sm120NicRailGraphOpDesc.row_indices ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, num_rows) == 48, "Sm120NicRailGraphOpDesc.num_rows ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, row_elems) == 56, "Sm120NicRailGraphOpDesc.row_elems ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, aux_row_bytes) == 64, "Sm120NicRailGraphOpDesc.aux_row_bytes ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, wire_codec) == 72, "Sm120NicRailGraphOpDesc.wire_codec ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, index_mode) == 76, "Sm120NicRailGraphOpDesc.index_mode ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, monoid_op) == 80, "Sm120NicRailGraphOpDesc.monoid_op ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, flags) == 84, "Sm120NicRailGraphOpDesc.flags ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, vc_id) == 88, "Sm120NicRailGraphOpDesc.vc_id ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailGraphOpDesc, rail_idx) == 92, "Sm120NicRailGraphOpDesc.rail_idx ABI offsetof mismatch");

struct Sm120NicRailVcPtrs {
    void* tx_buf;
    void* rx_buf;
    void* tx_doorbell_base;
    void* rx_doorbell_base;
    void* tx_seq_dev;
    void* tx_done_dev;
    void* rx_seq_dev;
    uint64_t slot_bytes;
};
static_assert(sizeof(Sm120NicRailVcPtrs) == 64, "Sm120NicRailVcPtrs ABI sizeof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, tx_buf) == 0, "Sm120NicRailVcPtrs.tx_buf ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, rx_buf) == 8, "Sm120NicRailVcPtrs.rx_buf ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, tx_doorbell_base) == 16, "Sm120NicRailVcPtrs.tx_doorbell_base ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, rx_doorbell_base) == 24, "Sm120NicRailVcPtrs.rx_doorbell_base ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, tx_seq_dev) == 32, "Sm120NicRailVcPtrs.tx_seq_dev ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, tx_done_dev) == 40, "Sm120NicRailVcPtrs.tx_done_dev ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, rx_seq_dev) == 48, "Sm120NicRailVcPtrs.rx_seq_dev ABI offsetof mismatch");
static_assert(offsetof(Sm120NicRailVcPtrs, slot_bytes) == 56, "Sm120NicRailVcPtrs.slot_bytes ABI offsetof mismatch");

struct Sm120OpDesc {
    int32_t op_kind;
    int32_t flags;
    int32_t in_slots[8];
    int32_t out_slots[4];
    int64_t u[8];
    float f[4];
};
static_assert(sizeof(Sm120OpDesc) == 136, "Sm120OpDesc ABI sizeof mismatch");
static_assert(offsetof(Sm120OpDesc, op_kind) == 0, "Sm120OpDesc.op_kind ABI offsetof mismatch");
static_assert(offsetof(Sm120OpDesc, flags) == 4, "Sm120OpDesc.flags ABI offsetof mismatch");
static_assert(offsetof(Sm120OpDesc, in_slots) == 8, "Sm120OpDesc.in_slots ABI offsetof mismatch");
static_assert(offsetof(Sm120OpDesc, out_slots) == 40, "Sm120OpDesc.out_slots ABI offsetof mismatch");
static_assert(offsetof(Sm120OpDesc, u) == 56, "Sm120OpDesc.u ABI offsetof mismatch");
static_assert(offsetof(Sm120OpDesc, f) == 120, "Sm120OpDesc.f ABI offsetof mismatch");

struct Sm120CuFuncLaunchDesc {
    uint64_t cu_func;
    uint64_t kernel_params;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t block_x;
    uint32_t block_y;
    uint32_t block_z;
    uint32_t smem_bytes;
    uint32_t num_slot_bindings;
    uint64_t slot_bind_slots;
    uint64_t slot_bind_params;
};
static_assert(sizeof(Sm120CuFuncLaunchDesc) == 64, "Sm120CuFuncLaunchDesc ABI sizeof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, cu_func) == 0, "Sm120CuFuncLaunchDesc.cu_func ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, kernel_params) == 8, "Sm120CuFuncLaunchDesc.kernel_params ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, grid_x) == 16, "Sm120CuFuncLaunchDesc.grid_x ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, grid_y) == 20, "Sm120CuFuncLaunchDesc.grid_y ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, grid_z) == 24, "Sm120CuFuncLaunchDesc.grid_z ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, block_x) == 28, "Sm120CuFuncLaunchDesc.block_x ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, block_y) == 32, "Sm120CuFuncLaunchDesc.block_y ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, block_z) == 36, "Sm120CuFuncLaunchDesc.block_z ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, smem_bytes) == 40, "Sm120CuFuncLaunchDesc.smem_bytes ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, num_slot_bindings) == 44, "Sm120CuFuncLaunchDesc.num_slot_bindings ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, slot_bind_slots) == 48, "Sm120CuFuncLaunchDesc.slot_bind_slots ABI offsetof mismatch");
static_assert(offsetof(Sm120CuFuncLaunchDesc, slot_bind_params) == 56, "Sm120CuFuncLaunchDesc.slot_bind_params ABI offsetof mismatch");
