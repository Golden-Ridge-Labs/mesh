// SPDX-License-Identifier: Apache-2.0
// Pure Zero-Allocation Branchless CUDA-Graph Executor for Blackwell SM120 (sm_120a).
// Executes CUfunction + StreamJoin + Tile/NIC Crossing ops in ONE native C++ call
// (sm120_graph_run) with zero-copy page-table slot aliasing and ZERO private cudaMalloc.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sm120_tile_abi.h"

typedef int (*Sm120TileTransportFn)(const void* desc_ptr, void* stream);
typedef int (*Sm120NicRailGraphOpFn)(const void* desc_ptr, void* stream);

struct Sm120Fa4FnTable {
    void* reserved[6];
    Sm120TileTransportFn tile_publish;
    Sm120TileTransportFn tile_await_fold;
};
static_assert(sizeof(Sm120Fa4FnTable) == 64, "Sm120Fa4FnTable ABI sizeof mismatch");

namespace {

constexpr int32_t kGraphMaxAuxStreams = SM120_GRAPH_MAX_AUX_STREAMS;

struct Sm120GraphPlan {
    int32_t num_ops;
    int32_t num_slots;
    int32_t num_io;
    int32_t enable_cuda_graph;
    int32_t has_captured;
    Sm120OpDesc* ops;
    int32_t* slot_alias_base;
    int64_t* slot_alias_off;
    void** slot_ptrs;
    void** last_io_ptrs;
    Sm120Fa4FnTable fa4_tbl;
    Sm120NicRailGraphOpFn nic_publish;
    Sm120NicRailGraphOpFn nic_await_fold;
    cudaStream_t cap_stream;
    cudaStream_t aux_streams[kGraphMaxAuxStreams];
    cudaEvent_t fork_ev;
    cudaEvent_t join_evs[kGraphMaxAuxStreams];
    cudaGraphExec_t graph_exec;
};

inline bool is_valid_graph_op_kind(int32_t k) {
    return k == SM120_GRAPH_OP_CU_FUNCTION || k == SM120_GRAPH_OP_STREAM_JOIN ||
           k == SM120_GRAPH_OP_TILE_PUBLISH || k == SM120_GRAPH_OP_TILE_AWAIT_FOLD ||
           k == SM120_GRAPH_OP_NIC_PUBLISH || k == SM120_GRAPH_OP_NIC_AWAIT_FOLD;
}

inline void* get_slot_ptr(const Sm120GraphPlan* p, int32_t s) {
    return (s >= 0 && s < p->num_slots) ? p->slot_ptrs[s] : nullptr;
}

inline void* offset_slot_ptr(void* base, int64_t byte_off) {
    return (base && byte_off > 0) ? reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(base) + byte_off) : base;
}

inline const Sm120CuFuncLaunchDesc* validate_cu_func_op(const Sm120OpDesc& op, int32_t num_slots) {
    if (op.u[0] == 0) return nullptr;
    const Sm120CuFuncLaunchDesc* ld = reinterpret_cast<const Sm120CuFuncLaunchDesc*>(static_cast<uintptr_t>(op.u[0]));
    if (!ld || ld->cu_func == 0 || ld->grid_x == 0 || ld->grid_y == 0 || ld->grid_z == 0 ||
        ld->block_x == 0 || ld->block_y == 0 || ld->block_z == 0) return nullptr;
    if ((op.flags & SM120_CU_FUNC_FLAG_BIND_SLOTS) != 0) {
        const int64_t nparams = op.u[3];
        if (nparams <= 0 || nparams > SM120_CU_FUNC_MAX_PARAMS || ld->kernel_params == 0) return nullptr;
        if (ld->num_slot_bindings > 0u) {
            if (ld->num_slot_bindings > static_cast<uint32_t>(SM120_CU_FUNC_MAX_PARAMS) ||
                ld->slot_bind_slots == 0u || ld->slot_bind_params == 0u) return nullptr;
            const int32_t* b_slots = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(ld->slot_bind_slots));
            const uint32_t* b_params = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(ld->slot_bind_params));
            for (uint32_t k = 0; k < ld->num_slot_bindings; ++k) {
                if (b_params[k] >= static_cast<uint32_t>(nparams) || b_slots[k] < 0 || b_slots[k] >= num_slots) return nullptr;
            }
        } else {
            const uint64_t in_map = static_cast<uint64_t>(op.u[1]);
            for (int k = 0; k < 8; ++k) {
                const uint32_t pidx = static_cast<uint32_t>((in_map >> (k * 8)) & 0xFFu);
                if (pidx == 0xFFu) continue;
                if (pidx >= static_cast<uint32_t>(nparams) || op.in_slots[k] < 0 || op.in_slots[k] >= num_slots) return nullptr;
            }
            const uint64_t out_map = static_cast<uint64_t>(op.u[2]);
            for (int k = 0; k < 4; ++k) {
                const uint32_t pidx = static_cast<uint32_t>((out_map >> (k * 8)) & 0xFFu);
                if (pidx == 0xFFu) continue;
                if (pidx >= static_cast<uint32_t>(nparams) || op.out_slots[k] < 0 || op.out_slots[k] >= num_slots) return nullptr;
            }
        }
    }
    return ld;
}

static void resolve_nic_rail_graph_fns(const Sm120Fa4FnTable& tbl, Sm120NicRailGraphOpFn& out_pub, Sm120NicRailGraphOpFn& out_await) {
    out_pub = nullptr;
    out_await = nullptr;
    const void* anchor = tbl.tile_publish ? reinterpret_cast<const void*>(tbl.tile_publish) : reinterpret_cast<const void*>(tbl.tile_await_fold);
    if (anchor != nullptr) {
        Dl_info info{};
        if (dladdr(anchor, &info) != 0 && info.dli_fname != nullptr) {
            if (void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)) {
                out_pub = reinterpret_cast<Sm120NicRailGraphOpFn>(dlsym(h, "sm120_nic_rail_publish_graph_op"));
                out_await = reinterpret_cast<Sm120NicRailGraphOpFn>(dlsym(h, "sm120_nic_rail_await_fold_graph_op"));
                dlclose(h);
            }
        }
    }
    if (!out_pub) out_pub = reinterpret_cast<Sm120NicRailGraphOpFn>(dlsym(RTLD_DEFAULT, "sm120_nic_rail_publish_graph_op"));
    if (!out_await) out_await = reinterpret_cast<Sm120NicRailGraphOpFn>(dlsym(RTLD_DEFAULT, "sm120_nic_rail_await_fold_graph_op"));
}

int sm120_graph_dispatch_ops(Sm120GraphPlan* p, cudaStream_t st) {
    void* st_vp = reinterpret_cast<void*>(st);
    auto sp = [&](int32_t s) -> void* { return get_slot_ptr(p, s); };
    uint32_t active_aux_mask = 0u, forked_aux_mask = 0u;
    int32_t lane_out_slot[kGraphMaxAuxStreams], lane_aux_out_slot[kGraphMaxAuxStreams];
    for (int k = 0; k < kGraphMaxAuxStreams; ++k) { lane_out_slot[k] = -1; lane_aux_out_slot[k] = -1; }

    auto join_aux_streams = [&](uint32_t mask) -> int {
        const uint32_t to_join = active_aux_mask & mask;
        if (to_join == 0u) return 0;
        for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
            if ((to_join & (1u << k)) == 0u) continue;
            cudaError_t e1 = cudaEventRecord(p->join_evs[k], p->aux_streams[k]);
            if (e1 != cudaSuccess) return static_cast<int>(e1);
            cudaError_t e2 = cudaStreamWaitEvent(st, p->join_evs[k], 0);
            if (e2 != cudaSuccess) return static_cast<int>(e2);
            lane_out_slot[k] = -1;
            lane_aux_out_slot[k] = -1;
        }
        active_aux_mask &= ~to_join;
        forked_aux_mask &= ~to_join;
        return 0;
    };
    auto select_tile_stream = [&](int32_t lane, void*& out_st_vp) -> int {
        if (lane <= 0 || lane > kGraphMaxAuxStreams) { out_st_vp = st_vp; return 0; }
        const int idx = lane - 1;
        if (!p->aux_streams[idx]) { cudaError_t ce = cudaStreamCreateWithFlags(&p->aux_streams[idx], cudaStreamNonBlocking); if (ce != cudaSuccess) return static_cast<int>(ce); }
        if (!p->fork_ev) { cudaError_t ce = cudaEventCreateWithFlags(&p->fork_ev, cudaEventDisableTiming); if (ce != cudaSuccess) return static_cast<int>(ce); }
        if (!p->join_evs[idx]) { cudaError_t ce = cudaEventCreateWithFlags(&p->join_evs[idx], cudaEventDisableTiming); if (ce != cudaSuccess) return static_cast<int>(ce); }
        if ((forked_aux_mask & (1u << idx)) == 0u) {
            cudaError_t e1 = cudaEventRecord(p->fork_ev, st);
            if (e1 != cudaSuccess) return static_cast<int>(e1);
            cudaError_t e2 = cudaStreamWaitEvent(p->aux_streams[idx], p->fork_ev, 0);
            if (e2 != cudaSuccess) return static_cast<int>(e2);
            forked_aux_mask |= (1u << idx);
        }
        active_aux_mask |= (1u << idx);
        out_st_vp = reinterpret_cast<void*>(p->aux_streams[idx]);
        return 0;
    };
    auto record_or_join_lane = [&](int32_t lane, bool explicit_join, int32_t s0, int32_t s1) -> int {
        if (lane <= 0) return 0;
        if (explicit_join) return join_aux_streams(1u << (lane - 1));
        lane_out_slot[lane - 1] = s0;
        lane_aux_out_slot[lane - 1] = s1;
        return 0;
    };

    for (int32_t i = 0; i < p->num_ops; ++i) {
        const Sm120OpDesc& op = p->ops[i];
        int rc = 0;
        if (op.op_kind == SM120_GRAPH_OP_STREAM_JOIN) {
            rc = join_aux_streams((op.u[0] > 0) ? static_cast<uint32_t>(op.u[0]) : 0x7Fu);
            if (rc != 0) return rc;
            continue;
        }
        const bool is_tile_op = (op.op_kind == SM120_GRAPH_OP_TILE_PUBLISH || op.op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD ||
                                 op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH || op.op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD);
        const int32_t cu_lane = (op.op_kind == SM120_GRAPH_OP_CU_FUNCTION && (op.flags & SM120_CU_FUNC_FLAG_INDIRECT_GRID) == 0)
                                    ? static_cast<int32_t>(op.u[4])
                                    : 0;
        const int32_t tile_lane = is_tile_op ? sm120_unpack_tile_stream_lane(op.flags) : cu_lane;
        if (!is_tile_op && active_aux_mask != 0u) {
            uint32_t dep_mask = 0u;
            for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
                if ((active_aux_mask & (1u << k)) == 0u) continue;
                if (cu_lane > 0 && (k + 1) == cu_lane) continue;
                const int32_t s0 = lane_out_slot[k], s1 = lane_aux_out_slot[k];
                if (s0 < 0 && s1 < 0) continue;
                for (int j = 0; j < 8; ++j) {
                    const int32_t in_s = op.in_slots[j];
                    if (in_s >= 0 && (in_s == s0 || in_s == s1)) { dep_mask |= (1u << k); break; }
                }
                if ((dep_mask & (1u << k)) == 0u && op.op_kind == SM120_GRAPH_OP_CU_FUNCTION && op.u[0] != 0) {
                    const Sm120CuFuncLaunchDesc* ld_dep = reinterpret_cast<const Sm120CuFuncLaunchDesc*>(static_cast<uintptr_t>(op.u[0]));
                    if (ld_dep && ld_dep->num_slot_bindings > 0u && ld_dep->slot_bind_slots != 0u) {
                        const int32_t* b_slots = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(ld_dep->slot_bind_slots));
                        for (uint32_t j = 0; j < ld_dep->num_slot_bindings; ++j) {
                            const int32_t bs = b_slots[j];
                            if (bs >= 0 && (bs == s0 || bs == s1)) { dep_mask |= (1u << k); break; }
                        }
                    }
                }
            }
            if (dep_mask != 0u) { rc = join_aux_streams(dep_mask); if (rc != 0) return rc; }
        }
        switch (op.op_kind) {
            case SM120_GRAPH_OP_TILE_PUBLISH: {
                if (!p->fa4_tbl.tile_publish) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                if ((rc = select_tile_stream(tile_lane, op_st_vp)) != 0) return rc;
                Sm120TilePublishDesc d{};
                d.src = offset_slot_ptr(sp(op.in_slots[0]), op.u[4]);
                d.local_dst = offset_slot_ptr(sp(op.out_slots[0]), op.u[5]);
                d.peer_dst = offset_slot_ptr(sp(op.out_slots[1]), op.u[5]);
                d.row_indices = sp(op.in_slots[1]); d.dev_row_count = sp(op.in_slots[2]); d.dev_seq = sp(op.in_slots[3]);
                d.dev_done = sp(op.in_slots[4]); d.peer_flag = sp(op.out_slots[2]);
                d.aux_src[0] = sp(op.in_slots[5]); d.aux_peer_dst[0] = sp(op.out_slots[3]);
                d.num_rows = op.u[0]; d.row_elems = op.u[1]; d.src_row_limit = op.u[2]; d.aux_row_bytes[0] = op.u[3];
                d.num_aux = (d.aux_src[0] && d.aux_row_bytes[0] > 0) ? 1 : 0;
                const Sm120UnpackedTilePubFlags uf = sm120_unpack_tile_pub_flags(op.flags);
                d.wire_codec = uf.wire_codec; d.index_mode = uf.index_mode; d.vc_id = uf.vc_id; d.flags = uf.tile_flags;
                rc = p->fa4_tbl.tile_publish(&d, op_st_vp);
                if (rc == 0) rc = record_or_join_lane(tile_lane, uf.explicit_join, op.out_slots[0], op.out_slots[1]);
                break;
            }
            case SM120_GRAPH_OP_TILE_AWAIT_FOLD: {
                if (!p->fa4_tbl.tile_await_fold) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                if ((rc = select_tile_stream(tile_lane, op_st_vp)) != 0) return rc;
                Sm120TileAwaitFoldDesc d{};
                d.out = offset_slot_ptr(sp(op.out_slots[0]), op.u[3]); d.out_aux = sp(op.out_slots[1]);
                d.local_src = offset_slot_ptr(sp(op.in_slots[0]), op.u[2]);
                d.peer_src = offset_slot_ptr(sp(op.in_slots[1]), op.u[4]);
                d.local_aux = sp(op.in_slots[2]); d.peer_aux = sp(op.in_slots[3]);
                d.row_indices = sp(op.in_slots[4]); d.local_flag = sp(op.in_slots[5]); d.dev_seq = sp(op.in_slots[6]);
                d.num_rows = op.u[0]; d.row_elems = op.u[1];
                const Sm120UnpackedTileFoldFlags uf = sm120_unpack_tile_fold_flags(op.flags);
                d.wire_codec = uf.wire_codec; d.index_mode = uf.index_mode; d.monoid_op = uf.monoid_op; d.vc_id = uf.vc_id; d.flags = uf.tile_flags;
                rc = p->fa4_tbl.tile_await_fold(&d, op_st_vp);
                if (rc == 0) rc = record_or_join_lane(tile_lane, uf.explicit_join, op.out_slots[0], op.out_slots[1]);
                break;
            }
            case SM120_GRAPH_OP_NIC_PUBLISH:
            case SM120_GRAPH_OP_NIC_AWAIT_FOLD: {
                Sm120NicRailGraphOpFn fn = (op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH) ? p->nic_publish : p->nic_await_fold;
                if (!fn) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                if ((rc = select_tile_stream(tile_lane, op_st_vp)) != 0) return rc;
                Sm120NicRailGraphOpDesc d{};
                d.nic_handle = (op.in_slots[3] >= 0) ? sp(op.in_slots[3]) : reinterpret_cast<void*>(static_cast<uintptr_t>(op.u[4]));
                d.local_src = sp(op.in_slots[0]); d.local_aux = sp(op.in_slots[1]); d.row_indices = sp(op.in_slots[2]);
                d.out = sp(op.out_slots[0]); d.out_aux = sp(op.out_slots[1]);
                d.num_rows = op.u[0]; d.row_elems = op.u[1]; d.aux_row_bytes = op.u[2]; d.rail_idx = static_cast<int32_t>(op.u[3]);
                const Sm120UnpackedTileFoldFlags uf = sm120_unpack_tile_fold_flags(op.flags);
                d.wire_codec = uf.wire_codec; d.index_mode = uf.index_mode; d.monoid_op = uf.monoid_op; d.vc_id = uf.vc_id; d.flags = uf.tile_flags;
                rc = fn(&d, op_st_vp);
                if (rc == 0) rc = record_or_join_lane(tile_lane, uf.explicit_join, op.out_slots[0], op.out_slots[1]);
                break;
            }
            case SM120_GRAPH_OP_CU_FUNCTION: {
                const Sm120CuFuncLaunchDesc* ld = validate_cu_func_op(op, p->num_slots);
                if (!ld) return static_cast<int>(cudaErrorInvalidValue);
                void* local_params[SM120_CU_FUNC_MAX_PARAMS];
                void** launch_params = reinterpret_cast<void**>(static_cast<uintptr_t>(ld->kernel_params));
                if ((op.flags & SM120_CU_FUNC_FLAG_BIND_SLOTS) != 0) {
                    const int32_t nparams = static_cast<int32_t>(op.u[3]);
                    memcpy(local_params, launch_params, static_cast<size_t>(nparams) * sizeof(void*));
                    if (ld->num_slot_bindings > 0u) {
                        const int32_t* b_slots = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(ld->slot_bind_slots));
                        const uint32_t* b_params = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(ld->slot_bind_params));
                        for (uint32_t k = 0; k < ld->num_slot_bindings; ++k) {
                            local_params[b_params[k]] = &p->slot_ptrs[b_slots[k]];
                        }
                    } else {
                        const uint64_t in_map = static_cast<uint64_t>(op.u[1]);
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t pidx = static_cast<uint32_t>((in_map >> (k * 8)) & 0xFFu);
                            if (pidx != 0xFFu) local_params[pidx] = &p->slot_ptrs[op.in_slots[k]];
                        }
                        const uint64_t out_map = static_cast<uint64_t>(op.u[2]);
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t pidx = static_cast<uint32_t>((out_map >> (k * 8)) & 0xFFu);
                            if (pidx != 0xFFu) local_params[pidx] = &p->slot_ptrs[op.out_slots[k]];
                        }
                    }
                    launch_params = local_params;
                }
                void* cu_st_vp = st_vp;
                if (cu_lane > 0 && (rc = select_tile_stream(cu_lane, cu_st_vp)) != 0) return rc;
                const CUresult cres = cuLaunchKernel(
                    reinterpret_cast<CUfunction>(static_cast<uintptr_t>(ld->cu_func)),
                    ld->grid_x, ld->grid_y, ld->grid_z, ld->block_x, ld->block_y, ld->block_z,
                    ld->smem_bytes, reinterpret_cast<CUstream>(cu_st_vp), launch_params, nullptr);
                rc = (cres == CUDA_SUCCESS) ? 0 : static_cast<int>(cres);
                if (rc == 0 && cu_lane > 0) rc = record_or_join_lane(cu_lane, false, op.out_slots[0], op.out_slots[1]);
                break;
            }
            default: return static_cast<int>(cudaErrorInvalidValue);
        }
        if (rc != 0) return rc;
    }
    return (active_aux_mask != 0u) ? join_aux_streams(0x7Fu) : 0;
}

}  // namespace

extern "C" {

void sm120_graph_destroy(void* handle) {
    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(handle);
    if (!p) return;
    if (p->graph_exec) cudaGraphExecDestroy(p->graph_exec);
    if (p->cap_stream) cudaStreamDestroy(p->cap_stream);
    if (p->fork_ev) cudaEventDestroy(p->fork_ev);
    for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
        if (p->aux_streams[k]) cudaStreamDestroy(p->aux_streams[k]);
        if (p->join_evs[k]) cudaEventDestroy(p->join_evs[k]);
    }
    free(p->ops); free(p->slot_alias_base); free(p->slot_alias_off);
    free(p->slot_ptrs); free(p->last_io_ptrs); free(p);
}

void* sm120_graph_create(
    const Sm120OpDesc* ops, int32_t num_ops, const int64_t* slot_bytes, int32_t num_slots, int32_t num_io,
    const int32_t* slot_alias_base, const int64_t* slot_alias_offset, int64_t scratch_bytes,
    int32_t enable_cuda_graph, void* fa4_bf16_fn,
    const int64_t* aux_i64, int32_t num_aux_i64, const float* aux_f32, int32_t num_aux_f32) {
    // Fail closed on any request for private bump-arena or private scratch allocation.
    if (num_ops < 0 || num_slots < 0 || num_io < 0 || num_io > num_slots || scratch_bytes > 0) return nullptr;
    if ((num_ops > 0 && !ops) || (num_slots > 0 && !slot_bytes)) return nullptr;

    bool needs_nic_pub = false, needs_nic_await = false;
    for (int32_t i = 0; i < num_ops; ++i) {
        const Sm120OpDesc& op = ops[i];
        if (!is_valid_graph_op_kind(op.op_kind)) return nullptr;
        if (op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH) needs_nic_pub = true;
        if (op.op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD) needs_nic_await = true;
        if ((op.op_kind == SM120_GRAPH_OP_TILE_PUBLISH || op.op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD) && !fa4_bf16_fn) return nullptr;
        for (int k = 0; k < 8; ++k) if (op.in_slots[k] >= num_slots || op.in_slots[k] < -1) return nullptr;
        for (int k = 0; k < 4; ++k) if (op.out_slots[k] >= num_slots || op.out_slots[k] < -1) return nullptr;
        if (op.op_kind == SM120_GRAPH_OP_CU_FUNCTION && !validate_cu_func_op(op, num_slots)) return nullptr;
    }
    for (int32_t s = 0; s < num_slots; ++s) {
        const int32_t base = slot_alias_base ? slot_alias_base[s] : -1;
        if (s >= num_io && base < 0) return nullptr;  // Every non-IO slot MUST alias the global page table / IO buffer.
        int32_t cur = base, hops = 0;
        while (cur >= 0) {
            if (cur >= num_slots || cur == s || ++hops > num_slots) return nullptr;
            cur = slot_alias_base ? slot_alias_base[cur] : -1;
        }
    }

    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(calloc(1, sizeof(Sm120GraphPlan)));
    if (!p) return nullptr;
    if (!enable_cuda_graph) return nullptr;
    p->num_ops = num_ops; p->num_slots = num_slots; p->num_io = num_io; p->enable_cuda_graph = 1;
    if (fa4_bf16_fn) p->fa4_tbl = *reinterpret_cast<const Sm120Fa4FnTable*>(fa4_bf16_fn);
    auto fail = [&]() -> void* { sm120_graph_destroy(p); return nullptr; };
    if (needs_nic_pub || needs_nic_await) {
        resolve_nic_rail_graph_fns(p->fa4_tbl, p->nic_publish, p->nic_await_fold);
        if ((needs_nic_pub && !p->nic_publish) || (needs_nic_await && !p->nic_await_fold)) return fail();
    }
    if (num_ops > 0) {
        p->ops = reinterpret_cast<Sm120OpDesc*>(malloc(static_cast<size_t>(num_ops) * sizeof(Sm120OpDesc)));
        if (!p->ops) return fail();
        memcpy(p->ops, ops, static_cast<size_t>(num_ops) * sizeof(Sm120OpDesc));
    }
    if (num_slots > 0) {
        p->slot_alias_base = reinterpret_cast<int32_t*>(malloc(static_cast<size_t>(num_slots) * sizeof(int32_t)));
        p->slot_alias_off = reinterpret_cast<int64_t*>(malloc(static_cast<size_t>(num_slots) * sizeof(int64_t)));
        p->slot_ptrs = reinterpret_cast<void**>(calloc(static_cast<size_t>(num_slots), sizeof(void*)));
        if (!p->slot_alias_base || !p->slot_alias_off || !p->slot_ptrs) return fail();
        for (int32_t s = 0; s < num_slots; ++s) {
            p->slot_alias_base[s] = slot_alias_base ? slot_alias_base[s] : -1;
            p->slot_alias_off[s] = slot_alias_offset ? slot_alias_offset[s] : 0;
        }
    }
    if (num_io > 0) { p->last_io_ptrs = reinterpret_cast<void**>(calloc(static_cast<size_t>(num_io), sizeof(void*))); if (!p->last_io_ptrs) return fail(); }
    (void)aux_i64; (void)num_aux_i64; (void)aux_f32; (void)num_aux_f32;
    if (cudaStreamCreateWithFlags(&p->cap_stream, cudaStreamNonBlocking) != cudaSuccess) return fail();
    uint32_t needed_lanes = 0u;
    for (int32_t i = 0; i < num_ops; ++i) {
        if (ops[i].op_kind == SM120_GRAPH_OP_TILE_PUBLISH || ops[i].op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD ||
            ops[i].op_kind == SM120_GRAPH_OP_NIC_PUBLISH || ops[i].op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD) {
            const int32_t lane = sm120_unpack_tile_stream_lane(ops[i].flags);
            if (lane > 0 && lane <= kGraphMaxAuxStreams) needed_lanes |= (1u << (lane - 1));
        }
    }
    if (needed_lanes != 0u) {
        if (cudaEventCreateWithFlags(&p->fork_ev, cudaEventDisableTiming) != cudaSuccess) return fail();
        for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
            if ((needed_lanes & (1u << k)) == 0u) continue;
            if (cudaStreamCreateWithFlags(&p->aux_streams[k], cudaStreamNonBlocking) != cudaSuccess) return fail();
            if (cudaEventCreateWithFlags(&p->join_evs[k], cudaEventDisableTiming) != cudaSuccess) return fail();
        }
    }
    return reinterpret_cast<void*>(p);
}

int sm120_graph_run(void* handle, void* const* io_ptrs, int32_t num_io, void* stream_ptr) {
    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(handle);
    if (!p || num_io != p->num_io || (num_io > 0 && !io_ptrs)) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (p->has_captured && p->graph_exec) {
        if (num_io == 0 || memcmp(p->last_io_ptrs, io_ptrs, static_cast<size_t>(num_io) * sizeof(void*)) == 0)
            return static_cast<int>(cudaGraphLaunch(p->graph_exec, st));
    }
    for (int32_t s = 0; s < num_io; ++s) {
        if (p->slot_alias_base[s] < 0) p->slot_ptrs[s] = io_ptrs[s];
    }
    for (int32_t s = 0; s < p->num_slots; ++s) {
        if (p->slot_alias_base[s] < 0) continue;
        int32_t root = s; int64_t off = 0;
        while (p->slot_alias_base[root] >= 0) { off += p->slot_alias_off[root]; root = p->slot_alias_base[root]; }
        uint8_t* rp = reinterpret_cast<uint8_t*>(p->slot_ptrs[root]);
        p->slot_ptrs[s] = rp ? (rp + off) : nullptr;
    }
    if (p->graph_exec) { cudaGraphExecDestroy(p->graph_exec); p->graph_exec = nullptr; p->has_captured = 0; }
    cudaStream_t cap_st = p->cap_stream;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) return static_cast<int>(err);
    int rc = sm120_graph_dispatch_ops(p, cap_st);
    cudaError_t end_err = cudaStreamEndCapture(cap_st, &graph);
    if (rc != 0) { if (graph) cudaGraphDestroy(graph); return rc; }
    if (end_err != cudaSuccess) { if (graph) cudaGraphDestroy(graph); return static_cast<int>(end_err); }
#if CUDART_VERSION >= 12000
    err = cudaGraphInstantiate(&p->graph_exec, graph, 0);
#else
    err = cudaGraphInstantiate(&p->graph_exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (num_io > 0) memcpy(p->last_io_ptrs, io_ptrs, static_cast<size_t>(num_io) * sizeof(void*));
    p->has_captured = 1;
    cudaGraphUpload(p->graph_exec, st);
    return static_cast<int>(cudaGraphLaunch(p->graph_exec, st));
}

int64_t sm120_graph_arena_bytes(const void*) { return 0; }
int32_t sm120_graph_num_ops(const void* handle) { const auto* p = reinterpret_cast<const Sm120GraphPlan*>(handle); return p ? p->num_ops : 0; }
int32_t sm120_graph_is_captured(const void* handle) { const auto* p = reinterpret_cast<const Sm120GraphPlan*>(handle); return p ? p->has_captured : 0; }

}  // extern "C"

static __global__ void mesh_phase_scan(const unsigned char *src, size_t n, int bytes, int *result) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto *imag = src + (2*i + 1)*bytes;
    for (int j = 0; j < bytes; ++j) {
        if (imag[j] & (j+1 == bytes ? 127 : 255)) {
            atomicExch(result, 1);
            return;
        }
    }
}

extern "C" int mesh_phase_support(const unsigned char *src, size_t n, int bytes, int *flag, cudaStream_t stream) {
    int result = 0;
    if (!n) return 0;
    if (cudaMemsetAsync(flag, 0, sizeof(int), stream) != cudaSuccess) return -1;
    mesh_phase_scan<<<(n+255)/256, 256, 0, stream>>>(src, n, bytes, flag);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&result, flag, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return -1;
    return result;
}
