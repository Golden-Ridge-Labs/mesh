#ifndef MESH_CAPS_H
#define MESH_CAPS_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pure structural transport capability descriptor and AOT plan invariant verifier.
   Runtime executes verified AOT plans verbatim; zero runtime cost-model re-solvers. */

#define MG_TRANSPORT_AUTO        0u
#define MG_TRANSPORT_DB_GATHER   1u
#define MG_TRANSPORT_DIRECT_RING 2u

#define MESH_TILE_PLAN_AUTO      0u
#define MESH_TILE_PLAN_16x16_KS2 1u
#define MESH_TILE_PLAN_32x32_KS4 2u
#define MESH_TILE_PLAN_64x64_DB  3u

struct mesh_dma_caps {
  uint32_t page_bytes;         /* MESH_PAGE_BYTES (4096) */
  uint32_t bulk_stride_pages;  /* BULK8 contiguous extent (8) */
  uint32_t direct_ring_slots;  /* MESH_DIRECT_SLOTS (1024) */
  uint32_t gpu_ring_slots;     /* MESH_GPU_RING_SLOTS (1024) */
  uint32_t gen_slots;          /* pipelined CB generations (kGenSlots) */
  uint32_t desc_flush_entries; /* MESH_DESC_FLUSH (240) */
  uint32_t max_wrs_per_desc;   /* max signaled WR batch per desc page (30) */
  uint32_t lane_wr_depth;      /* per-port RDMA send-lane bulk8 WR credit depth */
  uint32_t max_row_strips;     /* counter_buf strip-arrival slot capacity (16) */
  float    hop_alpha_us;       /* reserved ABI slot, no timing input */
  float    doorbell_alpha_us;  /* reserved ABI slot, no timing input */
  float    db_gather_alpha_us; /* reserved ABI slot, no timing input */
  uint32_t gpu_cores;          /* physical GPU core count on local node */
  uint32_t gpu_sram_bytes;     /* usable threadgroup SRAM bytes per CU */
};

struct mesh_crossing_spec {
  uint32_t pages_per_frame;     /* F_c */
  uint32_t grid_x;              /* row-tile count ceil(M / tile_m) of producing op */
  uint32_t can_direct_ring;     /* 1 iff structural preconditions hold for direct_rings */
  uint32_t can_strip;           /* 1 iff producing op supports row-strip streaming */
  uint32_t n_peers;             /* distinct destination peers in this crossing */
  uint32_t n_relayed_peers;     /* destination peers requiring >= 2 hops */
  uint32_t max_hop;             /* maximum hop distance to any destination peer (1 = clique) */
  uint32_t active_direct_ports; /* active serving local ports carrying this crossing */
};

struct mesh_crossing_plan {
  uint32_t transport_mode; /* MG_TRANSPORT_DB_GATHER (1) or MG_TRANSPORT_DIRECT_RING (2) */
  uint32_t strip_count;    /* 1..max_row_strips */
  uint32_t multipath;      /* 0 or 1 */
};

static inline int mesh_caps_verify_crossing_plan(const struct mesh_dma_caps *caps,
                                                 const struct mesh_crossing_spec *spec,
                                                 const struct mesh_crossing_plan *plan,
                                                 uint32_t graph_total_direct_pushes) {
  if (!caps || !spec || !plan) return -EINVAL;
  if (plan->multipath > 1u) return -EINVAL;
  if (plan->transport_mode == MG_TRANSPORT_DB_GATHER) {
    if (plan->strip_count > 1u) return -EINVAL;
    return 0;
  }
  if (plan->transport_mode != MG_TRANSPORT_DIRECT_RING) return -EINVAL;
  if (spec->can_direct_ring == 0u) return -EINVAL;

  const uint32_t s = (plan->strip_count == 0u) ? 1u : plan->strip_count;
  const uint32_t max_s = caps->max_row_strips ? caps->max_row_strips : 16u;
  if (s > max_s) return -EINVAL;

  /* Certificate 1: Ring-slot conservation across all in-flight generations. */
  const uint32_t gen_slots = caps->gen_slots ? caps->gen_slots : 1u;
  const uint32_t pushes = (graph_total_direct_pushes >= s) ? graph_total_direct_pushes : s;
  if ((uint64_t)gen_slots * (uint64_t)pushes >= (uint64_t)caps->direct_ring_slots) {
    return -EINVAL;
  }

  /* Certificate 2: Exact tile and bulk8 divisibility for multi-strip streaming. */
  const uint32_t bulk_stride = caps->bulk_stride_pages ? caps->bulk_stride_pages : 8u;
  const uint32_t ppf = spec->pages_per_frame;
  if (s > 1u) {
    if (spec->can_strip == 0u) return -EINVAL;
    if (spec->grid_x < s || (spec->grid_x % s) != 0u) return -EINVAL;
    if (ppf == 0u || (ppf % s) != 0u) return -EINVAL;
    if (((ppf / s) % bulk_stride) != 0u) return -EINVAL;
  }

  /* Certificate 3: Direct-clique or credit-safe RDMA send-lane WR depth. */
  const uint32_t f_s = (s > 1u) ? (ppf / s) : ppf;
  const uint32_t n_peers = spec->n_peers ? spec->n_peers : 1u;
  const uint32_t chunks_per_peer = (f_s + bulk_stride - 1u) / bulk_stride;
  const uint32_t total_wrs_per_strip = chunks_per_peer * n_peers;
  if (spec->max_hop > 1u) {
    const uint32_t rel = spec->n_relayed_peers > 0u ? spec->n_relayed_peers : 1u;
    const uint32_t wr_budget = caps->lane_wr_depth / (gen_slots * rel);
    if (total_wrs_per_strip > wr_budget) return -EINVAL;
  } else {
    const uint32_t ports = spec->active_direct_ports ? spec->active_direct_ports : 1u;
    const uint32_t wrs_per_port = (total_wrs_per_strip + ports - 1u) / ports;
    if (wrs_per_port > caps->lane_wr_depth) return -EINVAL;
  }
  return 0;
}

struct mesh_ctx;
void mesh_switch_query_dma_caps_for_peers(struct mesh_ctx *ctx, const uint32_t *peer_nodes, uint32_t n_peers,
                                          uint32_t gen_slots, uint32_t max_row_strips,
                                          uint32_t gpu_cores, uint32_t gpu_sram_bytes,
                                          struct mesh_dma_caps *out);
void mesh_switch_query_dma_caps(struct mesh_ctx *ctx, uint32_t gen_slots, uint32_t max_row_strips,
                                uint32_t gpu_cores, uint32_t gpu_sram_bytes,
                                struct mesh_dma_caps *out);

#ifdef __cplusplus
}
#endif
#endif
