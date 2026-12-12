#include "mesh-switched.h"
#include "mesh-caps.h"
#include <signal.h>
#include <string.h>
#include <unistd.h>

void mesh_switch_query_dma_caps_for_peers(struct mesh_ctx *ctx,const uint32_t *peer_nodes,uint32_t n_peers,
                                          uint32_t gen_slots,uint32_t max_row_strips,
                                          uint32_t gpu_cores,uint32_t gpu_sram_bytes,
                                          struct mesh_dma_caps *out){
  if(!out)return;
  out->page_bytes=MESH_PAGE_BYTES;
  out->bulk_stride_pages=8u;
  out->direct_ring_slots=MESH_AOT_KICK_SLOTS;
  out->gpu_ring_slots=MESH_AOT_KICK_SLOTS;
  out->gen_slots=gen_slots?gen_slots:4u;
  out->desc_flush_entries=MESH_DESC_FLUSH;
  out->max_wrs_per_desc=30u;
  out->lane_wr_depth=MESH_SWITCH_FLIGHT/(2u*MESH_LINK_STREAMS*8u);
  out->max_row_strips=max_row_strips?max_row_strips:16u;
  out->hop_alpha_us=out->doorbell_alpha_us=out->db_gather_alpha_us=0.0f;
  out->gpu_cores=gpu_cores?gpu_cores:12u;
  out->gpu_sram_bytes=gpu_sram_bytes?gpu_sram_bytes:32768u;

  struct hdr *m=ctx?ctx->M:NULL;
  if(!m)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t line[MESH_PORTS];
  mesh_switch_ports_read(sw,line);

  for(int pass=0;pass<2;pass++){
    const int filter=(pass==0 && peer_nodes && n_peers>0u);
    uint32_t n_serving=0u,min_depth=UINT32_MAX;
    for(uint32_t p=0u;p<MESH_PORTS;p++){
      if(mesh_port_state(line[p])!=CHILD_SERVING)continue;
      if(filter){
        const uint32_t pp=mesh_port_peer(line[p]);
        int matched=0;
        for(uint32_t k=0u;k<n_peers;k++)if(peer_nodes[k]==pp){matched=1;break;}
        if(!matched)continue;
      }
      n_serving++;
      const struct mesh_switch_cable *cb=sw->cable+p;
      const uint32_t tf=atomic_load_explicit(&cb->transport_flags,memory_order_acquire);
      const int is_nhi=(tf&MESH_CABLE_DIRECT_NHI)!=0u;
      const uint32_t d=atomic_load_explicit(&cb->lane_wr_depth,memory_order_acquire);
      const uint32_t depth=(d>0u)?d:(is_nhi?510u:256u);
      if(depth<min_depth)min_depth=depth;
    }
    if(n_serving>0u){
      out->lane_wr_depth=min_depth;
      return;
    }
    if(!filter)return;
  }
}

void mesh_switch_query_dma_caps(struct mesh_ctx *ctx,uint32_t gen_slots,uint32_t max_row_strips,
                                uint32_t gpu_cores,uint32_t gpu_sram_bytes,
                                struct mesh_dma_caps *out){
  mesh_switch_query_dma_caps_for_peers(ctx,NULL,0u,gen_slots,max_row_strips,gpu_cores,gpu_sram_bytes,out);
}

/* ---- design/SPEC-09-aot-static-nhi.md: Singular AOT Static-Schedule Edge-DMA API ---- */
int mesh_aot_query_peer_ports(struct mesh_ctx *ctx,uint32_t peer_node,
                              uint32_t *out_ports,uint64_t *out_wires,uint32_t max_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !out_ports || !max_ports)return 0;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t line[MESH_PORTS];
  mesh_switch_ports_read(sw,line);
  uint32_t ports[MESH_PORTS];
  uint64_t wires[MESH_PORTS];
  uint32_t n=0u;
  for(uint32_t p=0u;p<MESH_PORTS;p++){
    if(mesh_port_state(line[p])!=CHILD_SERVING || mesh_port_peer(line[p])!=peer_node)continue;
    const uint32_t tf=atomic_load_explicit(&sw->cable[p].transport_flags,memory_order_acquire);
    if(!(tf&MESH_CABLE_AOT))continue;
    const uint64_t wid=atomic_load_explicit(&mesh_lanes_at(m,p*MESH_LINK_STREAMS)->wire,memory_order_acquire);
    if(!wid)continue;
    ports[n]=p;wires[n]=wid;n++;
  }
  for(uint32_t i=1u;i<n;i++){
    const uint32_t kp=ports[i];
    const uint64_t kw=wires[i];
    uint32_t j=i;
    while(j>0u && wires[j-1u]>kw){ports[j]=ports[j-1u];wires[j]=wires[j-1u];j--;}
    ports[j]=kp;wires[j]=kw;
  }
  const uint32_t ret=n<max_ports?n:max_ports;
  for(uint32_t i=0u;i<ret;i++){
    out_ports[i]=ports[i];
    if(out_wires)out_wires[i]=wires[i];
  }
  return (int)ret;
}

int mesh_aot_acquire_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports,
                           struct mesh_aot_ring_info *out){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS || !out)return EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  uint32_t acquired=0u;
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)goto fail;
    struct mesh_aot_port *ap=&sw->aot[p];
    int ok=0;
    for(int pass=0;pass<2 && !ok;pass++){
      uint64_t cur=atomic_load_explicit(&ap->owner,memory_order_acquire);
      if(cur==self){ok=1;break;}
      if(pass==0 && cur!=0u)continue;
      if(pass==1 && cur!=0u && (kill((pid_t)cur,0)==0 || errno!=ESRCH))continue;
      if(atomic_compare_exchange_strong_explicit(&ap->owner,&cur,self,memory_order_acq_rel,memory_order_relaxed))ok=1;
    }
    if(!ok)goto fail;
    acquired++;
  }
  const uintptr_t base=(uintptr_t)&sw->aot[0];
  const uintptr_t end=(uintptr_t)(&sw->aot[MESH_PORTS-1]+1);
  out->num_slots=MESH_AOT_KICK_SLOTS;
  out->num_ports=MESH_PORTS;
  out->base_ptr=(void *)base;
  out->map_bytes=(size_t)(end-base);
  for(uint32_t p=0u;p<8u;p++){
    out->port_kick_u64_off[p]=(p<MESH_PORTS)
      ?(uint32_t)(((uintptr_t)sw->aot[p].kick_slots-base)/sizeof(uint64_t)):0u;
  }
  return 0;
fail:
  for(uint32_t i=0u;i<acquired;i++){
    const uint32_t p=ports[i];
    uint64_t exp=self;
    atomic_compare_exchange_strong_explicit(&sw->aot[p].owner,&exp,0u,memory_order_acq_rel,memory_order_relaxed);
  }
  return EBUSY;
}

static int aot_wait_acks(struct mesh_switch *sw,const uint32_t *ports,const uint64_t *seqs,uint32_t n_ports,uint32_t timeout_ms){
  for(uint32_t t=0u;t<timeout_ms*20u;t++){
    uint32_t done=0u;
    for(uint32_t i=0u;i<n_ports;i++){
      const uint64_t ack=atomic_load_explicit(&sw->aot[ports[i]].ack_seq,memory_order_acquire);
      if(ack>=seqs[i])done++;
    }
    if(done==n_ports){
      for(uint32_t i=0u;i<n_ports;i++){
        const int32_t st=atomic_load_explicit(&sw->aot[ports[i]].cmd_status,memory_order_acquire);
        if(st!=0)return st;
      }
      return 0;
    }
    usleep(50);
  }
  return -ETIMEDOUT;
}

int mesh_aot_unbind_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports,uint32_t *out_rx_armed){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t seqs[MESH_PORTS];
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)return -EINVAL;
    struct mesh_aot_port *ap=&sw->aot[p];
    atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_UNBIND,memory_order_relaxed);
    atomic_store_explicit(&ap->cmd_arg,0u,memory_order_relaxed);
    const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
    seqs[i]=s;
    atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  }
  const int rc=aot_wait_acks(sw,ports,seqs,n_ports,2000u);
  if(out_rx_armed){
    for(uint32_t i=0u;i<n_ports;i++)
      out_rx_armed[i]=atomic_load_explicit(&sw->aot[ports[i]].rx_armed,memory_order_acquire);
  }
  return rc;
}

int mesh_aot_flush_ports(struct mesh_ctx *ctx,const uint32_t *ports,const uint32_t *peer_rx_armed,uint32_t n_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !peer_rx_armed || !n_ports || n_ports>MESH_PORTS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t seqs[MESH_PORTS];
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)return -EINVAL;
    struct mesh_aot_port *ap=&sw->aot[p];
    atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_FLUSH,memory_order_relaxed);
    atomic_store_explicit(&ap->cmd_arg,peer_rx_armed[i],memory_order_relaxed);
    const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
    seqs[i]=s;
    atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  }
  return aot_wait_acks(sw,ports,seqs,n_ports,6000u);
}

int mesh_aot_arm_port(struct mesh_ctx *ctx,uint32_t port,
                      const struct mesh_aot_tx_op *tx_ops,uint32_t tx_count,
                      const struct mesh_aot_rx_op *rx_ops,uint32_t rx_count){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || port>=MESH_PORTS || tx_count>MESH_AOT_MAX_TX_OPS || rx_count>MESH_AOT_MAX_RX_OPS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  struct mesh_aot_port *ap=&sw->aot[port];
  if(tx_count && tx_ops)memcpy(ap->tx_ops,tx_ops,(size_t)tx_count*sizeof *tx_ops);
  if(rx_count && rx_ops)memcpy(ap->rx_ops,rx_ops,(size_t)rx_count*sizeof *rx_ops);
  ap->tx_count=tx_count;
  ap->rx_count=rx_count;
  for(uint32_t s=0u;s<MESH_AOT_KICK_SLOTS;s++)
    atomic_store_explicit(&ap->kick_slots[s],0u,memory_order_relaxed);
  for(uint32_t s=0u;s<MESH_AOT_RELAY_SLOTS;s++)
    atomic_store_explicit(&ap->relay_slots[s],0u,memory_order_relaxed);
  atomic_store_explicit(&ap->kick_cons,0u,memory_order_relaxed);
  atomic_store_explicit(&ap->relay_cons,0u,memory_order_relaxed);
  atomic_store_explicit(&ap->relay_prod,0u,memory_order_relaxed);
  atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_ARM,memory_order_relaxed);
  atomic_store_explicit(&ap->cmd_arg,0u,memory_order_relaxed);
  const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
  atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  return aot_wait_acks(sw,&port,&s,1u,2000u);
}

void mesh_aot_release_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)continue;
    uint64_t exp=self;
    atomic_compare_exchange_strong_explicit(&sw->aot[p].owner,&exp,0u,memory_order_acq_rel,memory_order_relaxed);
  }
}
