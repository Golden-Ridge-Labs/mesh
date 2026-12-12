#include "tile_codec.h"
#ifdef __METAL_VERSION__
kernel void binary_product(device const uint *groups, device const uchar *a, device const uchar *b,
                           device uchar *dst, constant uint &count, uint i [[thread_position_in_grid]]) {
    if(i<count) binary_product_lane(groups+5*i,a,b,dst);
}
#else
extern "C" void mesh_binary_product(const uint *groups, const uchar *a,
                                     const uchar *b, uchar *dst, uint count) {
    for(uint i=0;i<count;++i) binary_product_lane(groups+5*i,a,b,dst);
}
#endif

#ifdef __METAL_VERSION__
kernel void binary_pack(device const uint *groups, device const uint *lanes,
                        device const uchar *src, device uchar *dst,
                        constant uint &count, uint i [[thread_position_in_grid]]) {
    if (i<count) pack_group(groups+6*i,lanes,src,dst);
}

kernel void binary_stats(device const uint *x, device const uchar *table, device Tile *tiles,
                         constant uint4 &cfg, uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint first=(i%cfg.z)*cfg.y;
    Tile t=select_tile(x,table,(i/cfg.z)*cfg.x+first,min(cfg.y,cfg.x-first),tid,32);
    if (!tid) tiles[i]=t;
}

kernel void binary_prefix(device Tile *tiles, device uint *length, constant uint &count,
                          uint tid [[thread_index_in_threadgroup]]) {
    uint pos=0, invalid=0;
    for(uint j=0; j<count; j+=32) {
        uint i=j+tid;
        uint bytes=0;
        if(i<count) {bytes=extent(tiles[i]); invalid|=uint(!tiles[i].count);}
        uint start=pos+simd_prefix_exclusive_sum(bytes);
        if(i<count) tiles[i].pos=start;
        pos+=simd_sum(bytes);
    }
    invalid=simd_max(invalid);
    if(!tid) *length=invalid ? 0 : pos;
}

kernel void binary_emit(device const uint *x, device const Tile *tiles, device uchar *dst,
                        uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    emit_tile(tiles[i],x,dst,tid,32);
}
#else
extern "C" uint mesh_binary_bind(const uint *x, uint rows, uint cols, uint block,
                                 const uchar *table, uchar *dst) {
    uint pos=0;
    for (uint row=0; row<rows; ++row) for (uint start=0; start<cols; start+=block) {
        Tile t=select_tile(x,table,row*cols+start,min(block,cols-start),0,1);
        if (!t.count) return 0;
        t.pos=pos;
        emit_tile(t,x,dst,0,1);
        pos+=extent(t);
    }
    return pos;
}

extern "C" void mesh_binary_pack(const uint *groups, const uint *lanes,
                                  const uchar *src, uchar *dst, uint count) {
    for (uint i=0; i<count; ++i) pack_group(groups+6*i, lanes, src, dst);
}
#endif
#undef MEM
#undef LOCAL
