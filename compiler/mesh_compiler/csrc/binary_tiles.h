#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define MEM device
#define LOCAL thread
#else
#define MEM
#define LOCAL
using uint = unsigned;
using uchar = unsigned char;
using std::min;
using std::max;
inline uint clz(uint x){return __builtin_clz(x);}
inline uint ctz(uint x){return __builtin_ctz(x);}
#endif

inline uint window8(MEM const uchar *a, uint n, uint bit, uint origin, uint m) {
    if (m) {
        if (bit < origin) return origin-bit < 8 ? (m << (origin-bit)) & 255 : 0;
        return bit-origin < 24 ? (m >> (bit-origin)) & 255 : 0;
    }
    uint j = bit >> 3, r = bit & 7;
    uint v = j < n ? a[j] : 0;
    if (j+1 < n) v |= uint(a[j+1]) << 8;
    return (v >> r) & 255;
}

inline uint significand(uint v) {return (v&0x7fffff) | (uint((v&0x7fffffff)>=0x800000)<<23);}
inline uint exponent_offset(uint v) {return max(1u,(v>>23)&255)-1;}

inline void binary_group(LOCAL const uint *g, MEM const uint *lanes, MEM const uchar *src, MEM uchar *dst, bool live) {
    uint width=g[2], eb=g[3], p=width-g[7]-eb, scale=g[4], low=g[5], packed=0;
    MEM uchar *out = dst + g[0];
    for (uint i=0; i<g[6]; ++i) {
        uint k=g[1]+i;
        MEM const uchar *a=src;
        uint n=0,bits,sign,trailing,origin=0,m=0;
        if (live) {
            uint v=lanes[k];
            m=significand(v);
            origin=exponent_offset(v);
            bits=m ? 32-clz(m)+origin : 0;
            trailing=m ? ctz(m)+origin : 0;
            sign=v>>31;
        } else {
            MEM const uint *l=lanes+5*k;
            a+=l[0]; n=l[1]; bits=l[2]; sign=l[3]; trailing=l[4];
        }
        uint shift = bits > p && bits-p > low ? bits-p : low;
        uint carry = shift && (window8(a,n,shift-1,origin,m)&1) &&
                     (trailing < shift-1 || (window8(a,n,shift,origin,m)&1));
        uint j=0;
        for (; j<(p+7)/8; ++j) {
            uint size = p-8*j < 8 ? p-8*j : 8;
            uint v = (window8(a,n,shift+8*j,origin,m)&((1u<<size)-1)) + carry;
            carry = v >> size;
            out[j] = uchar(v & ((1u<<size)-1));
        }
        if (carry) {
            ++shift;
            out[(p-1)/8] |= uchar(1u<<((p-1)&7));
        }
        for (; j<(width+7)/8; ++j) out[j]=0;
        uint delta = scale-shift;
        for (uint k=0; delta; ++k,delta>>=1)
            out[(p+k)/8] |= uchar((delta&1)<<((p+k)&7));
        if (g[7]==1) out[(width-1)/8] |= uchar(sign<<((width-1)&7));
        else for (uint b=0; b<g[7]; ++b) {
            uint bit=width-g[7]+b;
            out[bit/8] |= uchar(((a[n+b/8]>>(b&7))&1)<<(bit&7));
        }
        if (width < 8) packed |= uint(out[0]) << (i*width);
    }
    if (width < 8) out[0] = uchar(packed);
}

inline uint field_byte(MEM const uchar *x, uint first, uint length, uint offset) {
    if (offset>=length) return 0;
    uint start=first+offset, n=min(8u,length-offset);
    uint a=x[start/8]>>(start&7);
    if ((start&7)+n>8) a|=uint(x[start/8+1])<<(8-(start&7));
    return a&((1u<<n)-1);
}

inline void binary_product_lane(MEM const uint *g, MEM const uchar *a, MEM const uchar *b, MEM uchar *dst) {
    uint wa=g[3], wb=g[4], wo=g[5], pa=g[6], pb=g[7], po=max(pa,pb);
    uint ea=g[8], eb=g[9], eo=g[10], i=g[11];
    uint ma=wa-ea-pa, mb=wb-eb-pb, mo=wo-eo-po;
    a+=g[0]+(i/8)*wa; b+=g[1]+(i/8)*wb;
    uint ia=(i&7)*wa, ib=(i&7)*wb;
    MEM uchar *z=dst+g[2]+i*(wo/8);
    for(uint j=0;j<wo/8;++j) z[j]=0;
    for(uint j=0;j<(ma+7)/8;++j) {
        uint x=field_byte(a,ia,ma,8*j);
        if (!x) continue;
        uint carry=0, k=0;
        for(; k<(mb+7)/8; ++k) {
            uint v=x*field_byte(b,ib,mb,8*k)+z[j+k]+carry;
            z[j+k]=uchar(v);
            carry=v>>8;
        }
        if(carry) z[j+k]=uchar(carry);
    }
    for(uint field=0;field<2;++field) {
        uint bits=field ? po : eo, base=field ? wo-po : mo, carry=0;
        for(uint j=0;j<bits;++j) {
            uint x=field ? (j<po-pa ? 0 : field_byte(a,ia+wa-pa,pa,j-(po-pa))&1)
                         : field_byte(a,ia+ma,ea,j)&1;
            uint y=field ? (j<po-pb ? 0 : field_byte(b,ib+wb-pb,pb,j-(po-pb))&1)
                         : field_byte(b,ib+mb,eb,j)&1;
            uint sum=x+y+carry;
            z[(base+j)/8]|=uchar((sum&1)<<((base+j)&7));
            carry=sum>>1;
        }
    }
}

#ifdef __METAL_VERSION__
kernel void binary_product(device const uint *groups, device const uchar *a, device const uchar *b,
                           device uchar *dst, constant uint &count, uint i [[thread_position_in_grid]]) {
    if(i<count) binary_product_lane(groups+12*i,a,b,dst);
}
#else
extern "C" void mesh_binary_product(const uint *groups, const uchar *a,
                                     const uchar *b, uchar *dst, uint count) {
    for(uint i=0;i<count;++i) binary_product_lane(groups+12*i,a,b,dst);
}
#endif

struct Tile {uint first,count,logw,eb,scale,pos;};

inline Tile select_tile(MEM const uint *x, MEM const uchar *table, uint first, uint count, uint tid, uint stride) {
    uint peak=0, hits=0, bottom=277, span=0, largest=0;
    for (uint i=tid; i<count; i+=stride) {
        uint v=x[first+i], m=significand(v), origin=exponent_offset(v);
        uint bits=m ? 32-clz(m)+origin : 0;
        if (m) {
            uint trailing=ctz(m)+origin;
            bottom=min(bottom,trailing);
            span=max(span,bits-trailing);
        }
        largest=max(largest,v&0x7fffffff);
        hits=bits>peak ? 1 : hits+uint(bits==peak);
        peak=max(peak,bits);
    }
#ifdef __METAL_VERSION__
    uint top=simd_max(peak);
    hits=simd_sum(peak==top ? hits : 0u);
    peak=top; bottom=simd_min(bottom);
    span=simd_max(span); largest=simd_max(largest);
#endif
    if (largest>=0x7f800000) return {first,0,0,0,0,0};
    uint ratio=(count-1)/hits;
    MEM const uchar *bounded=table+2*(ratio ? 32-clz(ratio) : 0);
    MEM const uchar *exact=table+2*(33+278*span+(peak ? peak-bottom : 0));
    MEM const uchar *fmt=exact[0]<=bounded[0] ? exact : bounded;
    uint w=1u<<fmt[0], eb=fmt[1], p=w-eb-1;
    uint scale=peak>p ? peak-p : 0;
    uint m=significand(largest), sig=m ? 32-clz(m) : 0;
    if (sig>p && (m>>(sig-p-1))==((1u<<(p+1))-1)) ++scale;
    return {first,count,fmt[0],eb,scale,0};
}

inline uint extent(Tile t) {
    uint w=1u<<t.logw;
    return 18+(w<8 ? (t.count+8/w-1)/(8/w) : t.count*(w/8));
}

inline void emit_tile(Tile t, MEM const uint *x, MEM uchar *dst, uint tid, uint stride) {
    uint w=1u<<t.logw, step=max(1u,8/w);
    uint low=t.eb>=9 ? 0 : t.scale-min(t.scale,(1u<<t.eb)-1);
    if (!tid) {
        dst[t.pos]=uchar(t.logw); dst[t.pos+1]=uchar(t.eb);
        for(uint j=0;j<8;++j) {
            dst[t.pos+2+j]=j<4 ? uchar((t.scale-149)>>(8*j)) : uchar(t.scale<149 ? 255 : 0);
            dst[t.pos+10+j]=j<4 ? uchar(t.count>>(8*j)) : 0;
        }
    }
    for(uint k=tid; k*step<t.count; k+=stride) {
        uint i=k*step;
        uint g[]={t.pos+18+k*max(1u,w/8),t.first+i,w,t.eb,t.scale,low,min(step,t.count-i),1};
        binary_group(g,x,dst,dst,true);
    }
}

#ifdef __METAL_VERSION__
kernel void binary_pack(device const uint *groups, device const uint *lanes,
                        device const uchar *src, device uchar *dst,
                        constant uint &count, uint i [[thread_position_in_grid]]) {
    if (i<count) {
        uint g[8];
        for(uint j=0;j<8;++j) g[j]=groups[8*i+j];
        binary_group(g,lanes,src,dst,false);
    }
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
    for (uint i=0; i<count; ++i) binary_group(groups+8*i, lanes, src, dst,false);
}
#endif
#undef MEM
#undef LOCAL
