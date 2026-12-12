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

struct CodecHeader {
    uint offset, width, exponent, phase, even, odd;
    uint lane_phase(uint i) const { return width ? phase : ((i&1) ? odd : even); }
    uint local_bit(uint i) const {
        return width ? (i&7)*width : ((i&15)/2)*(even+odd)+(i&1)*even;
    }
    uint byte_base(uint i) const { return offset+(width ? (i/8)*width : (i/16)*(even+odd)); }
};

inline CodecHeader codec_header(MEM const uchar *h) {
    uint tag=h[0], ext=tag>>7;
    if(tag==128) return {20,0,0,0,h[1],h[19]};
    return {18+2*ext,1u<<(tag&127),h[1],ext ? uint(h[19]) : 1u,0,0};
}

inline void radix_write(MEM uchar *dst, CodecHeader h, uint i, uint power) {
    uint bit=h.local_bit(i), shift=bit&7;
    MEM uchar *p=dst+h.byte_base(i)+bit/8;
    uint v=(power&((1u<<h.lane_phase(i))-1))<<shift;
    *p=uchar((shift ? uint(*p) : 0u)|v);
    if(shift+h.lane_phase(i)>8) p[1]=uchar(v>>8);
}

inline uint radix_read(MEM const uchar *src, CodecHeader h, uint i, uint phase) {
    uint bits=h.lane_phase(i);
    return field_byte(src+h.byte_base(i),h.local_bit(i),bits,0)<<(phase-bits);
}

inline void pack_group(MEM const uint *g, MEM const uint *lanes, MEM const uchar *src, MEM uchar *dst) {
    dst+=g[0];
    CodecHeader h=codec_header(dst);
    if(!h.width) {
        for(uint j=0;j<g[5];++j) radix_write(dst,h,g[1]+j,lanes[5*(g[2]+j)+3]);
        return;
    }
    uint args[]={h.byte_base(g[1])+h.local_bit(g[1])/8,g[2],h.width,h.exponent,g[3],g[4],g[5],h.phase};
    binary_group(args,lanes,src,dst,false);
}

inline void binary_product_lane(MEM const uint *g, MEM const uchar *a, MEM const uchar *b, MEM uchar *dst) {
    a+=g[0]; b+=g[1]; dst+=g[2];
    CodecHeader left=codec_header(a), right=codec_header(b), out=codec_header(dst);
    uint i=g[3];
    if(!out.width) {
        for(uint j=i;j<i+g[4];++j) {
            uint bits=out.lane_phase(j);
            radix_write(dst,out,j,radix_read(a,left,j,bits)+radix_read(b,right,j,bits));
        }
        return;
    }
    uint pa=left.lane_phase(i), pb=right.lane_phase(i), po=out.phase;
    uint wa=left.width ? left.width : pa, wb=right.width ? right.width : pb, wo=out.width;
    uint ea=left.exponent, eb=right.exponent, eo=out.exponent;
    uint ma=wa-ea-pa, mb=wb-eb-pb, mo=wo-eo-po;
    a+=left.byte_base(i); b+=right.byte_base(i);
    uint ia=left.local_bit(i), ib=right.local_bit(i);
    MEM uchar *z=dst+out.offset+i*(wo/8);
    for(uint j=0;j<wo/8;++j) z[j]=0;
    for(uint j=0;j<(ma+7)/8+uint(!ma);++j) {
        uint x=ma ? field_byte(a,ia,ma,8*j) : 1;
        if (!x) continue;
        uint carry=0, k=0;
        for(; k<(mb+7)/8+uint(!mb); ++k) {
            uint v=x*(mb ? field_byte(b,ib,mb,8*k) : 1u)+z[j+k]+carry;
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
