#include "pareto.hpp"
#include "binary_tiles.h"

extern "C" Index mesh_l1() {
    Index smallest = 0;
#ifdef __APPLE__
    for (const char *key : {"hw.l1dcachesize", "hw.perflevel0.l1dcachesize", "hw.perflevel1.l1dcachesize"}) {
        Index size = 0, len = sizeof(size);
        if (sysctlbyname(key, &size, &len, nullptr, 0) == 0 && size)
            smallest = smallest ? std::min(size, smallest) : size;
    }
#endif
    return smallest;
}

extern "C" Index mesh_index(const double *costs, Index n, Index dims,
                            Index *order, double *lower, double *hot, Index slots) {
    Frontier tree{costs, dims, 0, order, lower, hot, slots};
    Index count = 0;
    for (Index i = 0; i < n; ++i) {
        const double *p = costs + i * dims;
        if (std::none_of(p, p + dims, [](double x) { return std::isnan(x); }))
            order[count++] = i;
    }
    if (count) tree.build(0, count, 0);
    return count;
}

extern "C" void mesh_query(const double *costs, Index count, Index dims, double eps,
                           Index *order, double *lower, double *hot, Index slots, Index rank, Index ranks, Index n,
                           unsigned char *keep, Index bytes, Index tile) {
    Frontier tree{costs, dims, eps, order, lower, hot, slots};
    parallel(bytes / tile, [&](Index block) {
        const Index first = (block * ranks + rank) * tile * 8;
        const Index end = std::min(first + tile * 8, n);
        auto out = keep + block * tile;
        std::memset(out, 0, tile);
        const double *last = nullptr;
        for (Index i = first; i < end; ++i) {
            const double *point = costs + i * dims;
            if (last && tree.dominates(last, point)) continue;
            if (const double *found = tree.witness(0, count, point)) last = found;
            else out[(i - first) / 8] |= 1u << ((i - first) % 8);
        }
    });
}

extern "C" void mesh_unstripe(const unsigned char *parts, Index ranks, Index span, Index tile,
                              unsigned char *out) {
    for (Index pos = 0; pos < span; pos += tile)
        for (Index r = 0; r < ranks; ++r)
            std::memcpy(out + pos * ranks + r * tile, parts + r * span + pos, tile);
}

extern "C" Index mesh_select(const unsigned char *keep, Index n, Index *rows) {
    Index count = 0;
    for (Index i = 0; i < n; ++i)
        if (keep[i / 8] & (1u << (i % 8))) rows[count++] = i;
    return count;
}

#ifdef __APPLE__
static Index links(Index lo, Index hi, Index skip, Index *out) {
    if (lo == hi) return skip;
    Index mid = lo + (hi - lo) / 2;
    Index right = links(mid + 1, hi, skip, out);
    out[2 * mid] = links(lo, mid, right, out);
    out[2 * mid + 1] = skip;
    return mid;
}

extern "C" void mesh_limits(const double *costs, Index n, Index dims, Index count, double eps,
                            Index *edges, double *bounds) {
    links(0, count, count, edges);
    parallel((n + 1023) / 1024, [&](Index block) {
        for (Index i = block * 1024 * dims; i < std::min(n, (block + 1) * 1024) * dims; ++i) {
            bounds[2 * i] = costs[i] + eps;
            bounds[2 * i + 1] = costs[i] - eps;
        }
    });
}

static void *mesh_make_pipeline(id<MTLDevice> dev, NSString *src, NSString *name) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { NSLog(@"%@", err); return nullptr; }
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) NSLog(@"%@", err);
    return (__bridge_retained void *)p;
}
extern "C" void *mesh_query_pipeline(void *device) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
inline ulong key(ulong x) {
    constexpr ulong sign = 1ul << 63;
    return (x & ~sign) == 0 ? sign : ((x & sign) ? ~x : (x ^ sign));
}
inline bool dominates(device const ulong *point, device const ulong2 *limits, ulong dims) {
    bool strict = false;
    for (ulong d = 0; d < dims; ++d) {
        ulong2 b = limits[d];
        ulong v = key(point[d]);
        if ((b.x & 0x7ffffffffffffffful) > 0x7ff0000000000000ul || v > key(b.x)) return false;
        strict |= (b.y & 0x7ffffffffffffffful) <= 0x7ff0000000000000ul && v < key(b.y);
    }
    return strict;
}
kernel void query(device const ulong *cost [[buffer(0)]],
                  device const ulong *order [[buffer(1)]],
                  device const ulong *lower [[buffer(2)]],
                  device const ulong2 *edges [[buffer(3)]],
                  device const ulong2 *limits [[buffer(4)]],
                  device uchar *part [[buffer(5)]],
                  constant ulong *cfg [[buffer(6)]],
                  uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ulong count = cfg[0], dims = cfg[1], width = cfg[6];
    ulong i = (gid / width * cfg[5] + cfg[2]) * width + gid % width;
    bool keep = i < cfg[3];
    if (keep) {
        device const ulong2 *bounds = limits + i * dims;
        ulong cur = count / 2;
        while (cur < count) {
            bool possible = dominates(lower + cur * dims, bounds, dims);
            if (possible && dominates(cost + order[cur] * dims, bounds, dims)) {
                keep = false;
                break;
            }
            cur = possible ? edges[cur].x : edges[cur].y;
        }
    }
    uint word = simd_sum(uint(keep) << lane);
    if (lane < 4 && gid / 8 + lane < cfg[4]) part[gid / 8 + lane] = uchar(word >> (8 * lane));
}
)";
    return mesh_make_pipeline(dev, src, @"query");
}
extern "C" void *mesh_binary_pipeline(void *device, const char *source, const char *name) {
    return mesh_make_pipeline((__bridge id<MTLDevice>)device, [NSString stringWithUTF8String:source], [NSString stringWithUTF8String:name]);
}
#endif


extern "C" Index mesh_skyline(const double *rows, Index n, Index *out) {
    thread_local std::vector<State> points;
    points.clear();
    for (Index i=0; i<n; ++i)
        points.push_back({rows[3*i], rows[3*i+1], rows[3*i+2], 0, i});
    Index count = 0;
    skyline(points, [&](const State &s) {
        for (auto p=&s; p<points.data()+n && p->b==s.b && p->k==s.k && p->r==s.r; ++p)
            out[count++] = p->option;
    });
    std::sort(out,out+count);
    return count;
}

extern "C" Index mesh_allocate(const double *rows, const Index *ends, Index layers,
                               double bytes, double kl, Index *path) {
    thread_local std::vector<State> current, next;
    thread_local std::vector<std::pair<Index, Index>> trace;
    current.assign(1, State{});
    trace.clear();
    for (Index i = 0, start = 0; i < layers; start = ends[i++]) {
        next.clear();
        for (const auto &s : current) for (Index j = start; j < ends[i]; ++j) {
            const double *p = rows + 3*j;
            if (s.b + p[0] <= bytes && s.k + p[1] <= kl)
                next.push_back({s.b+p[0], s.k+p[1], s.r+p[2], s.parent, j-start});
        }
        if (next.empty()) return 0;
        current.clear();
        skyline(next, [&](State s) {
            trace.emplace_back(s.parent, s.option);
            s.parent = trace.size()-1;
            current.push_back(s);
        });
    }
    auto winner = std::min_element(current.begin(), current.end(), [](const State &a, const State &b) {
        return std::tie(a.r,a.k,a.b) < std::tie(b.r,b.k,b.b);
    });
    for (Index j=winner->parent; layers; j=trace[j].first) path[--layers] = trace[j].second;
    return 1;
}
