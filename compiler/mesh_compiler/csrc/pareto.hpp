#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <tuple>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#import <Metal/Metal.h>
#endif

namespace {
using Index = std::size_t;

template<class F>
void parallel(Index n, F fn) {
#ifdef __APPLE__
    if (n > 1) {
        dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn, [](void *p, size_t i) {
            (*static_cast<F *>(p))(i);
        });
        return;
    }
#endif
    for (Index i = 0; i < n; ++i) fn(i);
}

struct Frontier {
    const double *costs;
    Index dims;
    double eps;
    Index *order;
    double *lower;
    double *hot;
    Index slots;

    const double *row(Index i) const { return costs + dims * order[i]; }

    void build(Index begin, Index end, Index axis, Index slot = 1) const {
        const Index mid = begin + (end - begin) / 2;
        std::nth_element(order + begin, order + mid, order + end, [&](Index a, Index b) {
            return costs[a * dims + axis] < costs[b * dims + axis];
        });
        double *bound = lower + mid * dims;
        std::copy_n(row(mid), dims, bound);
        auto child = [&](Index side) {
            const Index lo = side ? mid + 1 : begin, hi = side ? end : mid;
            if (lo != hi) build(lo, hi, (axis + 1) % dims, slot * 2 + side);
        };
        if (end - begin > 4096) parallel(2, child);
        else { child(0); child(1); }
        auto merge = [&](Index lo, Index hi) {
            if (lo == hi) return;
            const double *other = lower + (lo + (hi - lo) / 2) * dims;
            for (Index d = 0; d < dims; ++d) bound[d] = std::min(bound[d], other[d]);
        };
        merge(begin, mid);
        merge(mid + 1, end);
        if (slot <= slots) {
            double *dst = hot + (slot - 1) * 2 * dims;
            std::copy_n(bound, dims, dst);
            std::copy_n(row(mid), dims, dst + dims);
        }
    }

    bool dominates(const double *a, const double *b) const {
        bool strict = false;
        for (Index d = 0; d < dims; ++d) {
            if (!(a[d] <= b[d] + eps)) return false;
            strict |= a[d] < b[d] - eps;
        }
        return strict;
    }

    const double *witness(Index begin, Index end, const double *point, Index slot = 1) const {
        if (begin == end) return nullptr;
        const Index mid = begin + (end - begin) / 2;
        const double *bounds = slot <= slots ? hot + (slot - 1) * 2 * dims : lower + mid * dims;
        if (!dominates(bounds, point)) return nullptr;
        const double *candidate = slot <= slots ? bounds + dims : row(mid);
        if (dominates(candidate, point)) return candidate;
        if (auto left = witness(begin, mid, point, 2 * slot)) return left;
        return witness(mid + 1, end, point, 2 * slot + 1);
    }
};

struct State { double b, k, r; Index parent, option; };

template<class Emit>
void skyline(std::vector<State> &next, Emit emit) {
    thread_local std::vector<double> axis, prefix;
    std::sort(next.begin(), next.end(), [](const State &a, const State &b) {
        return std::tie(a.b,a.k,a.r,a.parent,a.option) < std::tie(b.b,b.k,b.r,b.parent,b.option);
    });
    axis.clear();
    for (const auto &s : next) axis.push_back(s.k);
    std::sort(axis.begin(), axis.end());
    axis.erase(std::unique(axis.begin(), axis.end()), axis.end());
    prefix.assign(axis.size()+1, INFINITY);

    for (const auto &s : next) {
        Index x = 1 + (std::lower_bound(axis.begin(), axis.end(), s.k) - axis.begin());
        double best = INFINITY;
        for (Index j=x; j; j-=j&-j) best = std::min(best, prefix[j]);
        if (best <= s.r) continue;
        for (Index j=x; j<prefix.size(); j+=j&-j) prefix[j] = std::min(prefix[j], s.r);
        emit(s);
    }
}
}
