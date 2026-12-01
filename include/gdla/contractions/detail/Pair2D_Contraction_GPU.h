// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Contraction.h"
#include "GPU_AtomPair_Batches.h"

#include <algorithm>

#if DDLA_HAS_GPU
namespace gdla::contractions::detail { namespace Pair2D {

using Loop3::detail::GemmChainJob;
using Loop3::detail::GemmJob;
using Loop3::detail::GPUAtomPairBatches;

inline void weight_local_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                             const std::vector<const Tile*>& local_w, Map& field,
                             bool transpose_w, GPUAtomPairBatches& batches) {
    struct Pending {
        Tile* source;
        Tile result;
        std::size_t p, s, centers;
    };
    std::exception_ptr error;
    try {
        constexpr std::size_t packing_limit = 2u << 20; // doubles
        std::size_t used = 0;
        std::vector<Pending> pending;
        std::vector<GemmJob> jobs;
        const auto flush = [&] {
            if (!jobs.empty()) batches.multiply(jobs, transpose_w, false);
            for (auto& item : pending) {
                const auto p = item.p, s = item.s, centers = item.centers;
                if (transpose_w) {
                    Tile h({p, centers, s});
                    detail::swap01(item.result.ptr(), h.ptr(), int(centers), int(p), int(s));
                    *item.source = std::move(h);
                } else {
                    Tile t({centers, p, s});
                    for (std::size_t u = 0; u < centers; ++u)
                        for (std::size_t i = 0; i < p; ++i)
                            for (std::size_t j = 0; j < s; ++j)
                                t.ptr()[(u*p+i)*s+j] = item.result.ptr()[(u*s+j)*p+i];
                    *item.source = std::move(t);
                }
            }
            pending.clear();
            jobs.clear();
            used = 0;
        };
        std::size_t index = 0;
        for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
            const auto* w = local_w[index++];
            const auto it = field.find({a, b});
            if (it == field.end()) continue;
            if (!w) { field.erase(it); continue; }
            const auto p = ao.at(a), s = ao.at(b);
            const auto u = aux.at(a), v = aux.at(b);
            const auto centers = transpose_w ? v : u;
            const auto inner = transpose_w ? u : v;
            const auto count = centers * p * s;
            if (used && count > packing_limit - used) flush();
            pending.push_back({&it->second, Tile({centers, p*s}), p, s, centers});
            jobs.push_back({w->ptr(), it->second.ptr(), pending.back().result.ptr(),
                            int(centers), int(p*s), int(inner)});
            used += count;
            if (used >= packing_limit) flush();
        }
        flush();
    } catch (...) {
        error = std::current_exception();
    }
    Loop3::detail::check_batch_errors(error, grid.comm());
}

inline Map weight_x_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                        const Map& c, const Map& w, const Map& g,
                        const std::vector<const Tile*>& local_w,
                        Map x, std::vector<Tile>& result, GPUAtomPairBatches& batches) {
    std::exception_ptr error;
    const auto& rows = grid.row_atoms();
    const auto& cols = grid.col_atoms();
    std::vector<Tile> packed;
    std::vector<GemmChainJob> jobs;
    for (int j : grid.atoms()) {
        const auto left = grid.panel(x, rows, Atoms{j}, Scope::Row);
        const auto right = grid.panel(c, cols, Atoms{j}, Scope::ColumnShared);
        if (error) continue;
        try {
            const auto l = detail::strip(left, rows, j, false);
            const auto r = detail::strip(right, cols, j, false);
            const auto q = ao.at(j);
            packed.resize(cols.size());
            for (std::size_t col = 0; col < cols.size(); ++col) {
                if (!r[col]) continue;
                const auto s = ao.at(cols[col]), v = aux.at(cols[col]);
                auto& ordered = packed[col];
                const Shape_Vector shape{s, q, v};
                if (ordered.empty() || !std::equal(ordered.shape.begin(), ordered.shape.end(),
                                                   shape.begin(), shape.end()))
                    ordered = Tile(shape);
                for (std::size_t k = 0; k < s; ++k)
                    for (std::size_t n = 0; n < q; ++n)
                        for (std::size_t m = 0; m < v; ++m)
                            ordered.ptr()[(k*q+n)*v+m] = r[col]->ptr()[(m*s+k)*q+n];
            }
            jobs.clear();
            for (std::size_t row = 0; row < rows.size(); ++row) {
                if (!l[row]) continue;
                const auto p = ao.at(rows[row]), u = aux.at(rows[row]);
                for (std::size_t col = 0; col < cols.size(); ++col) {
                    const auto index = row * cols.size() + col;
                    if (!local_w[index] || !r[col]) continue;
                    const auto s = ao.at(cols[col]), v = aux.at(cols[col]);
                    auto& out = result[index];
                    detail::allocate(out, {p, s});
                    // X^T W gives [p,q,v], followed by a product with
                    // C[s,q,v]^T. The GPU intermediate stays contiguous.
                    jobs.push_back({l[row]->ptr(), local_w[index]->ptr(), packed[col].ptr(), out.ptr(),
                                    {int(p*q), int(v), int(u)}, {int(p), int(s), int(q*v)}});
                }
            }
            if (!jobs.empty()) batches.multiply_chain(jobs, true, false, false, true);
        } catch (...) {
            error = std::current_exception();
        }
    }
    Loop3::detail::check_batch_errors(error, grid.comm());

    weight_local_gpu(grid, ao, aux, local_w, x, true, batches);
    auto h = detail::slots(grid);
    std::size_t index = 0;
    for (int a : rows) for (int b : cols) {
        const auto it = x.find({a, b});
        if (it != x.end()) h[index] = std::move(it->second);
        ++index;
    }
    x.clear();

    for (int a : grid.atoms()) {
        const auto c_panel = grid.panel(c, Atoms{a}, rows, Scope::RowShared);
        const auto w_panel = grid.panel(w, Atoms{a}, cols, Scope::Column);
        const auto g_panel = grid.panel(g, Atoms{a}, cols, Scope::Column);
        if (error) continue;
        try {
            const auto cs = detail::strip(c_panel, rows, a, true);
            const auto ws = detail::strip(w_panel, cols, a, true);
            const auto gs = detail::strip(g_panel, cols, a, true);
            const auto p = ao.at(a), u = aux.at(a);
            jobs.clear();
            for (std::size_t row = 0; row < rows.size(); ++row) {
                if (!cs[row]) continue;
                const auto n = ao.at(rows[row]);
                for (std::size_t col = 0; col < cols.size(); ++col) {
                    if (!ws[col] || !gs[col]) continue;
                    const auto v = aux.at(cols[col]), s = ao.at(cols[col]);
                    auto& out = h[row * cols.size() + col];
                    detail::allocate(out, {n, v, s});
                    // C^T W gives [p,n,v], reinterpreted as [p,(n,v)]
                    // and transposed in the following product with G.
                    jobs.push_back({cs[row]->ptr(), ws[col]->ptr(), gs[col]->ptr(), out.ptr(),
                                    {int(p*n), int(v), int(u)}, {int(n*v), int(s), int(p)}});
                }
            }
            if (!jobs.empty()) batches.multiply_chain(jobs, true, false, true, false);
        } catch (...) {
            error = std::current_exception();
        }
    }
    Loop3::detail::check_batch_errors(error, grid.comm());
    return detail::release(grid, h);
}

}} // namespace gdla::contractions::detail::Pair2D
#endif
