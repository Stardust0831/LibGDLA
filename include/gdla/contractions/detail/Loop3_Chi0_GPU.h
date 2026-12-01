// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Loop3_Product2D.h"
#include "Pair2D_Chi0.h"

#if DDLA_HAS_GPU
namespace gdla::contractions::detail { namespace Loop3 { namespace detail {

// Y stores [p,(nu,s)]. Close X and Y after making nu the outer index.
inline void close_chi0_crossed_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                                 const Map& x, const Map& y, std::vector<Tile>& sums,
                                 GPUProducts& gpu) {
    std::exception_ptr error;
    try {
        constexpr std::size_t packing_limit = 2u << 20; // doubles
        std::size_t packed_elements = 0;
        std::vector<Tile> packed;
        std::vector<GemmJob> jobs;
        const auto flush = [&] {
            if (!jobs.empty()) gpu.batches().multiply(jobs, false, true);
            packed.clear();
            jobs.clear();
            packed_elements = 0;
        };
        std::size_t index = 0;
        for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
            auto& out = sums[index++];
            const auto* xt = tensor(x, a, b);
            const auto* yt = tensor(y, a, b);
            if (!xt || !yt) continue;
            const auto na = ao.at(a), nb = ao.at(b), ma = aux.at(a), mb = aux.at(b);
            const auto count = na * mb * nb;
            if (packed_elements && count > packing_limit - packed_elements) flush();
            packed.emplace_back(Shape_Vector{mb, na, nb});
            Pair2D::detail::swap01(yt->ptr(), packed.back().ptr(), int(na), int(mb), int(nb));
            Pair2D::detail::allocate(out, {ma, mb});
            jobs.push_back({xt->ptr(), packed.back().ptr(), out.ptr(),
                            int(ma), int(mb), int(na * nb)});
            packed_elements += count;
            if (packed_elements >= packing_limit) flush();
        }
        flush();
    } catch (...) {
        error = std::current_exception();
    }
    check_batch_errors(error, grid.comm());
}

inline void close_chi0_direct_gpu(const Grid& grid, const Sizes& ao, const Sizes& aux,
                                const Map& x, const Map& c, const Map& gp,
                                std::vector<Tile>& sums, GPUProducts& gpu) {
    const auto& rows = grid.row_atoms();
    const auto& cols = grid.col_atoms();
    std::vector<const Tile*> green;
    std::exception_ptr error;
    try {
        for (int a : rows) for (int b : cols) green.push_back(tensor(gp, a, b));
    } catch (...) {
        error = std::current_exception();
    }

    Grid::PackedPanel left, right;
    std::vector<double> left_ordered, right_ordered;
    std::vector<GemmChainJob> jobs;
    for (int j : grid.atoms()) {
        grid.atom_panel(x, j, Scope::Row, left);
        grid.atom_panel(c, j, Scope::ColumnShared, right);
        // A failed rank still participates in the remaining panel broadcasts.
        if (error) continue;
        try {
            const auto nj = ao.at(j);
            Pair2D::chi0_detail::order_panel(left, rows, ao, aux, nj, left_ordered);
            Pair2D::chi0_detail::order_panel(right, cols, ao, aux, nj, right_ordered);
            jobs.clear();
            for (std::size_t row = 0; row < rows.size(); ++row) {
                if (left.offsets[row] == left.offsets[row + 1]) continue;
                const auto na = ao.at(rows[row]), ma = aux.at(rows[row]);
                for (std::size_t col = 0; col < cols.size(); ++col) {
                    const auto index = row * cols.size() + col;
                    if (!green[index] || right.offsets[col] == right.offsets[col + 1]) continue;
                    const auto nb = ao.at(cols[col]), mb = aux.at(cols[col]);
                    auto& out = sums[index];
                    Pair2D::detail::allocate(out, {ma, mb});
                    jobs.push_back({left_ordered.data() + left.offsets[row], green[index]->ptr(),
                                    right_ordered.data() + right.offsets[col], out.ptr(),
                                    {int(ma * nj), int(nb), int(na)},
                                    {int(ma), int(mb), int(nj * nb)}});
                }
            }
            if (!jobs.empty()) gpu.batches().multiply_chain(jobs, false, false, false, true);
        } catch (...) {
            error = std::current_exception();
        }
    }
    check_batch_errors(error, grid.comm());
}

}}} // namespace gdla::contractions::detail::Loop3::detail
#endif
