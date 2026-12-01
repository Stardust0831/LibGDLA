#pragma once

#include "device_panel.hpp"
#include "output_triangle.hpp"
#include "kernels.hpp"
#include <set>

namespace gdla::detail {

template <class T, class F>
void selected_spans(Matrix<T> &c, int i, int j, OutputTriangle tri, F visit) {
    const bool dense = c.format() == Format::Dense;
    const int m = c.rows().width(i), n = c.cols().width(j);
    const int ld = dense ? c.descriptor()[ddla::DDLA_LLD_] : c.physical_cols(j);
    T *base = dense ? c.dense_data() + c.local_dense_offset(i, j) : c.tile_data(i, j);
    for (int line = 0; line < (dense ? n : m); ++line) {
        int first = 0, end = dense ? m : n;
        if (tri.selected()) {
            const int delta = dense ? c.cols().offset(j) + line - c.rows().offset(i)
                                    : c.rows().offset(i) + line - c.cols().offset(j);
            if ((tri.flag() == 'U') == dense)
                end = std::min(end, delta + 1);
            else
                first = std::max(first, delta);
        }
        if (first < end)
            visit(base + std::size_t(line) * ld + first, end - first, dense ? first : line,
                  dense ? line : first);
    }
}

template <class T> void scale_output(Matrix<T> &c, int i, int j, OutputTriangle tri, T beta) {
    if (beta == T(1))
        return;
    const auto h = c.grid().handle();
    auto scale = [&](T *p, int n) {
        if (beta == T{})
            ddla::DDLA_CHECK(ddla::ddlaMemset(h, p, 0, n * sizeof(T)));
        else
            ddla::scal(h, n, beta, p, 1);
    };
    if (c.format() != Format::Dense && tri.covers(c.rows(), c.cols(), i, j)) {
        T *p = c.tile_data(i, j);
        std::size_t count = std::size_t(c.physical_rows(i)) * c.physical_cols(j);
        while (count) {
            int n = static_cast<int>(std::min<std::size_t>(INT_MAX, count));
            scale(p, n);
            p += n;
            count -= n;
        }
    } else
        selected_spans(c, i, j, tri, [&](T *p, int n, int, int) { scale(p, n); });
}

#if DDLA_HAS_GPU
// Pointer arrays and dimensions are the only GEMM arguments staged from host.
// Each output appears once per contracted panel.
template <class T>
void run_device_batch(ddla::DdlaHandle_t h, const std::vector<Product<T>> &jobs, T alpha) {
    for (std::size_t first = 0; first < jobs.size();) {
        const int count = static_cast<int>(std::min<std::size_t>(jobs.size() - first, INT_MAX / 3));
        std::vector<T *> addresses(3 * count);
        std::vector<int> dims(3 * count);
        const auto &shape = jobs[first];
        bool uniform = true;
        for (int i = 0; i < count; ++i) {
            const auto &p = jobs[first + i];
            addresses[i] = const_cast<T *>(p.b);
            addresses[count + i] = const_cast<T *>(p.a);
            addresses[2 * count + i] = p.c;
            dims[i] = p.n;
            dims[count + i] = p.m;
            dims[2 * count + i] = p.k;
            uniform = uniform && p.m == shape.m && p.n == shape.n && p.k == shape.k;
        }
        ddla::vector<T *> pointers(h, addresses.size());
        ddla::vector<int> sizes(h, uniform ? 0 : dims.size());
        try {
            ddla::DDLA_CHECK(
                ddla::ddlaMemcpy(h, pointers.data(), addresses.data(), addresses.size() * sizeof(T *)));
            T **b = pointers.data(), **a = b + count, **c = a + count;
            if (uniform)
                ddla::gemmBatched<T>(h, 'N', 'N', shape.n, shape.m, shape.k, alpha, b, shape.n, a,
                                     shape.k, T(1), c, shape.n, count);
            else {
                ddla::DDLA_CHECK(
                    ddla::ddlaMemcpy(h, sizes.data(), dims.data(), dims.size() * sizeof(int)));
                int *m = sizes.data(), *n = m + count, *k = n + count;
                ddla::gemmVbatched<T>(h, 'N', 'N', m, n, k, alpha, b, m, a, k, T(1), c, m, count);
            }
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
        } catch (...) {
            (void)ddla::ddlaSynchronize(h);
            throw;
        }
        first += count;
    }
}

#endif

template <class T>
void tiled_product(char oa, char ob, T alpha, const Matrix<T> &a, const Matrix<T> &b, T beta,
                   Matrix<T> &c, OutputTriangle tri) {
    const auto &g = c.grid();
    const auto h = g.handle();
    const auto &inner = oa == 'N' ? a.cols() : a.rows();
    const bool active = alpha != T{} && c.rows().size() && c.cols().size() && inner.size();
    if (!active && beta == T(1))
        return;
    using Key = std::pair<int, int>;
    std::set<Key> discard;
    ddla::vector<T> dummy(h);
    collective_try(g, [&] {
        if (active && c.on_device())
            dummy.resize(1);
        if (c.format() == Format::Dense) {
            for (int i = g.myrow(); i < c.rows().blocks(); i += g.nrows())
                for (int j = g.mycol(); j < c.cols().blocks(); j += g.ncols())
                    scale_output(c, i, j, tri, beta);
        } else
            c.for_each_local_tile([&](int i, int j) {
                if (beta == T{} &&
                    (c.structure() != Structure::General || tri.covers(c.rows(), c.cols(), i, j)))
                    discard.emplace(i, j);
                scale_output(c, i, j, tri, beta);
            });
    });
    std::optional<PanelGrid> routing;
    std::optional<PanelIndices> left_index, right_index;
    BatchKernel<T> host_kernel(h);
    if (active && !c.on_device()) {
        collective_try(g, [&] {
            left_index.emplace(a, oa, true);
            right_index.emplace(b, ob, false);
        });
        routing.emplace(g);
    }
    for (int k = 0; active && k < inner.blocks(); ++k) {
        const int width = a.format() != Format::AtomPair ? inner.fixed_size()
                          : b.format() != Format::AtomPair
                              ? (ob == 'N' ? b.rows() : b.cols()).fixed_size()
                              : inner.width(k);
        DevicePanel<T> lhs, rhs;
        Panel<T> host_left, host_right;
        if (routing) {
            host_left = operand_panel(*routing, a, *left_index, oa, true, k, width, c);
            host_right = operand_panel(*routing, b, *right_index, ob, false, k, width, c);
            collective_try(g, [&] {
                for (const auto &[i, t] : host_left)
                    lhs.tiles.emplace_back(i, t.ptr());
                for (const auto &[j, t] : host_right)
                    rhs.tiles.emplace_back(j, t.ptr());
            });
        }
#if DDLA_HAS_GPU
        else {
            lhs = device_panel(a, oa, true, k, width, c, dummy.data());
            rhs = device_panel(b, ob, false, k, width, c, dummy.data());
        }
#endif
        collective_try(g, [&] {
            struct Partial {
                int i, j;
                ddla::vector<T> values;
            };
            std::vector<Partial> partials;
            std::vector<Product<T>> jobs;
            for (const auto &[i, l] : lhs.tiles)
                for (const auto &[j, r] : rhs.tiles) {
                    if (!tri.touches(c.rows(), c.cols(), i, j))
                        continue;
                    const int m = c.physical_rows(i), n = c.physical_cols(j);
                    T *target = nullptr;
                    if (c.format() != Format::Dense) {
                        target = c.allocate_tile(i, j);
                        discard.erase({i, j});
                    }
                    if (!target || !tri.covers(c.rows(), c.cols(), i, j)) {
                        partials.push_back({i, j, ddla::vector<T>(h, std::size_t(m) * n)});
                        target = partials.back().values.data();
                        ddla::DDLA_CHECK(ddla::ddlaMemset(h, target, 0, std::size_t(m) * n * sizeof(T)));
                    }
                    jobs.push_back({m, n, width, l, r, target});
                }
#if DDLA_HAS_GPU
            if (c.on_device())
                run_device_batch(h, jobs, alpha);
            else
#endif
                host_kernel.accumulate(jobs, alpha);
            for (auto &p : partials) {
                const int ld = c.physical_cols(p.j);
                selected_spans(c, p.i, p.j, tri, [&](T *dst, int count, int row, int col) {
                    ddla::axpy(h, count, T(1), p.values.data() + std::size_t(row) * ld + col,
                               c.format() == Format::Dense ? ld : 1, dst, 1);
                });
            }
        });
    }
    collective_try(g, [&] {
        for (const auto &[i, j] : discard)
            MatrixAccess<T>::erase(c, i, j);
        if (c.format() != Format::Dense)
            c.for_each_local_tile([&](int i, int j) {
                T *tile = c.tile_data(i, j);
                const int m = c.rows().width(i), n = c.cols().width(j), ld = c.physical_cols(j);
                if (c.structure() == Structure::Hermitian && i == j)
                    ddla::herm_complete(h, c.uplo() == Uplo::Upper ? 'L' : 'U', m, tile, ld);
                if (n < ld)
                    for (int row = 0; row < m; ++row)
                        ddla::DDLA_CHECK(ddla::ddlaMemset(h, tile + std::size_t(row) * ld + n, 0,
                                                          (ld - n) * sizeof(T)));
                if (m < c.physical_rows(i))
                    ddla::DDLA_CHECK(
                        ddla::ddlaMemset(h, tile + std::size_t(m) * ld, 0,
                                         std::size_t(c.physical_rows(i) - m) * ld * sizeof(T)));
            });
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
    });
}
} // namespace gdla::detail
