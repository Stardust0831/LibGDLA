#pragma once

#include "kernels.hpp"
#include "panels.hpp"
#include <optional>

namespace gdla::detail {

template <class Make>
auto factor_storage(const Grid &grid, Make make) -> decltype(make()) {
    std::optional<decltype(make())> value;
    collective_try(grid, [&] { value.emplace(make()); });
    return std::move(*value);
}

// Publish a successful result into dst's existing storage, so the dense buffer
// and retained sparse tiles keep their addresses. Fill-in is allocated and
// agreed before any value changes. Tiles missing from src are released. src
// has dst's axes and format on dst's handle, possibly as a host workspace.
template <class T>
void factor_publish(Matrix<T> &dst, Matrix<T> &src) {
    using Access = MatrixAccess<T>;
    const auto &grid = dst.grid();
    if (!dst.on_device()) {
        collective_try(grid, [&] {
            if (dst.format() == Format::Dense)
                std::copy(src.local_dense().begin(), src.local_dense().end(), dst.local_dense().begin());
            else
                Access::publish_host_tiles(dst, src);
            Access::set_structure(dst, src.structure(), src.uplo());
        });
        return;
    }
    const auto h = grid.handle();
    std::vector<std::pair<int, int>> created, stale;
    try {
        collective_try(grid, [&] {
            if (dst.format() == Format::Dense)
                return;
            dst.for_each_local_tile([&](int i, int j) {
                if (!src.has_local(i, j))
                    stale.emplace_back(i, j);
            });
            src.for_each_local_tile([&](int i, int j) {
                if (!dst.has_local(i, j)) {
                    dst.allocate_tile(i, j);
                    created.emplace_back(i, j);
                }
            });
        });
    } catch (...) {
        for (const auto &[i, j] : created)
            Access::erase(dst, i, j);
        throw;
    }
    collective_try(grid, [&] {
        if (dst.format() == Format::Dense) {
            ddla::DDLA_CHECK(
                ddla::ddlaMemcpy(h, dst.dense_data(), src.dense_data(), dst.dense_size() * sizeof(T)));
        } else {
            src.for_each_local_tile([&](int i, int j) {
                const auto count = std::size_t(src.physical_rows(i)) * src.physical_cols(j);
                ddla::DDLA_CHECK(
                    ddla::ddlaMemcpy(h, dst.tile_data(i, j), src.tile_data(i, j), count * sizeof(T)));
            });
            for (const auto &[i, j] : stale)
                Access::erase(dst, i, j);
        }
        Access::set_structure(dst, src.structure(), src.uplo());
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
    });
}

inline bool factor_entry(char region, int i, int j) {
    return region == 'A' || (region == 'L' ? i >= j : i <= j);
}

template <class T>
std::size_t factor_dense_index(const Matrix<T> &a, int i, int j) {
    const int lr = ddla::indxg2l(i, a.rows().fixed_size(), a.grid().nrows());
    const int lc = ddla::indxg2l(j, a.cols().fixed_size(), a.grid().ncols());
    return lr + std::size_t(lc) * a.descriptor()[ddla::DDLA_LLD_];
}

// Run a LibDDLA operation on an independently owned result. Only the factor
// for POTRS is read-only. Other routines use the mutable buffer in place.
template <class T, class Operation>
int call_dense_factor(Matrix<T> &output, const Matrix<T> *factor, Operation op) {
    const auto &grid = output.grid();
    auto handle = grid.handle();
    auto &out = output.local_dense();
    int info = 0;
#if DDLA_HAS_GPU
    if (ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU) {
        ddla::vector<T> device_out(handle), device_factor(handle);
        dense_gpu_phase(handle, [&] {
            device_out.resize(out.size());
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, device_out.data(), out.data(), out.size() * sizeof(T)));
            if (factor) {
                const auto &input = factor->local_dense();
                device_factor.resize(input.size());
                ddla::DDLA_CHECK(
                    ddla::ddlaMemcpy(handle, device_factor.data(), input.data(), input.size() * sizeof(T)));
            }
        });
        dense_gpu_phase(handle, [&] {
            op(device_out.data(), device_factor.data(), info);
            if (!info)
                ddla::DDLA_CHECK(
                    ddla::ddlaMemcpy(handle, out.data(), device_out.data(), out.size() * sizeof(T)));
        });
    } else
#endif
    {
        collective_try(grid, [&] { op(out.data(), factor ? factor->local_dense().data() : nullptr, info); });
    }
    MPI_Allreduce(MPI_IN_PLACE, &info, 1, MPI_INT, MPI_MAX, grid.comm());
    return info;
}

// Dense factorizations need equal row and column block sizes, checked by the
// caller. LibDDLA works on a copy, so a numerical failure leaves A intact.
template <class T>
int factor_dense_potrf(char uplo, Matrix<T> &a) {
    if (a.rows().size() == 0) return 0;
    auto work = factor_storage(a.grid(), [&] { return a; });
    const int info = call_dense_factor<T>(work, nullptr, [&](T *out, const T *, int &status) {
        ddla::ppotrf(a.grid().handle(), uplo, a.rows().size(), out, 1, 1, work.descriptor(), status);
    });
    if (info) return info;
    // HIP POTRF may clobber the unused half. Publish only the requested
    // entries; preserve the user's opposite half and local LLD padding.
    const int block = a.rows().fixed_size(), ld = a.descriptor()[ddla::DDLA_LLD_];
    const int nr = ddla::num_loc(a.rows().size(), block, a.grid().myrow(), 0, a.grid().nrows());
    const int nc = ddla::num_loc(a.cols().size(), block, a.grid().mycol(), 0, a.grid().ncols());
    for (int c = 0; c < nc; ++c) {
        const int j = ddla::indxl2g(c, block, a.grid().mycol(), 0, a.grid().ncols());
        for (int r = 0; r < nr; ++r) {
            const int i = ddla::indxl2g(r, block, a.grid().myrow(), 0, a.grid().nrows());
            if (factor_entry(uplo, i, j))
                a.local_dense()[r + std::size_t(c) * ld] = work.local_dense()[r + std::size_t(c) * ld];
        }
    }
    return 0;
}

template <class T>
int factor_dense_lu(Matrix<T> &a) {
    if (a.rows().size() == 0 || a.cols().size() == 0) return 0;
    auto work = factor_storage(a.grid(), [&] { return a; });
    const int info = call_dense_factor<T>(work, nullptr, [&](T *out, const T *, int &status) {
        ddla::pgetrf_nopiv(a.grid().handle(), a.rows().size(), a.cols().size(), out, work.descriptor(),
                           status);
    });
    if (info) return info;
    factor_publish(a, work);
    return 0;
}

// LibDDLA POTRS assumes valid Cholesky factors and exposes no INFO argument.
// Report a missing or zero diagonal just as the sparse solve does.
template <class T>
int factor_zero_diagonal(const Matrix<T> &factor) {
    const auto &grid = factor.grid();
    const int n = factor.rows().size(), block = factor.rows().fixed_size();
    int first = n;
    for (int i = 0; i < n;) {
        const int width = std::min(block, n - i);
        const int ordinal = i / block;
        if (ordinal % grid.nrows() == grid.myrow() && ordinal % grid.ncols() == grid.mycol()) {
            auto pos = factor_dense_index(factor, i, i);
            const std::size_t stride = std::size_t(factor.descriptor()[ddla::DDLA_LLD_]) + 1;
            for (int k = 0; k < width; ++k, pos += stride) {
                if (factor.local_dense()[pos] == T{}) {
                    first = i + k;
                    break;
                }
            }
            if (first != n) break;
        }
        i += width;
    }
    MPI_Allreduce(MPI_IN_PLACE, &first, 1, MPI_INT, MPI_MIN, grid.comm());
    return first == n ? 0 : first + 1;
}

// B's row blocks match the factor's, checked by the caller.
template <class T>
int factor_dense_potrs(char uplo, const Matrix<T> &a, Matrix<T> &b) {
    if (a.rows().size() == 0 || b.cols().size() == 0) return 0;
    if (const int missing = factor_zero_diagonal(a)) return missing;
    auto work = factor_storage(b.grid(), [&] { return b; });
    const int info = call_dense_factor<T>(work, &a, [&](T *out, const T *factor, int &) {
        ddla::ppotrs(a.grid().handle(), 'L', uplo, 'N', a.rows().size(), b.cols().size(), factor,
                     a.descriptor(), out, work.descriptor());
    });
    if (info) return info;
    factor_publish(b, work);
    return 0;
}

} // namespace gdla::detail
