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
    int info = 0;
#if DDLA_HAS_GPU
    if (output.on_device()) {
        dense_gpu_phase(handle, [&] {
            op(output.dense_data(), factor ? factor->dense_data() : nullptr, info);
        });
    } else if (ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU) {
        auto &out = output.local_dense();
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
        auto &out = output.local_dense();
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
    const auto &g = a.grid();
    const int block = a.rows().fixed_size(), ld = a.descriptor()[ddla::DDLA_LLD_];
    const int nr = ddla::num_loc(a.rows().size(), block, g.myrow(), 0, g.nrows());
    const int nc = ddla::num_loc(a.cols().size(), block, g.mycol(), 0, g.ncols());
    if (a.on_device()) {
        const auto h = g.handle();
        T *dst_base = a.dense_data();
        const T *src_base = work.dense_data();
        const std::size_t pitch = std::size_t(ld) * sizeof(T);
        collective_try(g, [&] {
            for (int c0 = 0; c0 < nc; c0 += block) {
                const int cw = std::min(block, nc - c0);
                const int gc = (c0 / block) * g.ncols() + g.mycol();
                const bool has_diag = gc >= g.myrow() && (gc - g.myrow()) % g.nrows() == 0;
                const int diag_r0 = has_diag ? ((gc - g.myrow()) / g.nrows()) * block : 0;
                if (uplo == 'L') {
                    if (has_diag && diag_r0 < nr) {
                        const int r_end = std::min(nr, diag_r0 + block);
                        for (int dc = 0; dc < cw; ++dc) {
                            const int r_start = diag_r0 + dc;
                            if (r_start < r_end) {
                                const std::size_t off = r_start + std::size_t(c0 + dc) * ld;
                                ddla::DDLA_CHECK(ddla::ddlaMemcpy(
                                    h, dst_base + off, src_base + off,
                                    std::size_t(r_end - r_start) * sizeof(T)));
                            }
                        }
                    }
                    const int rb_after = gc < g.myrow() ? 0 : (gc - g.myrow()) / g.nrows() + 1;
                    const int r_after = rb_after * block;
                    if (r_after < nr) {
                        const std::size_t off = r_after + std::size_t(c0) * ld;
                        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(
                            h, dst_base + off, pitch, src_base + off, pitch,
                            std::size_t(nr - r_after) * sizeof(T), cw));
                    }
                } else {
                    const int rb_before =
                        gc <= g.myrow() ? 0 : (gc - g.myrow() + g.nrows() - 1) / g.nrows();
                    const int r_before = std::min(nr, rb_before * block);
                    if (r_before > 0) {
                        const std::size_t off = std::size_t(c0) * ld;
                        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(
                            h, dst_base + off, pitch, src_base + off, pitch,
                            std::size_t(r_before) * sizeof(T), cw));
                    }
                    if (has_diag && diag_r0 < nr) {
                        const int max_len = nr - diag_r0;
                        for (int dc = 0; dc < cw; ++dc) {
                            const int len = std::min(max_len, dc + 1);
                            if (len > 0) {
                                const std::size_t off = diag_r0 + std::size_t(c0 + dc) * ld;
                                ddla::DDLA_CHECK(ddla::ddlaMemcpy(
                                    h, dst_base + off, src_base + off,
                                    std::size_t(len) * sizeof(T)));
                            }
                        }
                    }
                }
            }
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
        });
        return 0;
    }
    for (int c = 0; c < nc; ++c) {
        const int j = ddla::indxl2g(c, block, g.mycol(), 0, g.ncols());
        for (int r = 0; r < nr; ++r) {
            const int i = ddla::indxl2g(r, block, g.myrow(), 0, g.nrows());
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
    const std::size_t stride = std::size_t(factor.descriptor()[ddla::DDLA_LLD_]) + 1;
    if (factor.on_device()) {
        std::vector<std::pair<int, int>> owned;
        std::size_t total = 0;
        for (int i = 0; i < n;) {
            const int width = std::min(block, n - i);
            const int ordinal = i / block;
            if (ordinal % grid.nrows() == grid.myrow() && ordinal % grid.ncols() == grid.mycol()) {
                owned.emplace_back(i, width);
                total += static_cast<std::size_t>(width);
            }
            i += width;
        }
        std::vector<T> diag;
        collective_try(grid, [&] {
            diag.resize(total);
            std::size_t off = 0;
            for (const auto &[i, width] : owned) {
                const auto pos = factor_dense_index(factor, i, i);
                ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(
                    grid.handle(), diag.data() + off, sizeof(T),
                    factor.dense_data() + pos, stride * sizeof(T),
                    sizeof(T), width));
                off += static_cast<std::size_t>(width);
            }
            if (!owned.empty())
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(grid.handle()));
        });
        std::size_t off = 0;
        for (const auto &[i, width] : owned) {
            for (int k = 0; k < width; ++k) {
                if (diag[off + k] == T{}) {
                    first = i + k;
                    break;
                }
            }
            if (first != n) break;
            off += static_cast<std::size_t>(width);
        }
    } else {
        for (int i = 0; i < n;) {
            const int width = std::min(block, n - i);
            const int ordinal = i / block;
            if (ordinal % grid.nrows() == grid.myrow() && ordinal % grid.ncols() == grid.mycol()) {
                auto pos = factor_dense_index(factor, i, i);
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
