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

inline bool factor_entry(char region, int i, int j) {
    return region == 'A' || (region == 'L' ? i >= j : i <= j);
}

inline int factor_block_at(const Axis &axis, int index) {
    if (axis.fixed_size()) return index / axis.fixed_size();
    int low = 0, high = axis.blocks();
    while (high - low > 1) {
        int mid = low + (high - low) / 2;
        if (axis.offset(mid) <= index)
            low = mid;
        else
            high = mid;
    }
    return low;
}

template <class T>
std::size_t factor_dense_index(const Matrix<T> &a, int i, int j) {
    const int lr = ddla::indxg2l(i, a.rows().fixed_size(), a.grid().nrows());
    const int lc = ddla::indxg2l(j, a.cols().fixed_size(), a.grid().ncols());
    return lr + std::size_t(lc) * a.descriptor()[ddla::DDLA_LLD_];
}

// Redistribute a scalar window directly from each input owner to the final
// output owners. Window bounds apply to the total traffic across all ranks,
// including incoming packets, and keep MPI counts/displacements within int.
// Only physically present source tiles send values. Destination may already
// hold a general matrix whose opposite triangle is to be preserved.
template <class T>
void factor_redistribute(const Matrix<T> &src, Matrix<T> &dst, char region) {
    const auto &grid = src.grid();
    const int m = src.rows().size(), n = src.cols().size();
    const int peers = grid.size();
    struct Entry {
        int i, j;
        T value;
    };
    static_assert(std::is_trivially_copyable_v<Entry>, "MPI scalar record");
    constexpr int window = 192;
    std::vector<std::vector<Entry>> mail;
    std::vector<Entry> send, recv;
    std::vector<int> sc, rc, sd, rd;
    collective_try(grid, [&] {
        mail.resize(peers);
        sc.resize(peers);
        rc.resize(peers);
        sd.resize(peers);
        rd.resize(peers);
    });
    for (int top = 0; top < m;) {
        const int bottom = top + std::min(window, m - top);
        for (int left = 0; left < n;) {
            const int right = left + std::min(window, n - left);
            if ((region == 'L' && bottom <= left) || (region == 'U' && right <= top)) {
                left = right;
                continue;
            }
            collective_try(grid, [&] {
                for (auto &part : mail)
                    part.clear();
                int si = factor_block_at(src.rows(), top), di = factor_block_at(dst.rows(), top);
                for (int i0 = top; i0 < bottom;) {
                    const int i1 = std::min({bottom, src.rows().offset(si + 1), dst.rows().offset(di + 1)});
                    int sj = factor_block_at(src.cols(), left), dj = factor_block_at(dst.cols(), left);
                    for (int j0 = left; j0 < right;) {
                        const int j1 =
                            std::min({right, src.cols().offset(sj + 1), dst.cols().offset(dj + 1)});
                        const bool mirror = !src.stored_side(si, sj);
                        const int bi = mirror ? sj : si, bj = mirror ? si : sj;
                        if ((!mirror || src.structure() == Structure::Hermitian) && src.has_local(bi, bj) &&
                            dst.stored_side(di, dj)) {
                            const auto *tile =
                                src.format() == Format::Dense
                                    ? nullptr
                                    : &src.local_tiles().at({src.rows().id(bi), src.cols().id(bj)});
                            auto &packet = mail[dst.owner(di, dj)];
                            for (int i = i0; i < i1; ++i)
                                for (int j = j0; j < j1; ++j) {
                                    if (!factor_entry(region, i, j)) continue;
                                    T x;
                                    if (tile) {
                                        const int r = (mirror ? j : i) - src.rows().offset(bi);
                                        const int c = (mirror ? i : j) - src.cols().offset(bj);
                                        x = (*tile)(r, c);
                                        if (mirror) x = conjugate_tile_value(x);
                                    } else
                                        x = src.local_dense()[factor_dense_index(src, i, j)];
                                    packet.push_back({i, j, x});
                                }
                        }
                        j0 = j1;
                        if (j1 == src.cols().offset(sj + 1)) ++sj;
                        if (j1 == dst.cols().offset(dj + 1)) ++dj;
                    }
                    i0 = i1;
                    if (i1 == src.rows().offset(si + 1)) ++si;
                    if (i1 == dst.rows().offset(di + 1)) ++di;
                }
                send.clear();
                for (int p = 0; p < peers; ++p) {
                    sc[p] = static_cast<int>(mail[p].size() * sizeof(Entry));
                    sd[p] = static_cast<int>(send.size() * sizeof(Entry));
                    send.insert(send.end(), mail[p].begin(), mail[p].end());
                }
            });
            MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, grid.comm());
            collective_try(grid, [&] {
                int bytes = 0;
                for (int p = 0; p < peers; ++p) {
                    rd[p] = bytes;
                    bytes += rc[p];
                }
                recv.resize(static_cast<std::size_t>(bytes) / sizeof(Entry));
            });
            MPI_Alltoallv(send.data(), sc.data(), sd.data(), MPI_BYTE, recv.data(), rc.data(), rd.data(),
                          MPI_BYTE, grid.comm());
            collective_try(grid, [&] {
                for (const auto &e : recv) {
                    if (dst.format() == Format::Dense) {
                        dst.local_dense()[factor_dense_index(dst, e.i, e.j)] = e.value;
                    } else {
                        const int i = factor_block_at(dst.rows(), e.i), j = factor_block_at(dst.cols(), e.j);
                        if (e.value == T{} && !dst.has_local(i, j)) continue;
                        auto &tile = MatrixAccess<T>::ensure(dst, i, j);
                        tile(e.i - dst.rows().offset(i), e.j - dst.cols().offset(j)) = e.value;
                    }
                }
            });
            left = right;
        }
        top = bottom;
    }
}

template <class T>
bool direct_factor_layout(const Matrix<T> &a) {
    return a.format() == Format::Dense && a.rows().fixed_size() == a.cols().fixed_size();
}

template <class T>
int factor_block_width(const Matrix<T> &a) {
    if (direct_factor_layout(a)) return a.rows().fixed_size();
    // Keep both grid axes occupied even for small irregular matrices.
    const int across_rows = std::max(1, a.rows().size() / a.grid().nrows());
    const int across_cols = std::max(1, a.cols().size() / a.grid().ncols());
    return std::min({64, across_rows, across_cols});
}

template <class T>
Matrix<T> factor_dense_copy(const Matrix<T> &src, int block, char region) {
    auto out = factor_storage(src.grid(), [&] {
        return Matrix<T>(src.grid(), Format::Dense, Axis::fixed(src.rows().size(), block),
                         Axis::fixed(src.cols().size(), block));
    });
    factor_redistribute(src, out, region);
    return out;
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

template <class T>
int factor_dense_potrf(char uplo, Matrix<T> &a) {
    if (a.rows().size() == 0) {
        if (a.structure() != Structure::General) {
            a = factor_storage(a.grid(), [&] {
                return Matrix<T>(a.grid(), a.format(), a.rows(), a.cols(), Structure::Triangular,
                                 uplo == 'L' ? Uplo::Lower : Uplo::Upper);
            });
        }
        return 0;
    }
    const bool direct = direct_factor_layout(a);
    auto work = direct ? factor_storage(a.grid(), [&] { return a; })
                       : factor_dense_copy(a, factor_block_width(a), uplo);
    const int info = call_dense_factor<T>(work, nullptr, [&](T *out, const T *, int &status) {
        ddla::ppotrf(a.grid().handle(), uplo, a.rows().size(), out, 1, 1, work.descriptor(), status);
    });
    if (info) return info;
    if (direct) {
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
    } else {
        auto result = factor_storage(a.grid(), [&] {
            if (a.structure() == Structure::General) return Matrix<T>(a);
            return Matrix<T>(a.grid(), a.format(), a.rows(), a.cols(), Structure::Triangular,
                             uplo == 'L' ? Uplo::Lower : Uplo::Upper);
        });
        factor_redistribute(work, result, uplo);
        a = std::move(result);
    }
    return 0;
}

template <class T>
int factor_dense_lu(Matrix<T> &a) {
    if (a.rows().size() == 0 || a.cols().size() == 0) return 0;
    const bool direct = direct_factor_layout(a);
    auto work = direct ? factor_storage(a.grid(), [&] { return a; })
                       : factor_dense_copy(a, factor_block_width(a), 'A');
    const int info = call_dense_factor<T>(work, nullptr, [&](T *out, const T *, int &status) {
        ddla::pgetrf_nopiv(a.grid().handle(), a.rows().size(), a.cols().size(), out, work.descriptor(),
                           status);
    });
    if (info) return info;
    if (direct)
        a = std::move(work);
    else {
        auto result =
            factor_storage(a.grid(), [&] { return Matrix<T>(a.grid(), a.format(), a.rows(), a.cols()); });
        factor_redistribute(work, result, 'A');
        a = std::move(result);
    }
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

template <class T>
int factor_dense_potrs(char side, char uplo, char trans, const Matrix<T> &a, Matrix<T> &b) {
    const int nrhs = side == 'L' ? b.cols().size() : b.rows().size();
    if (a.rows().size() == 0 || nrhs == 0) return 0;
    const int block = factor_block_width(a);
    std::optional<Matrix<T>> adapted;
    if (!direct_factor_layout(a)) adapted.emplace(factor_dense_copy(a, block, uplo));
    const auto &factor = adapted ? *adapted : a;
    if (const int missing = factor_zero_diagonal(factor)) return missing;
    const bool direct = b.format() == Format::Dense && b.rows().fixed_size() == block &&
                        (side == 'L' || b.cols().fixed_size() == block);
    auto work = direct ? factor_storage(b.grid(), [&] { return b; }) : factor_dense_copy(b, block, 'A');
    const int info = call_dense_factor<T>(work, &factor, [&](T *out, const T *fac, int &) {
        ddla::ppotrs(a.grid().handle(), side, uplo, trans, a.rows().size(), nrhs, fac, factor.descriptor(),
                     out, work.descriptor());
    });
    if (info) return info;
    if (direct)
        b = std::move(work);
    else {
        auto result =
            factor_storage(b.grid(), [&] { return Matrix<T>(b.grid(), b.format(), b.rows(), b.cols()); });
        factor_redistribute(work, result, 'A');
        b = std::move(result);
    }
    return 0;
}

} // namespace gdla::detail
