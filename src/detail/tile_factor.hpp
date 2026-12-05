#pragma once

#include "dense_factor.hpp"
#include "output_triangle.hpp"
#include "panels.hpp"
#include "tile_factor_kernels.hpp"
#include <optional>
#include <set>

namespace gdla::detail {

// Index physically stored tiles on this rank. Numerical updates insert fill in
// both indices, so the next pivot sees the updated distributed sparse pattern.
class FactorPattern {
    using Lines = std::map<int,std::set<int>>;
    Lines rows_in_col_, cols_in_row_;
public:
    template<class T>
    explicit FactorPattern(const Matrix<T>& a) {
        for (const auto& item : a.local_tiles())
            insert(a.rows().ordinal(item.first.first), a.cols().ordinal(item.first.second));
    }

    void insert(int i, int j) {
        if (rows_in_col_[j].insert(i).second) cols_in_row_[i].insert(j);
    }

    class Range {
    public:
        Range(const Lines& lines, int first, int last) : lines_(lines), first_(first), last_(last) {}
        template<class F>
        void visit(int k, int, bool dense, F f) const {
            if (dense) {
                for (int i = first_; i < last_; ++i) f(i);
                return;
            }
            const auto it = lines_.find(k);
            if (it == lines_.end()) return;
            const auto& line = it->second;
            for (auto p = line.lower_bound(first_); p != line.end() && *p < last_; ++p) f(*p);
        }
    private:
        const Lines& lines_;
        int first_, last_;
    };

    Range range(bool by_column, int first, int last) const {
        return Range(by_column ? rows_in_col_ : cols_in_row_, first, last);
    }
};

template<class T>
Matrix<T> factor_work(const Matrix<T>& a, Structure structure) {
    if (a.storage() == Storage::Tiled && structure == a.structure()) return Matrix<T>(a);
    Matrix<T> out(a.grid(), Storage::Tiled, a.partition(), a.rows(), a.cols(), structure, a.uplo());
    if (a.format() == Format::Dense) {
        for (int i = a.grid().myrow(); i < a.rows().blocks(); i += a.grid().nrows())
            for (int j = a.grid().mycol(); j < a.cols().blocks(); j += a.grid().ncols())
                out.set_tile(i,j,a.local_tile(i,j));
    } else {
        for (const auto& item : a.local_tiles()) {
            const int i = a.rows().ordinal(item.first.first), j = a.cols().ordinal(item.first.second);
            out.set_tile(i,j,item.second);
        }
    }
    return out;
}

// Broadcast just the current square diagonal block. For a rectangular final LU
// tile the local factorization also covers the extra rows or columns before
// extracting the square triangular factors required by its neighbors.
template<class T, class Producer>
int factor_pivot(const Matrix<T>& a, int k, int d, std::vector<T>& diag, Producer produce) {
    const int root = a.owner(k,k);
    int info = 0;
    collective_try(a.grid(), [&] {
        diag.resize(std::size_t(d) * d);
        if (root != a.grid().rank()) return;
        if (!a.has_local(k,k)) { info = 1; return; }
        info = produce();
        if (!info) {
            auto tile = a.local_tile(k,k);
            pack_factor_tile(tile, d, d, diag);
        }
    });
    MPI_Bcast(&info, 1, MPI_INT, root, a.grid().comm());
    if (info) return a.rows().offset(k) + info;
    auto* bytes = reinterpret_cast<unsigned char*>(diag.data());
    const auto size = diag.size() * sizeof(T);
    for (std::size_t start = 0; start < size;) {
        const int n = static_cast<int>(std::min<std::size_t>(INT_MAX, size - start));
        MPI_Bcast(bytes+start, n, MPI_BYTE, root, a.grid().comm());
        start += n;
    }
    return 0;
}

template<class T>
void factor_panel_solve(Matrix<T>& a, int k, bool column, const FactorPattern::Range& indices,
                        TileFactorKernels<T>& kernels, char uplo, char trans, char diag) {
    indices.visit(k, 0, false, [&](int outer) {
        const int i = column ? outer : k, j = column ? k : outer;
        auto& tile = MatrixAccess<T>::ensure(a,i,j);
        kernels.solve(tile, a.rows().width(i), a.cols().width(j),
                      column ? 'R' : 'L', uplo, trans, diag);
    });
}

template<class T>
void factor_update(const PanelGrid& routing, BatchKernel<T>& kernel, int k, int d,
                   const Matrix<T>& a, char op_a, const FactorPattern::Range& ai,
                   const Matrix<T>& b, char op_b, const FactorPattern::Range& bi,
                   Matrix<T>& c, FactorPattern& cp, char update_side) {
    auto l = operand_panel(routing, a, ai, op_a, true, k, d, c);
    auto r = operand_panel(routing, b, bi, op_b, false, k, d, c);
    collective_try(c.grid(), [&] {
        std::vector<Product<T>> jobs;
        for (auto& [i, left] : l) {
            for (auto& [j, right] : r) {
                if ((update_side == 'L' && i < j) || (update_side == 'U' && i > j)) continue;
                auto& out = MatrixAccess<T>::ensure(c,i,j);
                cp.insert(i,j);
                jobs.push_back({c.physical_rows(i),c.physical_cols(j),d,left.ptr(),right.ptr(),out.ptr()});
            }
        }
        kernel.accumulate(jobs,T(-1));
    });
}

template<class T>
void finish_factor_diagonal(const Matrix<T>& original, Matrix<T>& work, int k, char uplo) {
    if (!work.has_local(k,k)) return;
    const int n = work.rows().width(k);
    auto& tile = MatrixAccess<T>::ensure(work,k,k);
    typename Matrix<T>::Tile saved;
    if (original.structure() == Structure::General) saved = original.local_tile(k,k);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (uplo == 'L' ? i < j : i > j)
                tile(i,j) = saved.empty() ? T{} : saved(i,j);
}

template<class T>
int tile_factor(Matrix<T>& a, char uplo, bool lu) {
    const bool lower = uplo == 'L';
    std::optional<Matrix<T>> result;
    std::optional<FactorPattern> pattern;
    collective_try(a.grid(), [&] {
        auto structure = a.structure() == Structure::Hermitian ? Structure::Triangular : a.structure();
        result.emplace(factor_work(a, structure));
        pattern.emplace(*result);
    });
    auto& work = *result;
    auto& index = *pattern;
    const int nr = a.rows().blocks(), nc = a.cols().blocks();
    PanelGrid routing(a.grid());
    TileFactorKernels<T> kernels(a.grid().handle());
    BatchKernel<T> batch(a.grid().handle());
    std::vector<T> diagonal;
    for (int k = 0; k < std::min(nr,nc); ++k) {
        const int m = a.rows().width(k), n = a.cols().width(k), d = std::min(m,n);
        int info = factor_pivot(work,k,d,diagonal,[&] {
            auto& tile = MatrixAccess<T>::ensure(work,k,k);
            return kernels.factor(tile,m,n,uplo,lu);
        });
        if (info) return info;
        const auto column = index.range(true,k+1,nr), row = index.range(false,k+1,nc);
        collective_try(a.grid(), [&] {
            kernels.set_diagonal(diagonal);
            if (lu || lower)
                factor_panel_solve(work,k,true,column,kernels,lu ? 'U' : 'L',lu ? 'N' : 'C','N');
            if (lu || !lower)
                factor_panel_solve(work,k,false,row,kernels,lu ? 'L' : 'U',lu ? 'N' : 'C',lu ? 'U' : 'N');
            // GEMM updates the whole physical diagonal tile; LAPACK may also
            // use the unused triangle as scratch. Restore its public semantics.
            if (!lu) finish_factor_diagonal(a,work,k,uplo);
        });
        if (k+1 < nr && k+1 < nc)
            factor_update(routing,batch,k,d,
                          work,lu || lower ? 'N' : 'C',lu || lower ? column : row,
                          work,lu || !lower ? 'N' : 'C',lu || !lower ? row : column,
                          work,index,lu ? 'A' : uplo);
    }
    if (work.format() == Format::Tiled) zero_sparse_padding(work);
    if (a.storage() == Storage::Dense) {
        for (const auto& item : work.local_tiles())
            a.set_tile_by_id(item.first.first, item.first.second, item.second);
    } else {
        factor_publish(a, work);
    }
    return 0;
}

template<class T>
int tile_cholesky_solve(const Matrix<T>& a, Matrix<T>& b, char uplo) {
    std::optional<Matrix<T>> result;
    std::optional<FactorPattern> factor_index, rhs_index;
    collective_try(a.grid(), [&] {
        result.emplace(factor_work(b,Structure::General));
        factor_index.emplace(a);
        rhs_index.emplace(*result);
    });
    auto& rhs = *result;
    PanelGrid routing(a.grid());
    TileFactorKernels<T> kernels(a.grid().handle());
    BatchKernel<T> batch(a.grid().handle());
    std::vector<T> diag;
    const int count = a.rows().blocks();
    for (bool forward : {true,false}) {
        const char op = forward == (uplo == 'L') ? 'N' : 'C';
        for (int step = 0; step < count; ++step) {
            const int k = forward ? step : count-1-step;
            const int d = a.rows().width(k);
            int info = factor_pivot(a,k,d,diag,[&] {
                const auto tile = a.local_tile(k,k);
                for (int i = 0; i < d; ++i)
                    if (tile(i,i) == T{}) return i+1;
                return 0;
            });
            if (info) return info;
            const auto row = rhs_index->range(false,0,b.cols().blocks());
            collective_try(a.grid(), [&] {
                kernels.set_diagonal(diag);
                factor_panel_solve(rhs,k,false,row,kernels,uplo,op,'N');
            });
            if (step+1 < count) {
                const auto column = factor_index->range(op=='N',forward ? k+1 : 0,forward ? count : k);
                factor_update(routing,batch,k,d,a,op,column,rhs,'N',row,rhs,*rhs_index,'A');
            }
        }
    }
    if (b.format() == Format::Dense) {
        // All dense tiles were present during preparation. This copy-back
        // performs no allocation and makes the successful solve visible.
        for (const auto& item : rhs.local_tiles())
            b.set_tile_by_id(item.first.first,item.first.second,item.second);
    } else {
        if (rhs.format() == Format::Tiled) zero_sparse_padding(rhs);
        factor_publish(b, rhs);
    }
    return 0;
}

} // namespace gdla::detail
