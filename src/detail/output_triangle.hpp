#pragma once

#include <gdla/matrix.hpp>
#include <optional>

namespace gdla::detail {

// Selection uses scalar coordinates: a diagonal can cross rectangular tiles
// even when C is square. Structured matrices themselves have matching cuts.
class OutputTriangle {
public:
    explicit OutputTriangle(std::optional<Uplo> uplo) : uplo_(uplo) {}
    bool selected() const { return bool(uplo_); }
    char flag() const { return upper() ? 'U' : 'L'; }
    bool contains(int row, int col) const {
        return !selected() || (upper() ? row <= col : row >= col);
    }
    bool touches(const Axis& rows, const Axis& cols, int i, int j) const {
        return upper() ? contains(rows.offset(i), cols.offset(j+1)-1)
                       : contains(rows.offset(i+1)-1, cols.offset(j));
    }
    bool covers(const Axis& rows, const Axis& cols, int i, int j) const {
        return upper() ? contains(rows.offset(i+1)-1, cols.offset(j))
                       : contains(rows.offset(i), cols.offset(j+1)-1);
    }
private:
    bool upper() const { return uplo_ == Uplo::Upper; }
    std::optional<Uplo> uplo_;
};

template<class T>
void finish_sparse(Matrix<T>& out, const Matrix<T>* old, OutputTriangle triangle) {
    const auto& rows = out.rows();
    const auto& cols = out.cols();
    for (const auto& [key, source] : out.local_tiles()) {
        const int i = rows.ordinal(key.first), j = cols.ordinal(key.second);
        const int m = rows.width(i), n = cols.width(j);
        const int pm = out.physical_rows(i), pn = out.physical_cols(j);
        const bool hermitian_diagonal = out.structure() == Structure::Hermitian && i == j;
        const bool whole = triangle.covers(rows,cols,i,j);
        if (m == pm && n == pn && whole && !hermitian_diagonal) continue;
        auto& tile = MatrixAccess<T>::ensure(out,i,j);
        for (int r=0; r<m; ++r) {
            if (hermitian_diagonal) tile(r,r) = T(std::real(source(r,r)));
            if (!whole)
                for (int c=0; c<n; ++c)
                    if (!triangle.contains(rows.offset(i)+r, cols.offset(j)+c))
                        tile(r,c) = hermitian_diagonal ? conjugate_tile_value(source(c,r)) : T{};
            std::fill_n(tile.ptr() + std::size_t(r)*pn+n, pn-n, T{});
        }
        std::fill(tile.ptr()+std::size_t(m)*pn, tile.ptr()+std::size_t(pm)*pn, T{});
    }
    // GEMMT on general sparse C preserves even old blocks with no product
    // contribution. Copy just the unselected entries, independently of beta.
    if (!triangle.selected() || !old || old->format() == Format::Dense ||
        out.structure() != Structure::General) return;
    for (const auto& [key, source] : old->local_tiles()) {
        const int i = rows.ordinal(key.first), j = cols.ordinal(key.second);
        if (triangle.covers(rows,cols,i,j)) continue;
        auto& tile = MatrixAccess<T>::ensure(out,i,j);
        for (int r=0; r<rows.width(i); ++r)
            for (int c=0; c<cols.width(j); ++c)
                if (!triangle.contains(rows.offset(i)+r, cols.offset(j)+c))
                    tile(r,c) = source(r,c);
    }
}
} // namespace gdla::detail
