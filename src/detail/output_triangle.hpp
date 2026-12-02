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

// Local factor kernels may write boundary padding. Restore its zeros.
template<class T>
void zero_sparse_padding(Matrix<T>& out) {
    const auto& rows = out.rows();
    const auto& cols = out.cols();
    for (const auto& item : out.local_tiles()) {
        const int i = rows.ordinal(item.first.first), j = cols.ordinal(item.first.second);
        const int m = rows.width(i), n = cols.width(j);
        const int pm = out.physical_rows(i), pn = out.physical_cols(j);
        if (m == pm && n == pn) continue;
        T* tile = out.tile_data(i, j);
        for (int r = 0; r < m; ++r)
            std::fill_n(tile + std::size_t(r) * pn + n, pn - n, T{});
        std::fill(tile + std::size_t(m) * pn, tile + std::size_t(pm) * pn, T{});
    }
}
} // namespace gdla::detail
