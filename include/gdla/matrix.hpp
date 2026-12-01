#pragma once

#include <ddla/ddla_desc.h>
#include <RI/global/Tensor.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <valarray>
#include <vector>

namespace gdla {

enum class Format { Dense, Tiled, AtomPair };
enum class Structure { General, Triangular, Hermitian };
enum class Uplo { Upper, Lower };

// Borrow a configured LibDDLA handle. The caller owns its lifetime and must
// keep its grid fixed while any associated Grid or Matrix is in use.
class Grid {
public:
    explicit Grid(ddla::DdlaHandle_t handle) : handle_(handle) {
        if (!handle)
            throw std::invalid_argument("Grid requires a configured LibDDLA handle");
        ddla::ddlaGetGridDims(handle_, nrows_, ncols_);
        ddla::ddlaGetGridCoords(handle_, myrow_, mycol_);
        if (nrows_ <= 0 || ncols_ <= 0 || myrow_ < 0 || myrow_ >= nrows_ ||
            mycol_ < 0 || mycol_ >= ncols_ || comm() == MPI_COMM_NULL)
            throw std::invalid_argument("Invalid LibDDLA process grid");
    }

    ddla::DdlaHandle_t handle() const { return handle_; }
    MPI_Comm comm() const { return ddla::ddlaGetCommunicator(handle_); }
    int rank() const { return ddla::ddlaGetRank(handle_); }
    int size() const { return ddla::ddlaGetSize(handle_); }
    int nrows() const { return nrows_; }
    int ncols() const { return ncols_; }
    int myrow() const { return myrow_; }
    int mycol() const { return mycol_; }
    int rank_at(int row, int col) const {
        if (row < 0 || row >= nrows_ || col < 0 || col >= ncols_)
            throw std::out_of_range("Process coordinates outside the grid");
        return ddla::ddlaRcToRank(handle_, row, col);
    }

private:
    ddla::DdlaHandle_t handle_;
    int nrows_, ncols_, myrow_, mycol_;
};

// Logical partition and optional physical atom IDs in ownership order.
// A regular partition retains its nominal block width even if its only
// block is partial, or the logical extent is zero.
class Axis {
public:
    static Axis fixed(int extent, int block, std::vector<int> ids = {}) {
        if (extent < 0 || block <= 0)
            throw std::invalid_argument("Invalid fixed axis extent or block size");
        const int count = extent / block + (extent % block != 0);
        std::vector<int> widths(count, block);
        if (extent % block != 0)
            widths.back() = extent % block;
        return Axis(std::move(widths), std::move(ids), block);
    }

    static Axis atom(std::vector<int> widths, std::vector<int> ids = {}) {
        int regular = widths.empty() ? 1 : widths.front();
        if (!widths.empty() && (widths.back() > regular ||
            !std::all_of(widths.begin(), widths.end() - 1,
                         [regular](int n){ return n == regular; })))
            regular = 0;
        return Axis(std::move(widths), std::move(ids), regular);
    }

    int size() const { return offsets_.back(); }
    int blocks() const { return static_cast<int>(ids_.size()); }
    int fixed_size() const { return fixed_; }
    int offset(int block) const { return offsets_.at(block); }
    int width(int block) const {
        const int begin = offsets_.at(block);
        return offsets_.at(static_cast<std::size_t>(block) + 1) - begin;
    }
    int id(int block) const { return ids_.at(block); }
    int ordinal(int id) const { return ordinals_.at(id); }
    bool aligned(const Axis& other) const { return offsets_ == other.offsets_; }
    bool same_blocks(const Axis& other) const { return aligned(other) && ids_ == other.ids_; }
    bool operator==(const Axis& other) const {
        return fixed_ == other.fixed_ && same_blocks(other);
    }
    bool operator!=(const Axis& other) const { return !(*this == other); }

private:
    Axis(std::vector<int> widths, std::vector<int> ids, int fixed)
        : fixed_(fixed), ids_(std::move(ids)) {
        if (widths.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("Axis exceeds the supported block count");
        if (ids_.empty()) {
            ids_.resize(widths.size());
            std::iota(ids_.begin(), ids_.end(), 0);
        }
        if (ids_.size() != widths.size())
            throw std::invalid_argument("Axis requires one ID per block");
        offsets_.reserve(widths.size() + 1);
        offsets_.push_back(0);
        for (int i = 0; i < blocks(); ++i) {
            if (widths[i] <= 0)
                throw std::invalid_argument("Atom block size must be positive");
            if (offsets_.back() > std::numeric_limits<int>::max() - widths[i])
                throw std::length_error("Axis exceeds the LibDDLA integer range");
            if (!ordinals_.emplace(ids_[i], i).second)
                throw std::invalid_argument("Duplicate block ID in an axis");
            offsets_.push_back(offsets_.back() + widths[i]);
        }
    }

    int fixed_;
    std::vector<int> offsets_, ids_;
    std::map<int,int> ordinals_;
};

template<class T>
RI::Tensor<T> make_tile(int rows, int cols) {
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("Stored tiles require positive dimensions");
    const auto nr = static_cast<std::size_t>(rows);
    const auto nc = static_cast<std::size_t>(cols);
    if (nr > std::numeric_limits<std::size_t>::max() / sizeof(T) / nc)
        throw std::length_error("Tile allocation exceeds addressable memory");
    // A newly stored edge or sparse output must start with zero padding.
    return RI::Tensor<T>({nr, nc}, std::make_shared<std::valarray<T>>(T{}, nr * nc));
}

namespace detail {
template<class T> struct MatrixAccess;
template<class T> T conjugate_tile_value(const T& x) { return x; }
template<class R> std::complex<R> conjugate_tile_value(const std::complex<R>& x) {
    return std::conj(x);
}
} // namespace detail

template<class T>
class Matrix {
public:
    using Tile = RI::Tensor<T>;
    using TileMap = std::map<std::pair<int,int>, Tile>;

    Matrix(const Grid& grid, Format format, Axis rows, Axis cols,
           Structure structure = Structure::General, Uplo uplo = Uplo::Lower)
        : grid_(grid), format_(format), rows_(std::move(rows)), cols_(std::move(cols)),
          structure_(structure), uplo_(uplo) {
        if (format_ != Format::AtomPair && (!rows_.fixed_size() || !cols_.fixed_size()))
            throw std::invalid_argument("Dense and Tiled matrices need fixed block sizes");
        if (structure_ != Structure::General) {
            if (format_ == Format::Dense)
                throw std::invalid_argument("Half storage requires Tiled or AtomPair format");
            if (!rows_.aligned(cols_) ||
                (format_ == Format::Tiled && rows_.fixed_size() != cols_.fixed_size()))
                throw std::invalid_argument("Structured matrices need matching tile partitions");
        }
        if (format_ == Format::Dense) {
            const int mb = rows_.fixed_size(), nb = cols_.fixed_size();
            // LibDDLA's LP64 num_loc and index helpers form block * nprocesses.
            if (mb > std::numeric_limits<int>::max() / grid_.nrows() ||
                nb > std::numeric_limits<int>::max() / grid_.ncols())
                throw std::length_error("Dense block span exceeds the descriptor integer range");
            ddla::DDLA_CHECK(ddla::ddlaDescInit(desc_.data(), grid_.handle(), rows_.size(),
                                                cols_.size(), mb, nb, 0, 0));
            const int local_cols = ddla::num_loc(cols_.size(), nb, grid_.mycol(), 0, grid_.ncols());
            const auto lld = static_cast<std::size_t>(desc_[ddla::DDLA_LLD_]);
            if (local_cols && lld > dense_.max_size() / local_cols)
                throw std::length_error("Local dense matrix exceeds addressable memory");
            // Some BLAS libraries require a valid pointer even on empty ranks.
            dense_.resize(std::max<std::size_t>(1, lld * local_cols));
        }
    }

    // RI::Tensor copies normally share storage. Matrix has value semantics.
    Matrix(const Matrix& x)
        : grid_(x.grid_), format_(x.format_), rows_(x.rows_), cols_(x.cols_),
          structure_(x.structure_), uplo_(x.uplo_), desc_(x.desc_), dense_(x.dense_) {
        for (const auto& item : x.tiles_)
            tiles_.emplace(item.first, clone(item.second));
    }
    Matrix(Matrix&&) noexcept = default;
    Matrix& operator=(Matrix&&) noexcept = default;
    Matrix& operator=(const Matrix& other) {
        if (this != &other) *this = Matrix(other);
        return *this;
    }

    const Grid& grid() const { return grid_; }
    Format format() const { return format_; }
    Structure structure() const { return structure_; }
    Uplo uplo() const { return uplo_; }
    const Axis& rows() const { return rows_; }
    const Axis& cols() const { return cols_; }

    int owner(int row, int col) const {
        // Equivalent to LibRI's cyclic assignment of ordered atom slots.
        // ddlaRcToRank also handles column-major process numbering.
        const int row_start = rows_.offset(row);
        const int col_start = cols_.offset(col);
        if (row == rows_.blocks() || col == cols_.blocks())
            throw std::out_of_range("Block index outside matrix");
        if (format_ == Format::AtomPair)
            return grid_.rank_at(row % grid_.nrows(), col % grid_.ncols());
        return grid_.rank_at(ddla::indxg2p(row_start, rows_.fixed_size(), 0, grid_.nrows()),
                             ddla::indxg2p(col_start, cols_.fixed_size(), 0, grid_.ncols()));
    }
    bool stored_side(int row, int col) const {
        return structure_ == Structure::General || (uplo_ == Uplo::Lower ? row >= col : row <= col);
    }
    int physical_rows(int row) const {
        return format_ == Format::AtomPair ? rows_.width(row) : rows_.fixed_size();
    }
    int physical_cols(int col) const {
        return format_ == Format::AtomPair ? cols_.width(col) : cols_.fixed_size();
    }

    bool has_local(int row, int col) const {
        if (owner(row, col) != grid_.rank() || !stored_side(row, col)) return false;
        return format_ == Format::Dense || tiles_.count(key(row, col)) != 0;
    }

    // The map uses physical IDs; all subscripted tile methods use ordinals.
    // Treat RI tensors exposed by this read-only view as immutable.
    const TileMap& local_tiles() const { return tiles_; }
    const std::vector<T>& local_dense() const { require_dense(); return dense_; }
    std::vector<T>& local_dense() { require_dense(); return dense_; }
    const int* descriptor() const { require_dense(); return desc_.data(); }

    // Return an independent, row-major physical tile. Dense edge tiles are
    // padded on extraction. An absent local sparse block has an empty shape.
    Tile local_tile(int row, int col) const {
        require_owner(row, col);
        if (format_ != Format::Dense) {
            const auto it = tiles_.find(key(row, col));
            return it == tiles_.end() ? Tile{} : clone(it->second);
        }
        Tile out = make_tile<T>(physical_rows(row), physical_cols(col));
        const auto start = dense_start(row, col);
        for (int j = 0; j < cols_.width(col); ++j)
            for (int i = 0; i < rows_.width(row); ++i)
                out(i,j) = dense_[start + i + std::size_t(j) * desc_[ddla::DDLA_LLD_]];
        return out;
    }

    // Import a logical or physically padded rank-local tile. Only valid
    // logical entries of the selected triangle are read from the source.
    void set_tile(int row, int col, const Tile& value) {
        require_owner(row, col);
        if (!stored_side(row, col))
            throw std::invalid_argument("Cannot store a tile outside selected UPLO");
        const int nr = rows_.width(row), nc = cols_.width(col);
        const int pr = physical_rows(row), pc = physical_cols(col);
        if (value.shape.size() != 2 || !value.data ||
            (value.shape[0] != std::size_t(nr) && value.shape[0] != std::size_t(pr)) ||
            (value.shape[1] != std::size_t(nc) && value.shape[1] != std::size_t(pc)) ||
            value.data->size() != value.shape[0] * value.shape[1])
            throw std::invalid_argument("Tile shape does not match matrix partition");
        if (format_ == Format::Dense) {
            const auto start = dense_start(row, col);
            for (int j = 0; j < nc; ++j)
                for (int i = 0; i < nr; ++i)
                    dense_[start + i + std::size_t(j) * desc_[ddla::DDLA_LLD_]] = value(i,j);
            return;
        }
        Tile tile = make_tile<T>(pr, pc);
        if (structure_ == Structure::General || row != col) {
            for (int i = 0; i < nr; ++i)
                std::copy_n(value.ptr() + i * value.shape[1], nc, tile.ptr() + std::size_t(i) * pc);
        } else {
            for (int i = 0; i < nr; ++i) {
                tile(i,i) = structure_ == Structure::Hermitian ? T(std::real(value(i,i))) : value(i,i);
                const int first = uplo_ == Uplo::Lower ? 0 : i + 1;
                const int stop = uplo_ == Uplo::Lower ? i : nc;
                for (int j = first; j < stop; ++j) {
                    tile(i,j) = value(i,j);
                    if (structure_ == Structure::Hermitian)
                        tile(j,i) = detail::conjugate_tile_value(value(i,j));
                }
            }
        }
        tiles_.insert_or_assign(key(row, col), std::move(tile));
    }

    void set_tile_by_id(int row_id, int col_id, const Tile& value) {
        set_tile(rows_.ordinal(row_id), cols_.ordinal(col_id), value);
    }

private:
    friend struct detail::MatrixAccess<T>;
    static Tile clone(const Tile& t) {
        return Tile(t.shape, std::make_shared<std::valarray<T>>(*t.data));
    }
    std::pair<int,int> key(int row, int col) const {
        return {rows_.id(row), cols_.id(col)};
    }
    void require_owner(int row, int col) const {
        if (owner(row, col) != grid_.rank())
            throw std::invalid_argument("Tile belongs to another MPI rank");
    }
    void require_dense() const {
        if (format_ != Format::Dense)
            throw std::logic_error("Dense buffer and descriptor require Dense format");
    }
    std::size_t dense_start(int row, int col) const {
        const int lr = ddla::indxg2l(rows_.offset(row), rows_.fixed_size(), grid_.nrows());
        const int lc = ddla::indxg2l(cols_.offset(col), cols_.fixed_size(), grid_.ncols());
        return lr + std::size_t(lc) * desc_[ddla::DDLA_LLD_];
    }

    Grid grid_;
    Format format_;
    Axis rows_, cols_;
    Structure structure_;
    Uplo uplo_;
    std::array<int, ddla::DDLA_DLEN_> desc_{};
    std::vector<T> dense_;
    TileMap tiles_;
};

namespace detail {
// Internal writable access for rank-owned entries of sparse storage.
// Callers must preserve zero padding before exposing the matrix to users.
template<class T>
struct MatrixAccess {
    static RI::Tensor<T>& ensure(Matrix<T>& matrix, int row, int col) {
        if (matrix.format_ == Format::Dense || !matrix.stored_side(row, col))
            throw std::logic_error("Tile accumulation requires a stored sparse output block");
        matrix.require_owner(row, col);
        const auto key = matrix.key(row, col);
        auto it = matrix.tiles_.lower_bound(key);
        if (it == matrix.tiles_.end() || it->first != key)
            it = matrix.tiles_.emplace_hint(it, key, make_tile<T>(
                matrix.physical_rows(row), matrix.physical_cols(col)));
        return it->second;
    }
};
} // namespace detail

} // namespace gdla
