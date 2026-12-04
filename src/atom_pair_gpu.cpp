// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
// Device implementation for the real, period-one atom-pair CWCG path.
#include <gdla/contractions/detail/AtomPair_Device.h>
#include "detail/atom_pair_gpu_api.hpp"
#ifdef GDLA_ENABLE_RCCL
#include "detail/rccl_panels.hpp"
#endif
#include <RI/global/Tensor.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <exception>
#include <memory>
#include <string>
#include <type_traits>
#include <string_view>
namespace gdla::contractions::detail::Pair2D {
namespace {
void check(gpu::Status status) {
    if (status != gpu::success)
        throw std::runtime_error(std::string("GPU CWCG: ") + GPU_RUNTIME(GetErrorString)(status));
}
void blas(gpu::BlasStatus status) {
    if (status != gpu::blas_success)
        throw std::runtime_error("GPU BLAS CWCG status " + std::to_string(static_cast<int>(status)));
}
template <class T> class Buffer {
    T *p_ = nullptr;
    size_t capacity_ = 0;

  public:
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
#ifdef GDLA_ENABLE_RCCL
        rccl_panels::Communicators::abort_if_unwinding();
#endif
        if (p_)
            (void)GPU_RUNTIME(Free)(p_);
    }
    T *ptr() const { return p_; }
    void reserve(size_t n) {
        if (n <= capacity_)
            return;
        if (n > SIZE_MAX / sizeof(T))
            throw std::length_error("GPU contraction buffer overflow");
        if (p_) {
            check(GPU_RUNTIME(Free)(p_));
            p_ = nullptr;
            capacity_ = 0;
        }
        check(GPU_RUNTIME(Malloc)(reinterpret_cast<void **>(&p_), n * sizeof(T)));
        capacity_ = n;
    }
    void upload(const T *x, size_t n) {
        reserve(n);
        if (n)
            check(GPU_RUNTIME(Memcpy)(p_, x, n * sizeof(T), gpu::host_to_device));
    }
    void upload(const std::vector<T> &x) { upload(x.data(), x.size()); }
};
using Pointers = std::vector<const Tile *>;
struct Panel {
    Buffer<double> data;
    Grid::PackedPanel packed;
    std::vector<double> &host = packed.values;
    const double *base = nullptr;
#ifdef GDLA_ENABLE_RCCL
    Buffer<rccl_panels::Segment> segments;
    std::vector<rccl_panels::Segment> host_segments;
    rccl_panels::OffsetWindow window;
    const Panel *resident_weights = nullptr;

    double *weight_row(const Grid &grid, int atom) {
        const auto &rows = grid.row_atoms();
        const auto found = std::find(rows.begin(), rows.end(), atom);
        if (found == rows.end()) throw std::logic_error("incorrect weight row owner");
        const size_t cols = grid.col_atoms().size();
        const size_t first = size_t(found - rows.begin()) * cols;
        const auto &src = resident_weights->packed.offsets;
        packed.offsets.resize(cols + 1);
        for (size_t j = 0; j <= cols; ++j)
            packed.offsets[j] = src[first + j] - src[first];
        return packed.offsets.back() ? resident_weights->data.ptr() + src[first] : nullptr;
    }
#endif
    template <class Source> void share(const Grid &, const Source &, int, Scope, bool aux_last = false);
    void set(const Pointers &tiles) {
        size_t count = 0;
        packed.offsets.resize(tiles.size() + 1);
        for (size_t j = 0; j < tiles.size(); ++j) {
            packed.offsets[j] = count;
            if (tiles[j] && !tiles[j]->empty())
                count += tiles[j]->shape.get_shape_all();
        }
        packed.offsets.back() = count;
        host.resize(count);
#pragma omp parallel for schedule(static) if (count > 65536)
        for (size_t j = 0; j < tiles.size(); ++j)
            if (tiles[j] && !tiles[j]->empty()) {
                const auto &t = *tiles[j];
                std::copy_n(t.ptr(), t.shape.get_shape_all(), host.data() + packed.offsets[j]);
            }
        data.upload(host);
        base = data.ptr();
    }
    const double *at(size_t j) const {
        return packed.offsets[j] != packed.offsets[j + 1] ? base + packed.offsets[j] : nullptr;
    }
};
template <class Func> void cells(const Grid &grid, Func work) {
    size_t id = 0;
    for (size_t x = 0; x < grid.row_atoms().size(); ++x)
        for (size_t y = 0; y < grid.col_atoms().size(); ++y, ++id)
            work(id, x, y, grid.row_atoms()[x], grid.col_atoms()[y]);
}
// Keep output accumulators on device over the entire MPI inner-atom sweep.
// A missing atom-pair contribution is distinct from allocating a numerical zero.
class Field {
    std::vector<Shape_Vector> shapes_;
    std::vector<size_t> offsets_{0};
    std::vector<unsigned char> live_;
    Buffer<double> data_;
    mutable std::vector<double> mirror_;

  public:
    template <class Shape> Field(const Grid &grid, Shape shape) {
        cells(grid, [&](size_t, size_t, size_t, int a, int b) {
            shapes_.push_back(shape(a, b));
            offsets_.push_back(offsets_.back() + shapes_.back().get_shape_all());
        });
        live_.resize(shapes_.size());
        data_.reserve(offsets_.back());
        if (offsets_.back())
            check(GPU_RUNTIME(Memset)(data_.ptr(), 0, offsets_.back() * sizeof(double)));
    }
    double *output(size_t j) {
        live_[j] = 1;
        return data_.ptr() + offsets_[j];
    }
    const double *at(size_t id) const { return live_[id] ? data_.ptr() + offsets_[id] : nullptr; }

#ifdef GDLA_ENABLE_RCCL
    size_t tile_words(size_t index) const {
        return live_[index] ? offsets_[index + 1] - offsets_[index] : 0;
    }

    void pack_root(const Grid &grid, int atom, bool row, Panel &panel) const {
        const auto &fixed = row ? grid.col_atoms() : grid.row_atoms();
        const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
        auto found = std::find(fixed.begin(), fixed.end(), atom);
        if (found == fixed.end()) throw std::logic_error("incorrect field panel owner");
        const size_t local = found - fixed.begin(), cols = grid.col_atoms().size();
        auto &offsets = panel.packed.offsets;
        offsets.resize(axis.size() + 1);
        offsets[0] = 0;
        auto &segments = panel.host_segments;
        segments.clear();
        for (size_t j = 0; j < axis.size(); ++j) {
            const size_t tile = row ? j * cols + local : local * cols + j;
            const size_t words = tile_words(tile);
            if (words) segments.push_back({at(tile), offsets[j], words});
            offsets[j + 1] = offsets[j] + words;
        }
        if (segments.empty()) return;
        panel.data.reserve(offsets.back());
        panel.segments.upload(segments);
        const dim3 blocks(16, std::min<size_t>(65535, segments.size()));
        GPU_LAUNCH(rccl_panels::gather_field, blocks, dim3(256), 0, 0,
                   panel.data.ptr(), panel.segments.ptr(), segments.size());
        check(GPU_RUNTIME(GetLastError)());
    }
#endif
    void prepare_mirror() const {
        if (mirror_.empty() && offsets_.back()) {
            mirror_.resize(offsets_.back());
            check(GPU_RUNTIME(Memcpy)(mirror_.data(), data_.ptr(), mirror_.size() * sizeof(double),
                                      gpu::device_to_host));
        }
    }
    // MPI uses host buffers on this backend. Mirror a finished rank-owned field
    // once, then pack strips directly using its existing offsets and live mask.
    // Local W products continue reading the same original device allocation.
    void pack(const Grid &grid, int k, Scope scope, Grid::PackedPanel &packed) const {
        prepare_mirror();
        grid.natural_panel(k, scope, packed, [&](const Atoms &atoms) {
            const bool row = scope == Scope::Row;
            const auto &fixed = row ? grid.col_atoms() : grid.row_atoms();
            const size_t col_count = grid.col_atoms().size();
            const auto where = std::find(fixed.begin(), fixed.end(), k);
            if (where == fixed.end() || *where != k)
                throw std::logic_error("Pair field panel owner mismatch");
            const size_t index = where - fixed.begin();
            auto tile = [&](size_t n) { return row ? n * col_count + index : index * col_count + n; };
            packed.offsets.resize(atoms.size() + 1);
            packed.offsets[0] = 0;
            for (size_t n = 0; n < atoms.size(); ++n) {
                const size_t id = tile(n);
                packed.offsets[n + 1] = packed.offsets[n] + (live_[id] ? offsets_[id + 1] - offsets_[id] : 0);
            }
            packed.values.resize(packed.offsets.back());
#pragma omp parallel for schedule(static) if (packed.values.size() > 65536)
            for (size_t n = 0; n < atoms.size(); ++n) {
                const auto count = packed.offsets[n + 1] - packed.offsets[n];
                if (count)
                    std::copy_n(mirror_.data() + offsets_[tile(n)], count,
                                packed.values.data() + packed.offsets[n]);
            }
        });
    }
    std::vector<Tile> download() {
        std::vector<Tile> result(shapes_.size());
        std::vector<double> host(offsets_.back());
        if (!host.empty())
            check(GPU_RUNTIME(Memcpy)(host.data(), data_.ptr(), host.size() * sizeof(double),
                                      gpu::device_to_host));
#pragma omp parallel for schedule(static) if (host.size() > 65536)
        for (size_t i = 0; i < shapes_.size(); ++i)
            if (live_[i]) {
                result[i] = Tile(shapes_[i]);
                std::copy_n(host.data() + offsets_[i], offsets_[i + 1] - offsets_[i], result[i].ptr());
            }
        return result;
    }
};
void fill(const Map &field, const Grid &grid, int atom, Scope scope, bool aux_last,
          Grid::PackedPanel &packed) {
    grid.atom_panel(field, atom, scope, packed, false, aux_last);
}
void fill(const Field &field, const Grid &grid, int atom, Scope scope, bool, Grid::PackedPanel &packed) {
    field.pack(grid, atom, scope, packed);
}
#ifdef GDLA_ENABLE_RCCL
void panel_offsets(const Grid &grid, const Map &field, size_t ordinal, bool row,
                   unsigned long long *offsets) {
    const int atom = grid.atoms()[ordinal];
    const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
    for (size_t j = 0; j < axis.size(); ++j) {
        const auto key = row ? std::make_pair(axis[j], atom) : std::make_pair(atom, axis[j]);
        const auto tile = field.find(key);
        const size_t words = tile == field.end() ? 0 : tile->second.shape.get_shape_all();
        offsets[j + 1] = offsets[j] + words;
    }
}

void panel_offsets(const Grid &grid, const Field &field, size_t ordinal, bool row,
                   unsigned long long *offsets) {
    const auto &axis = row ? grid.row_atoms() : grid.col_atoms();
    const size_t local = ordinal / static_cast<size_t>(row ? grid.ncols() : grid.nrows());
    const size_t cols = grid.col_atoms().size();
    for (size_t j = 0; j < axis.size(); ++j) {
        const size_t tile = row ? j * cols + local : local * cols + j;
        offsets[j + 1] = offsets[j] + field.tile_words(tile);
    }
}
#endif
template <class Source>
void Panel::share(const Grid &grid, const Source &field, int atom, Scope scope, bool aux_last) {
#ifdef GDLA_ENABLE_RCCL
    if (const auto *transport = rccl_panels::Communicators::active()) {
        const bool row = scope == Scope::Row;
        if (!row && scope != Scope::Column) throw std::logic_error("unsupported RCCL panel scope");
        const int root = grid.panel_root(atom, row);
        const bool owner = root == (row ? grid.mycol() : grid.myrow());
        double *payload = nullptr;
        if (owner) {
            if constexpr (std::is_same_v<Source, Field>) {
                field.pack_root(grid, atom, row, *this);
            } else if (resident_weights) {
                payload = weight_row(grid, atom);
            } else {
                grid.pack_local_map(field, atom, row, aux_last, packed);
                data.upload(host);
            }
        } else {
            packed.offsets.resize((row ? grid.row_atoms() : grid.col_atoms()).size() + 1);
        }
        if ((row ? grid.ncols() : grid.nrows()) > 1)
            window.receive(grid, row, atom, packed.offsets, [&](size_t k, auto *out) {
                panel_offsets(grid, field, k, row, out);
            });
        const size_t words = packed.offsets.back();
        if (words) {
            if (!payload) {
                data.reserve(words);
                payload = data.ptr();
            }
            transport->broadcast(payload, words, root, row);
        }
        base = payload;
        return;
    }
#endif
    fill(field, grid, atom, scope, aux_last, packed);
    data.upload(host);
    base = data.ptr();
}
struct Operands {
    const double *a, *b;
    double *c;
};
struct Batch {
    using Shape = std::array<int, 5>;
    std::map<Shape, std::vector<Operands>> groups;
    void add(bool ta, bool tb, int m, int n, int k, const double *a, const double *b, double *c) {
        groups[{int(ta), int(tb), m, n, k}].push_back({a, b, c});
    }
};
struct Perm {
    const double *src;
    double *dst;
    int x, y, z;
    bool swap_last;
};
__global__ void permute(const Perm *ops) {
    const Perm t = ops[blockIdx.y];
    const size_t len = size_t(t.x) * t.y * t.z;
    for (size_t q = size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < len;
         q += size_t(gridDim.x) * blockDim.x) {
        const size_t a = q / t.z / t.y, b = q / t.z % t.y, c = q % t.z;
        const size_t dst = t.swap_last ? (a * t.z + c) * t.y + b : (b * t.x + a) * t.z + c;
        t.dst[dst] = t.src[q];
    }
}
// Variable-shape atom-pair batches share one launch. Prefix sums map CTA
// indices to real output tiles; a single large tile never pads its peers.
struct VariableOp {
    Operands pointers;
    int m, n, k;
    bool trans_a, trans_b;
    std::uint64_t tile_end;
};
constexpr unsigned variable_edge = 16;
constexpr unsigned variable_half = variable_edge / 2;

// Each 8x8 workgroup forms a 16x16 output tile, four accumulators per
// thread. Output addresses within each half-row are contiguous. A/B reads
// are reused across the four accumulators, including transposed inputs.
__global__ void variable_gemm(const VariableOp *ops, int count, std::uint64_t tiles, double beta) {
    for (std::uint64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (ops[mid].tile_end <= tile)
                lo = mid + 1;
            else
                hi = mid;
        }
        const VariableOp op = ops[lo];
        const auto index = tile - (lo ? ops[lo - 1].tile_end : 0);
        const auto ntiles = (std::uint64_t(op.n) + variable_edge - 1) / variable_edge;
        const auto r = (index / ntiles) * variable_edge + threadIdx.y;
        const auto c = (index % ntiles) * variable_edge + threadIdx.x;
        if (r >= op.m || c >= op.n)
            continue;
        const auto rr = r + variable_half, cc = c + variable_half;
        const size_t stride_a = op.trans_a ? op.m : 1, stride_b = op.trans_b ? 1 : op.n;
        const double *a0 = op.pointers.a + (op.trans_a ? r : r * op.k);
        const double *b0 = op.pointers.b + (op.trans_b ? c * op.k : c);
        const auto da = op.trans_a ? size_t(variable_half) : size_t(variable_half) * op.k;
        const auto db = op.trans_b ? size_t(variable_half) * op.k : size_t(variable_half);
        double sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
        for (int k = 0; k < op.k; ++k) {
            const double a = a0[size_t(k) * stride_a], b = b0[size_t(k) * stride_b];
            const double other_a = rr < op.m ? a0[size_t(k) * stride_a + da] : 0;
            const double other_b = cc < op.n ? b0[size_t(k) * stride_b + db] : 0;
            sum00 += a * b;
            sum01 += a * other_b;
            sum10 += other_a * b;
            sum11 += other_a * other_b;
        }
        double *out = op.pointers.c + r * op.n + c;
        const auto second_row = size_t(variable_half) * op.n;
        out[0] = beta == 0 ? sum00 : sum00 + beta * out[0];
        if (cc < op.n)
            out[variable_half] = beta == 0 ? sum01 : sum01 + beta * out[variable_half];
        if (rr < op.m) {
            out[second_row] = beta == 0 ? sum10 : sum10 + beta * out[second_row];
            if (cc < op.n)
                out[second_row + variable_half] =
                    beta == 0 ? sum11 : sum11 + beta * out[second_row + variable_half];
        }
    }
}
// Reuse one packed table for the three pointer arrays of each batched GEMM.
class PointerTables {
    std::vector<const double *> host_;
    Buffer<const double *> device_;

  public:
    const double **upload(const std::vector<Operands> &operands) {
        const size_t count = operands.size();
        if (count > INT_MAX || count > host_.max_size() / 3)
            throw std::length_error("GPU contraction batch exceeds pointer-array limit");
        host_.resize(3 * count);
        for (size_t i = 0; i < count; ++i) {
            host_[i] = operands[i].a;
            host_[count + i] = operands[i].b;
            host_[2 * count + i] = operands[i].c;
        }
        device_.upload(host_);
        return device_.ptr();
    }
};
struct Engine {
    gpu::BlasHandle handle;
    PointerTables pointer_arrays;
    size_t scratch_words;
    Buffer<Perm> perms;
    Buffer<double> tmp1;
    Buffer<VariableOp> device_ops;
    std::vector<VariableOp> descriptions;
    Engine() {
        size_t free_bytes = 0, total_bytes = 0;
        check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes));
        // The single shared scratch slab is reused across all center and partner
        // batches. Keep headroom for persistent fields and MPI panel buffers.
        scratch_words = std::max<size_t>(1, std::min<size_t>(256u << 20, free_bytes / 32) / sizeof(double));
        blas(GPU_BLAS(Create)(&handle));
    }
    ~Engine() { (void)GPU_BLAS(Destroy)(handle); }
    void variable(Batch &batch, double beta) {
        descriptions.clear();
        std::uint64_t end = 0;
        for (const auto &group : batch.groups) {
            const auto &s = group.first;
            const auto rows = (std::uint64_t(s[2]) + variable_edge - 1) / variable_edge;
            const auto cols = (std::uint64_t(s[3]) + variable_edge - 1) / variable_edge;
            const auto tiles = rows * cols;
            for (const auto &dst : group.second) {
                if (tiles > UINT64_MAX - end)
                    throw std::length_error("GPU contraction variable batch tile overflow");
                end += tiles;
                descriptions.push_back({dst, s[2], s[3], s[4], s[0] != 0, s[1] != 0, end});
            }
        }
        if (descriptions.size() > INT_MAX)
            throw std::length_error("GPU contraction variable batch exceeds LP64 range");
        device_ops.upload(descriptions);
        const unsigned grid = static_cast<unsigned>(std::min<std::uint64_t>(end, 65535));
        GPU_LAUNCH(variable_gemm, dim3(grid), dim3(variable_half, variable_half), 0, 0, device_ops.ptr(),
                   static_cast<int>(descriptions.size()), end, beta);
        check(GPU_RUNTIME(GetLastError)());

        batch.groups.clear();
    }
    void run(Batch &batch, double beta) {
        if (batch.groups.size() > 1) {
            variable(batch, beta);
            return;
        }
        const double one = 1;
        for (const auto &group : batch.groups) {
            const auto &s = group.first;
            const auto &ops = group.second;
            const int m = s[2], n = s[3], k = s[4];
            const auto ta = s[0] ? gpu::transpose : gpu::no_transpose,
                       tb = s[1] ? gpu::transpose : gpu::no_transpose;
            const size_t count = ops.size();
            auto ap = pointer_arrays.upload(ops), bp = ap + count;
            auto cp = const_cast<double **>(bp + count);
            blas(GPU_BLAS(DgemmBatched)(handle, tb, ta, n, m, k, &one, bp, s[1] ? k : n, ap, s[0] ? m : k,
                                        &beta, cp, n, static_cast<int>(count)));
        }
        batch.groups.clear();
    }
    void swap(const std::vector<Perm> &list) {
        if (list.empty())
            return;
        perms.upload(list);
        for (size_t start = 0; start < list.size(); start += 65535) {
            const size_t chunk = std::min<size_t>(65535, list.size() - start);
            size_t largest = 0;
            for (size_t i = start; i < start + chunk; ++i)
                largest = std::max(largest, size_t(list[i].x) * list[i].y * list[i].z);
            dim3 blocks(std::max<size_t>(1, std::min<size_t>(65535, (largest + 255) / 256)), chunk);
            GPU_LAUNCH(permute, blocks, dim3(256), 0, 0, perms.ptr() + start);
            check(GPU_RUNTIME(GetLastError)());
        }
    }
};
struct BasisPair {
    int orbitals, auxiliaries;
};
std::vector<BasisPair> basis_on(const Atoms &atoms, const Sizes &ao, const Sizes &aux) {
    std::vector<BasisPair> result;
    for (int a : atoms)
        result.push_back({static_cast<int>(ao.at(a)), static_cast<int>(aux.at(a))});
    return result;
}
// Route C[b,a] to owner(a,b) once, preserving the tensor's original [aux,b,a] layout.
// Grid::to_owners shares same-owner tensors and exchanges remote tiles in bounded packets.
Map reversed_coefficients(const Grid &grid, const Map &c) {
    Map reversed;
    for (const auto &[key, tile] : c)
        reversed.emplace(std::make_pair(key.second, key.first), tile);
    return grid.to_owners(reversed);
}

enum class Product { X, Y, HC, CT };

// The C256 replay validated this CT layout on gfx906. Preserve the prior
// dispatch for other shapes, devices, and panels with fewer products.
constexpr int ct_orbitals = 13, ct_auxiliaries = 61;
constexpr std::size_t ct_min_partners = 64, ct_min_products = 8192;

bool supports_ct_pretranspose() {
#if defined(__HIP_PLATFORM_AMD__)
    int device;
    hipDeviceProp_t properties{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&properties, device));
    const std::string_view arch(properties.gcnArchName);
    return arch.substr(0, arch.find(':')) == "gfx906";
#else
    return false;
#endif
}

bool pretranspose_ct_panel(Panel &left, const Panel &right, std::vector<Perm> &transposes, Engine &engine) {
    constexpr int inner = ct_orbitals * ct_auxiliaries;
    constexpr std::size_t tile_words = ct_orbitals * inner;
    const auto words = left.packed.offsets.back();
    const auto partners = right.packed.offsets.back() / tile_words;
    // Each live left tile is reused across all live column partners.
    if (partners < ct_min_partners || words / tile_words <= (ct_min_products - 1) / partners ||
        words > engine.scratch_words)
        return false;
    engine.tmp1.reserve(words);
    transposes.clear();
    for (std::size_t row = 0; row + 1 < left.packed.offsets.size(); ++row)
        if (const auto *src = left.at(row))
            transposes.push_back({src, engine.tmp1.ptr() + left.packed.offsets[row], 1, inner, ct_orbitals, true});
    engine.swap(transposes);
    left.base = engine.tmp1.ptr();
    return true;
}
template <class Left, class Right>
void multiply(const Grid &grid, const Sizes &ao, const Sizes &aux, const Left &first, const Right &second,
              Product kind, Field &result, Engine &engine) {
    const auto rows = basis_on(grid.row_atoms(), ao, aux), cols = basis_on(grid.col_atoms(), ao, aux);
    Panel left, right;
    std::vector<Perm> transposes;
    const auto matches = [](const BasisPair &basis) { return basis.orbitals == ct_orbitals; };
    const bool can_pretranspose = kind == Product::CT && cols.size() >= ct_min_partners &&
        std::all_of(rows.begin(), rows.end(), matches) && std::all_of(cols.begin(), cols.end(), matches) &&
        supports_ct_pretranspose();
    for (int k : grid.atoms()) {
        left.share(grid, first, k, Scope::Row);
        right.share(grid, second, k, Scope::Column);
        const int k_ao = ao.at(k), k_aux = aux.at(k);
        const bool pretransposed = can_pretranspose && k_ao == ct_orbitals && k_aux == ct_auxiliaries &&
            pretranspose_ct_panel(left, right, transposes, engine);
        Batch batch;
        cells(grid, [&](size_t id, size_t x, size_t y, int, int) {
            const auto *l = left.at(x), *r = right.at(y);
            if (!l || !r)
                return;
            int m = rows[x].orbitals, n = cols[y].orbitals, inner = k_ao;
            if (kind == Product::Y) {
                batch.add(false, true, cols[y].auxiliaries * n, m, inner, r, l, result.output(id));
                return;
            }
            if (kind == Product::X)
                m *= rows[x].auxiliaries;
            else
                inner *= k_aux;
            batch.add(kind == Product::CT && !pretransposed, false, m, n, inner, l, r, result.output(id));
        });
        engine.run(batch, 1.0);
    }
}

enum class Weight { BothCenters, LeftPartner, RightPartner, Y };
struct WeightedCell {
    int u, v, p, s, q;
    const double *left, *right, *w;
    double *out;
    size_t words;
};
// The left/right scratch belongs to one bounded block of cells. A single
// large physical cell is allowed even when it exceeds the staging target.
class WeightedBatch {
    Engine &engine_;
    Weight kind_;
    std::vector<WeightedCell> cells_;
    size_t words_ = 0;

  public:
    WeightedBatch(Engine &engine, Weight kind) : engine_(engine), kind_(kind) {}
    void push(const WeightedCell &cell) {
        const size_t target = engine_.scratch_words;
        if (!cells_.empty() && (cell.words > target - std::min(target, words_) || cells_.size() >= 32768))
            flush();
        cells_.push_back(cell);
        words_ += cell.words;
    }
    void flush() {
        if (cells_.empty())
            return;
        engine_.tmp1.reserve(words_);
        Batch first, second;
        std::vector<Perm> perms;
        size_t offset = 0;
        for (const auto &e : cells_) {
            auto *tmp = engine_.tmp1.ptr() + offset;
            if (kind_ == Weight::BothCenters) {
                // X[u,p,q]^T W[u,v] gives tmp[p,q,v] directly. The C
                // panel is packed once as C[s,q,v], shared by every row.
                first.add(true, false, e.p * e.q, e.v, e.u, e.left, e.w, tmp);
                second.add(false, true, e.p, e.s, e.q * e.v, tmp, e.right, e.out);
            } else if (kind_ == Weight::LeftPartner) {
                // H_11 contribution: tmp[p,i,v] = C[u,p,i]^T W[u,v].
                first.add(true, false, e.p * e.q, e.v, e.u, e.left, e.w, tmp);
                second.add(true, false, e.q * e.v, e.s, e.p, tmp, e.right, e.out);
            } else if (kind_ == Weight::RightPartner) {
                first.add(true, false, e.v, e.p * e.s, e.u, e.w, e.left, tmp);
                perms.push_back({tmp, e.out, e.v, e.p, e.s, false});
            } else {
                first.add(false, false, e.u, e.s * e.p, e.v, e.w, e.left, tmp);
                perms.push_back({tmp, e.out, e.u, e.s, e.p, true});
            }
            offset += e.words;
        }
        engine_.run(first, 0.0);
        engine_.swap(perms);
        engine_.run(second, 1.0);
        cells_.clear();
        words_ = 0;
    }
};

void weighted_x(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &reversed_c, const Map &w, const Map &g,
                const Panel &weight, const Field &x, Field &result, Field &h, Engine &engine) {
    const auto rows = basis_on(grid.row_atoms(), ao, aux), cols = basis_on(grid.col_atoms(), ao, aux);
    {
        Panel left, right;
        for (int j : grid.atoms()) {
            left.share(grid, x, j, Scope::Row);
            right.share(grid, reversed_c, j, Scope::Column, true);
            WeightedBatch batch(engine, Weight::BothCenters);
            const int q = ao.at(j);
            cells(grid, [&](size_t id, size_t x, size_t y, int, int) {
                auto *l = left.at(x), *r = right.at(y), *wptr = weight.at(id);
                if (!l || !r || !wptr)
                    return;
                int u = rows[x].auxiliaries, v = cols[y].auxiliaries, p = rows[x].orbitals,
                    s = cols[y].orbitals;
                batch.push({u, v, p, s, q, l, r, wptr, result.output(id), size_t(v) * p * q});
            });
            batch.flush();
        }
    }
    {
        WeightedBatch batch(engine, Weight::RightPartner);
        cells(grid, [&](size_t id, size_t, size_t, int a, int b) {
            if (!x.at(id) || !weight.at(id))
                return;
            int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
            batch.push({u, v, p, s, 0, x.at(id), nullptr, weight.at(id), h.output(id), size_t(v) * p * s});
        });
        batch.flush();
    }
    {
        Panel cp, wp, gp;
#ifdef GDLA_ENABLE_RCCL
        wp.resident_weights = &weight;
#endif
        for (int a : grid.atoms()) {
            cp.share(grid, reversed_c, a, Scope::Row);
            wp.share(grid, w, a, Scope::Column);
            gp.share(grid, g, a, Scope::Column);
            WeightedBatch batch(engine, Weight::LeftPartner);
            const int u = aux.at(a), p = ao.at(a);
            cells(grid, [&](size_t id, size_t x, size_t y, int, int) {
                if (!cp.at(x) || !wp.at(y) || !gp.at(y))
                    return;
                int v = cols[y].auxiliaries, s = cols[y].orbitals, q = rows[x].orbitals;
                batch.push({u, v, p, s, q, cp.at(x), gp.at(y), wp.at(y), h.output(id), size_t(p) * q * v});
            });
            batch.flush();
        }
    }
}
template <class Input>
void weighted_y(const Grid &grid, const Sizes &ao, const Sizes &aux, const Panel &weight, const Input &input,
                Field &out, Engine &engine) {
    WeightedBatch batch(engine, Weight::Y);
    cells(grid, [&](size_t id, size_t, size_t, int a, int b) {
        if (!weight.at(id) || !input.at(id))
            return;
        int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        batch.push({u, v, p, s, 0, input.at(id), nullptr, weight.at(id), out.output(id), size_t(u) * s * p});
    });
    batch.flush();
}
// A rank-local device failure can occur between grid.panel collectives.
// Peers may already be blocked inside the next panel, so a new allreduce here
// cannot reliably propagate the error. Report the failing rank and terminate
// the active communicator immediately. Single-rank callers receive the exception.
void fail_peers(const Grid &grid, const char *stage, const char *reason) {
    int size = 0, rank = 0;
    MPI_Comm_size(grid.comm(), &size);
    if (size < 2)
        return;
    MPI_Comm_rank(grid.comm(), &rank);
    std::fprintf(stderr, "LibGDLA atom-pair rank %d failed in %s: %s\n", rank, stage, reason);
    std::fflush(stderr);
    MPI_Abort(grid.comm(), 74);
}
template <class Work> auto run_sweep(const Grid &grid, const char *stage, Work work) -> decltype(work()) {
    try {
        return work();
    } catch (const std::exception &e) {
        fail_peers(grid, stage, e.what());
        throw;
    } catch (...) {
        fail_peers(grid, stage, "unknown failure");
        throw;
    }
}

void contract_impl(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                   const Map &g, Map &sigma) {
#ifdef GDLA_ENABLE_RCCL
    rccl_panels::Communicators collectives(grid);
#endif
    Engine engine;
    const auto reversed_c = reversed_coefficients(grid, c);
    Field out(grid, [&](int a, int b) { return Shape_Vector{ao.at(a), ao.at(b)}; });
    Panel weight;
    weight.set(local_weights(grid, w));
    std::vector<double>().swap(weight.host);
    {
        Field h(grid, [&](int a, int b) { return Shape_Vector{ao.at(a), aux.at(b), ao.at(b)}; });
        {
            Field x(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
            multiply(grid, ao, aux, c, g, Product::X, x, engine);
            weighted_x(grid, ao, aux, reversed_c, w, g, weight, x, out, h, engine);
        }
        multiply(grid, ao, aux, h, c, Product::HC, out, engine);
    }
    {
        Field t(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
        {
            Field y(grid, [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; });
            multiply(grid, ao, aux, g, reversed_c, Product::Y, y, engine);
            weighted_y(grid, ao, aux, weight, y, t, engine);
        }
        multiply(grid, ao, aux, reversed_c, t, Product::CT, out, engine);
    }
    auto tiles = out.download();
    sigma = detail::release(grid, tiles);
}
} // namespace

void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    run_sweep(grid, "atom-pair contraction", [&] { contract_impl(grid, ao, aux, c, w, g, sigma); });
}
namespace {
void chi0_cross(const Grid &grid, const Sizes &ao, const Sizes &aux, const Field &x, const Field &y,
                Field &sum, Engine &engine) {
    // Chunk the Y permutation; X and the output stay resident throughout.
    struct Cell {
        size_t id;
        int u, v, p, s;
        const double *x;
        const double *y;
    };
    std::vector<Cell> pending;
    size_t words = 0;
    auto flush = [&] {
        if (pending.empty())
            return;
        engine.tmp1.reserve(words);
        std::vector<Perm> permutations;
        Batch batch;
        size_t offset = 0;
        for (auto &cell : pending) {
            auto *dst = engine.tmp1.ptr() + offset;
            const auto v = cell.v, p = cell.p, s = cell.s;
            permutations.push_back({cell.y, dst, v, s, p, true});
            batch.add(false, true, cell.u, v, p * s, cell.x, dst, sum.output(cell.id));
            offset += size_t(v) * p * s;
        }
        engine.swap(permutations);
        engine.run(batch, 1.);
        pending.clear();
        words = 0;
    };
    cells(grid, [&](size_t id, size_t, size_t, int a, int b) {
        const auto *xp = x.at(id);
        const auto *yp = y.at(id);
        if (!xp || !yp)
            return;
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        const size_t span = size_t(v) * p * s;
        if (words + span > engine.scratch_words || pending.size() >= 32768)
            flush();
        pending.push_back({id, u, v, p, s, xp, yp});
        words += span;
    });
    flush();
}

void chi0_direct(const Grid &grid, const Sizes &ao, const Sizes &aux, const Field &x, const Map &reversed_c,
                 const Map &gp, Field &sum, Engine &engine) {
    Panel weight;
    weight.set(local_weights(grid, gp));
    std::vector<double>().swap(weight.host);
    Panel left, right;
    Buffer<double> lp, rp;
    for (int j : grid.atoms()) {
        left.share(grid, x, j, Scope::Row);
        right.share(grid, reversed_c, j, Scope::Column);
        const auto &lo = left.packed.offsets;
        const auto &ro = right.packed.offsets;
        lp.reserve(lo.back());
        rp.reserve(ro.back());
        std::vector<Perm> perms;
        const int q = ao.at(j);
        for (size_t ix = 0; ix < grid.row_atoms().size(); ++ix)
            if (left.at(ix)) {
                int a = grid.row_atoms()[ix];
                perms.push_back({left.at(ix), lp.ptr() + lo[ix], int(aux.at(a)), int(ao.at(a)), q, false});
            }
        for (size_t iy = 0; iy < grid.col_atoms().size(); ++iy)
            if (right.at(iy)) {
                int b = grid.col_atoms()[iy];
                perms.push_back({right.at(iy), rp.ptr() + ro[iy], int(aux.at(b)), int(ao.at(b)), q, true});
            }
        engine.swap(perms);
        WeightedBatch batch(engine, Weight::BothCenters);
        cells(grid, [&](size_t id, size_t ix, size_t iy, int a, int b) {
            if (!left.at(ix) || !right.at(iy) || !weight.at(id))
                return;
            int u = ao.at(a), p = aux.at(a), v = ao.at(b), s = aux.at(b);
            batch.push({u, v, p, s, q, lp.ptr() + lo[ix], rp.ptr() + ro[iy], weight.at(id), sum.output(id),
                        size_t(v) * p * q});
        });
        batch.flush();
    }
}
} // namespace

Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &plus,
                     const Map &minus) {
    return run_sweep(grid, "atom pair chi0", [&] {
        Engine engine;
        Field sum(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), aux.at(b)}; });
        const auto reversed_c = reversed_coefficients(grid, c);
        auto accumulate = [&](const Map &gp, const Map &gn) {
            Field x(grid, [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; });
            multiply(grid, ao, aux, c, gn, Product::X, x, engine);
            {
                Field y(grid, [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; });
                multiply(grid, ao, aux, gp, reversed_c, Product::Y, y, engine);
                chi0_cross(grid, ao, aux, x, y, sum, engine);
            }
            chi0_direct(grid, ao, aux, x, reversed_c, gp, sum, engine);
        };
        accumulate(plus, minus);
        accumulate(minus, plus);
        auto blocks = sum.download();
        return detail::release(grid, blocks);
    });
}

} // namespace gdla::contractions::detail::Pair2D
