// Pack a cyclic atom strip into one row-major GEMM operand. Reversed C
// has already changed MPI owner. Only its orbital axes can transpose here.
__global__ void pack_mpi_product(const double *strip, double *matrix, int outer, int count,
                                 int rows, int cols, bool left, bool transpose_tile) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rows * cols;
    if (i >= count * outer * words) return;
    const int matrix_cols = (left ? count : outer) * cols;
    const int matrix_row = i / matrix_cols, matrix_col = i % matrix_cols;
    const int block_row = matrix_row / rows, block_col = matrix_col / cols;
    const int tile = left ? block_col * outer + block_row : block_row * outer + block_col;
    const int row = matrix_row % rows, col = matrix_col % cols;
    matrix[i] = strip[size_t(tile) * words + (transpose_tile ? col * rows + row : row * cols + col)];
}

template <bool transposed_tile>
__global__ void pack_mpi_closure_left(const double *strip, double *packed, int atoms) {
    pack_closure_tile<transposed_tile, true>(strip, packed, atoms, 0);
}

// Restrict Y in column bands and the H11 closure in row bands.
constexpr int dense_product_band = 16;

struct DenseProductBand {
    int first_row, first_col, rows, columns;
};

__global__ void scatter_mpi_product(const double *matrix, double *tiles, int local_rows, int local_cols,
                                    int rows, int cols, bool transpose_tile, bool add,
                                    int row_rank = 0, int col_rank = 0, int row_stride = 0, int col_stride = 0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int words = rows * cols;
    if (i >= local_rows * local_cols * words) return;
    const int tile = i / words, entry = i % words;
    const int a = tile / local_cols, b = tile % local_cols;
    // A zero row stride selects the full product. When restricted, blocks
    // outside the upper triangle need not have initialized GEMM results.
    if (row_stride && row_rank + a*row_stride > col_rank + b*col_stride) return;
    const int row = transpose_tile ? entry % rows : entry / cols;
    const int col = transpose_tile ? entry / rows : entry % cols;
    const size_t matrix_row = size_t(a) * rows + row;
    const int matrix_col = b * cols + col;
    const double value = matrix[matrix_row * (local_cols * cols) + matrix_col];
    if (add) tiles[i] += value;
    else tiles[i] = value;
}

constexpr size_t dense_scatter_scratch_words = (size_t{32} << 20) / sizeof(double);

// Each complete atom row occupies the same contiguous range before and
// after the permutation. Finish one band before overwriting its input.
void scatter_mpi_product_in_place(double *field, int local_rows, int local_cols,
                                  int rows, int cols, bool transpose_tile) {
    const size_t row_words = size_t(local_cols) * rows * cols;
    const int band = static_cast<int>(std::min<size_t>(local_rows,
        std::max<size_t>(1, dense_scatter_scratch_words / row_words)));
    Buffer<double> scratch;
    scratch.reserve(size_t(band) * row_words);
    for (int first = 0; first < local_rows; first += band) {
        const int count = std::min(band, local_rows - first);
        const size_t words = size_t(count) * row_words;
        auto *begin = field + size_t(first) * row_words;
        scatter_mpi_product<<<(words + 255) / 256, 256>>>(
            begin, scratch.ptr(), count, local_cols, rows, cols, transpose_tile, false);
        check(GPU_RUNTIME(GetLastError)());
        check(GPU_RUNTIME(MemcpyAsync)(begin, scratch.ptr(), words * sizeof(double), gpu::device_to_device, 0));
    }
}

// X=C G, Y=G C^T (stored with transposed orbital axes), HC and C^T T.
// A process row shares left strips and a process column shares right
// strips; every process accumulates its own output matrix across K panels.
void mpi_dense_product(const Grid &grid, const double *first, const double *second, Product kind,
                       double *output, int width, Engine &engine,
                       int ao = dense22::ao, int aux = dense22::aux, bool upper = false,
                       bool reuse_output = false) {
    const int fused = aux * ao;
    const bool x = kind == Product::X, y = kind == Product::Y;
    const int rows = x ? fused : ao, cols = y ? fused : ao;
    const int inner = (x || y) ? ao : fused;
    const int local_rows = static_cast<int>(grid.row_atoms().size());
    const int local_cols = static_cast<int>(grid.col_atoms().size());
    const int m = local_rows * rows, n = local_cols * cols;
    const int atoms = static_cast<int>(grid.atoms().size());
    const double one = 1., zero = 0.;
    // The left panel pack depends on local rows, including on rectangular
    // process grids. These dimensions favor NT on the tuned device.
    const bool closure_nt = !x && !y && local_rows >= 32 && local_rows <= 128 &&
        local_cols >= 32 && local_cols <= 256 && supports_ct_pretranspose();
    MpiDenseStrip left(engine.mpi_dense_payload), right(engine.mpi_dense_payload);
    Buffer<double> a, b, result;
    auto *matrix = output;
    if (!reuse_output) {
        result.reserve(size_t(m) * n);
        matrix = result.ptr();
    }

    std::vector<DenseProductBand> bands;
    if (upper && y) {
        const auto &row_ids = grid.row_atoms(), &col_ids = grid.col_atoms();
        for (int first_col = 0; first_col < local_cols; first_col += dense_product_band) {
            const int end = std::min(local_cols, first_col + dense_product_band);
            const auto row_end = std::upper_bound(row_ids.begin(), row_ids.end(), col_ids[end - 1]);
            if (row_end != row_ids.begin())
                bands.push_back({0, first_col * cols, int(row_end - row_ids.begin()) * rows,
                                 (end - first_col) * cols});
        }
    } else if (upper) {
        for (int first = 0; first < local_rows; first += dense_product_band) {
            const int col = first_upper_column(grid, first);
            if (col < local_cols)
                bands.push_back({first * rows, col * cols,
                                 std::min(dense_product_band, local_rows - first) * rows,
                                 (local_cols - col) * cols});
        }
    } else {
        bands.push_back({0, 0, m, n});
    }

    int transposed_panels = 0;
    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(atoms - begin, width), k = count * inner;
        const double *left_tiles = left.get(grid, first, rows * inner, true, begin, count);
        const double *right_tiles = right.get(grid, second, inner * cols, false, begin, count);
        a.reserve(size_t(m) * k);
        b.reserve(size_t(k) * n);
        const bool transpose_left = closure_nt && (count == 16 || count == 32);
        if (transpose_left) {
            ++transposed_panels;
            const dim3 blocks((fused + 31) / 32, (local_rows + 3) / 4, count);
            if (kind == Product::CT)
                pack_mpi_closure_left<true><<<blocks, 256>>>(left_tiles, a.ptr(), local_rows);
            else
                pack_mpi_closure_left<false><<<blocks, 256>>>(left_tiles, a.ptr(), local_rows);
        } else {
            pack_mpi_product<<<(m*k+255)/256, 256>>>(left_tiles, a.ptr(), local_rows, count,
                                                      rows, inner, true, kind == Product::CT);
        }
        check(GPU_RUNTIME(GetLastError)());
        pack_mpi_product<<<(k*n+255)/256, 256>>>(right_tiles, b.ptr(), local_cols, count,
                                                  inner, cols, false, y);
        check(GPU_RUNTIME(GetLastError)());
        // B^T A^T is column-major. The alternate pack stores A in column-major order.
        const auto op = transpose_left ? gpu::transpose : gpu::no_transpose;
        const auto *beta = begin == 0 ? &zero : &one;
        for (const auto &band : bands) {
            const auto *left = a.ptr() + (transpose_left ? size_t(band.first_row) : size_t(band.first_row) * k);
            blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, op,
                 band.columns, band.rows, k, &one, b.ptr() + band.first_col, n,
                 left, transpose_left ? m : k, beta,
                 matrix + size_t(band.first_row) * n + band.first_col, n));
        }
    }
    if (reuse_output) {
        scatter_mpi_product_in_place(output, local_rows, local_cols, rows, cols, y);
        return;
    }
    if (!x && !y && grid.rank() == 0 && experiment_flag("GDLA_DENSE22_AUDIT"))
        std::fprintf(stderr, "GDLA_MPI_CLOSURE_LAYOUT kind=%s local=%dx%d panel=%d transposed_panels=%d\n",
                     kind == Product::HC ? "HC" : "CT", local_rows, local_cols, width, transposed_panels);
    scatter_mpi_product<<<(m*n+255)/256, 256>>>(matrix, output, local_rows, local_cols,
                                                rows, cols, y, !x && !y, grid.myrow(), grid.mycol(),
                                                upper ? grid.nrows() : 0, grid.ncols());
    check(GPU_RUNTIME(GetLastError)());
}

// Consume the same packed C strip for both signed X fields. Keep each
// sign's GEMM accumulation in its X buffer and reuse one scratch buffer
// to permute the two completed fields back to atom-pair tile order.
void mpi_dense_x_pair(const Grid &grid, const double *coeff, const Buffer<double> (&g)[2],
                      Buffer<double> (&x)[2], int width, Engine &engine) {
    constexpr int ao = dense22::ao, fused = dense22::aux * ao;
    const int nr = grid.row_atoms().size(), nc = grid.col_atoms().size();
    const int m = nr * fused, n = nc * ao, atoms = grid.atoms().size();
    const double one = 1.0, zero = 0.0;
    MpiDenseStrip left(engine.mpi_dense_payload), right(engine.mpi_dense_payload);
    Buffer<double> packed_c, packed_g;
    packed_c.reserve(size_t(m) * width * ao);
    packed_g.reserve(size_t(n) * width * ao);
    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(atoms - begin, width), k = count * ao;
        const auto *cs = left.get(grid, coeff, fused * ao, true, begin, count);
        pack_mpi_product<<<(m*k+255)/256,256>>>(cs, packed_c.ptr(), nr, count, fused, ao, true, false);
        check(GPU_RUNTIME(GetLastError)());
        for (int sign = 0; sign < 2; ++sign) {
            const auto *gs = right.get(grid, g[sign].ptr(), ao * ao, false, begin, count);
            pack_mpi_product<<<(k*n+255)/256,256>>>(gs, packed_g.ptr(), nc, count, ao, ao, false, false);
            check(GPU_RUNTIME(GetLastError)());
            blas(GPU_BLAS(Dgemm)(engine.handle, gpu::no_transpose, gpu::no_transpose,
                n, m, k, &one, packed_g.ptr(), n, packed_c.ptr(), k,
                begin == 0 ? &zero : &one, x[sign].ptr(), n));
        }
    }
    for (auto &field : x)
        scatter_mpi_product_in_place(field.ptr(), nr, nc, fused, ao, false);
}

__device__ int transpose_slice_value(int index, int words, int stride, int residue) {
    return (index / words * stride + residue) * words + index % words;
}

__global__ void add_symmetric_crossed_sigma(const double *sigma21, const double *peer,
                                           double *output, int local_atoms, int stride, int residue) {
    constexpr int ao = dense22::ao, words = ao * ao;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= local_atoms * local_atoms * words) return;
    const int q = i % ao, p = i / ao % ao;
    const int b = i / words % local_atoms, a = i / (words * local_atoms);
    const int mirror = ((b * local_atoms + a) * ao + q) * ao + p;
    const int destination = transpose_slice_value(i, words, stride, residue);
    output[destination] += sigma21[destination] + peer[mirror];
}

__global__ void fill_term22_lower(double *output, const double *peer, int local_atoms,
                                  int row, int col, int column_stride, int stride, int residue) {
    constexpr int ao = dense22::ao, words = ao * ao;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= local_atoms * local_atoms * words) return;
    const int q = i % ao, p = i / ao % ao;
    const int b = i / words % local_atoms, a = i / (words * local_atoms);
    if (column_stride * stride * a + row > column_stride * (b * stride + residue) + col)
        output[transpose_slice_value(i, words, stride, residue)] =
            peer[((b * local_atoms + a) * ao + q) * ao + p];
}

__global__ void pack_transpose_slice(const double *field, double *packed, int words_per_tile,
                                      int words, int stride, int residue) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) packed[i] = field[transpose_slice_value(i, words_per_tile, stride, residue)];
}

// For R = stride * C, rank (r,c) has a square slice for each column residue.
// Its transpose goes to (c + C * residue, r % C). Round t chooses
// residue = t - r / C modulo stride, so each exchange has a matching peer.
class MpiSigmaTranspose {
    const Grid &grid_;
    int stride_, slice_words_, words_per_tile_;
    Buffer<double> packed_, received_;

public:
    MpiSigmaTranspose(const Grid &grid, int words_per_tile)
        : grid_(grid), stride_(grid.nrows() / grid.ncols()),
          slice_words_(grid.row_atoms().size() * grid.row_atoms().size() * words_per_tile),
          words_per_tile_(words_per_tile) {}

    template<class Visit>
    void visit(const double *local, const char *stage, int sign, bool audit, Visit consume) {
        const int columns = grid_.ncols();
        for (int round = 0; round < stride_; ++round) {
            const int residue = (round + stride_ - grid_.myrow() / columns) % stride_;
            const int peer = (grid_.mycol() + columns * residue) * columns + grid_.myrow() % columns;
            const double *send = local;
            if (stride_ > 1) {
                packed_.reserve(slice_words_);
                pack_transpose_slice<<<(slice_words_ + 255) / 256, 256>>>(
                    local, packed_.ptr(), words_per_tile_, slice_words_, stride_, residue);
                check(GPU_RUNTIME(GetLastError)());
                send = packed_.ptr();
            }
            const double *mirror = send;
            if (peer != grid_.rank()) {
                received_.reserve(slice_words_);
                exchange_panel(peer, send, received_.ptr(), slice_words_);
                mirror = received_.ptr();
                if (audit)
                    std::fprintf(stderr,"GDLA_MPI_%s_EXCHANGE rank=%d sign=%d bytes=%zu transport=%s\n",
                                 stage,grid_.rank(),sign,size_t(slice_words_) * sizeof(double),panel_transport_name());
            }
            consume(mirror, stride_, residue);
        }
    }
};

constexpr int symmetry_check_threads = 128;

__global__ void tile_transpose_errors(const double *local, const double *peer, int atoms,
                                      int basis, double *errors, int stride, int residue) {
    const int tile = blockIdx.x, thread = threadIdx.x;
    const int words = basis * basis;
    const int other_tile = (tile % atoms) * atoms + tile / atoms;
    __shared__ double differences[symmetry_check_threads];
    __shared__ double scales[symmetry_check_threads];
    double difference = 0., scale = 0.;
    for (int index = thread; index < words; index += blockDim.x) {
        const int transposed = (index % basis) * basis + index / basis;
        const double a = local[size_t(tile * stride + residue) * words + index];
        const double b = peer[size_t(other_tile) * words + transposed];
        if (!isfinite(a) || !isfinite(b)) {
            difference = INFINITY;
            continue;
        }
        difference = fmax(difference, fabs(a - b));
        scale = fmax(scale, fmax(fabs(a), fabs(b)));
    }
    differences[thread] = difference;
    scales[thread] = scale;
    for (int step = symmetry_check_threads / 2; step > 0; step /= 2) {
        __syncthreads();
        if (thread < step) {
            differences[thread] = fmax(differences[thread], differences[thread + step]);
            scales[thread] = fmax(scales[thread], scales[thread + step]);
        }
    }
    if (thread == 0)
        errors[tile * stride + residue] = scales[0] > 0. ? differences[0] / scales[0] : differences[0];
}

// Compare populated device fields after screening, including implicit zeros.
// Per-block scaling prevents large blocks from masking a weak asymmetric one.
bool verify_cwcg_symmetry(const Grid &grid, const double *w, const Buffer<double> (&g)[2]) {
    const int atoms = static_cast<int>(grid.row_atoms().size()), slice_cells = atoms * atoms;
    const size_t cells = grid.row_atoms().size() * grid.col_atoms().size();
    size_t free_bytes = 0, total_bytes = 0;
    const size_t exchange = cells * dense22::aux * dense22::aux * sizeof(double);
    int room = GPU_RUNTIME(MemGetInfo)(&free_bytes, &total_bytes) == gpu::success &&
               free_bytes >= exchange + cells * sizeof(double);
    if (MPI_Allreduce(MPI_IN_PLACE, &room, 1, MPI_INT, MPI_MIN, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to check Gamma CWCG symmetry workspace");
    if (!room) return false;

    const std::array<const double *, 3> fields{w, g[0].ptr(), g[1].ptr()};
    const std::array<int, 3> bases{dense22::aux, dense22::ao, dense22::ao};
    Buffer<double> errors;
    errors.reserve(cells);
    std::vector<double> tile_errors(cells);
    std::array<double, 3> maxima{};
    for (size_t field = 0; field < fields.size(); ++field) {
        const int basis = bases[field];
        MpiSigmaTranspose transpose(grid, basis * basis);
        transpose.visit(fields[field], "SYMMETRY", static_cast<int>(field), false,
            [&](const double *peer, int stride, int residue) {
                tile_transpose_errors<<<slice_cells, symmetry_check_threads>>>(
                    fields[field], peer, atoms, basis, errors.ptr(), stride, residue);
                check(GPU_RUNTIME(GetLastError)());
            });
        check(GPU_RUNTIME(Memcpy)(tile_errors.data(), errors.ptr(), cells * sizeof(double),
                                  gpu::device_to_host));
        maxima[field] = *std::max_element(tile_errors.begin(), tile_errors.end());
    }
    if (MPI_Allreduce(MPI_IN_PLACE, maxima.data(), static_cast<int>(maxima.size()),
                      MPI_DOUBLE, MPI_MAX, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to verify Gamma CWCG input symmetry");

    constexpr double tolerance = 1.e-11;
    const bool symmetric = std::all_of(maxima.begin(), maxima.end(),
                                       [](double error) { return error <= tolerance; });
    if (grid.rank() == 0 && experiment_flag("GDLA_DENSE22_AUDIT"))
        std::fprintf(stderr, "GDLA_CWCG_SYMMETRY accepted=%d W=%.6g G0=%.6g G1=%.6g\n",
                     int(symmetric), maxima[0], maxima[1], maxima[2]);
    return symmetric;
}

void mirror_mpi_term22(const Grid &grid, Buffer<double> (&out)[2]) {
    constexpr int ao = dense22::ao;
    const int local_atoms = grid.row_atoms().size(), words = local_atoms * local_atoms * ao * ao;
    MpiSigmaTranspose transpose(grid,ao*ao);
    const bool audit = experiment_flag("GDLA_DENSE22_AUDIT");
    for (int sign = 0; sign < 2; ++sign) {
        auto *local = out[sign].ptr();
        transpose.visit(local,"TERM22",sign,audit,[&](const double *peer, int stride, int residue) {
            fill_term22_lower<<<(words+255)/256,256>>>(
                local,peer,local_atoms,grid.myrow(),grid.mycol(),grid.ncols(),stride,residue);
            check(GPU_RUNTIME(GetLastError)());
        });
    }
}

// Both signs have the same atom ownership and use the same transpose schedule.
void add_mpi_symmetric_crossed(const Grid &grid, const double *coeff, Buffer<double> (&h)[2],
                             Buffer<double> (&out)[2], int width, Engine &engine) {
    constexpr int ao = dense22::ao, tile = dense22::tile;
    const int local_atoms = grid.row_atoms().size();
    const size_t cells = grid.row_atoms().size() * grid.col_atoms().size();
    const int slice_words = local_atoms * local_atoms * ao * ao;
    const size_t words = cells * ao * ao;
    MpiSigmaTranspose transpose(grid,ao*ao);
    Buffer<double> sigma21;
    sigma21.reserve(words);
    const bool audit = experiment_flag("GDLA_DENSE22_AUDIT");
    for (int sign = 0; sign < 2; ++sign) {
        check(GPU_RUNTIME(Memset)(sigma21.ptr(),0,words*sizeof(double)));
        mpi_dense_product(grid,h[sign].ptr(),coeff,Product::HC,sigma21.ptr(),width,engine);
        transpose.visit(sigma21.ptr(),"SIGMA21",sign,audit,[&](const double *mirror, int stride, int residue) {
            add_symmetric_crossed_sigma<<<(slice_words+255)/256,256>>>(
                sigma21.ptr(),mirror,out[sign].ptr(),local_atoms,stride,residue);
            check(GPU_RUNTIME(GetLastError)());
        });
        // Reuse the H21 buffer to accumulate H11 independently.
        check(GPU_RUNTIME(Memset)(h[sign].ptr(),0,cells*tile*sizeof(double)));
    }
}
