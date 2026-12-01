// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "GW_Block2D.h"
#include <array>
#if DDLA_HAS_GPU
#include "GPU_Backend.h"
#include <exception>
#include <memory>
#include <optional>
#endif

namespace gdla::contractions::detail { namespace Loop3 {
using namespace Pair2D;
using Dims = std::array<Sizes,3>;

namespace detail {
struct GemmJob {
    const double *a, *b;
    double *out;
    int m,n,k;
};


#if DDLA_HAS_GPU
class GPUAtomPairBatches {
public:
    explicit GPUAtomPairBatches(GPU_Backend::Queue queue) : queue(queue) {}
    GPUAtomPairBatches(const GPUAtomPairBatches&) = delete;
    GPUAtomPairBatches& operator=(const GPUAtomPairBatches&) = delete;
    ~GPUAtomPairBatches() {
        ddla::ddlaSynchronize(queue);
        if (device_values) ddla::ddlaFree(queue, device_values);
        if (device_pointers) ddla::ddlaFree(queue, device_pointers);
    }

    void multiply(const std::vector<GemmJob>& jobs, bool ta, bool tb) {
        std::map<std::array<int, 3>, std::vector<const GemmJob*>> groups;
        for (const auto& job : jobs) groups[{job.m, job.n, job.k}].push_back(&job);
        // Target 64 MiB of matrix storage. Run a larger product by itself.
        constexpr std::size_t target_elements = 8u << 20;
        for (const auto& group : groups) {
            const auto [m, n, k] = group.first;
            const auto& items = group.second;
            const std::size_t a = std::size_t(m) * k, b = std::size_t(k) * n, c = std::size_t(m) * n;
            const auto limit = std::max<std::size_t>(1, target_elements / (a + b + c));
            for (std::size_t first = 0; first < items.size();) {
                const auto count = std::min(limit, items.size() - first);
                const auto input_count = count * (a + b);
                const auto output_count = count * c;
                const auto total = input_count + output_count;
                if (total > host_values.max_size())
                    throw std::length_error("Loop3 GPU batch exceeds supported storage");
                host_values.resize(std::max(input_count, output_count));
                host_pointers.resize(3 * count);
                reserve(device_values, value_capacity, total);
                reserve(device_pointers, pointer_capacity, host_pointers.size());
                for (std::size_t i = 0; i < count; ++i) {
                    const auto* job = items[first + i];
                    const auto left = i * a, right = count * a + i * b;
                    std::copy_n(job->a, a, host_values.data() + left);
                    std::copy_n(job->b, b, host_values.data() + right);
                    host_pointers[i] = device_values + left;
                    host_pointers[count + i] = device_values + right;
                    host_pointers[2 * count + i] = device_values + input_count + i * c;
                }
                GPU_Backend::upload(input_count, host_values.data(), device_values, queue);
                GPU_Backend::upload(host_pointers.size(), host_pointers.data(), device_pointers, queue);
                // Row-major C = A B becomes column-major C^T = B^T A^T.
                ddla::gemmBatched(queue, tb ? 'T' : 'N', ta ? 'T' : 'N', n, m, k, 1.0,
                                  device_pointers + count, tb ? k : n,
                                  device_pointers, ta ? m : k, 0.0,
                                  device_pointers + 2 * count, n, static_cast<int>(count));
                GPU_Backend::download(output_count, device_values + input_count, host_values.data(), queue);
                GPU_Backend::sync(queue);
                for (std::size_t i = 0; i < count; ++i)
                    for (std::size_t j = 0; j < c; ++j)
                        items[first + i]->out[j] += host_values[i * c + j];
                first += count;
            }
        }
    }

private:
    GPU_Backend::Queue queue;
    double* device_values = nullptr;
    double** device_pointers = nullptr;
    std::size_t value_capacity = 0, pointer_capacity = 0;
    std::vector<double> host_values;
    std::vector<double*> host_pointers;

    template<class T>
    void reserve(T*& data, std::size_t& capacity, std::size_t count) {
        if (count <= capacity) return;
        GPU_Backend::free(data, queue);
        data = nullptr;
        capacity = 0;
        GPU_Backend::allocate(&data, count, queue);
        capacity = count;
    }

};

class GPUProducts {
public:
    explicit GPUProducts(MPI_Comm comm) : context(comm) {}

    void gemm_block_cyclic(const BlockCyclic::Matrix& a, const BlockCyclic::Matrix& b,
                           BlockCyclic::Matrix& c) {
        if (!summa_workspace) summa_workspace.emplace(context.queue());
        BlockCyclic::detail::gemm_gpu(a, b, c, *summa_workspace, 0.0);
    }

    void release_atom_pair_workspace() { atom_pair_batches.reset(); }

    void release_workspace() {
        atom_pair_batches.reset();
        summa_workspace.reset();
    }

    void run(const std::vector<GemmJob>& jobs, bool ta, bool tb, MPI_Comm comm) {
        std::exception_ptr error;
        try {
            if (!jobs.empty()) {
                if (!atom_pair_batches) atom_pair_batches.emplace(context.queue());
                atom_pair_batches->multiply(jobs, ta, tb);
            }
        } catch (...) {
            error = std::current_exception();
        }
        int failed = static_cast<bool>(error);
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
        if (error) std::rethrow_exception(error);
        if (failed) throw std::runtime_error("Loop3 GPU GEMM failed on a peer rank");
    }

private:
    GPU_Backend::Context context;
    std::optional<BlockCyclic::detail::GPUSummaWorkspace> summa_workspace;
    std::optional<GPUAtomPairBatches> atom_pair_batches;
};
#endif

inline Sizes compound(const Sizes& a,const Sizes& b) {
    Sizes sizes;
    for (auto item:a) sizes.emplace(item.first,item.second*b.at(item.first));
    return sizes;
}

class Products {
    const Grid& grid;
    const BlockCyclic::Layout* layout;
    std::map<int,std::size_t> atom_index;
#if DDLA_HAS_GPU
    std::unique_ptr<GPUProducts> gpu_products;
#endif
    Block2D::Axis axis(const Sizes& dims) const {
        Block2D::Axis a;
        for (int i:grid.atoms()) a.append(dims.at(i));
        return a;
    }
public:
    explicit Products(const Grid& grid)
        : grid(grid), layout(nullptr) {
        for (int atom:grid.atoms()) atom_index.emplace(atom,atom_index.size());
    }
    void set_layout(const BlockCyclic::Layout* value) { layout=value; }
    void enable_gpu() {
#if DDLA_HAS_GPU
        gpu_products = std::make_unique<GPUProducts>(grid.comm());
#else
        throw std::invalid_argument("Loop3 GPU products require the LibDDLA GPU build");
#endif
    }
    void release_atom_pair_workspace() {
#if DDLA_HAS_GPU
        if (gpu_products) gpu_products->release_atom_pair_workspace();
#endif
    }
    void release_gpu_workspace() {
#if DDLA_HAS_GPU
        if (gpu_products) gpu_products->release_workspace();
#endif
    }
    // Outer matrix indices are atom IDs with an arbitrary local basis width.
    // A transposed operand keeps its native key and contiguous storage.
    Map operator()(const Map& a,bool ta,const Map& b,bool tb,
                   const Sizes& rows,const Sizes& inner,const Sizes& cols) {
        if (layout) {
            const auto r=axis(rows), k=axis(inner), c=axis(cols);
            using Orientation=Block2D::detail::Orientation;
            BlockCyclic::Matrix product(*layout,r.size(),c.size());
            {
                auto left=Block2D::from_pairs_oriented(*layout,atom_index,a,Orientation{ta?k:r,ta?r:k,false,'G'},ta);
                auto right=Block2D::from_pairs_oriented(*layout,atom_index,b,Orientation{tb?c:k,tb?k:c,false,'G'},tb);
#if DDLA_HAS_GPU
                if (gpu_products)
                    gpu_products->gemm_block_cyclic(left, right, product);
                else
#endif
                    BlockCyclic::gemm(left, right, product);
            }
            return Block2D::to_pairs_oriented(grid,*layout,product,Orientation{r,c,false,'G'},
                [&](std::size_t i,std::size_t j){ return Shape_Vector{r.width(i),c.width(j)}; });
        }
        auto result=Pair2D::detail::slots(grid);
        Grid::PackedPanel lp,rp;
        std::vector<GemmJob> jobs;
        for (int mid:grid.atoms()) {
            grid.atom_panel(a,mid,ta?Scope::RowShared:Scope::Row,lp);
            grid.atom_panel(b,mid,tb?Scope::ColumnShared:Scope::Column,rp);
            jobs.clear();
            std::size_t index=0;
            for (std::size_t x=0;x<grid.row_atoms().size();++x) for (std::size_t y=0;y<grid.col_atoms().size();++y,++index) {
                if (lp.offsets[x]==lp.offsets[x+1] || rp.offsets[y]==rp.offsets[y+1]) continue;
                const auto m=rows.at(grid.row_atoms()[x]), n=cols.at(grid.col_atoms()[y]);
                Pair2D::detail::allocate(result[index],{m,n});
                jobs.push_back({lp.values.data()+lp.offsets[x],rp.values.data()+rp.offsets[y],
                                result[index].ptr(),int(m),int(n),int(inner.at(mid))});
            }
#if DDLA_HAS_GPU
            if (gpu_products) {
                gpu_products->run(jobs, ta, tb, grid.comm());
                continue;
            }
#endif
            #pragma omp parallel for schedule(static)
            for (std::size_t t=0;t<jobs.size();++t) {
                const auto& j=jobs[t];
                Pair2D::gemm(ta,tb,j.m,j.n,j.k,j.a,j.b,j.out,1.);
            }
        }
        return Pair2D::detail::release(grid,result);
    }

};
} } }
