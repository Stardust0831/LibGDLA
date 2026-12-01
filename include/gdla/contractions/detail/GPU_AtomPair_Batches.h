// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include <ddla/ddla_config.h>

#if DDLA_HAS_GPU
#include "GPU_Backend.h"
#endif
#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <exception>

namespace gdla::contractions::detail { namespace Loop3 { namespace detail {

struct GemmJob {
    const double *a, *b;
    double *out;
    int m,n,k;
};


#if DDLA_HAS_GPU
struct GemmChainJob {
    const double *a, *b, *c;
    double* out;
    std::array<int, 3> first, second; // M, N, K for the two products
};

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

    void multiply_chain(const std::vector<GemmChainJob>& jobs, bool ta, bool tb,
                        bool transpose_intermediate, bool tc) {
        using Shape = std::array<int, 3>;
        std::map<std::pair<Shape, Shape>, std::vector<const GemmChainJob*>> groups;
        for (const auto& job : jobs) groups[{job.first, job.second}].push_back(&job);
        constexpr std::size_t target_elements = 8u << 20;
        for (const auto& group : groups) {
            const auto [m, n, k] = group.first.first;
            const auto [fm, fn, fk] = group.first.second;
            const auto& items = group.second;
            const std::array<std::size_t, 3> sizes{
                std::size_t(m) * k, std::size_t(k) * n, std::size_t(fk) * fn};
            const auto intermediate = std::size_t(m) * n, output = std::size_t(fm) * fn;
            const auto limit = std::max<std::size_t>(1, target_elements /
                (sizes[0] + sizes[1] + sizes[2] + intermediate + output));
            for (std::size_t first = 0; first < items.size();) {
                const auto count = std::min(limit, items.size() - first);
                std::vector<std::array<std::size_t, 3>> offsets(count);
                std::array<std::unordered_map<const double*, std::size_t>, 3> packed;
                host_values.clear();
                for (std::size_t i = 0; i < count; ++i) {
                    const auto& job = *items[first + i];
                    const std::array<const double*, 3> operands{job.a, job.b, job.c};
                    for (std::size_t j = 0; j < operands.size(); ++j) {
                        const auto found = packed[j].try_emplace(operands[j], host_values.size());
                        if (found.second)
                            host_values.insert(host_values.end(), operands[j], operands[j] + sizes[j]);
                        offsets[i][j] = found.first->second;
                    }
                }
                const auto input = host_values.size();
                const auto output_offset = input + count * intermediate;
                host_values.resize(std::max(input, count * output));
                host_pointers.resize(5 * count);
                reserve(device_values, value_capacity, output_offset + count * output);
                reserve(device_pointers, pointer_capacity, host_pointers.size());
                for (std::size_t i = 0; i < count; ++i) {
                    for (std::size_t j = 0; j < sizes.size(); ++j)
                        host_pointers[j * count + i] = device_values + offsets[i][j];
                    host_pointers[3 * count + i] = device_values + input + i * intermediate;
                    host_pointers[4 * count + i] = device_values + output_offset + i * output;
                }
                GPU_Backend::upload(input, host_values.data(), device_values, queue);
                GPU_Backend::upload(host_pointers.size(), host_pointers.data(), device_pointers, queue);
                ddla::gemmBatched(queue, tb ? 'T' : 'N', ta ? 'T' : 'N', n, m, k, 1.0,
                                  device_pointers + count, tb ? k : n, device_pointers, ta ? m : k,
                                  0.0, device_pointers + 3 * count, n, static_cast<int>(count));
                // The next product reinterprets the contiguous intermediate
                // with its own dimensions and consumes it on the same queue.
                ddla::gemmBatched(queue, tc ? 'T' : 'N', transpose_intermediate ? 'T' : 'N',
                                  fn, fm, fk, 1.0, device_pointers + 2 * count, tc ? fk : fn,
                                  device_pointers + 3 * count, transpose_intermediate ? fm : fk,
                                  0.0, device_pointers + 4 * count, fn, static_cast<int>(count));
                GPU_Backend::download(count * output, device_values + output_offset,
                                      host_values.data(), queue);
                GPU_Backend::sync(queue);
                for (std::size_t i = 0; i < count; ++i)
                    for (std::size_t j = 0; j < output; ++j)
                        items[first + i]->out[j] += host_values[i * output + j];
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

inline void check_batch_errors(const std::exception_ptr& error, MPI_Comm comm) {
    int failed = static_cast<bool>(error);
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("Loop3 GPU GEMM failed on a peer rank");
}

#endif
}}} // namespace gdla::contractions::detail::Loop3::detail
