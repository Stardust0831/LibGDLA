#pragma once

#include <ddla/ddla.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gdla::detail {

// Inputs are row-major and already have the requested transpose/conjugation.
// All C buffers in one call are disjoint and contain their previous partial sum.
// A positive ldc selects a column-major C, e.g. a Dense block, with logical
// m and n; ldb is then the row length of the padded B tile.
template<class T>
struct Product {
    int m, n, k;
    const T* a;
    const T* b;
    T* c;
    int ldb = 0, ldc = 0;
};

// Column-major outputs grouped by shape: C += alpha A^T B^T for row-major A, B.
// The caller supplies the pointer arrays BLAS reads for each group.
template<class T, class Launch>
void column_major_groups(std::vector<Product<T>>& jobs, Launch launch) {
    std::sort(jobs.begin(), jobs.end(), [](const Product<T>& x, const Product<T>& y) {
        return std::tie(x.m, x.n, x.k, x.ldb, x.ldc) < std::tie(y.m, y.n, y.k, y.ldb, y.ldc);
    });
    for (std::size_t first = 0; first < jobs.size();) {
        std::size_t last = first + 1;
        while (last < jobs.size() && last - first < INT_MAX &&
               std::tie(jobs[last].m, jobs[last].n, jobs[last].k, jobs[last].ldb, jobs[last].ldc) ==
                   std::tie(jobs[first].m, jobs[first].n, jobs[first].k, jobs[first].ldb, jobs[first].ldc))
            ++last;
        launch(first, last);
        first = last;
    }
}

template<class T>
class BatchKernel {
public:
    explicit BatchKernel(ddla::DdlaHandle_t handle)
        : handle_(handle), device_values_(handle),
          device_pointers_(handle), device_dims_(handle) {}

    void accumulate(const std::vector<Product<T>>& jobs, T alpha) {
        if (jobs.empty() || alpha == T{}) return;
        for (const auto& job : jobs) {
            if (job.m <= 0 || job.n <= 0 || job.k <= 0 || !job.a || !job.b || !job.c)
                throw std::invalid_argument("invalid local tile product");
        }
#if DDLA_HAS_GPU
        if (ddla::ddlaGetBackend(handle_) == ddla::DdlaBackend::GPU) {
            std::size_t first = 0;
            while (first < jobs.size()) {
                // Bound staging memory even when a panel has many output tiles.
                // A single larger tile product always fits in its own batch.
                constexpr std::size_t budget = 32u * 1024u * 1024u / sizeof(T);
                std::size_t used = 0, last = first;
                while (last < jobs.size() && last - first < INT_MAX) {
                    const auto& p = jobs[last];
                    const auto need = footprint(p);
                    if (last != first && (used >= budget || need > budget - used)) break;
                    used += need;
                    ++last;
                }
                gpu_batch(jobs, first, last, alpha);
                first = last;
            }
            return;
        }
#endif
        using Shape = std::array<int, 3>;
        std::map<Shape, std::vector<const Product<T>*>> groups;
        for (const auto& p : jobs) groups[{p.m, p.n, p.k}].push_back(&p);
        for (const auto& group : groups) {
            const auto& shape = group.first;
            const auto& items = group.second;
            std::size_t first = 0;
            while (first < items.size()) {
                const int count = static_cast<int>(std::min<std::size_t>(items.size() - first, INT_MAX));
                const std::size_t batch = static_cast<std::size_t>(count);
                inputs_.resize(2 * batch);
                outputs_.resize(batch);
                for (int i = 0; i < count; ++i) {
                    const auto& p = *items[first + i];
                    inputs_[i] = p.b;
                    inputs_[batch + i] = p.a;
                    outputs_[i] = p.c;
                }
                // Column-major C^T = B^T A^T consumes row-major buffers directly.
                ddla::gemmBatched<T>(handle_, 'N', 'N', shape[1], shape[0], shape[2],
                                     alpha, inputs_.data(), shape[1], inputs_.data() + batch,
                                     shape[2], T(1), outputs_.data(), shape[1], count);
                first += batch;
            }
        }
    }

private:
    ddla::DdlaHandle_t handle_;
    std::vector<const T*> inputs_;
    std::vector<T*> outputs_;
    ddla::vector<T> device_values_;
    ddla::vector<T*> device_pointers_;
    ddla::vector<int> device_dims_;

#if DDLA_HAS_GPU
    std::vector<T> host_values_;
    std::vector<T*> pointers_;
    std::vector<int> dims_;
    std::vector<std::size_t> input_offsets_;
    std::unordered_map<const T*, std::pair<std::size_t, std::size_t>> packed_inputs_;

    static std::size_t entries(int rows, int cols) {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    }
    static std::size_t footprint(const Product<T>& p) {
        const auto a = entries(p.m, p.k), b = entries(p.k, p.n), c = entries(p.m, p.n);
        const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
        if (a > limit || b > limit - a || c > limit - a - b)
            throw std::length_error("tile product exceeds addressable storage");
        return a + b + c;
    }
    std::size_t pack_input(const T* data, std::size_t size) {
        // A row or column panel is shared by several C tiles on this rank.
        const auto cached = packed_inputs_.find(data);
        if (cached != packed_inputs_.end() && cached->second.second == size)
            return cached->second.first;
        const auto offset = host_values_.size();
        host_values_.insert(host_values_.end(), data, data + size);
        packed_inputs_[data] = {offset, size};
        return offset;
    }
    void gpu_batch(const std::vector<Product<T>>& jobs, std::size_t first,
                   std::size_t last, T alpha) {
        const auto batch = last - first;
        const auto count = static_cast<int>(batch);
        packed_inputs_.clear();
        host_values_.clear();
        pointers_.resize(3 * batch);
        input_offsets_.resize(2 * batch);
        dims_.resize(3 * batch);
        bool uniform = true;
        for (std::size_t i = 0; i < batch; ++i) {
            const auto& p = jobs[first + i];
            input_offsets_[i] = pack_input(p.b, entries(p.k, p.n));
            input_offsets_[batch + i] = pack_input(p.a, entries(p.m, p.k));
            dims_[i] = p.n;
            dims_[batch + i] = p.m;
            dims_[2 * batch + i] = p.k;
            uniform = uniform && p.n == jobs[first].n && p.m == jobs[first].m && p.k == jobs[first].k;
        }
        const auto output_start = host_values_.size();
        for (std::size_t i = first; i < last; ++i) {
            const auto& p = jobs[i];
            host_values_.insert(host_values_.end(), p.c, p.c + entries(p.m, p.n));
        }

        // clear() retains capacity while avoiding a copy of stale scratch on growth.
        device_values_.clear();
        device_pointers_.clear();
        device_dims_.clear();
        device_values_.resize(host_values_.size());
        device_pointers_.resize(pointers_.size());
        if (!uniform) device_dims_.resize(dims_.size());

        auto offset = output_start;
        for (std::size_t i = 0; i < batch; ++i) {
            pointers_[i] = device_values_.data() + input_offsets_[i];
            pointers_[batch + i] = device_values_.data() + input_offsets_[batch + i];
            pointers_[2 * batch + i] = device_values_.data() + offset;
            offset += entries(jobs[first + i].m, jobs[first + i].n);
        }
        try {
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, device_values_.data(), host_values_.data(),
                                              host_values_.size() * sizeof(T)));
            // A, B and C point into the same device allocation. Upload all
            // three pointer arrays together on the handle's stream.
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, device_pointers_.data(), pointers_.data(),
                                              pointers_.size() * sizeof(T*)));
            auto left = device_pointers_.data();
            auto right = left + batch;
            auto output = right + batch;
            if (uniform) {
                const auto& p = jobs[first];
                ddla::gemmBatched<T>(handle_, 'N', 'N', p.n, p.m, p.k, alpha,
                                     left, p.n, right, p.k, T(1), output, p.n, count);
            } else {
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, device_dims_.data(), dims_.data(),
                                                  dims_.size() * sizeof(int)));
                int* m = device_dims_.data();
                int* n = m + batch;
                int* k = n + batch;
                ddla::gemmVbatched<T>(handle_, 'N', 'N', m, n, k, alpha, left, m,
                                      right, k, T(1), output, m, count);
            }
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, host_values_.data() + output_start,
                                              device_values_.data() + output_start,
                                              (host_values_.size() - output_start) * sizeof(T)));
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
        } catch (...) {
            // Queued transfers may still refer to our host vectors on an error.
            (void)ddla::ddlaSynchronize(handle_);
            throw;
        }
        offset = output_start;
        for (std::size_t i = first; i < last; ++i) {
            const auto size = entries(jobs[i].m, jobs[i].n);
            std::copy_n(host_values_.data() + offset, size, jobs[i].c);
            offset += size;
        }
    }
#endif
};

#if DDLA_HAS_GPU
// A local staging failure must reach every rank before any caller enters the
// next collective or publishes its new C. Queued transfers borrow host buffers.
template<class Operation>
void dense_gpu_phase(ddla::DdlaHandle_t handle, Operation operation) {
    std::exception_ptr error;
    try {
        operation();
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
    } catch (...) {
        (void)ddla::ddlaSynchronize(handle);
        error = std::current_exception();
    }
    int failed = error ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, ddla::ddlaGetCommunicator(handle));
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("dense GPU GEMM failed on another MPI rank");
}
#endif

} // namespace gdla::detail
