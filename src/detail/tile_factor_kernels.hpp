#pragma once

#include "kernels.hpp"
#include <gdla/matrix.hpp>

namespace gdla::detail {

// Pack logical entries only. A padded edge must never introduce a zero pivot.
// All LAPACK/BLAS operands below are column-major, regardless of source format.
template<class T>
void pack_factor_tile(const RI::Tensor<T>& tile, int m, int n, std::vector<T>& values) {
    values.resize(std::size_t(m) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            values[i + std::size_t(j) * m] = tile(i,j);
}

template<class T>
class TileFactorKernels {
public:
    explicit TileFactorKernels(ddla::DdlaHandle_t handle)
        : handle_(handle), device_data_(handle), device_diagonal_(handle), device_info_(handle),
          gpu_(ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU) {}

    ~TileFactorKernels() {
        // An exceptional backend return can leave a transfer borrowing host storage.
        if (gpu_) (void)ddla::ddlaSynchronize(handle_);
    }

    int factor(RI::Tensor<T>& tile, int m, int n, char uplo, bool lu) {
        pack_factor_tile(tile, m, n, values_);
        T* data = upload(device_data_, values_);
        int info = 0;
        if (lu) {
            info = lu_diagonal(m, n, data);
        } else {
            int* status = &info;
            if (gpu_) {
                device_info_.resize(1);
                status = device_info_.data();
            }
            ddla::potrf<T>(handle_, uplo, m, data, m, status);
            if (gpu_) download(&info, status, 1);
        }
        if (!info) unpack(tile, m, n);
        return info;
    }

    void set_diagonal(std::vector<T>& diagonal) {
        diagonal_ = upload(device_diagonal_, diagonal);
        // The caller owns the broadcast buffer, including on exception paths.
        if (gpu_) ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
    }

    void solve(RI::Tensor<T>& tile, int m, int n, char side, char uplo,
               char trans, char diag) {
        pack_factor_tile(tile, m, n, values_);
        T* data = upload(device_data_, values_);
        ddla::trsm<T>(handle_, side, uplo, trans, diag, m, n, T(1),
                      diagonal_, side == 'L' ? m : n, data, m);
        unpack(tile, m, n);
    }

private:
    ddla::DdlaHandle_t handle_;
    ddla::vector<T> device_data_, device_diagonal_;
    ddla::vector<int> device_info_;
    bool gpu_;
    std::vector<T> values_, pivots_;
    T* diagonal_ = nullptr;

    T* upload(ddla::vector<T>& device, std::vector<T>& host) {
        if (!gpu_) return host.data();
        device.clear();
        device.resize(host.size());
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, device.data(), host.data(), host.size() * sizeof(T)));
        return device.data();
    }

    template<class V>
    void download(V* host, const V* device, std::size_t count) {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, host, device, count * sizeof(V)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
    }

    void unpack(RI::Tensor<T>& tile, int m, int n) {
        if (gpu_) download(values_.data(), device_data_.data(), values_.size());
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                tile(i,j) = values_[i + std::size_t(j) * m];
    }

    // LibDDLA exposes distributed pivot-free LU; its public local GETRF
    // performs pivoting. Use local TRSM and GEMM for the diagonal tile.
    int lu_diagonal(int m, int n, T* a) {
        const int d = std::min(m, n);
        for (int p = 0; p < d; ++p) {
            T* pivot = a + p + std::size_t(p) * m;
            if (!gpu_ && *pivot == T{}) return p+1;
            const int below = m-p-1, right = n-p-1;
            if (!below) continue;
            ddla::trsm<T>(handle_, 'R', 'U', 'N', 'N', below, 1, T(1), pivot, 1, pivot+1, m);
            if (right)
                ddla::gemm<T>(handle_, 'N', 'N', below, right, 1, T(-1), pivot+1, m,
                              pivot+m, m, T(1), pivot+m+1, m);
        }
        if (!gpu_) return 0;
        // Pivots before the first zero are computed exactly as in the checked
        // loop, so the first exact zero of the final diagonal is the failing
        // pivot. Later entries may be non-finite and are discarded.
        pivots_.resize(d);
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(handle_, pivots_.data(), sizeof(T), a,
                                            (std::size_t(m) + 1) * sizeof(T), sizeof(T), d));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
        for (int p = 0; p < d; ++p)
            if (pivots_[p] == T{}) return p+1;
        return 0;
    }
};

} // namespace gdla::detail
