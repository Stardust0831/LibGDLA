// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdla::contractions::detail::Pair2D::rccl_panels {
inline void check_rccl(ncclResult_t result) {
    if (result != ncclSuccess)
        throw std::runtime_error(std::string("RCCL panel broadcast: ") + ncclGetErrorString(result));
}

inline void check_mpi(int result) {
    if (result != MPI_SUCCESS)
        throw std::runtime_error("MPI failed while preparing RCCL panels");
}

// RCCL disallows two ranks on the same device within a communicator. Keep
// the MPI path if a caller maps multiple ranks onto one accelerator.
inline bool distinct_devices(const Grid &grid) {
    int device, name_length;
    std::array<char, MPI_MAX_PROCESSOR_NAME + 32> id{};
    check_mpi(MPI_Get_processor_name(id.data(), &name_length));
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetPCIBusId(id.data() + MPI_MAX_PROCESSOR_NAME, 32, device) != hipSuccess)
        throw std::runtime_error("cannot identify the HIP device for RCCL");
    std::vector<decltype(id)> all(grid.size());
    check_mpi(MPI_Allgather(id.data(), id.size(), MPI_CHAR, all.data(), id.size(), MPI_CHAR, grid.comm()));
    std::sort(all.begin(), all.end());
    return std::adjacent_find(all.begin(), all.end()) == all.end();
}

class Communicators {
    const Grid &grid_;
    std::array<ncclComm_t, 2> group_{};
    static inline thread_local Communicators *active_ = nullptr;
    Communicators *previous_ = active_;
    int exceptions_ = std::uncaught_exceptions();

  public:
    explicit Communicators(const Grid &grid) : grid_(grid) {
        if (grid.size() == 1 || !distinct_devices(grid)) {
            active_ = nullptr;
            return;
        }
        for (int axis = 0; axis < 2; ++axis) {
            const bool row = axis == 0;
            const int rank = row ? grid.mycol() : grid.myrow();
            const int size = row ? grid.ncols() : grid.nrows();
            if (size == 1) continue;
            ncclUniqueId id;
            if (rank == 0) check_rccl(ncclGetUniqueId(&id));
            check_mpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, grid.panel_group(row)));
            check_rccl(ncclCommInitRank(&group_[axis], size, id, rank));
        }
        active_ = this;
    }
    Communicators(const Communicators &) = delete;
    Communicators &operator=(const Communicators &) = delete;
    static Communicators *active() { return active_; }

    // Device frees and communicator destruction can wait for outstanding
    // collectives. On a rank-local exception abort before that wait, using
    // the same failure policy as the enclosing distributed contraction.
    static void abort_if_unwinding() noexcept {
        if (active_ && std::uncaught_exceptions() > active_->exceptions_)
            MPI_Abort(active_->grid_.comm(), 74);
    }

    ~Communicators() {
        abort_if_unwinding();
        active_ = previous_;
        for (auto comm : group_)
            if (comm && ncclCommDestroy(comm) != ncclSuccess) MPI_Abort(grid_.comm(), 74);
    }

    void broadcast(double *data, size_t count, int root, bool row) const {
        if (auto comm = group_[row ? 0 : 1])
            check_rccl(ncclBroadcast(data, data, count, ncclDouble, root, comm, 0));
    }
};

struct Segment {
    const double *src;
    size_t offset, count;
};

__global__ void gather_field(double *out, const Segment *segments, size_t count) {
    for (size_t j = blockIdx.y; j < count; j += gridDim.y) {
        const auto seg = segments[j];
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < seg.count;
             i += size_t(gridDim.x) * blockDim.x)
            out[seg.offset + i] = seg.src[i];
    }
}

// Each strip has a unique root in its process row or column. Exchange the
// exact sparse offsets for several upcoming strips in one collective.
class OffsetWindow {
    std::vector<unsigned long long> offsets_;
    size_t next_ = 0, begin_ = 0, end_ = 0;

  public:
    template<class RootOffsets>
    void receive(const Grid &grid, bool row, int atom, std::vector<unsigned long long> &offsets,
                 RootOffsets root_offsets) {
        const auto &atoms = grid.atoms();
        const size_t width = offsets.size();
        if (next_ >= atoms.size() || atoms[next_] != atom)
            throw std::logic_error("nonsequential RCCL panel sweep");
        const int coord = row ? grid.mycol() : grid.myrow();
        if (next_ == end_) {
            const size_t capacity = std::max<size_t>(1, (512 * 1024) / width);
            const size_t mpi_limit = static_cast<size_t>(std::numeric_limits<int>::max()) / width;
            if (!mpi_limit) throw std::length_error("panel offset count exceeds MPI limit");
            begin_ = next_;
            end_ = begin_ + std::min({atoms.size() - begin_, size_t(64), capacity, mpi_limit});
            offsets_.assign((end_ - begin_) * width, 0);
            for (size_t k = begin_; k < end_; ++k)
                if (grid.panel_root(atoms[k], row) == coord)
                    root_offsets(k, offsets_.data() + (k - begin_) * width);
            check_mpi(MPI_Allreduce(MPI_IN_PLACE, offsets_.data(), static_cast<int>(offsets_.size()),
                                    MPI_UNSIGNED_LONG_LONG, MPI_MAX, grid.panel_group(row)));
        }
        if (grid.panel_root(atom, row) != coord)
            std::copy_n(offsets_.begin() + (next_ - begin_) * width, width, offsets.begin());
        ++next_;
    }
};
} // namespace gdla::contractions::detail::Pair2D::rccl_panels
