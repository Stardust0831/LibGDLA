// Create the local BLAS queue before attaching it to a periodic solver.
#pragma once
#include "GPU_Backend.h"
#include "periodic_distribution.hpp"
#include <memory>

namespace gdla::contractions::periodic_detail {

inline std::shared_ptr<detail::GPU_Backend::Context> make_gpu_context(MPI_Comm comm, bool host_mpi) {
    Verdict verdict(comm);
    std::shared_ptr<detail::GPU_Backend::Context> context;
    verdict.run([&] {
        context=std::make_shared<detail::GPU_Backend::Context>();
        context->prepare(host_mpi);
        int devices=0;
        ddla::DDLA_CHECK(ddla::ddlaGetDeviceCount(context->queue(),&devices));
        if (devices<=0) throw std::runtime_error("Periodic contractions require a visible GPU");
    });
    verdict.agree();
    // LibDDLA coordinates failures within its collective setup.
    verdict.run([&] { context->connect(comm); });
    verdict.agree();
    return context;
}

} // namespace gdla::contractions::periodic_detail
