// Collective, opt-in calibration on the solver's communicator and backend.
#pragma once
#include "periodic_gw_cost.hpp"
#include <ddla/ddla_config.h>
#if DDLA_HAS_GPU
#include "periodic_loop3_gpu.hpp"
#endif

namespace gdla::contractions::periodic_detail {

// Time the slowest rank in each round. Discard the warmup and take a median
// to keep BLAS startup and communicator initialization out of the weights.
template<class Probe>
double probe_seconds(MPI_Comm comm,Verdict& verdict,Probe probe) {
    std::array<double,3> samples{};
    for (int i=-1;i<3;++i) {
        MPI_Barrier(comm);
        const auto start=MPI_Wtime();
        verdict.run(probe);
        double elapsed=MPI_Wtime()-start;
        verdict.agree();
        if (i>=0) samples[i]=elapsed;
    }
    MPI_Allreduce(MPI_IN_PLACE,samples.data(),3,MPI_DOUBLE,MPI_MAX,comm);
    std::sort(samples.begin(),samples.end());
    return samples[1];
}

template<class T>
GwCostWeights calibrate_gw(MPI_Comm comm
#if DDLA_HAS_GPU
                           ,PeriodicLoop3Device<T>* device,PeriodicLoop3Transport<T>* transport
#endif
                           ) {
    constexpr int n=256,words=n*n;
    constexpr double bytes=words*sizeof(T);
    constexpr double flops=(std::is_same_v<T,double> ? 2. : 8.)*n*n*n;
    int rank=0,ranks=1;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&ranks);
    const int next=(rank+1)%ranks,prev=(rank+ranks-1)%ranks;
    Verdict verdict(comm);
    std::vector<T> a,b,c;
    verdict.run([&] {
        a.assign(words,T(0.25));
        b.assign(words,T(0.5));
        c.resize(words);
    });
    verdict.agree();
    double compute=0,copy=0,transfer=0;
#if DDLA_HAS_GPU
    if (device) {
        const auto q=device->queue();
        ddla::vector<T> x(q),y(q),z(q);
        verdict.run([&] {
            if (ranks>1 && !transport->ccl())
                throw std::logic_error("Multi-rank GW calibration requires CCL");
            x.resize(words); y.resize(words); z.resize(words);
            gpu::upload(words,a.data(),x.data(),q);
            gpu::upload(words,b.data(),y.data(),q);
            gpu::sync(q);
        });
        verdict.agree();
        compute=probe_seconds(comm,verdict,[&] {
            ddla::gemm(q,'N','N',n,n,n,T(1),x.data(),n,y.data(),n,T(0),z.data(),n);
            gpu::sync(q);
        });
        copy=probe_seconds(comm,verdict,[&] {
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(q,z.data(),x.data(),gpu::bytes<T>(words)));
            gpu::sync(q);
        });
        if (ranks>1) transfer=probe_seconds(comm,verdict,[&] {
            const PeriodicCCLTransfer send{next,x.data(),gpu::bytes<T>(words)};
            const PeriodicCCLTransfer recv{prev,z.data(),gpu::bytes<T>(words)};
            exchange_periodic_ccl(transport->ccl(),ddla::ddlaGetStream(q),&send,1,&recv,1);
            gpu::sync(q);
        });
    } else
#endif
    {
        compute=probe_seconds(comm,verdict,[&] {
            gemm(false,false,n,n,n,a.data(),b.data(),c.data());
        });
        copy=probe_seconds(comm,verdict,[&] {
            std::copy_n(a.data(),words,c.data());
        });
        if (ranks>1) transfer=probe_seconds(comm,verdict,[&] {
            if (MPI_Sendrecv(a.data(),words,datatype<T>(),next,0,c.data(),words,datatype<T>(),
                             prev,0,comm,MPI_STATUS_IGNORE)!=MPI_SUCCESS)
                throw std::runtime_error("GW calibration transfer failed");
        });
    }
    // The traffic model charges both endpoints. Both owned and received
    // intermediates incur a local memory pass, with traffic charged separately.
    return {compute/flops,transfer/(2*bytes),copy/bytes,copy/bytes};
}

} // namespace gdla::contractions::periodic_detail
