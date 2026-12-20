#include "detail/atom_pair_gpu_api.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gdla::contractions::periodic_detail {
namespace {

// All views index the same raw [v,s,j] tensor. The two closures consume
// [j,v,s] and [s,v,j] respectively. Move whole scalars without arithmetic.
template<class Word>
__global__ void reorder(Word* out,const Word* in,unsigned v,unsigned s,unsigned j,
                        int before,int after) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=v*s*j) return;
    const unsigned l=t%j,x=(t/j)%s,h=t/(j*s);
    const unsigned a=(l*v+h)*s+x,b=(x*v+h)*j+l;
    out[after==1 ? a : after==2 ? b : t]=in[before==1 ? a : before==2 ? b : t];
}
} // namespace

void permute_gw_coeff(void* stream,void* scratch,void* block,int bytes,
                      int v,int s,int j,int before,int after) {
#if defined(__HIPCC__)
    auto queue=static_cast<hipStream_t>(stream);
#else
    auto queue=static_cast<cudaStream_t>(stream);
#endif
    // Arena::add already validates each block's element count against INT_MAX.
    const unsigned n=unsigned(v)*s*j;
    if (!n || before==after) return;
    const auto launch=[&](auto word) {
        using Word=decltype(word);
        reorder<Word><<<(n+255)/256,256,0,queue>>>(static_cast<Word*>(scratch),
            static_cast<const Word*>(block),v,s,j,before,after);
    };
    switch (bytes) {
    case 4: launch(std::uint32_t{}); break;
    case 8: launch(std::uint64_t{}); break;
    case 16: launch(uint4{}); break;
    default: throw std::invalid_argument("Unsupported periodic GW scalar size");
    }
    auto status=GPU_RUNTIME(GetLastError)();
    if (status==gpu::success)
        status=GPU_RUNTIME(MemcpyAsync)(block,scratch,std::size_t(n)*bytes,
                                        GPU_RUNTIME(MemcpyDeviceToDevice),queue);
    if (status!=gpu::success)
        throw std::runtime_error(std::string("Periodic GW coefficient permutation failed (")+
                                 GPU_RUNTIME(GetErrorString)(status)+")");
}

} // namespace gdla::contractions::periodic_detail
