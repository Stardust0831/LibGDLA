#pragma once

#include <cstddef>

namespace gdla::contractions::periodic_detail {

// Both views use the same logical indices (auxiliary, partner AO, local AO).
// The strides are in scalar elements. A missing source represents a zero tile.
struct ChiCopy {
    const void* source;
    void* target;
    std::size_t source_stride[3];
    std::size_t target_stride[3];
    int extent[3];
};

void copy_chi_tiles(void* stream,const ChiCopy* device_copies,std::size_t count,
                    std::size_t largest_tile,int scalar_bytes);

// All offsets are inside the int-bounded X arena. One destination has
// one writer. Its source is a direct GEMM result, never another image.
struct ChiXRow { int begin,end; };
struct ChiXEntry { int index; double weight; };
struct ChiXJob { int src,dst,start[3],dim[3]; };

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline double chi_x_element(const ChiXJob& job,const ChiXRow* rows,const ChiXEntry* entries,
                            const double* src,int u,int j,int p) {
    const auto a=rows[job.start[0]+u],b=rows[job.start[1]+j],c=rows[job.start[2]+p];
    double value=0;
    for (int i=a.begin;i<a.end;++i) {
        double partner=0;
        for (int k=b.begin;k<b.end;++k) {
            const int base=(entries[i].index*job.dim[1]+entries[k].index)*job.dim[2];
            double local=0;
            for (int l=c.begin;l<c.end;++l)
                local+=entries[l].weight*src[base+entries[l].index];
            partner+=entries[k].weight*local;
        }
        value+=entries[i].weight*partner;
    }
    return value;
}

void restore_chi_x(void* stream,double* x,const ChiXJob* jobs,std::size_t count,
                   const ChiXRow* rows,const ChiXEntry* entries);

struct BlockNormSpec {
    const void* data;
    std::size_t size;
};

void compute_block_max_norms(void* stream,const BlockNormSpec* device_specs,
                             std::size_t count,int scalar_bytes,
                             double* device_norms);

} // namespace gdla::contractions::periodic_detail
