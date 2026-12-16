// Both GW half-products have the same three rotation axes as chi0 X.
// GW stores (auxiliary, local AO, partner AO), with partner AO contiguous.
#pragma once
#include "periodic_chi_stars.hpp"

namespace gdla::contractions::periodic_detail {

inline ChiXJob gw_x_job(const ChiXStars& stars,const Key& k,std::size_t src,std::size_t dst) {
    auto t=stars.job(k,src,dst);
    std::swap(t.dim[1],t.dim[2]);
    std::swap(t.start[1],t.start[2]);
    return t;
}

// Move images aside only when their source is in this same execution
// directory on the same owner. All ranks agree on the smaller term streams.
inline Directory split_gw_images(const ChiXStars& stars,Directory& direct) {
    Directory images;
    if (stars.empty()) return images;
    for (auto it=direct.begin();it!=direct.end();) {
        const auto* src=stars.source(it->first);
        const auto from=src ? direct.find(*src) : direct.end();
        if (from!=direct.end() && from->second==it->second)
            images.insert(direct.extract(it++));
        else ++it;
    }
    return images;
}

template<class T,class Local>
void restore_gw_images(const ChiXStars& stars,const Directory& images,int rank,Local& local) {
    struct Task { ChiXJob job; const T* src; T* dst; };
    std::vector<Task> tasks;
    for (const auto& [k,owner]:images) {
        if (owner!=rank) continue;
        const auto& src=local.at(*stars.source(k));
        auto& dst=local.try_emplace(k,src.shape).first->second;
        tasks.push_back({gw_x_job(stars,k,0,0),src.ptr(),dst.ptr()});
    }
    #pragma omp parallel for schedule(dynamic) if(tasks.size()>1)
    for (std::size_t i=0;i<tasks.size();++i) {
        const auto& [t,src,dst]=tasks[i];
        stars.restore_tile(t,src,dst);
    }
}

} // namespace gdla::contractions::periodic_detail
