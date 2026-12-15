// Optional crystal stars of the real X(A,K,V) half product.
#pragma once
#include "periodic_distribution.hpp"
#include "periodic_chi_copy.hpp"
#include <cmath>

namespace gdla::contractions::periodic_detail {

class ChiXStars {
    struct Image {
        Key source;
        std::array<int,3> axes;
    };
    std::map<Key,Image> images_;
    std::vector<int> starts_{0};
    std::vector<ChiXRow> rows_;
    std::vector<ChiXEntry> entries_;
public:
    // Matrix rows are destination components, columns are source components.
    template<class Element>
    int add_axis(int n,Element element) {
        if (n<=0 || rows_.size()>std::size_t(INT_MAX-n))
            throw std::invalid_argument("Invalid X rotation dimension");
        for (int i=0;i<n;++i) {
            int first=int(entries_.size());
            for (int j=0;j<n;++j) {
                const double v=element(i,j);
                if (!v) continue;
                if (!std::isfinite(v) || entries_.size()>=INT_MAX)
                    throw std::invalid_argument("Invalid X rotation coefficient");
                entries_.push_back({j,v});
            }
            if (first==int(entries_.size())) throw std::invalid_argument("Empty X rotation row");
            rows_.push_back({first,int(entries_.size())});
        }
        starts_.push_back(int(rows_.size()));
        return int(starts_.size()-2);
    }
    void add_image(Key target,Key source,int aux,int partner,int local) {
        if (!images_.emplace(target,Image{source,{aux,partner,local}}).second)
            throw std::invalid_argument("Duplicate X star image");
    }
    bool empty() const { return images_.empty(); }
    const auto& rows() const { return rows_; }
    const auto& entries() const { return entries_; }
    const Key* source(const Key& k) const {
        const auto it=images_.find(k);
        return it==images_.end()?nullptr:&it->second.source;
    }

    // Exact collective agreement: the omitted keys determine exchange counts.
    void validate(MPI_Comm comm,Cell period,const Basis& ao,const Basis& aux) const {
        Verdict verdict(comm);
        std::vector<double> spec;
        verdict.run([&] {
            spec.push_back(double(images_.size()));
            for (const auto& [dst,img]:images_) {
                const auto& src=img.source;
                if (src[0]!=dst[0] || src[1]!=dst[1] || images_.count(src) ||
                    displacement(cell(src),{},{},period)!=cell(src) ||
                    displacement(cell(dst),{},{},period)!=cell(dst))
                    throw std::invalid_argument("Invalid X star representative or image");
                spec.insert(spec.end(),dst.begin(),dst.end());
                spec.insert(spec.end(),src.begin(),src.end());
                const std::size_t dims[]{aux.at(dst[0]),ao.at(dst[1]),ao.at(dst[0])};
                for (int d=0;d<3;++d) {
                    const auto a=std::size_t(img.axes[d]);
                    if (a>=starts_.size()-1 || std::size_t(starts_[a+1]-starts_[a])!=dims[d])
                        throw std::invalid_argument("Wrong X rotation shape");
                    spec.push_back(starts_[a]);
                }
            }
            spec.push_back(double(rows_.size()));
            for (auto row:rows_) spec.push_back(row.end);
            for (auto e:entries_) { spec.push_back(e.index); spec.push_back(e.weight); }
        });
        verdict.agree();
        unsigned long long length=spec.size();
        MPI_Bcast(&length,1,MPI_UNSIGNED_LONG_LONG,0,comm);
        require(comm,length==spec.size(),"Inconsistent X star plan size");
        std::array<double,512> page;
        bool same=true;
        for (std::size_t i=0;i<spec.size();i+=page.size()) {
            int n=int(std::min(page.size(),spec.size()-i));
            std::copy_n(spec.data()+i,n,page.data());
            MPI_Bcast(page.data(),n,MPI_DOUBLE,0,comm);
            same&=std::equal(page.data(),page.data()+n,spec.data()+i);
        }
        require(comm,same,"Inconsistent X star plans");
    }

    ChiXJob job(const Key& target,std::size_t src,std::size_t dst) const {
        ChiXJob task{int(src),int(dst),{},{}};
        const auto axes=images_.at(target).axes;
        for (int d=0;d<3;++d) {
            task.start[d]=starts_[axes[d]];
            task.dim[d]=starts_[axes[d]+1]-task.start[d];
        }
        return task;
    }
    void restore(double* buffer,const std::vector<ChiXJob>& jobs) const {
        #pragma omp parallel for schedule(dynamic) if(jobs.size()>1)
        for (std::size_t i=0;i<jobs.size();++i) {
            const auto& t=jobs[i];
            for (int u=0;u<t.dim[0];++u)
                for (int j=0;j<t.dim[1];++j)
                    for (int p=0;p<t.dim[2];++p)
                        buffer[t.dst+(u*t.dim[1]+j)*t.dim[2]+p]=
                            chi_x_element(t,rows_.data(),entries_.data(),buffer+t.src,u,j,p);
        }
    }
};

} // namespace gdla::contractions::periodic_detail
