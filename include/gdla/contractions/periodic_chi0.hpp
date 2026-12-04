// Image-resolved independent-particle response for small periodic unit cells.
#pragma once
#include "periodic_gw.hpp"
#include "detail/periodic_chi_products.hpp"

namespace gdla::contractions {
template<class T=double> class PeriodicPolarizability {
    using Tiles=periodic_detail::ChiTiles<T>;
    using Sites=std::map<int,periodic_detail::ChiSite<T>>;
    using Key=periodic_detail::Key;
public:
    using Basis=periodic_detail::Basis;
    using Cell=periodic_detail::Cell;
    using Native=periodic_detail::Native<T>;
    using Position=std::array<double,3>;
    Native chi0s;
    PeriodicPolarizability(Basis ao,Basis aux):ao_(std::move(ao)),aux_(std::move(aux)) {}
    void use_gpu(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic chi0 backend before set_parallel");
        gpu_=enabled;
    }
    void set_parallel(MPI_Comm comm,const std::map<int,Position>& atoms,const std::array<Position,3>&,Cell period) {
        using namespace periodic_detail;
        bool ok=!ao_.empty() && ao_.size()==aux_.size() && atoms.size()==ao_.size() && ao_.size()<=INT_MAX/3;
        Verdict verdict(comm);
        std::vector<int> spec,ref;
        verdict.run([&] {
            spec={period[0],period[1],period[2],int(gpu_)};
            for (auto n:period) ok=ok && n>0;
            for (auto [a,n]:ao_) {
                auto u=aux_.count(a)?aux_.at(a):0;
                ok=ok && atoms.count(a) && n && u && n<=INT_MAX && u<=INT_MAX;
                spec.insert(spec.end(),{a,int(n),int(u)});
            }
            ref=spec;
        });
        verdict.agree();
        require(comm,ok && spec.size()<=INT_MAX,"Invalid periodic chi0 basis or cell");
        int len=int(spec.size());
        MPI_Bcast(&len,1,MPI_INT,0,comm);
        require(comm,len==int(spec.size()),"Inconsistent periodic chi0 atom count");
        MPI_Bcast(ref.data(),len,MPI_INT,0,comm);
        require(comm,spec==ref,"Inconsistent periodic chi0 configuration");
        auto next=duplicate_comm(comm,verdict);
        std::unique_ptr<ChiProducts<T>> blas;
#if DDLA_HAS_GPU
        auto context=gpu_ ? make_gpu_context(next->value, true) : nullptr;
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(context); });
#else
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(gpu_); });
#endif
        verdict.agree();
        blas_=std::move(blas); comm_=std::move(next); period_=period;
        MPI_Comm_rank(comm,&rank_); MPI_Comm_size(comm,&ranks_);
        sites_.clear(); positive_.clear(); negative_.clear(); chi0s.clear();
    }
    void set_symmetry(bool active,const std::map<std::pair<int,int>,std::set<Cell>>&) {
        if (active) throw std::invalid_argument("Periodic chi0 requires unrestricted output sectors");
    }
    void set_Cs(const Native& input,double threshold,const std::string& name="") {
        auto packed=periodic_detail::pack_chi_sites(inputs(periodic_detail::C,input,threshold));
        blas_->invalidate_coefficients();
        sites_[name]=std::move(packed);
    }
    void set_Gs_pos(const Native& input,double threshold,const std::string& name="") {
        positive_[name]=inputs(periodic_detail::G,input,threshold);
    }
    void set_Gs_neg(const Native& input,double threshold,const std::string& name="") {
        negative_[name]=inputs(periodic_detail::G,input,threshold);
    }
    void free_Cs(const std::string& name="") { if (blas_) blas_->invalidate_coefficients(); sites_.erase(name); }
    void free_Gs_pos(const std::string& name="") { positive_.erase(name); }
    void free_Gs_neg(const std::string& name="") { negative_.erase(name); }

    void cal_chi0s(const std::array<std::string,3>& names={"","",""}) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        require(comm_->value,sites_.count(names[0]) && positive_.count(names[1]) && negative_.count(names[2]),
                "Missing periodic chi0 input");
        const auto& cs=sites_.at(names[0]);
        const auto& pos=positive_.at(names[1]);
        const auto& neg=negative_.at(names[2]);
        Native result;
        Verdict verdict(comm_->value);
        verdict.run([&] {
            if (pos.empty() || neg.empty() || cs.empty()) return;
            // A direct term needs G_AB(R). A crossed term needs a C_AI G_IB path.
            std::set<Key> outputs;
            for (const auto* gs:{&pos,&neg}) {
                std::map<int,std::vector<Key>> from;
                for (const auto& [g,t]:*gs) {
                    if (cs.count(g[0]) && cs.count(g[1])) outputs.insert(g);
                    if (cs.count(g[1])) from[g[0]].push_back(g);
                }
                for (const auto& [a,site]:cs) for (const auto& e:site.neighbors)
                    for (const auto& g:from[e.key[1]])
                        outputs.insert(key(a,g[1],displacement(cell(e.key),cell(g),{},period_)));
            }
            auto owners=place(outputs,ranks_,[&](const Key& k){return aux_.at(k[0])*aux_.at(k[1]);});
            std::vector<Key> local;
            std::set<int> left,right;
            for (const auto& [k,owner]:owners) if (owner==rank_) {
                local.push_back(k); left.insert(k[0]); right.insert(k[1]);
            }
            Tiles sums;
            for (bool swapped:{false,true}) {
                const auto& outer=swapped?neg:pos;
                const auto& inner=swapped?pos:neg;
                auto x=chi_half(*blas_,cs,inner,left,ao_,period_,false);
                auto y=chi_half(*blas_,cs,outer,right,ao_,period_,true);
                for (const auto& k:local) {
                    auto [it,fresh]=sums.try_emplace(k,shape(W,k,ao_,aux_));
                    if (!chi_close(*blas_,k,cs.at(k[0]),cs.at(k[1]),period_,x,y,outer,it->second,!fresh))
                        sums.erase(it);
                }
            }
            for (auto& [k,t]:sums) result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(t));
        });
        try {
            verdict.agree();
        } catch (...) {
            blas_->invalidate_coefficients();
            throw;
        }
        chi0s.swap(result);
    }
private:
    // Replicate screened primitive-cell inputs for owner-local contractions.
    // MPI runs only in the setters. Each chi0 output has a single numeric owner.
    Tiles inputs(periodic_detail::Field field,const Native& input,double threshold) const {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        double root_threshold=threshold;
        MPI_Bcast(&root_threshold,1,MPI_DOUBLE,0,comm_->value);
        require(comm_->value,threshold==root_threshold,"Inconsistent or NaN periodic chi0 threshold");
        auto store=distribute(comm_->value,rank_,ranks_,period_,ao_,aux_,field,input,threshold);
        if (ranks_>1) {
            std::vector<std::vector<Key>> by_owner(ranks_);
            for (const auto& [k,owner]:store.owner) by_owner[owner].push_back(k);
            std::vector<T> buf;
            for (int owner=0; owner<ranks_; ++owner) {
                const auto& ks=by_owner[owner];
                if (ks.empty()) continue;
                std::size_t total=0;
                for (const auto& k:ks) total+=static_cast<std::size_t>(count(shape(field,k,ao_,aux_)));
                buf.resize(total);
                if (rank_==owner) {
                    std::size_t off=0;
                    for (const auto& k:ks) {
                        const auto& t=store.local.at(k);
                        const auto n=static_cast<std::size_t>(count(t.shape));
                        std::copy_n(t.ptr(),n,buf.data()+off);
                        off+=n;
                    }
                }
                for (std::size_t pos=0; pos<total;) {
                    const int chunk=static_cast<int>(std::min<std::size_t>(total-pos,INT_MAX));
                    MPI_Bcast(buf.data()+pos,chunk,datatype<T>(),owner,comm_->value);
                    pos+=static_cast<std::size_t>(chunk);
                }
                if (rank_!=owner) {
                    std::size_t off=0;
                    for (const auto& k:ks) {
                        auto dims=shape(field,k,ao_,aux_);
                        const auto n=static_cast<std::size_t>(count(dims));
                        auto& t=store.local.try_emplace(k,std::move(dims)).first->second;
                        std::copy_n(buf.data()+off,n,t.ptr());
                        off+=n;
                    }
                }
            }
        }
        return std::move(store.local);
    }
    Basis ao_,aux_;
    Cell period_{};
    bool gpu_=false;
    int rank_=0,ranks_=0;
    std::unique_ptr<periodic_detail::Comm> comm_;
    std::unique_ptr<periodic_detail::ChiProducts<T>> blas_;
    std::map<std::string,Sites> sites_;
    std::map<std::string,Tiles> positive_,negative_;
};
} // namespace gdla::contractions
