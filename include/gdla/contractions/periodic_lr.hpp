// Periodic linear-response vertices. Inputs use the same atom and image
// indices as RI::Tensor maps. No LibRI physics or LRI driver is invoked.
#pragma once
#include "detail/periodic_fourier.hpp"

namespace gdla::contractions {
class PeriodicLR {
    using Mesh = periodic_detail::FourierMesh;
    using Z = Mesh::Z;
    using Tile = Mesh::Tile;
    using Verdict = periodic_detail::Verdict;
public:
    using Basis = periodic_detail::Basis;
    using Point = Mesh::Point;
    using Blocks = Mesh::Blocks;
    using Matrices = std::map<int,std::map<int,Tile>>;
    enum class Kernel { Hartree, Exchange };
    struct Result {
        Matrices A, B;  // [k1][k2](j,b,i,a), one MPI owner per k pair
    };

    // psi[k][I](band,AO) is replicated, occupied bands first. Each input
    // (I,J,R) block is supplied on one rank. The returned AO-MO coefficients
    // are replicated so that each pair owner can evaluate its own vertices.
    PeriodicLR(MPI_Comm comm, Basis ao, Basis aux, std::vector<Point> k,
               int occ, int virt, bool gpu=false)
        : ao_(std::move(ao)), aux_(std::move(aux)), k_(std::move(k)),
          mesh_(comm,ao_,aux_,k_,gpu,occ,virt), o_(occ), v_(virt) {
        if (occ<=0 || virt<=0 || occ>INT_MAX-virt)
            throw std::invalid_argument("LR requires occupied and virtual bands");
        bands_=o_+v_;
        periodic_detail::count({o_,v_,o_,v_});
        periodic_detail::count({std::size_t(mesh_.naux),std::size_t(mesh_.naux)});
        periodic_detail::count({std::size_t(mesh_.naux),std::max(o_,v_),std::max(o_,v_)});
    }
    // mesh_ refers to this object's immutable basis and k grid.
    PeriodicLR(const PeriodicLR&)=delete;
    PeriodicLR& operator=(const PeriodicLR&)=delete;

    const Matrices& cal_Csk_ao_mo(const Blocks& c, const Matrices& psi) {
        using namespace periodic_detail;
        mesh_.validate(c,C);
        Verdict verdict(mesh_.comm);
        Matrices next, orbitals;
        verdict.run([&] {
            orbitals=psi;
            for (std::size_t l=0; l<k_.size(); ++l) {
                for (auto [i,n] : ao_) {
                    if (!has_valid_shape_and_storage(psi.at(l).at(i),{bands_,n}))
                        throw std::invalid_argument("Invalid LR orbitals");
                    RI::Shape_Vector dims{aux_.at(i),n,bands_};
                    count(dims);
                    next[l][i]=Tile(dims);
                }
                std::vector<Z> panel;
                for (const auto& [i,row] : c) for (const auto& [jr,t] : row) {
                    const auto [j,r]=jr;
                    const int rows=aux_.at(i)*ao_.at(i);
                    const auto& p=psi.at(l).at(j);
                    const Z phase=Mesh::phase(k_[l],r);
                    panel.resize(bands_*ao_.at(j));
                    for (std::size_t s=0; s<panel.size(); ++s) panel[s]=phase*p.ptr()[s];
                    mesh_.product(false,true,rows,bands_,ao_.at(j),t.ptr(),panel.data(),
                                  next.at(l).at(i).ptr(),true);
                }
            }
        });
        verdict.agree();
        for (auto& [l,row] : next) for (auto& [i,t] : row) mesh_.sum(t);
        half_.swap(next);
        psi_.swap(orbitals);
        return half_;
    }

    // Hartree takes V(R) at q=0, exchange takes W(R) at q=k2-k1.
    // Build only one dense auxiliary metric at a time, shared by A and B.
    Result compute(const Blocks& interaction, Kernel kernel) {
        if (half_.empty()) throw std::logic_error("LR requires cal_Csk_ao_mo");
        int mode=int(kernel);
        MPI_Bcast(&mode,1,MPI_INT,0,mesh_.comm);
        periodic_detail::require(mesh_.comm,mode==int(kernel),"Inconsistent LR kernel");
        mesh_.validate(interaction,periodic_detail::W,true);
        const bool hartree=kernel==Kernel::Hartree;
        Verdict verdict(mesh_.comm);
        std::map<Point,std::vector<std::pair<int,int>>> pairs;
        Result out;
        const std::size_t m=mesh_.naux;
        Tile metric;
        verdict.run([&] {
            metric=Tile({m,m});
            for (std::size_t x=0; x<k_.size(); ++x) for (std::size_t y=0; y<k_.size(); ++y) {
                Point q{};
                if (!hartree) for (int d=0; d<3; ++d) {
                    q[d]=k_[y][d]-k_[x][d];
                    q[d]-=std::floor(q[d]);
                }
                auto& tasks=pairs[q]; // every rank must visit the same q list
                if ((x*k_.size()+y)%mesh_.ranks==std::size_t(mesh_.rank)) tasks.emplace_back(x,y);
            }
        });
        verdict.agree();
        // C++17 OpenMP compilers cannot capture structured bindings in lambdas.
        for (const auto& entry : pairs) {
            const auto& q=entry.first;
            const auto& tasks=entry.second;
            verdict.run([&] {
                std::fill_n(metric.ptr(),m*m,Z{});
                for (const auto& [i,row] : interaction) for (const auto& [jr,t] : row) {
                    const auto [j,r]=jr;
                    const Z phase=Mesh::phase(q,r);
                    for (std::size_t a=0; a<t.shape[0]; ++a)
                        for (std::size_t b=0; b<t.shape[1]; ++b)
                            metric(mesh_.u.at(i)+a,mesh_.u.at(j)+b)+=phase*t(a,b);
                }
            });
            verdict.agree();
            mesh_.sum(metric);
            verdict.run([&] {
                for (auto [x,y] : tasks) {
                    if (hartree) {
                        auto ia=vertex(x,x,false,true,false);
                        auto jb=vertex(y,y,false,true,true);
                        out.A[x][y]=close(jb,metric,ia,true);
                        conjugate(jb);
                        out.B[x][y]=close(jb,metric,ia,true);
                    } else {
                        auto ji=vertex(y,x,false,false,true);
                        auto ba=vertex(y,x,true,true,false);
                        out.A[x][y]=reorder(close(ji,metric,ba),true);
                        auto bi=vertex(y,x,true,false,true);
                        auto ja=vertex(y,x,false,true,false);
                        out.B[x][y]=reorder(close(bi,metric,ja),false);
                    }
                }
            });
            verdict.agree();
        }
        return out;
    }

private:
    const Basis ao_,aux_;
    const std::vector<Point> k_;
    Mesh mesh_;
    const std::size_t o_,v_;
    std::size_t bands_;
    Matrices half_,psi_;

    static void conjugate(Tile& t) {
        for (auto& z : *t.data) z=std::conj(z);
    }
    // Both LRI endpoints contribute. Conjugating the whole vertex switches
    // from a conjugated left orbital to a conjugated right orbital.
    Tile vertex(int l, int r, bool vl, bool vr, bool conjugate_left) {
        const std::size_t nl=vl?v_:o_, nr=vr?v_:o_, il=vl?o_:0, ir=vr?o_:0;
        Tile result({std::size_t(mesh_.naux),nl,nr});
        for (auto [i,n] : ao_) {
            const auto& pl=psi_.at(l).at(i);
            const auto& pr=psi_.at(r).at(i);
            const auto& cl=half_.at(l).at(i);
            const auto& cr=half_.at(r).at(i);
            // Fuse the auxiliary index into a BLAS dimension. This uses
            // two GEMMs per atom, including on the device.
            const auto m=aux_.at(i);
            std::vector<Z> left(nl*n),right(n*m*nr),packed(m*nl*n),tmp(nl*m*nr);
            for (std::size_t a=0; a<nl; ++a) for (std::size_t t=0; t<n; ++t)
                left[a*n+t]=std::conj(pl(il+a,t));
            for (std::size_t u=0; u<m; ++u) for (std::size_t t=0; t<n; ++t) {
                for (std::size_t a=0; a<nl; ++a) packed[(u*nl+a)*n+t]=std::conj(cl(u,t,il+a));
                for (std::size_t b=0; b<nr; ++b) right[(t*m+u)*nr+b]=cr(u,t,ir+b);
            }
            auto* z=result.ptr()+mesh_.u.at(i)*nl*nr;
            mesh_.product(false,false,nl,m*nr,n,left.data(),right.data(),tmp.data());
            mesh_.product(false,true,m*nl,nr,n,packed.data(),pr.ptr()+ir*n,z);
            for (std::size_t u=0; u<m; ++u) for (std::size_t a=0; a<nl; ++a)
                for (std::size_t b=0; b<nr; ++b) z[(u*nl+a)*nr+b]+=tmp[(a*m+u)*nr+b];
        }
        if (!conjugate_left) conjugate(result);
        return result;
    }
    Tile close(const Tile& l, const Tile& metric, const Tile& r, bool transpose=false) {
        const std::size_t a=l.shape[1]*l.shape[2], b=r.shape[1]*r.shape[2], m=mesh_.naux;
        Tile tmp({a,m}), result({l.shape[1],l.shape[2],r.shape[1],r.shape[2]});
        mesh_.product(true,transpose,a,m,m,l.ptr(),metric.ptr(),tmp.ptr());
        mesh_.product(false,false,a,b,m,tmp.ptr(),r.ptr(),result.ptr());
        return result;
    }
    Tile reorder(const Tile& t, bool is_a) const {
        Tile out({o_,v_,o_,v_});
        for (std::size_t j=0; j<o_; ++j) for (std::size_t b=0; b<v_; ++b)
            for (std::size_t i=0; i<o_; ++i) for (std::size_t a=0; a<v_; ++a)
                out(j,b,i,a)=is_a?t(j,i,b,a):t(b,i,j,a);
        return out;
    }
};
} // namespace gdla::contractions
