// Site-centered panels for the direct and crossed periodic polarizability terms.
#pragma once
#include "periodic_products.hpp"
#include <exception>
#include <memory>
#if __has_include(<ddla/ddla_config.h>)
#include <ddla/ddla_config.h>
#endif
#if DDLA_HAS_GPU
#include "periodic_gpu_context.hpp"
#include <ddla/ddla_vector.h>
#endif

namespace gdla::contractions::periodic_detail {
template<class T> using ChiTiles = std::map<Key,RI::Tensor<T>>;

// The same queue and growable work buffers serve every atom, image and time point.
template<class T> class ChiProducts {
#if DDLA_HAS_GPU
    struct Device {
        detail::GPU_Backend::Queue queue;
        ddla::vector<T> left,right,result,intermediate;
        std::map<const T*,ddla::vector<T>> coefficients;
        explicit Device(detail::GPU_Backend::Queue handle)
            : queue(handle),left(handle),right(handle),result(handle),intermediate(handle) {}
    };
    // Retire the device buffers before releasing the queue.
    std::shared_ptr<detail::GPU_Backend::Context> context_;
    std::unique_ptr<Device> device_;
#endif
public:
#if DDLA_HAS_GPU
    explicit ChiProducts(std::shared_ptr<detail::GPU_Backend::Context> context)
        : context_(std::move(context)) {
        if (context_) device_=std::make_unique<Device>(context_->queue());
    }
#else
    explicit ChiProducts(bool gpu) {
        if (gpu) throw std::invalid_argument("Periodic chi0 needs a GPU build of LibDDLA");
    }
#endif
    // C may be replaced or freed between time points.
    void invalidate_coefficients() {
#if DDLA_HAS_GPU
        if (device_) device_->coefficients.clear();
#endif
    }
    bool uses_gpu() const {
#if DDLA_HAS_GPU
        return device_!=nullptr;
#else
        return false;
#endif
    }
    // Both direct GEMMs share the device scratch. Only the auxiliary output returns.
    void direct(int u,int p,int v,int s,int width,const T* x,const T* g,const T* c,T* out,bool add) {
        const int rows=count({std::size_t(u),std::size_t(width)});
        const int inner=count({std::size_t(s),std::size_t(width)});
#if DDLA_HAS_GPU
        if (device_) {
            namespace gpu=detail::GPU_Backend;
            auto& d=*device_;
            auto q=d.queue;
            const auto nx=std::size_t(rows)*p,nf=std::size_t(rows)*s,no=std::size_t(u)*v;
            d.left.resize(nx); d.right.resize(std::size_t(p)*s);
            d.intermediate.resize(nf); d.result.resize(no);
            auto [it,inserted]=d.coefficients.try_emplace(c,q);
            if (inserted) {
                auto nc=std::size_t(v)*inner;
                it->second.resize(nc);
                gpu::upload(nc,c,it->second.data(),q);
            }
            gpu::upload(nx,x,d.left.data(),q);
            gpu::upload(std::size_t(p)*s,g,d.right.data(),q);
            ddla::gemm(q,'N','N',s,rows,p,T(1),d.right.data(),s,d.left.data(),p,
                       T(0),d.intermediate.data(),s);
            if (add) gpu::upload(no,out,d.result.data(),q);
            ddla::gemm(q,'T','N',v,u,inner,T(1),it->second.data(),inner,d.intermediate.data(),inner,
                       add?T(1):T(0),d.result.data(),v);
            gpu::download(no,d.result.data(),out,q); gpu::sync(q);
            return;
        }
#endif
        std::vector<T> f(std::size_t(rows)*s);
        gemm(false,false,rows,s,p,x,g,f.data());
        gemm(false,true,u,v,inner,f.data(),c,out,add);
    }
    void multiply(int m,int n,int k,const T* a,const T* b,T* c,bool bt=false,bool add=false) {
#if DDLA_HAS_GPU
        if (device_) {
            namespace g=detail::GPU_Backend;
            auto& d=*device_;
            auto q=d.queue;
            auto na=std::size_t(m)*k,nb=std::size_t(k)*n,nc=std::size_t(m)*n;
            d.left.resize(na); d.right.resize(nb); d.result.resize(nc);
            g::upload(na,a,d.left.data(),q); g::upload(nb,b,d.right.data(),q);
            if (add) g::upload(nc,c,d.result.data(),q);
            ddla::gemm(q,bt?'T':'N','N',n,m,k,T(1),d.right.data(),bt?k:n,
                       d.left.data(),k,add?T(1):T(0),d.result.data(),n);
            g::download(nc,d.result.data(),c,q); g::sync(q);
            return;
        }
#endif
        gemm(false,bt,m,n,k,a,b,c,add);
    }
};

// OpenMP workers cannot propagate exceptions across the parallel region.
class ChiWorkerErrors {
public:
    template<class F> void run(F&& work) {
        try {
            work();
        } catch (...) {
            #pragma omp critical(gdla_periodic_chi0_failure)
            {
                if (!error_) error_ = std::current_exception();
            }
        }
    }
    void rethrow() const {
        if (error_) std::rethrow_exception(error_);
    }
private:
    std::exception_ptr error_;
};

struct ChiNeighbor { Key key; int offset,width; };
template<class T> struct ChiSite {
    int ao=0,aux=0,width=0;
    std::vector<ChiNeighbor> neighbors;
    std::vector<T> left,right;
};

template<class T>
std::map<int,ChiSite<T>> pack_chi_sites(const ChiTiles<T>& cs) {
    std::map<int,ChiSite<T>> sites;
    for (const auto& [k,c]:cs) {
        auto& a=sites[k[0]];
        a.aux=int(c.shape[0]); a.ao=int(c.shape[1]);
        int width=int(c.shape[2]);
        if (width>INT_MAX-a.width) throw std::length_error("Periodic chi0 AO panel too wide");
        a.neighbors.push_back({k,a.width,width});
        a.width+=width;
    }
    for (auto& [atom,a]:sites) {
        auto size=count({std::size_t(a.aux),std::size_t(a.ao),std::size_t(a.width)});
        a.left.resize(size); a.right.resize(size);
        for (const auto& e:a.neighbors) {
            const T* src=cs.at(e.key).ptr();
            for (int u=0;u<a.aux;++u) for (int p=0;p<a.ao;++p) {
                int row=u*a.ao+p;
                std::copy_n(src+row*e.width,e.width,a.left.data()+row*a.width+e.offset);
                for (int i=0;i<e.width;++i)
                    a.right[(u*a.width+e.offset+i)*a.ao+p]=src[row*e.width+i];
            }
        }
    }
    return sites;
}

// X_A,K(V) = sum_(I,T) C_A,I(T) G_I,K(V-T).
// In the crossed term the right C uses G_K,I(T-V) with a plain transpose.
template<class T>
ChiTiles<T> chi_half(ChiProducts<T>& blas,const std::map<int,ChiSite<T>>& sites,
                     const ChiTiles<T>& gs,const std::set<int>& active,const Basis& ao,Cell period,bool reverse) {
    std::map<int,std::vector<Key>> next;
    for (const auto& [g,t]:gs) next[g[reverse?1:0]].push_back(g);
    ChiTiles<T> result;
    if (!blas.uses_gpu()) {
        struct PanelTask {
            const ChiSite<T>* site;
            int n;
            std::vector<ChiNeighbor> cols;
            std::vector<T*> dsts;
        };
        std::vector<PanelTask> tasks;
        for (int atom:active) {
            const auto& a=sites.at(atom);
            std::set<Key> keys;
            for (const auto& e:a.neighbors) for (const auto& g:next[e.key[1]]) {
                auto r=reverse?displacement(cell(e.key),{},cell(g),period):
                               displacement(cell(e.key),cell(g),{},period);
                keys.insert(key(atom,g[reverse?0:1],r));
            }
            for (auto it=keys.begin();it!=keys.end();) {
                PanelTask task{&a,0,{},{}};
                do {
                    int width=int(ao.at((*it)[1]));
                    if (task.n && width>256-task.n) break;
                    Key ck=*it++;
                    auto& tile=result.try_emplace(ck,RI::Shape_Vector{std::size_t(a.aux),std::size_t(reverse?a.ao:width),std::size_t(reverse?width:a.ao)}).first->second;
                    task.cols.push_back({ck,task.n,width});
                    task.dsts.push_back(tile.ptr());
                    task.n+=width;
                } while (it!=keys.end() && task.n<256);
                tasks.push_back(std::move(task));
            }
        }
        ChiWorkerErrors errors;
        #pragma omp parallel if(tasks.size()>1)
        {
            std::vector<T> panel,x;
            #pragma omp for schedule(dynamic)
            for (std::size_t ti=0;ti<tasks.size();++ti) {
                errors.run([&] {
                    const auto& task=tasks[ti];
                    const auto& a=*task.site;
                    const int n=task.n;
                    const auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
                    panel.assign(std::size_t(a.width)*n,T(0));
                    x.resize(std::size_t(rows)*n);
                    for (const auto& e:a.neighbors) for (const auto& col:task.cols) {
                        auto delta=reverse?displacement(cell(e.key),{},cell(col.key),period):
                                           displacement(cell(col.key),{},cell(e.key),period);
                        auto k=reverse?key(col.key[1],e.key[1],delta):key(e.key[1],col.key[1],delta);
                        auto g=gs.find(k);
                        if (g==gs.end()) continue;
                        auto src=g->second.ptr();
                        for (int i=0;i<e.width;++i) {
                            T* dst=panel.data()+std::size_t(e.offset+i)*n+col.offset;
                            if (reverse) for (int j=0;j<col.width;++j) dst[j]=src[j*e.width+i];
                            else std::copy_n(src+i*col.width,col.width,dst);
                        }
                    }
                    gemm(false,false,rows,n,a.width,a.left.data(),panel.data(),x.data());
                    for (std::size_t ci=0;ci<task.cols.size();++ci) {
                        const auto& col=task.cols[ci];
                        T* dst=task.dsts[ci];
                        if (reverse) {
                            for (int r=0;r<rows;++r)
                                std::copy_n(x.data()+std::size_t(r)*n+col.offset,col.width,dst+r*col.width);
                        } else {
                            for (int u=0;u<a.aux;++u) for (int j=0;j<col.width;++j) for (int p=0;p<a.ao;++p)
                                dst[(u*col.width+j)*a.ao+p]=x[(std::size_t(u)*a.ao+p)*n+col.offset+j];
                        }
                    }
                });
            }
        }
        errors.rethrow();
        return result;
    }
    for (int atom:active) {
        const auto& a=sites.at(atom);
        std::set<Key> keys;
        for (const auto& e:a.neighbors) for (const auto& g:next[e.key[1]]) {
            auto r=reverse?displacement(cell(e.key),{},cell(g),period):
                           displacement(cell(e.key),cell(g),{},period);
            keys.insert(key(atom,g[reverse?0:1],r));
        }
        for (auto it=keys.begin();it!=keys.end();) {
            // Bound the translation expansion of G to a panel of AO columns.
            std::vector<ChiNeighbor> cols;
            int n=0;
            do {
                int width=int(ao.at((*it)[1]));
                if (n && width>256-n) break;
                cols.push_back({*it++,n,width}); n+=width;
            } while (it!=keys.end() && n<256);
            auto rows=count({std::size_t(a.aux),std::size_t(a.ao)});
            std::vector<T> panel(std::size_t(a.width)*n), x(std::size_t(rows)*n);
            for (const auto& e:a.neighbors) for (const auto& col:cols) {
                auto delta=reverse?displacement(cell(e.key),{},cell(col.key),period):
                                   displacement(cell(col.key),{},cell(e.key),period);
                auto k=reverse?key(col.key[1],e.key[1],delta):key(e.key[1],col.key[1],delta);
                auto g=gs.find(k);
                if (g==gs.end()) continue;
                auto src=g->second.ptr();
                for (int i=0;i<e.width;++i) {
                    T* dst=panel.data()+std::size_t(e.offset+i)*n+col.offset;
                    if (reverse) for (int j=0;j<col.width;++j) dst[j]=src[j*e.width+i];
                    else std::copy_n(src+i*col.width,col.width,dst);
                }
            }
            blas.multiply(rows,n,a.width,a.left.data(),panel.data(),x.data());
            for (const auto& col:cols) {
                auto& tile=result.try_emplace(col.key,RI::Shape_Vector{std::size_t(a.aux),std::size_t(reverse?a.ao:col.width),std::size_t(reverse?col.width:a.ao)}).first->second;
                // Normal X is stored (u,j,p), reverse Y is stored (u,p,j).
                // Both closures then consume contiguous AO pairs.
                if (reverse) {
                    for (int r=0;r<rows;++r)
                        std::copy_n(x.data()+std::size_t(r)*n+col.offset,col.width,tile.ptr()+r*col.width);
                } else {
                    for (int u=0;u<a.aux;++u) for (int j=0;j<col.width;++j) for (int p=0;p<a.ao;++p)
                        tile.ptr()[(u*col.width+j)*a.ao+p]=x[(std::size_t(u)*a.ao+p)*n+col.offset+j];
                }
            }
        }
    }
    return result;
}

// Each output owner closes both signs locally. F is scratch for this (A,B,R) only.
template<class T>
bool chi_close(ChiProducts<T>& blas,const Key& k,const ChiSite<T>& a,const ChiSite<T>& b,Cell period,
               const ChiTiles<T>& x,const ChiTiles<T>& y,const ChiTiles<T>& g,RI::Tensor<T>& out,bool add) {
    bool have=add;
    auto direct=g.find(k);
    if (direct!=g.end()) {
        auto rows=count({std::size_t(a.aux),std::size_t(b.width)});
        std::vector<T> left(std::size_t(rows)*a.ao);
        bool any=false;
        for (const auto& e:b.neighbors) {
            auto z=x.find(key(k[0],e.key[1],displacement(cell(k),cell(e.key),{},period)));
            if (z==x.end()) continue;
            any=true;
            auto src=z->second.ptr();
            for (int u=0;u<a.aux;++u)
                std::copy_n(src+std::size_t(u)*e.width*a.ao,std::size_t(e.width)*a.ao,
                            left.data()+(std::size_t(u)*b.width+e.offset)*a.ao);
        }
        if (any) {
            blas.direct(a.aux,a.ao,b.aux,b.ao,b.width,left.data(),direct->second.ptr(),
                        b.right.data(),out.ptr(),have);
            have=true;
        }
    }
    auto l=x.find(k),r=y.find(key(k[1],k[0],displacement({},{},cell(k),period)));
    if (l!=x.end() && r!=y.end()) {
        auto width=count({std::size_t(a.ao),std::size_t(b.ao)});
        blas.multiply(a.aux,b.aux,width,l->second.ptr(),r->second.ptr(),out.ptr(),true,have);
        have=true;
    }
    return have;
}
} // namespace gdla::contractions::periodic_detail
