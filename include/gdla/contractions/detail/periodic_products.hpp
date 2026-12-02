#pragma once
#include "periodic_distribution.hpp"
#include <RI/global/Blas_Interface.h>
#include <optional>

namespace gdla::contractions::periodic_detail {
enum class Stage { LeftCG, RightCG, Close22, Close21, Close12, Pair11, Close11 };
struct Term {
    Key out;
    std::array<Key,3> input;
};
struct Operands {
    std::array<Field,3> field;
    int count;
};
inline Operands operands(Stage stage) {
    switch (stage) {
    case Stage::LeftCG: case Stage::RightCG: return {{C,G,G},2};
    case Stage::Pair11: return {{C,W,G},3};
    case Stage::Close11: return {{H,C,C},2};
    default: return {{X,W,C},3};
    }
}

// Metadata-only sparse joins. Each loop pairs at most two independent translations.
template<class Emit>
void visit(Stage stage,const Directory& cs,const Directory& ws,const Directory& gs,
           const Directory& tmp,Cell period,Emit emit) {
    std::map<int,std::vector<Key>> by_atom;
    if (stage==Stage::LeftCG || stage==Stage::RightCG) {
        const bool right = stage==Stage::RightCG;
        for (const auto& [g,owner] : gs) by_atom[g[right ? 1 : 0]].push_back(g);
        for (const auto& [c,owner] : cs) for (const auto& g : by_atom[c[1]]) {
            auto r = right ? displacement(cell(c),{},cell(g),period)
                           : displacement(cell(c),cell(g),{},period);
            emit(Term{key(c[0],g[right ? 0 : 1],r),{c,g,{}}});
        }
        return;
    }
    for (const auto& [c,owner] : cs) by_atom[c[0]].push_back(c);
    if (stage==Stage::Close11) {
        for (const auto& [h,owner] : tmp) for (const auto& c : by_atom[h[1]])
            emit(Term{key(h[0],c[1],displacement(cell(h),cell(c),{},period)),{h,c,{}}});
        return;
    }
    for (const auto& [w,owner] : ws) {
        if (stage==Stage::Pair11) {
            if (!gs.count(w)) continue;
            for (const auto& c : by_atom[w[0]])
                emit(Term{key(c[1],w[1],displacement(cell(w),{},cell(c),period)),{c,w,w}});
            continue;
        }
        const bool reverse=stage==Stage::Close12;
        for (const auto& c : by_atom[w[reverse ? 0 : 1]]) {
            Key x,out;
            if (stage==Stage::Close22) {
                x=key(w[0],c[1],displacement(cell(w),cell(c),{},period));
                out=w;
            } else if (reverse) {
                x=key(w[1],w[0],displacement({},{},cell(w),period));
                out=key(c[1],w[1],displacement(cell(w),{},cell(c),period));
            } else {
                x=w;
                out=key(w[0],c[1],displacement(cell(w),cell(c),{},period));
            }
            if (tmp.count(x)) emit(Term{out,{x,w,c}});
        }
    }
}

template<class T>
void gemm(bool ta,bool tb,int m,int n,int k,const T* a,const T* b,T* out,bool add=false) {
    RI::Blas_Interface::gemm(ta?'T':'N',tb?'T':'N',m,n,k,T(1),a,ta?m:k,
                             b,tb?k:n,add?T(1):T(0),out,n);
}

// Close21 and Close12 visit W first. All C images joined to that W share
// the same X, so one CPU panel needs only the last packed W-X product.
template<class T> struct ProductScratch {
    std::vector<T> temporary,packed;
    std::optional<Key> last_w;
};

template<class T>
void product(ProductScratch<T>& scratch,Stage stage,const Key& w_key,const RI::Tensor<T>& a,const RI::Tensor<T>& b,
             const RI::Tensor<T>* third,RI::Tensor<T>& out) {
    if (stage==Stage::LeftCG || stage==Stage::RightCG) {
        gemm(false,stage==Stage::RightCG,a.shape[0]*a.shape[1],out.shape[2],a.shape[2],
             a.ptr(),b.ptr(),out.ptr(),true);
        return;
    }
    if (stage==Stage::Close11) {
        gemm(false,false,out.shape[0],out.shape[1],a.shape[1]*a.shape[2],
             a.ptr(),b.ptr(),out.ptr(),true);
        return;
    }
    const auto& c=*third;
    if (stage==Stage::Pair11) {
        // The first GEMM already stores (p,i*v). Its ordinary transpose is (i*v,p).
        const size_t u=a.shape[0],p=a.shape[1],i=a.shape[2],v=b.shape[1],s=c.shape[1];
        scratch.temporary.resize(p*i*v);
        gemm(true,false,p*i,v,u,a.ptr(),b.ptr(),scratch.temporary.data());
        gemm(true,false,i*v,s,p,scratch.temporary.data(),c.ptr(),out.ptr(),true);
        return;
    }
    const bool reverse=stage==Stage::Close12;
    const size_t u=a.shape[0], p=a.shape[1], j=a.shape[2];
    const size_t v=c.shape[0];
    if (stage==Stage::Close22 || scratch.last_w!=w_key) {
        scratch.temporary.resize(v*p*j);
        scratch.packed.resize(p*v*j);
        gemm(!reverse,false,v,p*j,u,b.ptr(),a.ptr(),scratch.temporary.data());
        for (size_t f=0;f<p;++f) for (size_t h=0;h<v;++h)
            std::copy_n(scratch.temporary.data()+(h*p+f)*j,j,scratch.packed.data()+(f*v+h)*j);
        scratch.last_w=w_key;
    }
    if (stage==Stage::Close22) {
        const size_t s=c.shape[1];
        scratch.temporary.resize(s*v*j);
        for (size_t f=0;f<s;++f) for (size_t h=0;h<v;++h)
            std::copy_n(c.ptr()+(h*s+f)*j,j,scratch.temporary.data()+(f*v+h)*j);
        gemm(false,true,p,s,v*j,scratch.packed.data(),scratch.temporary.data(),out.ptr(),true);
    } else if (reverse) {
        // Directly accumulate the transpose of packed * C into physical (I,B).
        gemm(true,true,c.shape[2],p,v*j,c.ptr(),scratch.packed.data(),out.ptr(),true);
    } else {
        gemm(false,false,p,c.shape[2],v*j,scratch.packed.data(),c.ptr(),out.ptr(),true);
    }
}
} // namespace gdla::contractions::periodic_detail
