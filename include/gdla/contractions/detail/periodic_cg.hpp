// Panel products for periodic C*G on the resident GPU path.
#pragma once
#include "periodic_chi_copy.hpp"
#include "periodic_gpu.hpp"
#include <climits>

namespace gdla::contractions::periodic_detail {

// Concatenate C neighbours along K and independent output cells along N.
// Each output slice stays in the accumulator until every neighbour has
// contributed. This avoids a full-size partial product for every (C,G) pair.
template<class T,class Blocks,class Input,class Output>
bool packed_cg(gpu::Queue queue,Stage stage,const Directory& cs,const Directory& gs,
               const Blocks& blocks,const Basis& ao,const Basis& aux,Cell period,
               std::size_t limit,Input input,Output output) {
    if (stage!=Stage::LeftCG && stage!=Stage::RightCG) return false;
    if (blocks.empty()) return true;
    if (limit<256 || blocks.size()<16) return false;

    // With complete G each owned output needs every C neighbour of its
    // left atom. Sparse inputs keep the original term/halo traversal.
    std::size_t remaining=gs.size();
    for (std::size_t dim:{ao.size(),ao.size(),std::size_t(period[0]),
                          std::size_t(period[1]),std::size_t(period[2])}) {
        if (!dim || remaining%dim) return false;
        remaining/=dim;
    }
    if (remaining!=1) return false;

    // Bound the two tall panels separately. The small G panel is at most
    // 512 by 512. At most 16 neighbours times 16 outputs per product.
    constexpr std::size_t words=(64u<<20)/sizeof(T);
    std::size_t rows=0,max_ao=0;
    for (const auto& [atom,n]:ao) {
        max_ao=std::max(max_ao,n);
        rows=std::max(rows,aux.at(atom)*n);
    }
    const std::size_t width=std::min<std::size_t>(512,words/rows);
    if (width/max_ao<4) return false;
    const bool right=stage==Stage::RightCG;
    ddla::vector<T> a(queue),b(queue),x(queue);
    ddla::vector<ChiCopy> device(queue);
    std::vector<ChiCopy> copies;
    const auto batch=std::min<std::size_t>(16,width/max_ao);
    a.resize(rows*width); b.resize(width*width); x.resize(rows*width);
    device.resize(batch*(batch+1));
    copies.reserve(device.size());
    auto pack=[&](const T* from,T* to,int m,int n,std::size_t ld,std::size_t stride,bool trans=false) {
        copies.push_back({from,to,{trans?1:ld,ld,trans?ld:1},{stride,std::size_t(n),1},{m,1,n}});
    };
    auto launch=[&] {
        gpu::upload(copies.size(),copies.data(),device.data(),queue);
        copy_chi_tiles(ddla::ddlaGetStream(queue),device.data(),copies.size(),
                       std::max(rows,max_ao)*max_ao,sizeof(T));
    };
    for (auto first=blocks.begin();first!=blocks.end();) {
        const int i=first->first[0],j=first->first[1];
        const int m=int(aux.at(i)*ao.at(i)),nj=int(ao.at(j));
        auto last=first;
        int n=0;
        while (last!=blocks.end() && last->first[0]==i && last->first[1]==j &&
               n<int(batch)*nj) {
            ++last; n+=nj;
        }
        bool add=false;
        for (auto begin=cs.lower_bound(Key{i,INT_MIN,INT_MIN,INT_MIN,INT_MIN});
             begin!=cs.end() && begin->first[0]==i;) {
            auto end=begin;
            int k=0;
            for (std::size_t t=0;t<batch && end!=cs.end() && end->first[0]==i;++t,++end)
                k+=int(ao.at(end->first[1]));
            copies.clear();
            int row=0;
            for (auto c=begin;c!=end;++c) {
                const auto& ck=c->first;
                const int l=ck[1],nl=int(ao.at(l));
                pack(input(C,ck).ptr,a.data()+row,m,nl,nl,k);
                int col=0;
                for (auto out=first;out!=last;++out,col+=nj) {
                    const auto r=cell(out->first);
                    const auto g=right ? key(j,l,displacement(cell(ck),{},r,period))
                                       : key(l,j,displacement(r,{},cell(ck),period));
                    pack(input(G,g).ptr,b.data()+row*n+col,nl,nj,right?nl:nj,n,right);
                }
                row+=nl;
            }
            launch();
            ddla::gemm(queue,'N','N',n,m,k,T(1),b.data(),n,a.data(),k,T(add),x.data(),n);
            gpu::sync(queue);
            add=true;
            begin=end;
        }
        if (!add) throw std::logic_error("Periodic CG output without a coefficient");
        copies.clear();
        int col=0;
        for (auto out=first;out!=last;++out,col+=nj)
            pack(x.data()+col,output(out->first).ptr,m,nj,n,nj);
        launch();
        gpu::sync(queue);
        first=last;
    }
    return true;
}
} // namespace gdla::contractions::periodic_detail
