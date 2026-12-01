// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Contraction.h"

namespace gdla::contractions::detail {
namespace Pair2D {
namespace chi0_detail {

inline void add_crossed(const Grid& grid, const Sizes& ao, const Sizes& aux,
                        const Map& x, const Map& y, std::vector<Tile>& sums)
{
    // X_AB[mu,p,s] Y_AB[nu,s,p] summed over the two AO indices.
    detail::for_cells(grid,[&](std::size_t i, std::size_t, std::size_t,
                               int a, int b, detail::Scratch& scratch) {
        const Tile* left = tensor(x,a,b);
        const Tile* right = tensor(y,a,b);
        if (!left || !right) return;
        const std::size_t na=ao.at(a), nb=ao.at(b), ma=aux.at(a), mb=aux.at(b);
        auto& ordered = scratch.first;
        ordered.resize(mb*na*nb);
        for (std::size_t v=0; v<mb; ++v)
            for (std::size_t p=0; p<na; ++p)
                for (std::size_t s=0; s<nb; ++s)
                    ordered[(v*na+p)*nb+s] = right->ptr()[(v*nb+s)*na+p];
        auto& out = sums[i];
        detail::allocate(out,{ma,mb});
        gemm(false,true,ma,mb,na*nb,left->ptr(),ordered.data(),out.ptr(),1.0);
    });
}

inline void add_direct(const Grid& grid, const Sizes& ao, const Sizes& aux,
                       const Map& x, const Map& c, const Map& gp, std::vector<Tile>& sums)
{
    // Gp_AB[p,s] stays at the output owner. X_AJ[mu,p,j] and C_BJ[nu,s,j]
    // pass through its grid row and column, one partner atom J at a time.
    const auto& rows = grid.row_atoms();
    const auto& cols = grid.col_atoms();
    std::vector<const Tile*> green;
    for (int a : rows) for (int b : cols) green.push_back(tensor(gp,a,b));
    Grid::PackedPanel left,right;
    std::vector<double> left_ordered,right_ordered;
    // Pack [outer,orbital,j] as [outer,j,orbital] once per panel tile.
    // X G then produces Z[mu,j,s] in the order consumed by the closing GEMM.
    auto order_panel=[&](const Grid::PackedPanel& panel,const Atoms& atoms,
                         std::size_t nj,std::vector<double>& ordered) {
        ordered.resize(panel.values.size());
        #pragma omp parallel for schedule(static) if(panel.values.size()>65536)
        for(std::size_t t=0;t<atoms.size();++t) {
            const auto start=panel.offsets[t];
            if(start==panel.offsets[t+1]) continue;
            const auto no=ao.at(atoms[t]), mu=aux.at(atoms[t]);
            for(std::size_t u=0;u<mu;++u) {
                const auto off=start+u*no*nj;
                for(std::size_t j=0;j<nj;++j)
                    for(std::size_t p=0;p<no;++p)
                        ordered[off+j*no+p]=panel.values[off+p*nj+j];
            }
        }
    };
    for(int j:grid.atoms()) {
        grid.atom_panel(x,j,Scope::Row,left);
        grid.atom_panel(c,j,Scope::ColumnShared,right);
        const auto nj=ao.at(j);
        order_panel(left,rows,nj,left_ordered);
        order_panel(right,cols,nj,right_ordered);
        detail::for_cells(grid,[&](std::size_t i,std::size_t row,std::size_t col,
                                   int a,int b,detail::Scratch& scratch) {
            if(!green[i] || left.offsets[row]==left.offsets[row+1] ||
               right.offsets[col]==right.offsets[col+1]) return;
            const auto na=ao.at(a),nb=ao.at(b),ma=aux.at(a),mb=aux.at(b);
            scratch.first.resize(ma*nj*nb);
            gemm(false,false,ma*nj,nb,na,left_ordered.data()+left.offsets[row],
                 green[i]->ptr(),scratch.first.data());
            auto& out=sums[i];
            detail::allocate(out,{ma,mb});
            gemm(false,true,ma,mb,nj*nb,scratch.first.data(),
                 right_ordered.data()+right.offsets[col],out.ptr(),1.);
        });
    }
}

} // namespace chi0_detail

inline void chi0(const Grid& grid, const Sizes& ao, const Sizes& aux,
                 const Map& c, const Map& gpos, const Map& gneg, Map& out)
{
    detail::check_basis(grid,ao,aux);
    detail::check_field(grid,c,ao,aux,'C');
    detail::check_field(grid,gpos,ao,aux,'G');
    detail::check_field(grid,gneg,ao,aux,'G');
    auto sums = detail::slots(grid);
    const auto accumulate = [&](const Map& gp, const Map& gn) {
        auto x = make_x(grid,ao,aux,c,gn);
        {
            auto y = make_y(grid,ao,aux,gp,c);
            chi0_detail::add_crossed(grid,ao,aux,x,y,sums);
        }
        chi0_detail::add_direct(grid,ao,aux,x,c,gp,sums);
    };
    accumulate(gpos,gneg);
    accumulate(gneg,gpos);
    out = detail::release(grid,sums);
}

} // namespace Pair2D
} // namespace gdla::contractions::detail
