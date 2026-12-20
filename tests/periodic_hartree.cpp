#include <gdla/contractions/periodic_hartree.hpp>
#include <iostream>

namespace {
using H=gdla::contractions::PeriodicHartree;
using Z=std::complex<double>;
using Tile=H::Tile;

// Independent scalar contraction, including both endpoints, non-real
// coefficients, a shifted mesh and translations outside its first cell.
void run(int rank,int ranks,bool gpu) {
    H::Basis basis{{0,1},{1,1}};
    const std::vector<H::Point> k{{.125,0,0},{.625,0,0}};
    H::Blocks c;
    Tile metric({2,2});
    metric(0,0)=2;
    metric(0,1)=metric(1,0)=.3;
    metric(1,1)=1;
    std::vector<Tile> density;
    Z vertex[2][2][2][2]{};
    for (int l=0; l<2; ++l) {
        Tile d({2,2});
        d(0,0)=.7;
        d(1,1)=-.2;
        d(0,1)=Z(.1,.3*(l+1));
        d(1,0)=std::conj(d(0,1));
        density.push_back(d);
    }
    for (int i : {0,1}) for (int j : {0,1}) for (int r : {-1,0,2}) {
        Tile t({1,1,1});
        t(0,0,0)=Z(.21+.05*r-.1*i,.07+.06*j);
        if ((1+r+4*i+2*j)%ranks==rank) c[i][{j,{r,0,0}}]=t;
        for (int l : {0,1}) {
            Z z=t(0,0,0)*std::exp(Z(0,2*std::acos(-1.)*k[l][0]*r));
            vertex[l][i][i][j]+=z;
            vertex[l][i][j][i]+=std::conj(z);
        }
    }
    auto result=H::compute(MPI_COMM_WORLD,basis,basis,k,c,metric,density,gpu);
    double err=0;
    for (int l : {0,1}) for (int i : {0,1}) for (int j : {0,1}) {
        Z ref{};
        for (int m : {0,1}) for (int a : {0,1}) for (int b : {0,1})
            for (int x : {0,1}) for (int y : {0,1})
                ref+=vertex[l][a][i][j]*metric(a,b)*vertex[m][b][x][y]*density[m](y,x);
        double e=std::abs(ref-result.at(l)(i,j));
        if (!(e<1e-12)) throw std::runtime_error("Hartree direct reference mismatch");
        err=std::max(err,e);
    }
    if (!rank) std::cout<<"Hartree ranks="<<ranks<<" gpu="<<gpu<<" error="<<err<<std::endl;
    if (rank==0) density.pop_back();
    bool caught=false;
    try { H::compute(MPI_COMM_WORLD,basis,basis,k,c,metric,density,gpu); }
    catch (const std::exception&) { caught=true; }
    if (!caught) throw std::runtime_error("Invalid rank-local density accepted");
}
} // namespace
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        run(rank,ranks,argc>1 && std::string(argv[1])=="--gpu");
    } catch (const std::exception& e) {
        std::cerr<<"Rank "<<rank<<": "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
