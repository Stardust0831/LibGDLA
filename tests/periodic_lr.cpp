#include <gdla/contractions/periodic_lr.hpp>
#include <fstream>
#include <iostream>
#include <RI/physics/LR.h>

namespace {
using namespace gdla::contractions;
using LR = PeriodicLR;
using Z = std::complex<double>;
using Tile = RI::Tensor<Z>;
using namespace periodic_detail;
const LR::Basis ao{{0,2},{1,3}}, aux{{0,2},{1,1}};
const std::vector<LR::Point> k{{0.,0.,0.},{1./3,0.,0.},{2./3,0.,0.}};
constexpr int occ=2, virt=3;
Tile sample(const RI::Shape_Vector& dims, int seed) {
    Tile t(dims);
    for (int n=0; n<count(dims); ++n)
        t.ptr()[n]=Z(.21*std::cos(seed+.7*n), .14*std::sin(.8*seed-.9*n));
    return t;
}
LR::Blocks blocks(Field f, int rank, int ranks, int seed) {
    LR::Blocks data;
    for (int i : {0,1}) for (int j : {0,1}) for (int r=-1; r<=1; ++r) {
        if (++seed%ranks!=rank) continue;
        Cell cell{r,0,0};
        data[i][{j,cell}]=sample(shape(f,key(i,j,cell),ao,aux),seed);
    }
    return data;
}

double compare(const LR::Matrices& ref, const LR::Matrices& actual, bool distributed) {
    double error=0;
    for (const auto& [i,row] : ref) for (const auto& [j,t] : row) {
        Tile result(t.shape);
        int copies=0;
        if (actual.count(i) && actual.at(i).count(j)) {
            const auto& got=actual.at(i).at(j);
            if (!has_valid_shape_and_storage(got,t.shape)) throw std::runtime_error("LR shape");
            result+=got;
            ++copies;
        }
        if (distributed) {
            MPI_Allreduce(MPI_IN_PLACE,&copies,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE,result.ptr(),count(t.shape),datatype<Z>(),MPI_SUM,MPI_COMM_WORLD);
        }
        if (copies!=1) throw std::runtime_error("LR pair owner count");
        for (int n=0; n<count(t.shape); ++n) {
            const double e=std::abs(t.ptr()[n]-result.ptr()[n]);
            if (!std::isfinite(e)) throw std::runtime_error("Nonfinite LR");
            error=std::max(error,e);
        }
    }
    return error;
}

void run(int rank, int ranks, bool gpu) {
    RI::LR<int,int,3,Z> oracle;
    oracle.init(k,occ,virt);
    oracle.set_parallel(MPI_COMM_SELF,ao.size(),k.size(),{3,1,1});
    for (int x=0; x<int(k.size()); ++x) {
        for (auto [i,n] : ao) oracle.map_psi[x][i]=sample({occ+virt,n},29*x+i+2);
        for (int y=0; y<int(k.size()); ++y) {
            LR::Point q{double((y-x+3)%3)/3,0,0};
            oracle.q2kpair[q].emplace_back(x,y);
        }
    }
    for (auto& [q,row] : oracle.q2kpair) oracle.q_list.push_back(q);
    auto c=blocks(C,0,1,0), v=blocks(W,0,1,17), w=blocks(W,0,1,24);
    oracle.set_Cs(c,0,{0,1},{0,1});
    oracle.set_Vs(v,0,{0,1},{0,1});
    oracle.set_Ws(w,0,{0,1},{0,1});
    std::ofstream log("/dev/null");
    oracle.cal_Csk_ao_mo("Cs_",log);
    LR lr(MPI_COMM_WORLD,ao,aux,k,occ,virt,gpu);
    const auto& half=lr.cal_Csk_ao_mo(blocks(C,rank,ranks,0),oracle.map_psi);
    const auto direct=lr.compute(blocks(W,rank,ranks,17),LR::Kernel::Hartree);
    const auto exchange=lr.compute(blocks(W,rank,ranks,24),LR::Kernel::Exchange);
    const std::vector<std::string> ov{"O","V","O","V"};
    const double errors[]={
        compare(oracle.Csk_ao_mo,half,false),
        compare(oracle.cal_cvc_mo_k_hartree_onthefly(ov,"Vs_",true),direct.A,true),
        compare(oracle.cal_cvc_mo_k_hartree_onthefly(ov,"Vs_",false),direct.B,true),
        compare(oracle.cal_cvc_mo_k_onthefly({"O","O","V","V"},"Ws_",true),exchange.A,true),
        compare(oracle.cal_cvc_mo_k_onthefly({"V","O","O","V"},"Ws_",false),exchange.B,true)};
    if (!rank) {
        std::cout << "LR ranks=" << ranks << " gpu=" << gpu << " errors C VA VB WA WB";
        for (double e : errors) std::cout << " " << e;
        std::cout << std::endl;
    }
    for (double e : errors) if (e>1.e-11) throw std::runtime_error("LR mismatch");
    if (ranks>1) {
        bool caught=false;
        try { lr.compute(v,LR::Kernel::Hartree); }
        catch (const std::invalid_argument&) { caught=true; }
        if (!caught) throw std::runtime_error("Repeated ownership accepted");
    }
}
} // namespace
int main(int argc, char** argv) {
    int provided,rank,ranks;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        if (provided<MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI requires MPI_THREAD_MULTIPLE");
        run(rank,ranks,argc>1 && std::string(argv[1])=="--gpu");
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
