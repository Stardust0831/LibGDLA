#include <gdla/contractions/periodic_chi0.hpp>
#include <gdla/gdla_config.h>
#include <RI/physics/RPA.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>

namespace {
using namespace gdla::contractions;
using periodic_detail::Cell;
using periodic_detail::Basis;
using Point=std::array<double,3>;
const std::array<Point,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
// verify_held_c swaps in a larger cell for a while.
Basis ao{{3,2},{8,1}}, aux{{3,1},{8,2}};
std::map<int,Point> positions{{3,{0,0,0}},{8,{.5,.5,.5}}};
template<class T> using Input=typename PeriodicPolarizability<T>::Native;
constexpr const char* layout_env="LIBGDLA_PERIODIC_CHI0_LAYOUT";
constexpr const char* symmetry_env="LIBGDLA_PERIODIC_CHI0_SYMMETRY";
// The GPU default shares X only when the build has a device transport for it.
constexpr bool default_shared_x=GDLA_HAS_SHARED_X;

// automatic and the env_ layouts select no layout; the env_ layouts set the environment.
enum class Layout { automatic, atom_pair, translation, shared_x, local_y, env_atom_pair, env_shared_x };
// The mirror symmetries are opt-in. automatic and transpose use symmetric G,
// and automatic selects nothing, so no mirror runs. env_off keeps the plain
// fixture and selects off through the environment. The Hermitian cases use
// Hermitian G and real C; auto_hermitian selects nothing and env_hermitian
// selects the symmetry through the environment.
enum class Symmetry { off, automatic, transpose, env_off, hermitian, auto_hermitian, env_hermitian };

const char* name(Layout layout) {
    switch (layout) {
    case Layout::automatic: return "default";
    case Layout::atom_pair: return "atom-pair";
    case Layout::translation: return "translation";
    case Layout::shared_x: return "shared-x";
    case Layout::local_y: return "local-y";
    case Layout::env_atom_pair: return "env-atom-pair";
    case Layout::env_shared_x: return "env-shared-x";
    }
    return "?";
}
const char* name(Symmetry symmetry) {
    switch (symmetry) {
    case Symmetry::off: return "off";
    case Symmetry::automatic: return "default";
    case Symmetry::transpose: return "transpose";
    case Symmetry::env_off: return "env-off";
    case Symmetry::hermitian: return "hermitian";
    case Symmetry::auto_hermitian: return "default-hermitian";
    case Symmetry::env_hermitian: return "env-hermitian";
    }
    return "?";
}

template<class T>
Input<T> fixture(int f,int rank,int ranks,Cell period,bool split) {
    Input<T> result;
    int id=0;
    for (auto [a,p] : ao) for (auto [b,q] : ao)
        for (int x=0;x<period[0];++x) for (int y=0;y<period[1];++y,++id) {
            if ((id+f*3)%7==4) continue;
            RI::Shape_Vector shape{p,q};
            if (f==0) shape={aux.at(a),p,q};

            auto add=[&](int owner,Cell r,double fraction) {
                if (rank!=owner) return;
                RI::Tensor<T> t(shape);
                for (size_t i=0;i<shape.get_shape_all();++i) {
                    double re=double((id*3+i+f)%13+1)/19;
                    if ((id+i)%3==0) re=-re;
                    if constexpr (std::is_same_v<T,double>) t.ptr()[i]=fraction*re;
                    else t.ptr()[i]=fraction*T(re,double(int((id+f*2+i)%5)-2)/11);
                }
                result[a][{b,r}]=std::move(t);
            };
            add(id%ranks,{x,y,0},split ? .25 : 1);
            if (split) add((id+1)%ranks,{x-period[0],y+period[1],0},.75);
        }
    return result;
}

// Each contribution t at (a,b,r) adds t/2 there and t^T/2 (or t^H/2) at
// (b,a,-r), so the summed G obeys G_ab(R) = G_ba(-R)^T (or ^H).
template<class T>
Input<T> symmetric(const Input<T>& input,bool hermitian=false) {
    Input<T> result;
    auto add=[&](int a,int b,Cell r,const RI::Tensor<T>& t,bool transpose) {
        const auto m=t.shape[0],n=t.shape[1];
        auto [it,fresh]=result[a].try_emplace({b,r},transpose ? RI::Shape_Vector{n,m} : t.shape);
        for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
            T v=T(.5)*t.ptr()[i*n+j];
            if constexpr (!std::is_floating_point_v<T>) if (transpose && hermitian) v=std::conj(v);
            it->second.ptr()[transpose ? j*m+i : i*n+j]+=v;
        }
    };
    for (const auto& [a,row]:input) for (const auto& [br,t]:row) {
        const auto& [b,r]=br;
        add(a,b,r,t,false);
        add(b,a,Cell{-r[0],-r[1],-r[2]},t,true);
    }
    return result;
}

template<class T>
void configure(PeriodicPolarizability<T>& solver,bool gpu,Layout layout,Symmetry symmetry) {
    solver.use_gpu(gpu);
    switch (layout) {
    case Layout::atom_pair: solver.use_translation_grid(false); break;
    case Layout::translation: solver.use_translation_grid(true,false); break;
    case Layout::shared_x: solver.use_translation_grid(true,true); break;
    case Layout::local_y: solver.use_local_crossed_half(); break;
    default: break;
    }
    if (symmetry==Symmetry::off) solver.use_transpose_symmetry(false);
    if (symmetry==Symmetry::transpose) solver.use_transpose_symmetry();
    if (symmetry==Symmetry::hermitian) solver.use_hermitian_symmetry();
}

template<class T>
Input<T> real_part(Input<T> input) {
    if constexpr (!std::is_floating_point_v<T>)
        for (auto& [a,row]:input) for (auto& [br,t]:row)
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=T(t.ptr()[i].real());
    return input;
}

// Every per-call buffer is released when cal_chi0s returns. The last output
// charge is the returned blocks, mirrors included, so the output peak covers
// them. On the CPU without mirrors the peak is the candidate blocks, below
// twice the returned ones in these fixtures, so a double charge shows.
template<class T>
int ledger_bad(const Input<T>& chi0s,bool gpu,bool mirror) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    long long held=0;
    for (auto b:{ChiBuffer::CFetch,ChiBuffer::G,ChiBuffer::XRound,ChiBuffer::Y,ChiBuffer::Output,
                 ChiBuffer::Scratch,ChiBuffer::DeviceX,ChiBuffer::DeviceY,ChiBuffer::DeviceOut})
        held+=ledger.current(b);
    long long bytes[2]={0,ledger.peak(ChiBuffer::Output)};
    for (const auto& [a,row]:chi0s) bytes[0]+=(long long)periodic_detail::tile_bytes(row);
    int bad=held!=0 || bytes[1]<bytes[0];
    MPI_Allreduce(MPI_IN_PLACE,bytes,2,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    if (!gpu && !mirror && bytes[0]>0 && bytes[1]>=2*bytes[0]) bad=1;
    return bad;
}

// Sums the blocks of every rank and compares them with ref, which only rank 0
// holds. A block on two ranks, a reference block on none or a wrong shape sets
// bad. Returns the largest absolute error on rank 0.
template<class T>
double reference_error(int rank,Cell period,const Input<T>& chi0s,const Input<T>& ref,int& bad) {
    double error=0;
    for (auto [a,p] : aux) for (auto [b,q] : aux)
        for (int x=-period[0]/2;x<(period[0]+1)/2;++x)
            for (int y=-period[1]/2;y<(period[1]+1)/2;++y) {
                auto k=std::make_pair(b,Cell{x,y,0});
                int present=chi0s.count(a) && chi0s.at(a).count(k);
                std::vector<T> value(p*q);
                if (present) {
                    const auto& t=chi0s.at(a).at(k);
                    if (t.shape.size()!=2 || t.shape[0]!=p || t.shape[1]!=q) bad=1;
                    else std::copy_n(t.ptr(),p*q,value.data());
                }
                MPI_Allreduce(MPI_IN_PLACE,&present,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE,value.data(),int(p*q),periodic_detail::datatype<T>(),MPI_SUM,MPI_COMM_WORLD);
                if (present>1) bad=1;
                if (!rank) {
                    const auto row=ref.find(a);
                    const RI::Tensor<T>* expect=nullptr;
                    if (row!=ref.end() && row->second.count(k)) expect=&row->second.at(k);
                    if (expect && expect->norm(2)>1e-12 && present!=1) bad=1;
                    for (size_t i=0;i<p*q;++i) {
                        double d=std::abs(value[i]-(expect ? expect->ptr()[i] : T(0)));
                        if (!std::isfinite(d)) bad=1;
                        error=std::max(error,d);
                    }
                }
            }
    return error;
}

// shared: 1 requires the X exchange on every rank, 0 forbids it, -1 accepts either.
template<class T>
void verify(int rank,int ranks,Cell period,bool gpu,Layout layout,Symmetry symmetry,int shared=-1) {
    const bool hermitian=symmetry==Symmetry::hermitian || symmetry==Symmetry::auto_hermitian ||
                         symmetry==Symmetry::env_hermitian;
    const bool symmetric_input=hermitian || symmetry==Symmetry::automatic || symmetry==Symmetry::transpose;
    const bool expect_mirror=symmetry==Symmetry::hermitian || symmetry==Symmetry::env_hermitian ||
                             symmetry==Symmetry::transpose;
    const bool expect_conjugate=expect_mirror && hermitian && !std::is_floating_point_v<T>;
    const bool env_shared=layout==Layout::env_shared_x;
    // The CPU default always shares X; the GPU default only with a device transport.
    const bool default_grid=layout==Layout::automatic && (!gpu || default_shared_x);
    const bool expect_grid=layout==Layout::translation || layout==Layout::shared_x || env_shared || default_grid;
    const bool may_share=ranks>1 && (layout==Layout::shared_x || env_shared || default_grid);
    if (!may_share) shared=0;
    // Field 0 is C; the Hermitian cases make it real.
    auto prepare=[&](int f,Input<T> input)->Input<T> {
        if (!f) return hermitian ? real_part<T>(std::move(input)) : input;
        return symmetric_input ? symmetric<T>(input,hermitian) : input;
    };
    auto field=[&](int f){ return prepare(f,fixture<T>(f,rank,ranks,period,true)); };
    PeriodicPolarizability<T> solver(ao,aux);
    configure(solver,gpu,layout,symmetry);
    if (layout==Layout::env_atom_pair) setenv(layout_env,"atom-pair",1);
    if (env_shared) setenv(layout_env,"shared-x",1);
    if (symmetry==Symmetry::env_off) setenv(symmetry_env,"off",1);
    if (symmetry==Symmetry::env_hermitian) setenv(symmetry_env,"hermitian",1);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    unsetenv(layout_env);
    unsetenv(symmetry_env);
    solver.set_Cs(field(0),.15,"c"); solver.set_Gs_pos(field(1),.15,"w"); solver.set_Gs_neg(field(2),.15,"g");
    solver.cal_chi0s({"c","w","g"});
    int ledger=ledger_bad<T>(solver.chi0s,gpu,expect_mirror);
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(prepare(0,fixture<T>(0,0,1,period,false)),.15);
        original.set_Gs_pos(prepare(1,fixture<T>(1,0,1,period,false)),.15);
        original.set_Gs_neg(prepare(2,fixture<T>(2,0,1,period,false)),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    int bad=0;
    double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);

    // Check the route that actually ran. Every fixture has mirror pairs.
    const auto route=solver.last_dispatch();
    long mirrored=long(route.mirrored);
    int shared_min=route.shared_x,shared_max=route.shared_x;
    MPI_Allreduce(MPI_IN_PLACE,&mirrored,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&shared_min,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&shared_max,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    int route_bad=route.transpose_symmetry!=expect_mirror || (mirrored>0)!=expect_mirror ||
                  route.conjugate!=expect_conjugate ||
                  route.translation_grid!=expect_grid || shared_min!=shared_max ||
                  (shared>=0 && shared_min!=shared);

    // Scaling C and its threshold keeps the same tiles and changes both C factors.
    // A sign-only change would miss a failure to invalidate both device caches.
    auto changed=field(0);
    for (auto& [a,row]:changed) for (auto& [br,t]:row)
        for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]*=T(-2);
    solver.set_Cs(changed,.30,"c");
    auto first=std::move(solver.chi0s);
    solver.cal_chi0s({"c","w","g"});
    ledger=ledger || ledger_bad<T>(solver.chi0s,gpu,expect_mirror);
    for (const auto& [a,row]:first) for (const auto& [br,t]:row) {
        const auto& again=solver.chi0s.at(a).at(br);
        for (std::size_t i=0;i<t.shape.get_shape_all();++i)
            if (std::abs(again.ptr()[i]-T(4)*t.ptr()[i])>1e-10) bad=1;
    }
    solver.set_Gs_neg({},0,"g");
    solver.cal_chi0s({"c","w","g"});
    if (!solver.chi0s.empty()) bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&route_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&ledger,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"LibRI chi0 reference ranks="<<ranks<<" period="<<period[0]<<"x"<<period[1]
                        <<" scalar_bytes="<<sizeof(T)<<" layout="<<name(layout)
                        <<" symmetry="<<name(symmetry)<<" route_grid="<<route.translation_grid
                        <<" route_shared_x="<<shared_min<<" route_transpose="<<route.transpose_symmetry
                        <<" route_conjugate="<<route.conjugate<<" mirrored="<<mirrored<<" max_abs="<<error<<" bad="<<bad
                        <<" route_bad="<<route_bad<<" ledger_bad="<<ledger<<std::endl;
    if (bad || route_bad || ledger || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
// Without shared X the GPU also cuts X into batches. A run with the default
// arena gives this rank's X and Y peaks. An arena of that Y plus room halfway
// between the largest X panel here (512 words) and the default X must then
// hold X to batches within that room and still match the reference. Each
// atom's X is 708 words at 59x2 and 1416 at 59x4, in two partner blocks.
template<class T>
void verify_small_arena(int rank,int ranks,Cell period,Layout layout,Symmetry symmetry) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    constexpr long long word=sizeof(T),panel=512;
    verify<T>(rank,ranks,period,true,layout,symmetry,0);
    const long long x=ledger.peak(ChiBuffer::DeviceX)/word,y=ledger.peak(ChiBuffer::DeviceY)/word;
    const long long room=std::max(panel,(x+panel)/2);
    char value[64];
    std::snprintf(value,sizeof value,"%.17g",double((y+room)*word)/(1024.0*1024.0));
    setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB",value,1);
    verify<T>(rank,ranks,period,true,layout,symmetry,0);
    unsetenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB");
    const long long small=ledger.peak(ChiBuffer::DeviceX)/word;
    int bad=small>room,batched=small<x;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&batched,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Non-shared GPU X batches layout="<<name(layout)<<" period="<<period[0]<<"x"<<period[1]
                        <<" rank0_x_words="<<x<<"->"<<small<<" room="<<room<<" batched="<<batched<<" bad="<<bad<<std::endl;
    if (bad || !batched) MPI_Abort(MPI_COMM_WORLD,2);
}
#endif

// A supercell-like cell: four atoms of each of two species, listed by species
// as ABACUS lists them, and a short period. The translation grid then cuts the
// atom pairs between the ranks, so a rank packs the C of a few atoms only and
// an atom's X comes from the ranks holding it; on the GPU, X batches mix atoms,
// here also cut by a small arena. Every rank packs less C left than one rank
// holding all of it.
template<class T>
void verify_held_c(int rank,int ranks,bool gpu) {
    using periodic_detail::ChiBuffer;
    const auto& ledger=periodic_detail::ChiMemoryLedger::instance();
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    for (int a=0;a<8;++a) {
        ao[a]=a<4 ? 2 : 1;
        aux[a]=a<4 ? 1 : 2;
        positions[a]={.125*a,.25*(a%4),.5*(a%2)};
    }
    const Cell period{2,1,1};
    long long full=0;
    {
        PeriodicPolarizability<T> solver(ao,aux);
        configure(solver,gpu,Layout::automatic,Symmetry::transpose);
        solver.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        solver.set_Cs(fixture<T>(0,0,1,period,false),.15,"c");
        solver.set_Gs_pos(symmetric<T>(fixture<T>(1,0,1,period,false)),.15,"w");
        solver.set_Gs_neg(symmetric<T>(fixture<T>(2,0,1,period,false)),.15,"g");
        solver.cal_chi0s({"c","w","g"});
        full=ledger.peak(ChiBuffer::CLeft);
    }
    verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::off,1);
    long long held=ledger.peak(ChiBuffer::CLeft);
    verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::transpose,1);
    held=std::max(held,ledger.peak(ChiBuffer::CLeft));
    int batched=1;
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    if (gpu) {
        // An arena of half of X and the largest Y group needs at least two X
        // batches: the batches get the arena less y_reserve, at least that Y.
        constexpr long long word=sizeof(T);
        const long long x=ledger.peak(ChiBuffer::DeviceX)/word,y=ledger.peak(ChiBuffer::DeviceY)/word;
        long long arena=x/2+y+1;
        MPI_Allreduce(MPI_IN_PLACE,&arena,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
        char value[64];
        std::snprintf(value,sizeof value,"%.17g",double(arena*word)/(1024.0*1024.0));
        setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB",value,1);
        verify<T>(rank,ranks,period,gpu,Layout::automatic,Symmetry::transpose,1);
        unsetenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB");
        held=std::max(held,ledger.peak(ChiBuffer::CLeft));
        batched=ledger.peak(ChiBuffer::DeviceX)/word<x;
        MPI_Allreduce(MPI_IN_PLACE,&batched,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    }
#endif
    // One solver keeps its C while G, and with it the outputs, change. Without
    // the G of atom 0 no rank closes atom 0 as a right atom, so every rank holds
    // it; without the G of atom 1 every rank needs atom 1 instead, and the ranks
    // that do not close atom 0 must drop its packed C (and its device copy) on
    // that miss. A call that packs C must then hold what a fresh solver holds,
    // and every call must give a fresh solver's outputs.
    int reuse_bad=0;
    {
        auto without=[](Input<T> g,int atom) {
            g.erase(atom);
            for (auto& [a,row]:g)
                for (auto it=row.begin();it!=row.end();) it=it->first.first==atom ? row.erase(it) : std::next(it);
            return g;
        };
        auto set_g=[&](PeriodicPolarizability<T>& s,int skip) {
            for (const int f:{1,2}) {
                auto g=symmetric<T>(fixture<T>(f,rank,ranks,period,true));
                if (skip>=0) g=without(std::move(g),skip);
                if (f==1) s.set_Gs_pos(std::move(g),.15,"w");
                else s.set_Gs_neg(std::move(g),.15,"g");
            }
        };
        auto same=[](const Input<T>& x,const Input<T>& y) {
            if (x.size()!=y.size()) return false;
            for (const auto& [a,row]:x) {
                const auto it=y.find(a);
                if (it==y.end() || it->second.size()!=row.size()) return false;
                for (const auto& [k,t]:row) {
                    const auto jt=it->second.find(k);
                    if (jt==it->second.end() || jt->second.shape.get_shape_all()!=t.shape.get_shape_all()) return false;
                    for (std::size_t i=0;i<t.shape.get_shape_all();++i)
                        if (std::abs(t.ptr()[i]-jt->second.ptr()[i])>1e-12) return false;
                }
            }
            return true;
        };
        auto start=[&](PeriodicPolarizability<T>& s) {
            configure(s,gpu,Layout::automatic,Symmetry::transpose);
            s.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
            s.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
        };
        PeriodicPolarizability<T> reused(ao,aux);
        start(reused);
        for (const int skip:{0,1,-1}) {
            set_g(reused,skip);
            reused.cal_chi0s({"c","w","g"});
            const long long mine=ledger.current(ChiBuffer::CLeft);
            PeriodicPolarizability<T> fresh(ao,aux);
            start(fresh);
            set_g(fresh,skip);
            fresh.cal_chi0s({"c","w","g"});
            // The full call reuses the cache without packing, so it may hold more.
            if (skip>=0 && ledger.current(ChiBuffer::CLeft)!=2*mine) reuse_bad=1;
            if (!same(reused.chi0s,fresh.chi0s)) reuse_bad=1;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&reuse_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    ao=ao0; aux=aux0; positions=positions0;
    MPI_Allreduce(MPI_IN_PLACE,&held,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&full,1,MPI_LONG_LONG,MPI_MIN,MPI_COMM_WORLD);
    const int bad=full<=0 || held>=full || !batched || reuse_bad;
    if (!rank) std::cout<<"Held C ranks="<<ranks<<" scalar_bytes="<<sizeof(T)<<" c_left_bytes max="<<held
                        <<" all="<<full<<" gpu_batched="<<batched<<" reuse_bad="<<reuse_bad<<" bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,2);
}

// Sparse support (review of #23). G couples only the atoms 0, N, 2N and 3N
// of one species (N ranks), or every atom to atom 0 only (hub); C has uneven
// neighbours. The right atoms of the outputs are then four atoms, which species
// dealing over every atom with C gave all to rank 0, or one atom, whose
// outputs must be dealt round-robin. Every rank must own at most 1.25 times
// its share of the output blocks and bytes and match LibRI; on the GPU also of
// the device output arena, and the outputs must fit a device budget of the
// largest arena, which is below all outputs on one rank.
template<class T>
void verify_sparse_owners(int rank,int ranks,bool gpu,bool hub) {
    const Basis ao0=ao,aux0=aux;
    const auto positions0=positions;
    ao.clear(); aux.clear(); positions.clear();
    const int atoms=4*ranks;
    for (int a=0;a<atoms;++a) {
        ao[a]=2;
        aux[a]=2;
        positions[a]={double(a)/atoms,.25*(a%4),.5*(a%2)};
    }
    const Cell period{2,1,1};
    // Each G tile on one rank, or all of them for the reference.
    auto sparse_g=[&](int f,bool all) {
        Input<T> g;
        int id=0;
        for (auto [a,p]:ao) for (auto [b,q]:ao) for (int x=0;x<period[0];++x,++id) {
            if (hub ? b!=0 : (a%ranks || b%ranks)) continue;
            if (!all && id%ranks!=rank) continue;
            RI::Tensor<T> t({p,q});
            for (std::size_t i=0;i<t.shape.get_shape_all();++i) t.ptr()[i]=T(double((id*5+i*3+f)%11+1)/17);
            g[a][{b,Cell{x,0,0}}]=std::move(t);
        }
        return g;
    };
    auto run=[&](PeriodicPolarizability<T>& s) {
        configure(s,gpu,Layout::automatic,Symmetry::off);
        s.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        s.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
        s.set_Gs_pos(sparse_g(1,false),.15,"w");
        s.set_Gs_neg(sparse_g(2,false),.15,"g");
        s.cal_chi0s({"c","w","g"});
    };
    Input<T> ref;
    if (!rank) {
        RI::RPA<int,int,3,T> original;
        original.set_parallel(MPI_COMM_SELF,positions,lattice,period);
        original.set_symmetry(false,{});
        original.set_Cs(fixture<T>(0,0,1,period,false),.15);
        original.set_Gs_pos(sparse_g(1,true),.15);
        original.set_Gs_neg(sparse_g(2,true),.15);
        original.cal_chi0s();
        ref=std::move(original.chi0s);
    }
    int bad=0;
    PeriodicPolarizability<T> solver(ao,aux);
    run(solver);
    double error=reference_error<T>(rank,period,solver.chi0s,ref,bad);
    // Blocks and bytes: this rank's, the largest and the sum over ranks.
    long long most[2]={0,0};
    for (const auto& [a,row]:solver.chi0s) {
        most[0]+=(long long)row.size();
        most[1]+=(long long)periodic_detail::tile_bytes(row);
    }
    long long all[2]={most[0],most[1]};
    MPI_Allreduce(MPI_IN_PLACE,most,2,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,all,2,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    for (int i:{0,1})
        if (all[i]==0 || 4*most[i]*ranks>5*all[i]) bad=1;
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    if (gpu) {
        // The device arena holds every planned output, also those that get no
        // term. Take the largest arena of the first run plus one word for rounding.
        const long long arena=periodic_detail::ChiMemoryLedger::instance().peak(periodic_detail::ChiBuffer::DeviceOut);
        long long budget=arena,arenas=arena;
        MPI_Allreduce(MPI_IN_PLACE,&budget,1,MPI_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&arenas,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
        if (4*budget*ranks>5*arenas) bad=1;
        budget+=(long long)sizeof(T);
        char value[64];
        std::snprintf(value,sizeof value,"%.17g",double(budget)/(1024.0*1024.0));
        setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB",value,1);
        PeriodicPolarizability<T> capped(ao,aux);
        run(capped);
        unsetenv("LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB");
        error=std::max(error,reference_error<T>(rank,period,capped.chi0s,ref,bad));
        if (budget>=arenas) bad=1;
    }
#endif
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    ao=ao0; aux=aux0; positions=positions0;
    if (!rank) std::cout<<"Sparse owners "<<(hub ? "hub" : "stride")<<" ranks="<<ranks<<" scalar_bytes="<<sizeof(T)
                        <<" blocks max="<<most[0]<<" all="<<all[0]<<" bytes max="<<most[1]<<" all="<<all[1]
                        <<" max_abs="<<error<<" bad="<<bad<<std::endl;
    if (bad || error>1e-10) MPI_Abort(MPI_COMM_WORLD,2);
}

// chi_x_panels cuts X into rounds of at most the budget and splits a
// translation between its tiles; only a single tile larger than the budget
// makes a larger round. Every X key lands in one round, an empty cell of a
// huge period costs nothing, and a budget that holds everything gives the
// panels of chi_half_panels.
void check_rounds(int rank) {
    using namespace periodic_detail;
    // Left atom 0 (3 aux, 2 AO) is its own only neighbour, so X_0,K(V) has
    // the key of G_0,K(V). Partners 1 to 4 have 4 AO: each X tile is 24 words.
    const Basis basis{{0,2},{1,4},{2,4},{3,4},{4,4}};
    std::map<int,ChiSite<double>> sites;
    auto& a=sites[0];
    a.aux=3; a.ao=2; a.width=2;
    a.neighbors={{key(0,0,{0,0,0}),0,2}};
    const std::set<int> active{0};
    int bad=0;
    auto run=[&](Cell period,const std::vector<Cell>& cells,std::size_t budget,std::vector<std::size_t> expect) {
        ChiTiles<double> gs;
        for (const auto& v:cells) for (int k=1;k<=4;++k) gs.emplace(key(0,k,v),RI::Tensor<double>({1,1}));
        std::vector<std::size_t> ends,words;
        const auto panels=chi_x_panels(sites,gs,active,basis,period,budget,ends);
        std::set<Key> seen;
        std::size_t first=0,columns=0;
        for (auto end:ends) {
            std::size_t w=0;
            for (std::size_t i=first;i<end;++i) {
                w+=std::size_t(a.aux)*a.ao*panels[i].width;
                for (const auto& col:panels[i].columns) { seen.insert(col.key); ++columns; }
            }
            words.push_back(w);
            first=end;
        }
        const bool ok=first==panels.size() && columns==gs.size() && seen.size()==gs.size() &&
                      std::all_of(seen.begin(),seen.end(),[&](const Key& k){ return gs.count(k)>0; }) &&
                      (expect.empty() || words==expect);
        if (!ok) bad=1;
        return panels;
    };
    // One translation of four tiles (96 words) is cut into rounds of 48.
    run({5,1,1},{{0,0,0}},48,{48,48});
    // Two translations, each larger than a 60-word budget.
    run({5,1,1},{{0,0,0},{1,0,0}},60,{48,48,48,48});
    // A tile larger than the budget gets a round of its own.
    run({5,1,1},{{0,0,0},{2,0,0}},10,std::vector<std::size_t>(8,24));
    // A sparse period of about 8e15 cells holds three translations.
    run({200001,200001,200001},{{0,0,0},{100000,-100000,5},{-7,3,99999}},72,{72,24,72,24,72,24});
    // A budget that holds everything reproduces chi_half_panels.
    const std::vector<Cell> cells{{0,0,0},{1,0,0},{-2,0,0}};
    const auto whole=run({5,1,1},cells,1000,{288});
    ChiTiles<double> gs;
    for (const auto& v:cells) for (int k=1;k<=4;++k) gs.emplace(key(0,k,v),RI::Tensor<double>({1,1}));
    const auto plain=chi_half_panels(sites,gs,active,basis,Cell{5,1,1},false);
    bool same=plain.size()==whole.size();
    for (std::size_t i=0;same && i<plain.size();++i) {
        same=plain[i].width==whole[i].width && plain[i].columns.size()==whole[i].columns.size();
        for (std::size_t c=0;same && c<plain[i].columns.size();++c)
            same=plain[i].columns[c].key==whole[i].columns[c].key && plain[i].columns[c].width==whole[i].columns[c].width;
    }
    if (!same) bad=1;
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"X round planner bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,3);
}

// Sets (or, with nullptr, clears) one variable for its lifetime, then restores it.
class EnvValue {
public:
    EnvValue(const char* name,const char* value) : name_(name) {
        if (const char* old=std::getenv(name)) { had_=true; old_=old; }
        if (value) setenv(name,value,1);
        else unsetenv(name);
    }
    EnvValue(const EnvValue&)=delete;
    EnvValue& operator=(const EnvValue&)=delete;
    ~EnvValue() {
        if (had_) setenv(name_,old_.c_str(),1);
        else unsetenv(name_);
    }
private:
    const char* name_;
    bool had_=false;
    std::string old_;
};

std::vector<double> values(const Input<double>& chi0s) {
    std::vector<double> out;
    for (const auto& [a,row]:chi0s) for (const auto& [key,t]:row)
        out.insert(out.end(),t.ptr(),t.ptr()+t.shape.get_shape_all());
    return out;
}

// A budget of the active backend must be a finite positive number of MiB. A
// bad value on one rank fails set_parallel on every rank and keeps the
// previous result. The other backend's budgets are not read.
// LIBGDLA_CHI0_MEMORY must be set on every rank or on none. Variables set
// for the whole run are restored afterwards.
void rejects_budgets(int rank,int ranks,bool gpu) {
    const Cell period{3,2,1};
    PeriodicPolarizability<double> solver(ao,aux);
    solver.use_gpu(gpu);
    auto run=[&] {
        solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
        solver.set_Cs(fixture<double>(0,rank,ranks,period,true),.15,"c");
        solver.set_Gs_pos(fixture<double>(1,rank,ranks,period,true),.15,"w");
        solver.set_Gs_neg(fixture<double>(2,rank,ranks,period,true),.15,"g");
        solver.cal_chi0s({"c","w","g"});
    };
    run();
    const auto previous=values(solver.chi0s);
    const char* active[]={"LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB",nullptr};
    const char* device[]={"LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB","LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB"};
    const char* const* names=gpu ? device : active;
    const char* inactive=gpu ? "LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB" : "LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB";
    int failures=0,cases=0;
    auto expect_failure=[&](const char* variable,const char* value,int victim) {
        int caught=0;
        {
            std::optional<EnvValue> env;
            if (rank==victim) env.emplace(variable,value);
            try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period); }
            catch (const std::exception&) { caught=1; }
        }
        MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        int kept=values(solver.chi0s)==previous;
        MPI_Allreduce(MPI_IN_PLACE,&kept,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        ++cases;
        if (!caught || !kept) ++failures;
    };
    for (int i=0;i<2 && names[i];++i)
        for (const char* value:{"1garbage","inf","nan","1e999","1e-400","0","-1"," ",""})
            expect_failure(names[i],value,ranks-1);
    // Flip the report on rank 0 only, whether or not the run sets it.
    if (ranks>1) expect_failure("LIBGDLA_CHI0_MEMORY",std::getenv("LIBGDLA_CHI0_MEMORY") ? nullptr : "1",0);
    // An inactive budget is never parsed, and the retry succeeds.
    {
        EnvValue env(inactive,"garbage");
        run();
    }
    int same=values(solver.chi0s)==previous;
    MPI_Allreduce(MPI_IN_PLACE,&same,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected bad budgets cases="<<cases<<" failures="<<failures<<" retry="<<same<<std::endl;
    if (failures || !same) MPI_Abort(MPI_COMM_WORLD,3);
}

// An unknown environment value fails set_parallel on every rank.
void rejects(int rank,bool gpu,const char* variable) {
    PeriodicPolarizability<double> solver(ao,aux);
    solver.use_gpu(gpu);
    setenv(variable,"unknown",1);
    int caught=0;
    try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
    catch (const std::exception&) { caught=1; }
    unsetenv(variable);
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected "<<variable<<"=unknown caught="<<caught<<std::endl;
    if (!caught) MPI_Abort(MPI_COMM_WORLD,3);
}

// Without a device transport for X, set_parallel rejects GPU shared X on every
// rank, whether the caller or the environment asks for it.
void rejects_gpu_shared_x(int rank) {
    for (bool env:{false,true}) {
        PeriodicPolarizability<double> solver(ao,aux);
        solver.use_gpu();
        if (env) setenv(layout_env,"shared-x",1);
        else solver.use_translation_grid(true,true);
        int caught=0;
        std::string message;
        try { solver.set_parallel(MPI_COMM_WORLD,positions,lattice,Cell{3,2,1}); }
        catch (const std::invalid_argument& e) { caught=1; message=e.what(); }
        unsetenv(layout_env);
        MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        if (!rank) std::cout<<"Rejected GPU shared X from the "<<(env ? "environment" : "caller")
                            <<" caught="<<caught<<" ("<<message<<")"<<std::endl;
        if (!caught) MPI_Abort(MPI_COMM_WORLD,3);
    }
}

// An explicit Hermitian symmetry rejects complex C on every rank. The same
// solver then accepts real C.
void rejects_complex_c(int rank,int ranks,bool gpu) {
    using T=std::complex<double>;
    const Cell period{3,2,1};
    PeriodicPolarizability<T> solver(ao,aux);
    solver.use_gpu(gpu);
    solver.use_hermitian_symmetry();
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,period);
    solver.set_Cs(fixture<T>(0,rank,ranks,period,true),.15,"c");
    solver.set_Gs_pos(symmetric<T>(fixture<T>(1,rank,ranks,period,true),true),.15,"w");
    solver.set_Gs_neg(symmetric<T>(fixture<T>(2,rank,ranks,period,true),true),.15,"g");
    int caught=0;
    try { solver.cal_chi0s({"c","w","g"}); }
    catch (const std::invalid_argument&) { caught=1; }
    solver.set_Cs(real_part<T>(fixture<T>(0,rank,ranks,period,true)),.15,"c");
    solver.cal_chi0s({"c","w","g"});
    int retried=solver.last_dispatch().conjugate && !solver.chi0s.empty();
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&retried,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Rejected Hermitian symmetry with complex C caught="<<caught
                        <<" retried="<<retried<<std::endl;
    if (!caught || !retried) MPI_Abort(MPI_COMM_WORLD,3);
}
}
// translation_owners on the planner counterexample of the review of #23:
// 128 atoms of one species with 600 ABFs, 8 ranks, outputs only between the
// atoms 0, 8, ..., 120 at two translations. Each rank gets 64 blocks (175.78
// MiB in FP64) and each right atom stays on one rank; species dealing over
// every atom gave all 512 to rank 0. With atom 0 the only right atom the plan
// falls back to dealing round-robin (32 blocks each). Two species of 8 atoms
// on 4 ranks keep each right atom on one rank, 2 atoms of each species per rank.
// Atoms with fewer neighbours are dealt by cost where that lowers the largest
// rank's cost (4 ranks), and keep atom order where it would not (8 ranks).
void check_owners(int rank) {
    using namespace periodic_detail;
    int bad=0;
    // width: the C neighbour width of a right atom (its AO count if absent);
    // even_work: every rank must then get the same estimated work.
    auto check=[&](const Basis& aux,const Basis& ao,const std::set<Key>& outputs,int ranks,
                   std::size_t blocks,std::size_t bytes,bool whole_b,const Basis& width={},bool even_work=true) {
        auto cost=[&](const Key& k) {
            const double u=double(aux.at(k[0])),p=double(ao.at(k[0])),v=double(aux.at(k[1])),q=double(ao.at(k[1]));
            const double w=double(width.count(k[1]) ? width.at(k[1]) : ao.at(k[1]));
            return u*q*(w*(p+v)+v*p);
        };
        auto size=[&](const Key& k){ return sizeof(double)*aux.at(k[0])*aux.at(k[1]); };
        const auto owners=translation_owners(outputs,ranks,aux,ao,cost,size);
        std::vector<std::size_t> count(std::size_t(ranks),0),total(std::size_t(ranks),0);
        std::vector<double> work(std::size_t(ranks),0);
        std::map<int,std::set<int>> b_ranks;
        for (const auto& [k,r]:owners) {
            ++count[std::size_t(r)];
            total[std::size_t(r)]+=size(k);
            work[std::size_t(r)]+=cost(k);
            b_ranks[k[1]].insert(r);
        }
        if (owners.size()!=outputs.size()) bad=1;
        for (int r=0;r<ranks;++r)
            if (count[std::size_t(r)]!=blocks || (bytes && total[std::size_t(r)]!=bytes)) bad=1;
        if (whole_b) for (const auto& [b,rs]:b_ranks) if (rs.size()!=1) bad=1;
        if (!width.empty() && even_work && *std::max_element(work.begin(),work.end())!=*std::min_element(work.begin(),work.end())) bad=1;
        return b_ranks;
    };
    Basis aux,ao;
    for (int a=0;a<128;++a) { aux[a]=600; ao[a]=13; }
    std::set<Key> stride,hub;
    for (int a=0;a<128;++a)
        for (int x=0;x<2;++x) {
            hub.insert(key(a,0,{x,0,0}));
            if (a%8==0) for (int b=0;b<128;b+=8) stride.insert(key(a,b,{x,0,0}));
        }
    check(aux,ao,stride,8,64,std::size_t(64)*600*600*sizeof(double),true);
    check(aux,ao,hub,8,32,std::size_t(32)*600*600*sizeof(double),false);
    Basis aux2,ao2;
    std::set<Key> dense;
    for (int a=0;a<16;++a) { aux2[a]=a<8 ? 97 : 72; ao2[a]=a<8 ? 18 : 13; }
    for (int a=0;a<16;++a) for (int b=0;b<16;++b) for (int x=0;x<3;++x) dense.insert(key(a,b,{x,0,0}));
    const auto b_ranks=check(aux2,ao2,dense,4,192,0,true);
    std::vector<int> per(8,0);
    for (const auto& [b,rs]:b_ranks) ++per[std::size_t(*rs.begin()*2+(b<8 ? 0 : 1))];
    for (int n:per) if (n!=2) bad=1;
    // Every 4th atom keeps only its on-site C (a surface or a vacancy
    // neighbour). Atom-order round-robin would give all of them to rank 0.
    Basis aux3,ao3,width3;
    std::set<Key> thin;
    for (int a=0;a<16;++a) { aux3[a]=600; ao3[a]=13; width3[a]=a%4 ? 390 : 13; }
    for (int a=0;a<16;++a) for (int b=0;b<16;++b) thin.insert(key(a,b,{0,0,0}));
    check(aux3,ao3,thin,4,64,std::size_t(64)*600*600*sizeof(double),true,width3);
    // On 8 ranks every rank gets two atoms and some rank two full ones in any
    // order, so dealing by cost gains nothing: atom order stays, atoms 0 and 8
    // on rank 0, 4 and 12 on rank 4.
    const auto thin8=check(aux3,ao3,thin,8,32,std::size_t(32)*600*600*sizeof(double),true,width3,false);
    for (int b=0;b<16;++b) if (*thin8.at(b).begin()!=b%8) bad=1;
    if (!rank) std::cout<<"Translation owners bad="<<bad<<std::endl;
    if (bad) MPI_Abort(MPI_COMM_WORLD,2);
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    // Test the built-in defaults. The environment cases set their own values.
    unsetenv(layout_env);
    unsetenv(symmetry_env);
    // --shared-x is kept as an alias: the GPU default already exchanges X.
    const std::string mode=argc==2 ? argv[1] : "";
    const bool gpu=mode=="--gpu" || mode=="--shared-x";
    // A GPU build shares X only with a device transport; without one
    // set_parallel rejects an explicit shared-X request.
    const bool x_transport=!gpu || default_shared_x;
    for (Symmetry symmetry:{Symmetry::off,Symmetry::automatic,Symmetry::transpose}) {
        for (Cell period:{Cell{3,2,1},Cell{1,1,1}}) {
            verify<double>(rank,ranks,period,gpu,Layout::automatic,symmetry);
            verify<std::complex<double>>(rank,ranks,period,gpu,Layout::automatic,symmetry);
            verify<double>(rank,ranks,period,gpu,Layout::atom_pair,symmetry);
        }
        if (ranks>1) {
            verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
            verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
            if (x_transport) {
                verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::shared_x,symmetry);
                verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::shared_x,symmetry);
            }
        }
    }
    // An even period has R = -R images on the zone boundary.
    verify<double>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::transpose);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_off);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::env_atom_pair,Symmetry::automatic);
    if (x_transport) verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::env_shared_x,Symmetry::automatic);
    // Hermitian G with real C: complex T mirrors conjugate transposes when
    // asked, real T falls back to the transpose, and no choice runs no mirror.
    for (Symmetry symmetry:{Symmetry::hermitian,Symmetry::auto_hermitian}) {
        for (Cell period:{Cell{3,2,1},Cell{1,1,1}})
            verify<std::complex<double>>(rank,ranks,period,gpu,Layout::automatic,symmetry);
        if (ranks>1) verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::translation,symmetry);
    }
    verify<std::complex<double>>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::hermitian);
    verify<std::complex<double>>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_hermitian);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::hermitian);
    verify<double>(rank,ranks,Cell{3,2,1},gpu,Layout::automatic,Symmetry::env_hermitian);
    rejects_complex_c(rank,ranks,gpu);
    rejects(rank,gpu,symmetry_env);
    rejects(rank,gpu,layout_env);
    rejects_budgets(rank,ranks,gpu);
    check_rounds(rank);
    check_owners(rank);
    if (!x_transport) rejects_gpu_shared_x(rank);
    // CPU shared X. At 59x2 each atom's X spans two 256-column panels, so up
    // to four ranks each produce a panel; local-y builds only the owned Y.
    if (!gpu && ranks>1) {
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::automatic,Symmetry::automatic,1);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::atom_pair,Symmetry::automatic,0);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::transpose);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::translation,Symmetry::automatic,0);
    }
    if (ranks>1 && x_transport) {
        verify_held_c<double>(rank,ranks,gpu);
        verify_held_c<std::complex<double>>(rank,ranks,gpu);
        for (const bool hub:{false,true}) {
            verify_sparse_owners<double>(rank,ranks,gpu,hub);
            verify_sparse_owners<std::complex<double>>(rank,ranks,gpu,hub);
        }
    }
    // Host X in rounds of a few panels, and closures that gather the right
    // layout of C from its left layout, on the shared, atom-pair and local-y routes.
    if (!gpu) {
        setenv("LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB","0.0005",1);
        setenv("LIBGDLA_PERIODIC_CHI0_C","left",1);
        verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::automatic,Symmetry::transpose);
        verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::hermitian);
        if (ranks>1) verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::local_y,Symmetry::transpose);
        unsetenv("LIBGDLA_PERIODIC_CHI0_C");
        verify<double>(rank,ranks,Cell{4,2,1},gpu,Layout::automatic,Symmetry::transpose);
        unsetenv("LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB");
        // Every rank uses the smallest round set on any rank, here rank 0 only.
        if (ranks>1) {
            if (!rank) setenv("LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB","0.0005",1);
            verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
            unsetenv("LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB");
        }
    }
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
    // The sparse C fixture still spans more than 128 AO columns here.
    // This also exercises partial neighbors at a reduction-slice boundary.
    if (gpu) {
        const int shares=ranks>1 && default_shared_x;
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::off);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::transpose);
        // Real inputs with the default layout, with and without the transpose symmetry.
        verify<double>(rank,ranks,Cell{59,1,1},gpu,Layout::automatic,Symmetry::automatic,shares);
        verify<double>(rank,ranks,Cell{59,1,1},gpu,Layout::automatic,Symmetry::transpose,shares);
        if (ranks>1) {
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::off);
            verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::local_y,Symmetry::transpose);
            if (x_transport) {
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::off,1);
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
                // At 59x2 each atom's X is a 512-word and a 196-word panel and the
                // largest Y group of a rank holds 118 to 236 words, so an arena of
                // 780 words runs every atom in two X batches with its Y beside them.
                setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB","0.00595",1);
                verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
                setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB","0.0119",1);
                verify<std::complex<double>>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::hermitian,1);
                // At 59x4 the first partner block (1024 words) exceeds an arena of
                // 1100 words less Y, so it is cut between its panels.
                setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB","0.00839",1);
                verify<double>(rank,ranks,Cell{59,4,1},gpu,Layout::shared_x,Symmetry::transpose,1);
                // Every rank uses the smallest arena set on any rank, here rank 0 only.
                if (!rank) setenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB","0.00595",1);
                else unsetenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB");
                verify<double>(rank,ranks,Cell{59,2,1},gpu,Layout::shared_x,Symmetry::off,1);
                unsetenv("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB");
            }
            verify_small_arena<std::complex<double>>(rank,ranks,Cell{59,2,1},Layout::local_y,Symmetry::transpose);
            verify_small_arena<double>(rank,ranks,Cell{59,4,1},Layout::translation,Symmetry::off);
        }
        verify_small_arena<double>(rank,ranks,Cell{59,4,1},Layout::atom_pair,Symmetry::transpose);
        verify_small_arena<std::complex<double>>(rank,ranks,Cell{59,2,1},Layout::atom_pair,Symmetry::off);
        verify<std::complex<double>>(rank,ranks,Cell{59,1,1},gpu,Layout::atom_pair,Symmetry::hermitian);
    }
#endif
    MPI_Finalize();
}
