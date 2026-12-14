// Image-resolved independent-particle response for periodic unit cells.
#pragma once
#include "periodic_gw.hpp"
#include "detail/periodic_chi_resident.hpp"
#include "detail/periodic_chi_memory.hpp"
#include <gdla/gdla_config.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <type_traits>

namespace gdla::contractions {
template<class T=double> class PeriodicPolarizability {
    using Tiles=periodic_detail::ChiTiles<T>;
    using Sites=std::map<int,periodic_detail::ChiSite<T>>;
    using Store=periodic_detail::Store<T>;
    using Key=periodic_detail::Key;
public:
    using Basis=periodic_detail::Basis;
    using Cell=periodic_detail::Cell;
    using Native=periodic_detail::Native<T>;
    using Position=std::array<double,3>;
    // The route the last cal_chi0s took on this rank.
    struct Dispatch {
        bool translation_grid=false;
        bool shared_x=false;            // X exchanged between ranks.
        bool transpose_symmetry=false;  // Mirror pairs share one contraction.
        bool conjugate=false;           // Mirrors are conjugate transposes.
        std::size_t mirrored=0;         // Local blocks returned as a mirror.
    };
    Native chi0s;
    PeriodicPolarizability(Basis ao,Basis aux):ao_(std::move(ao)),aux_(std::move(aux)) {}
    void use_gpu(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic chi0 backend before set_parallel");
        gpu_=enabled;
    }
    // Spread translations of each atom pair across the communicator. With
    // share_x every rank computes part of the half product X and the ranks
    // exchange it: through host MPI on the CPU, and on the GPU through the
    // LibDDLA communication handle created in set_parallel.
    // Without an explicit layout, CPU runs use the translation grid with X
    // shared through host MPI. GPU runs do the same when the build has a device
    // transport for X (GDLA_HAS_SHARED_X) and otherwise use the atom-pair layout.
    // LIBGDLA_PERIODIC_CHI0_LAYOUT=atom-pair, local-y or shared-x replaces that
    // default on either backend. Without that transport, set_parallel rejects
    // shared X on the GPU.
    void use_translation_grid(bool enabled=true,bool share_x=false) {
        if (comm_) throw std::logic_error("Select the periodic chi0 grid before set_parallel");
        translation_grid_=enabled;
        shared_x_=enabled && share_x;
        layout_explicit_=true;
    }
    void use_local_crossed_half(bool enabled=true) {
        if (comm_) throw std::logic_error("Select the periodic chi0 half-product layout before set_parallel");
        local_y_=enabled;
        layout_explicit_=true;
    }
    // The mirror symmetries are off unless the caller enables one; the solver
    // does not check the relation against the inputs.
    // LIBGDLA_PERIODIC_CHI0_SYMMETRY=off, transpose or hermitian applies when
    // the caller has not chosen.
    //
    // Both Green functions must satisfy G_IJ(R) = G_JI(-R)^T, as real
    // time-reversal-symmetric inputs do. Then chi_AB(R) = chi_BA(-R)^T, so
    // one block of each mirror pair is contracted and the other transposed.
    void use_transpose_symmetry(bool enabled=true) {
        if (comm_) throw std::logic_error("Select periodic chi0 transpose symmetry before set_parallel");
        symmetry_=enabled ? Mirror::transpose : Mirror::off;
    }
    // Both Green functions must satisfy G_IJ(R) = G_JI(-R)^H, as Hermitian
    // G(k) does, and every C must be real. Then chi_AB(R) = chi_BA(-R)^H.
    // For real T this is the transpose symmetry.
    void use_hermitian_symmetry(bool enabled=true) {
        if (comm_) throw std::logic_error("Select periodic chi0 Hermitian symmetry before set_parallel");
        symmetry_=enabled ? Mirror::hermitian : Mirror::off;
    }
    const Dispatch& last_dispatch() const { return dispatch_; }
    void set_parallel(MPI_Comm comm,const std::map<int,Position>& atoms,const std::array<Position,3>&,Cell period) {
        using namespace periodic_detail;
        bool ok=!ao_.empty() && ao_.size()==aux_.size() && atoms.size()==ao_.size() && ao_.size()<=INT_MAX/3;
        bool translation_grid=layout_explicit_ && translation_grid_;
        bool shared_x=layout_explicit_ && shared_x_;
        bool local_y=layout_explicit_ && local_y_;
        if (!layout_explicit_) {
            // The CPU exchanges X through host MPI. The GPU exchanges device
            // buffers, so shared X is its default only when the build has a
            // device transport for X.
            const char* fallback=!gpu_ || GDLA_HAS_SHARED_X ? "shared-x" : "atom-pair";
            const char* mode=std::getenv("LIBGDLA_PERIODIC_CHI0_LAYOUT");
            const std::string_view value(mode ? mode : fallback);
            ok=ok && (value=="atom-pair" || value=="local-y" || value=="shared-x");
            shared_x=value=="shared-x";
            translation_grid=shared_x;
            local_y=value=="local-y";
        }
        Mirror mirror=symmetry_;
        if (mirror==Mirror::unset) {
            mirror=Mirror::off;
            if (const char* mode=std::getenv("LIBGDLA_PERIODIC_CHI0_SYMMETRY")) {
                const std::string_view value(mode);
                ok=ok && (value=="off" || value=="transpose" || value=="hermitian");
                mirror=value=="transpose" ? Mirror::transpose :
                       value=="hermitian" ? Mirror::hermitian : Mirror::off;
            }
        }
        // A real Hermitian matrix is symmetric, so real T has one mirror relation.
        if (std::is_floating_point_v<T> && mirror!=Mirror::off) mirror=Mirror::transpose;
        Verdict verdict(comm);
        std::vector<int> spec,ref;
        std::size_t x_round_words=0,device_x_words=0,device_out_words=0;
        bool memory_report=false;
        verdict.run([&] {
            // Memory budgets of the active backend, in words of T. A malformed
            // value throws here, inside the agreement.
            if (gpu_) {
                device_x_words=chi_budget_words<T>("LIBGDLA_PERIODIC_CHI0_DEVICE_X_MIB",2048);
                device_out_words=chi_budget_words<T>("LIBGDLA_PERIODIC_CHI0_DEVICE_OUT_MIB",1024);
            } else {
                x_round_words=chi_budget_words<T>("LIBGDLA_PERIODIC_CHI0_X_ROUND_MIB",1024);
            }
            // The memory report is collective, so every rank must agree on it.
            memory_report=std::getenv("LIBGDLA_CHI0_MEMORY")!=nullptr;
            spec={period[0],period[1],period[2],int(gpu_)};
            for (auto n:period) ok=ok && n>0;
            for (auto [a,n]:ao_) {
                auto u=aux_.count(a)?aux_.at(a):0;
                ok=ok && atoms.count(a) && n && u && n<=INT_MAX && u<=INT_MAX;
                spec.insert(spec.end(),{a,int(n),int(u)});
            }
            spec.push_back(int(translation_grid));
            spec.push_back(int(shared_x));
            spec.push_back(int(local_y));
            spec.push_back(int(mirror));
            spec.push_back(int(memory_report));
            ref=spec;
        });
        verdict.agree();
        require(comm,ok && spec.size()<=INT_MAX,"Invalid periodic chi0 basis, cell or layout");
        int len=int(spec.size());
        MPI_Bcast(&len,1,MPI_INT,0,comm);
        require(comm,len==int(spec.size()),"Inconsistent periodic chi0 atom count");
        MPI_Bcast(ref.data(),len,MPI_INT,0,comm);
        require(comm,spec==ref,"Inconsistent periodic chi0 configuration");
#if DDLA_HAS_GPU && !GDLA_HAS_SHARED_X
        // Without a device transport for X, the exchange would hand device
        // buffers to a host-only MPI.
        require(comm,!(gpu_ && shared_x),
                "This build has no device transport for periodic chi0 shared X on the GPU");
#endif
        // Every rank uses the smallest budget set on any rank, so ranks that
        // share X need no reduction in each call.
        std::array<unsigned long long,3> budgets{x_round_words,device_x_words,device_out_words};
        MPI_Allreduce(MPI_IN_PLACE,budgets.data(),3,MPI_UNSIGNED_LONG_LONG,MPI_MIN,comm);
        x_round_words=std::size_t(budgets[0]);
        device_x_words=std::size_t(budgets[1]);
        device_out_words=std::size_t(budgets[2]);
        auto next=duplicate_comm(comm,verdict);
        std::unique_ptr<ChiProducts<T>> blas;
#if DDLA_HAS_GPU
        bool use_mpi=true;
#if GDLA_HAS_PERIODIC_CCL && GDLA_HAS_DDLA_BUFFER_COMMUNICATION && !GDLA_HAS_PERIODIC_MPI
        // Opt-in CCL-only builds can share X through their existing DDLA queue.
        use_mpi=!shared_x;
#endif
        auto context=gpu_ ? make_gpu_context(next->value, use_mpi) : nullptr;
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(context); });
#else
        verdict.run([&] { blas=std::make_unique<ChiProducts<T>>(gpu_); });
#endif
        verdict.agree();
        blas_=std::move(blas); comm_=std::move(next); period_=period;
        translation_grid_=translation_grid; shared_x_=shared_x; local_y_=local_y;
        mirror_=mirror; dispatch_={};
        x_round_words_=x_round_words; device_x_words_=device_x_words; device_out_words_=device_out_words;
        memory_report_=memory_report;
        MPI_Comm_rank(comm,&rank_); MPI_Comm_size(comm,&ranks_);
        cs_.clear(); positive_.clear(); negative_.clear(); chi0s.clear();
        clear_site_cache();
    }
    void set_symmetry(bool active,const std::map<std::pair<int,int>,std::set<Cell>>&) {
        if (active) throw std::invalid_argument("Periodic chi0 requires unrestricted output sectors");
    }
    void set_Cs(const Native& input,double threshold,const std::string& name="") {
        auto store=inputs(periodic_detail::C,input,threshold);
        // The Hermitian mirror needs C to be real on every rank.
        int real=1;
        if constexpr (!std::is_floating_point_v<T>) {
            for (const auto& [k,t]:store.local)
                real=real && std::all_of(t.ptr(),t.ptr()+periodic_detail::count(t.shape),
                                         [](const T& x){return x.imag()==0;});
            MPI_Allreduce(MPI_IN_PLACE,&real,1,MPI_INT,MPI_MIN,comm_->value);
        }
        // Allocate the map node before any rank changes its inputs. Moving the
        // agreed node into cs_ allocates nothing, so either every rank stores
        // the new C or none does.
        std::map<std::string,CInput> next;
        periodic_detail::Verdict verdict(comm_->value);
        verdict.run([&] { next.emplace(name,CInput{std::move(store),real!=0}); });
        verdict.agree();
        invalidate_sites(name);
        cs_.erase(name);
        cs_.insert(next.extract(next.begin()));
    }
    void set_Gs_pos(const Native& input,double threshold,const std::string& name="") {
        positive_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void set_Gs_neg(const Native& input,double threshold,const std::string& name="") {
        negative_.insert_or_assign(name,inputs(periodic_detail::G,input,threshold));
    }
    void free_Cs(const std::string& name="") { invalidate_sites(name); cs_.erase(name); }
    void free_Gs_pos(const std::string& name="") { positive_.erase(name); }
    void free_Gs_neg(const std::string& name="") { negative_.erase(name); }

    void cal_chi0s(const std::array<std::string,3>& names={"","",""}) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        require(comm_->value,cs_.count(names[0]) && positive_.count(names[1]) && negative_.count(names[2]),
                "Missing periodic chi0 input");
        const auto& c_input=cs_.at(names[0]);
        const auto& cs_store=c_input.store;
        const auto& pos_store=positive_.at(names[1]);
        const auto& neg_store=negative_.at(names[2]);
        // Every rank holds the same reduced flag for C, so all ranks agree here.
        if (mirror_==Mirror::hermitian && !c_input.real)
            throw std::invalid_argument("Periodic chi0 Hermitian symmetry requires real C");
        Native result;
        Dispatch route;
        route.translation_grid=translation_grid_;
        route.transpose_symmetry=mirror_!=Mirror::off;
        route.conjugate=mirror_==Mirror::hermitian;
        if (pos_store.owner.empty() || neg_store.owner.empty() || cs_store.owner.empty()) {
            chi0s.swap(result);
            dispatch_=route;
            return;
        }
        // The ledger allocates nothing, so it cannot fail on one rank here.
        auto& ledger=ChiMemoryLedger::instance();
        ledger.reset_peaks(memory_report_);
        ledger.mark("begin");
        Verdict verdict(comm_->value);
        try {
            std::map<int,std::vector<Key>> c_by_atom;
            std::vector<Key> local;
            std::map<Key,Key> mirrors;
            std::vector<std::set<int>> left_all,right_all,needed_c_all,held_all,left_nbrs,right_nbrs;
            std::vector<std::set<Key>> local_all;
            // The ranks that produce the X panels of each left atom, when they are restricted.
            std::map<int,std::vector<int>> producers;
            verdict.run([&] {
                // Allocate inside run() so that a local failure reaches every rank.
                for (auto* sets:{&left_all,&right_all,&needed_c_all,&left_nbrs,&right_nbrs}) sets->resize(ranks_);
                local_all.resize(ranks_);
                for (const auto& [k,owner]:cs_store.owner) c_by_atom[k[0]].push_back(k);
                // Summed AO width of the C neighbours of each atom.
                std::map<int,double> width;
                for (const auto& [a,ckeys]:c_by_atom)
                    for (const auto& ck:ckeys) width[a]+=double(ao_.at(ck[1]));
                // A direct term needs G_AB(R). A crossed term needs a C_AI G_IB path.
                std::set<Key> outputs;
                for (const auto* gs:{&pos_store.owner,&neg_store.owner}) {
                    std::map<int,std::vector<Key>> from;
                    for (const auto& [g,owner]:*gs) {
                        if (c_by_atom.count(g[0]) && c_by_atom.count(g[1])) outputs.insert(g);
                        if (c_by_atom.count(g[1])) from[g[0]].push_back(g);
                    }
                    for (const auto& [a,ckeys]:c_by_atom) for (const auto& ck:ckeys)
                        for (const auto& g:from[ck[1]])
                            outputs.insert(key(a,g[1],displacement(cell(ck),cell(g),{},period_)));
                }
                std::map<Key,int> owners;
                // Only the contracted block of each mirror pair gets an owner.
                if (route.transpose_symmetry) outputs=mirror_pairs(outputs,mirrors);
                if (translation_grid_) {
                    // Estimated closure cost of an output (A,B,R).
                    auto cost=[&](const Key& k) {
                        const double u=double(aux_.at(k[0])),p=double(ao_.at(k[0]));
                        const double v=double(aux_.at(k[1])),q=double(ao_.at(k[1]));
                        // Direct: u·W_B·q·(p+v) over the neighbours of B. Crossed: u·v·p·q.
                        return u*q*(width.at(k[1])*(p+v)+v*p);
                    };
                    // The outputs of a left atom A are split over all ranks (the GPU
                    // closes X batches in lockstep, the CPU closes X rounds of all
                    // atoms), per atom pair (A,B) in one of three ways:
                    //  - A pair too costly for one rank whose R outputs still give every
                    //    rank a long run (dense k) is dealt round-robin: each rank closes
                    //    1/N of it, whatever the cost model says.
                    //  - Otherwise the pair goes whole to the rank of its right atom B.
                    //    Each species (atoms of equal aux and AO sizes) gives every rank
                    //    the same number of its atoms, round-robin in atom order, so
                    //    every rank closes the same species mix for every A without a
                    //    cost model, and needs the right C of atoms/N atoms only.
                    //  - The atoms left over when a species does not divide by N are
                    //    cut, per A, into one contiguous range per rank of equal
                    //    estimated cost, in an order that interleaves the species.
                    constexpr std::size_t long_run=8;
                    std::map<int,int> rank_of;
                    std::map<int,double> place;
                    {
                        std::map<std::pair<std::size_t,std::size_t>,std::vector<int>> species;
                        for (const auto& [a,ckeys]:c_by_atom) species[{aux_.at(a),ao_.at(a)}].push_back(a);
                        for (const auto& [shape,atoms]:species) {
                            const std::size_t whole=atoms.size()/std::size_t(ranks_)*std::size_t(ranks_);
                            for (std::size_t i=0;i<atoms.size();++i) {
                                if (i<whole) rank_of[atoms[i]]=int(i%std::size_t(ranks_));
                                place[atoms[i]]=(double(i)+.5)/double(atoms.size());
                            }
                        }
                    }
                    struct Run { std::set<Key>::const_iterator begin,end; std::size_t n=0; double cost=0; };
                    std::size_t dealt=0;
                    for (auto it=outputs.begin();it!=outputs.end();) {
                        std::vector<Run> runs;
                        double total=0;
                        for (const int a=(*it)[0];it!=outputs.end() && (*it)[0]==a;) {
                            Run run{it,it};
                            for (;run.end!=outputs.end() && (*run.end)[0]==a && (*run.end)[1]==(*it)[1];++run.end) {
                                ++run.n;
                                run.cost+=cost(*run.end);
                            }
                            total+=run.cost;
                            it=run.end;
                            runs.push_back(run);
                        }
                        std::vector<const Run*> cut;
                        double rest=0;
                        for (const auto& run:runs) {
                            const int b=(*run.begin)[1];
                            if (run.n>=long_run*std::size_t(ranks_) && run.cost>total/double(ranks_)/2) {
                                for (auto k=run.begin;k!=run.end;++k) owners[*k]=int(dealt++%std::size_t(ranks_));
                            } else if (rank_of.count(b)) {
                                for (auto k=run.begin;k!=run.end;++k) owners[*k]=rank_of.at(b);
                            } else {
                                cut.push_back(&run);
                                rest+=run.cost;
                            }
                        }
                        // The runs of one A have distinct right atoms, so the order is
                        // total; std::sort, unlike stable_sort, allocates nothing.
                        std::sort(cut.begin(),cut.end(),[&](const Run* x,const Run* y) {
                            const int bx=(*x->begin)[1],by=(*y->begin)[1];
                            return std::make_pair(place.at(bx),bx)<std::make_pair(place.at(by),by);
                        });
                        double done=0;
                        for (const Run* run:cut)
                            for (auto k=run->begin;k!=run->end;++k) {
                                const double w=cost(*k);
                                owners[*k]=int(std::min(double(ranks_-1),std::floor(double(ranks_)*(done+w/2)/rest)));
                                done+=w;
                            }
                    }
                } else {
                    owners=place_3d(outputs,ranks_,[&](const Key& k){return sizeof(T)*aux_.at(k[0])*aux_.at(k[1]);});
                }
                for (const auto& [k,owner]:owners) {
                    left_all[owner].insert(k[0]);
                    right_all[owner].insert(k[1]);
                    needed_c_all[owner].insert(k[0]);
                    needed_c_all[owner].insert(k[1]);
                    local_all[owner].insert(k);
                    if (owner==rank_) local.push_back(k);
                }
                if (translation_grid_ && shared_x_) {
                    // Shared X needs the same left atoms, so the same X panels, on
                    // every rank, also on a rank that closes none of an atom's outputs.
                    std::set<int> all;
                    for (const auto& atoms:left_all) all.insert(atoms.begin(),atoms.end());
                    for (int r=0; r<ranks_; ++r) {
                        left_all[r]=all;
                        needed_c_all[r].insert(all.begin(),all.end());
                    }
                }
                // A rank holds the packed C of the atoms in held_all and only the
                // shape (neighbours, widths) of the other atoms it plans with.
                // With shared X, the X panels of an atom go to the ranks that
                // close it as a right atom and so hold its C anyway, widened to
                // neighbouring ranks until the atom has at least its share of the
                // X work in producers. Few atoms (dense k) keep every rank
                // producing every atom, as before; many atoms (supercells) spread C.
                held_all=needed_c_all;
                if (translation_grid_ && shared_x_ && ranks_>1) {
                    const auto& all=left_all[rank_];
                    auto x_work=[&](int a) { return double(aux_.at(a))*double(ao_.at(a))*width.at(a); };
                    double total=0;
                    for (int a:all) total+=x_work(a);
                    for (int r=0; r<ranks_; ++r)
                        for (int b:right_all[r])
                            if (all.count(b)) producers[b].push_back(r);
                    for (int a:all) {
                        auto& ranks=producers[a];
                        // An atom no rank closes as a right atom stays on every rank.
                        const auto need=ranks.empty() ? std::size_t(ranks_) : std::size_t(
                            std::clamp(std::ceil(double(ranks_)*x_work(a)/total-1e-9),1.0,double(ranks_)));
                        std::set<int> chosen(ranks.begin(),ranks.end());
                        int lo=ranks.empty() ? 0 : ranks.front(),hi=ranks.empty() ? -1 : ranks.back();
                        for (bool up=true; chosen.size()<need; up=!up) {
                            if ((up || lo==0) && hi+1<ranks_) chosen.insert(++hi);
                            else if (lo>0) chosen.insert(--lo);
                            else for (int r=0; r<ranks_ && chosen.size()<need; ++r) chosen.insert(r);
                        }
                        ranks.assign(chosen.begin(),chosen.end());
                    }
                    if (std::all_of(producers.begin(),producers.end(),
                                    [&](const auto& entry){return entry.second.size()==std::size_t(ranks_);}))
                        producers.clear();
                    else {
                        for (int r=0; r<ranks_; ++r) held_all[r]=right_all[r];
                        for (const auto& [a,ranks]:producers)
                            for (int r:ranks) held_all[r].insert(a);
                    }
                }
                for (int r=0; r<ranks_; ++r) {
                    for (int a:left_all[r])
                        for (const auto& ck:c_by_atom.at(a)) left_nbrs[r].insert(ck[1]);
                    for (int b:right_all[r])
                        for (const auto& ck:c_by_atom.at(b)) right_nbrs[r].insert(ck[1]);
                }
            });
            verdict.agree();

            // Reuse packed C across time points while C and the atoms it serves are
            // unchanged. Only the atoms in held_all are packed; the right layout only
            // for this rank's right atoms; the other planned atoms keep their shape.
            const bool right_c=keep_right_c();
            const auto& held=held_all[rank_];
            const auto& right_set=right_all[rank_];
            auto ready=[&](int a) {
                const auto it=cached_sites_.find(a);
                if (it==cached_sites_.end()) return false;
                if (held.count(a) && it->second.left.empty()) return false;
                return !(right_c && right_set.count(a) && it->second.right.empty());
            };
            bool cache_hit=cached_c_store_==&cs_store;
            for (int a:needed_c_all[rank_]) cache_hit=cache_hit && ready(a);
            int all_cached=cache_hit ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE,&all_cached,1,MPI_INT,MPI_MIN,comm_->value);
            if (!all_cached) {
                if (cached_c_store_!=&cs_store) clear_site_cache();
                // Drop the packed C of atoms this rank no longer holds, so that the
                // cache stays bounded when the held atoms change between calls.
                verdict.run([&] {
                    bool dropped=false;
                    for (auto& [atom,site]:cached_sites_) {
                        if (held.count(atom) || (site.left.empty() && site.right.empty())) continue;
                        cached_left_bytes_-=site.left.size()*sizeof(T);
                        cached_right_bytes_-=site.right.size()*sizeof(T);
                        site=chi_site_shape<T>(site.aux,site.ao,c_by_atom.at(atom),ao_);
                        dropped=true;
                    }
                    left_charge_.set(ChiBuffer::CLeft,cached_left_bytes_);
                    right_charge_.set(ChiBuffer::CRight,cached_right_bytes_);
                    // Device copies are keyed by the freed host panels.
                    if (dropped) blas_->invalidate_coefficients();
                });
                verdict.agree();
                // Fetch only the C keys of the atoms each rank holds.
                std::vector<std::set<Key>> want_c;
                verdict.run([&] {
                    want_c.resize(ranks_);
                    for (int r=0; r<ranks_; ++r)
                        for (int a:held_all[r])
                            for (const auto& ck:c_by_atom.at(a)) want_c[r].insert(ck);
                });
                verdict.agree();
                Tiles fetched_c=fetch_needed(C,cs_store,want_c,verdict);
                ChiCharge fetched_charge(ChiBuffer::CFetch,tile_bytes(fetched_c));
                ledger.mark("c_fetched");
                verdict.run([&] {
                    ChiTimer timer(ChiPhase::Pack);
                    // Pack one atom at a time and drop its fetched tiles at once, so the
                    // fetched copy and the packed panels never coexist in full. A packed
                    // site stays as it is, so GPU coefficient pointers stay valid; a
                    // shape-only site, or one now lacking its right layout, is replaced.
                    for (auto it=fetched_c.begin();it!=fetched_c.end();) {
                        const int atom=it->first[0];
                        auto end=it;
                        std::vector<const std::pair<const Key,RI::Tensor<T>>*> tiles;
                        for (;end!=fetched_c.end() && end->first[0]==atom;++end) tiles.push_back(&*end);
                        if (!ready(atom)) {
                            auto site=pack_chi_site(tiles,right_c && right_set.count(atom));
                            const auto old=cached_sites_.find(atom);
                            if (old!=cached_sites_.end()) {
                                // A replaced left panel may have a device copy keyed by its address.
                                if (!old->second.left.empty()) blas_->invalidate_coefficients();
                                cached_left_bytes_-=old->second.left.size()*sizeof(T);
                                cached_right_bytes_-=old->second.right.size()*sizeof(T);
                            }
                            cached_left_bytes_+=site.left.size()*sizeof(T);
                            cached_right_bytes_+=site.right.size()*sizeof(T);
                            cached_sites_.insert_or_assign(atom,std::move(site));
                            left_charge_.set(ChiBuffer::CLeft,cached_left_bytes_);
                            right_charge_.set(ChiBuffer::CRight,cached_right_bytes_);
                        }
                        it=fetched_c.erase(it,end);
                        fetched_charge.set(tile_bytes(fetched_c));
                    }
                    for (int a:needed_c_all[rank_])
                        if (!cached_sites_.count(a))
                            cached_sites_.emplace(a,chi_site_shape<T>(int(aux_.at(a)),int(ao_.at(a)),c_by_atom.at(a),ao_));
                    cached_c_store_=&cs_store;
                    ledger.mark("c_packed");
                });
                verdict.agree();
            }

            // Fetch only the G+ and G- tiles needed by each rank's half-contractions and direct closures.
            auto build_want_g=[&](const Store& g_store) {
                std::vector<std::set<Key>> want(ranks_);
                for (const auto& [g,owner]:g_store.owner) {
                    for (int r=0; r<ranks_; ++r) {
                        if (left_nbrs[r].count(g[0]) || right_nbrs[r].count(g[1]) || local_all[r].count(g))
                            want[r].insert(g);
                    }
                }
                return want;
            };
            std::vector<std::set<Key>> want_pos,want_neg;
            verdict.run([&] {
                want_pos=build_want_g(pos_store);
                want_neg=build_want_g(neg_store);
            });
            verdict.agree();
            Tiles pos=fetch_needed(G,pos_store,want_pos,verdict);
            Tiles neg=fetch_needed(G,neg_store,want_neg,verdict);
            ChiCharge g_charge(ChiBuffer::G,tile_bytes(pos)+tile_bytes(neg));
            ledger.mark("g_fetched");

            const auto& cs=cached_sites_;
            const auto& left=left_all[rank_];
            const auto& right=right_all[rank_];
            MPI_Comm x_comm=MPI_COMM_NULL;
#if DDLA_HAS_GPU
            std::unique_ptr<ChiDeviceClosures<T>> device_closures;
            verdict.run([&] {
                // With held C every rank must take part in the shared X batches.
                if (blas_->uses_gpu() && (!local.empty() || !producers.empty())) {
                    auto candidate=std::make_unique<ChiDeviceClosures<T>>(*blas_);
                    if (!candidate->begin(local,cs,device_out_words_))
                        throw std::runtime_error("Periodic chi0 GPU output exceeds device budget");
                    device_closures=std::move(candidate);
                }
            });
#endif
            // Equal left atom sets give all ranks the same X panels and offsets.
            if (shared_x_ && ranks_>1 &&
                std::all_of(left_all.begin(),left_all.end(),[&](const auto& atoms){return atoms==left;})) {
                verdict.agree();
                int ready=!blas_->uses_gpu();
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                if (blas_->uses_gpu()) ready=device_closures!=nullptr;
#endif
                MPI_Allreduce(MPI_IN_PLACE,&ready,1,MPI_INT,MPI_MIN,comm_->value);
                if (ready) x_comm=comm_->value;
            }
            route.shared_x=x_comm!=MPI_COMM_NULL;
            const bool share=x_comm!=MPI_COMM_NULL;
            const bool gpu=blas_->uses_gpu();
            // The translation grid and local-y layouts build only the crossed
            // half Y of the outputs they own.
            const bool stream_y=translation_grid_ || local_y_;
            std::set<Key> crossed;
            Tiles sums;
            ChiCharge out_charge;
            std::vector<Key> keys;
            std::vector<ChiCloseScratch<T>> scratch;
            verdict.run([&] {
                if (stream_y)
                    for (const auto& k:local) crossed.insert(key(k[1],k[0],displacement({},{},cell(k),period_)));
                if (gpu) return;
                keys.assign(local.begin(),local.end());
                scratch.resize(std::size_t(thread_count()));
            });
            // With shared X the GPU sign routine starts with collectives, so a
            // local failure must be agreed on first. The CPU agrees after each
            // sign's planning, before its first exchange. Without sharing
            // nothing below is collective until the final agreement.
            if (share && gpu) verdict.agree();
            // Words of one host round of direct X, at most INT_MAX for the
            // Allgatherv counts.
            const std::size_t round_words=std::min<std::size_t>(x_round_words_,INT_MAX);
            for (bool swapped:{false,true}) {
                const auto& outer=swapped?neg:pos;
                const auto& inner=swapped?pos:neg;
                if (gpu) {
                    verdict.run([&] {
#if DDLA_HAS_GPU && GDLA_HAS_CHI0_KERNELS
                        if (!device_closures) return;
                        if (!producers.empty() && !share)
                            throw std::logic_error("Periodic chi0 holds part of C without shared X");
                        if (!device_closures->add_resident_sign(cs,left,right,ao_,period_,inner,outer,stream_y,x_comm,
                                                                device_x_words_,
                                                                producers.empty() ? nullptr : &producers))
                            throw std::runtime_error("Periodic chi0 GPU intermediates exceed device budget");
#else
                        throw std::runtime_error("Periodic chi0 GPU requires device-resident kernels");
#endif
                    });
                    if (share) verdict.agree();
                    continue;
                }
                // Direct X streams through bounded rounds. With shared X the panels
                // of a round are split over the ranks and gathered in place; every
                // output owner then closes the round before the buffer is reused.
                ChiXRounds<T> rounds;
                Tiles y;
                ChiCharge y_charge;
                std::vector<RI::Tensor<T>*> outs;
                std::vector<const T*> direct_g,crossed_y;
                std::vector<char> have;
                verdict.run([&] {
                    outs.assign(keys.size(),nullptr);
                    direct_g.assign(keys.size(),nullptr);
                    crossed_y.assign(keys.size(),nullptr);
                    have.assign(keys.size(),0);
                    std::vector<std::size_t> ends;
                    auto panels=chi_x_panels(cs,inner,left,ao_,period_,round_words,ends);
                    // Restricted producers presume shared X; the planning above ensures it.
                    if (!producers.empty() && !share)
                        throw std::logic_error("Periodic chi0 holds part of C without shared X");
                    rounds.plan(std::move(panels),std::move(ends),share?ranks_:1,
                                producers.empty() ? nullptr : &producers);
                    {
                        ChiTimer timer(ChiPhase::YBuild);
                        y=chi_half_y(chi_half_panels(cs,outer,right,ao_,period_,true,stream_y?&crossed:nullptr),
                                     outer,period_,y_charge);
                    }
                    ledger.mark("y_built");
                    out_charge.set(ChiBuffer::Output,output_bytes(local));
                    for (std::size_t i=0;i<keys.size();++i) {
                        const auto& k=keys[i];
                        auto [it,fresh]=sums.try_emplace(k,shape(W,k,ao_,aux_));
                        outs[i]=&it->second;
                        have[i]=fresh?0:1;
                        const auto g=outer.find(k);
                        direct_g[i]=g==outer.end()?nullptr:g->second.ptr();
                        const auto m=y.find(key(k[1],k[0],displacement({},{},cell(k),period_)));
                        crossed_y[i]=m==y.end()?nullptr:m->second.ptr();
                    }
                });
                if (share) verdict.agree();
                for (std::size_t r=0;r<rounds.rounds();++r) {
                    verdict.run([&] {
                        ChiTimer timer(ChiPhase::XProduce);
                        rounds.produce(r,inner,period_,share?rank_:0,share?ranks_:1);
                    });
                    if (share) {
                        verdict.agree();
                        ChiTimer timer(ChiPhase::XExchange);
                        require(x_comm,rounds.exchange(x_comm),"Periodic chi0 X exchange failed");
                    }
                    if (!r) ledger.mark(swapped ? "x_round0_neg" : "x_round0_pos");
                    verdict.run([&] {
                        ChiTimer timer(ChiPhase::Close);
                        ChiWorkerErrors errors;
                        auto find=[&](const Key& k) { return rounds.find(k); };
                        #pragma omp parallel for schedule(dynamic) if(keys.size()>1)
                        for (std::size_t i=0;i<keys.size();++i) {
                            errors.run([&] {
                                const auto& k=keys[i];
                                have[i]=chi_close(k,cs.at(k[0]),cs.at(k[1]),period_,find,direct_g[i],crossed_y[i],
                                                  outs[i]->ptr(),have[i]!=0,scratch[thread_index()])?1:0;
                            });
                        }
                        errors.rethrow();
                    });
                }
                verdict.run([&] {
                    for (std::size_t i=0;i<keys.size();++i)
                        if (!have[i]) sums.erase(keys[i]);
                    ledger.mark(swapped ? "closed_neg" : "closed_pos");
                });
            }
            verdict.run([&] {
#if DDLA_HAS_GPU
                if (device_closures) device_closures->finish(result);
#endif
                for (auto& [k,t]:sums) result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(t));
                route.mirrored=add_mirrors(local,mirrors,route.conjugate,result);
                // The returned blocks, mirrors included.
                std::size_t bytes=0;
                for (const auto& [atom,row]:result) bytes+=tile_bytes(row);
                out_charge.set(ChiBuffer::Output,bytes);
                ledger.mark("mirrored");
            });
            verdict.agree();
            if (memory_report_) ledger.report(comm_->value,"cal_chi0s");
        } catch (...) {
            clear_site_cache();
            throw;
        }
        chi0s.swap(result);
        dispatch_=route;
    }
private:
    // Keep one block of each (A,B,R), (B,A,-R) pair and map it to the block
    // returned as its transpose or conjugate transpose. Within each atom pair
    // the kept block alternates, so the atom grid owners of both blocks share
    // the closures. Every rank derives the same choice from the replicated
    // directories.
    std::set<Key> mirror_pairs(const std::set<Key>& outputs,std::map<Key,Key>& mirrors) const {
        using namespace periodic_detail;
        std::set<Key> kept;
        std::map<std::pair<int,int>,std::size_t> pairs;
        for (const auto& k:outputs) {
            const auto m=key(k[1],k[0],displacement({},{},cell(k),period_));
            // A missing mirror, for example after screening, is contracted directly.
            if (m==k || !outputs.count(m)) {
                kept.insert(k);
                continue;
            }
            if (m<k) continue;
            const bool first=pairs[{k[0],k[1]}]++%2==0;
            kept.insert(first?k:m);
            mirrors.emplace(first?k:m,first?m:k);
        }
        return kept;
    }
    static std::size_t add_mirrors(const std::vector<Key>& local,const std::map<Key,Key>& mirrors,
                                   bool conjugate,Native& result) {
        using namespace periodic_detail;
        std::size_t added=0;
        for (const auto& k:local) {
            const auto m=mirrors.find(k);
            if (m==mirrors.end()) continue;
            const auto row=result.find(k[0]);
            if (row==result.end()) continue;
            const auto tile=row->second.find(std::make_pair(k[1],cell(k)));
            if (tile==row->second.end()) continue;
            const auto& source=tile->second;
            const std::size_t rows=source.shape[0],cols=source.shape[1];
            RI::Tensor<T> target({cols,rows});
            constexpr std::size_t edge=32;
            for (std::size_t i0=0;i0<rows;i0+=edge) for (std::size_t j0=0;j0<cols;j0+=edge)
                for (std::size_t i=i0;i<std::min(rows,i0+edge);++i)
                    for (std::size_t j=j0;j<std::min(cols,j0+edge);++j)
                        target.ptr()[j*rows+i]=source.ptr()[i*cols+j];
            if constexpr (!std::is_floating_point_v<T>)
                if (conjugate)
                    for (std::size_t i=0;i<rows*cols;++i) target.ptr()[i]=std::conj(target.ptr()[i]);
            const auto& mirror=m->second;
            result[mirror[0]].emplace(std::make_pair(mirror[1],cell(mirror)),std::move(target));
            ++added;
        }
        return added;
    }
    std::size_t output_bytes(const std::vector<Key>& keys) const {
        std::size_t bytes=0;
        for (const auto& k:keys) bytes+=sizeof(T)*aux_.at(k[0])*aux_.at(k[1]);
        return bytes;
    }
    // The host closures read the right layout of C from a packed copy unless
    // LIBGDLA_PERIODIC_CHI0_C=left asks them to gather it per neighbour from
    // the left layout. The GPU builds its right layout on the device.
    bool keep_right_c() const {
        if (blas_->uses_gpu()) return false;
        const char* mode=std::getenv("LIBGDLA_PERIODIC_CHI0_C");
        return !(mode && std::string_view(mode)=="left");
    }
    static int thread_count() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }
    static int thread_index() {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    }
    void clear_site_cache() {
        cached_left_bytes_=cached_right_bytes_=0;
        left_charge_.release(); right_charge_.release();
        cached_sites_.clear();
        cached_c_store_=nullptr;
        if (blas_) blas_->invalidate_coefficients();
    }
    void invalidate_sites(const std::string& name) {
        auto it=cs_.find(name);
        if (it!=cs_.end() && &it->second.store==cached_c_store_) clear_site_cache();
    }
    // Single-owner distributed storage; inputs are fetched on demand in cal_chi0s.
    Store inputs(periodic_detail::Field field,const Native& input,double threshold) const {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic chi0 needs set_parallel");
        double root_threshold=threshold;
        MPI_Bcast(&root_threshold,1,MPI_DOUBLE,0,comm_->value);
        require(comm_->value,threshold==root_threshold,"Inconsistent or NaN periodic chi0 threshold");
        return distribute(comm_->value,rank_,ranks_,period_,ao_,aux_,field,input,threshold);
    }
    // Coalesced non-blocking point-to-point fetch of each rank's requested subset of tiles.
    Tiles fetch_needed(periodic_detail::Field field,const Store& store,
                       const std::vector<std::set<Key>>& want,
                       periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        Tiles out;
        std::map<int,std::vector<T>> send_bufs,recv_bufs;
        std::map<int,std::vector<std::pair<Key,int>>> recv_items;
        std::vector<MPI_Request> reqs;
        ChiCharge buffers;
        verdict.run([&] {
            for (const auto& k:want[rank_]) {
                const int owner=store.owner.at(k);
                if (owner==rank_) {
                    out.emplace(k,store.local.at(k));
                } else {
                    recv_items[owner].emplace_back(k,count(shape(field,k,ao_,aux_)));
                }
            }
            for (int r=0; r<ranks_; ++r) {
                if (r==rank_) continue;
                for (const auto& k:want[r]) {
                    if (store.owner.at(k)!=rank_) continue;
                    const auto& t=store.local.at(k);
                    const int n=count(t.shape);
                    auto& buf=send_bufs[r];
                    const auto off=buf.size();
                    buf.resize(off+static_cast<std::size_t>(n));
                    std::copy_n(t.ptr(),n,buf.data()+off);
                }
            }
            std::size_t total_reqs=0;
            auto chunks=[](std::size_t n){ return n/INT_MAX+(n%INT_MAX!=0); };
            for (const auto& [peer,items]:recv_items) {
                std::size_t tot=0;
                for (const auto& [k,n]:items) tot+=static_cast<std::size_t>(n);
                recv_bufs[peer].resize(tot);
                total_reqs+=chunks(tot);
            }
            for (const auto& [peer,buf]:send_bufs) total_reqs+=chunks(buf.size());
            reqs.reserve(total_reqs);
            std::size_t words=0;
            for (const auto& [peer,buf]:send_bufs) words+=buf.size();
            for (const auto& [peer,buf]:recv_bufs) words+=buf.size();
            buffers.set(field==C ? ChiBuffer::CFetch : ChiBuffer::G,words*sizeof(T));
        });
        verdict.agree();
        auto post=[&](T* ptr,std::size_t n,int peer,bool recv) {
            while (n) {
                const int c=static_cast<int>(std::min<std::size_t>(n,INT_MAX));
                auto& req=reqs.emplace_back();
                if (recv) MPI_Irecv(ptr,c,datatype<T>(),peer,2,comm_->value,&req);
                else MPI_Isend(ptr,c,datatype<T>(),peer,2,comm_->value,&req);
                ptr+=c; n-=static_cast<std::size_t>(c);
            }
        };
        for (auto& [peer,buf]:recv_bufs) post(buf.data(),buf.size(),peer,true);
        for (auto& [peer,buf]:send_bufs) post(buf.data(),buf.size(),peer,false);
        for (std::size_t i=0; i<reqs.size();) {
            const int n=static_cast<int>(std::min<std::size_t>(reqs.size()-i,INT_MAX));
            MPI_Waitall(n,reqs.data()+i,MPI_STATUSES_IGNORE);
            i+=static_cast<std::size_t>(n);
        }
        verdict.run([&] {
            for (const auto& [peer,items]:recv_items) {
                const auto& buf=recv_bufs.at(peer);
                std::size_t off=0;
                for (const auto& [k,n]:items) {
                    RI::Tensor<T> t(shape(field,k,ao_,aux_));
                    std::copy_n(buf.data()+off,n,t.ptr());
                    out.emplace(k,std::move(t));
                    off+=static_cast<std::size_t>(n);
                }
            }
        });
        verdict.agree();
        return out;
    }

    Basis ao_,aux_;
    Cell period_{};
    bool gpu_=false;
    bool translation_grid_=false;
    bool shared_x_=false;
    bool local_y_=false;
    // unset: the caller has not chosen, so the environment or off applies.
    enum class Mirror { off, transpose, hermitian, unset };
    Mirror symmetry_=Mirror::unset;       // Requested before set_parallel.
    Mirror mirror_=Mirror::off;           // Agreed in set_parallel.
    bool layout_explicit_=false;
    // Agreed in set_parallel: budgets of the active backend in words of T
    // (smallest over the ranks), and whether each call reports its buffers.
    std::size_t x_round_words_=0,device_x_words_=0,device_out_words_=0;
    bool memory_report_=false;
    Dispatch dispatch_;
    int rank_=0,ranks_=0;
    std::unique_ptr<periodic_detail::Comm> comm_;
    std::unique_ptr<periodic_detail::ChiProducts<T>> blas_;
    // C and its realness are stored together so that one map update covers both.
    struct CInput {
        Store store;
        bool real=true;  // Every rank's C is real.
    };
    std::map<std::string,CInput> cs_;
    std::map<std::string,Store> positive_,negative_;
    const Store* cached_c_store_=nullptr;
    std::size_t cached_left_bytes_=0,cached_right_bytes_=0;
    periodic_detail::ChiCharge left_charge_,right_charge_;
    Sites cached_sites_;
};
} // namespace gdla::contractions
