// Persistent numerical inputs and owner-local outputs for periodic GPU CWCG.
#pragma once
#include "periodic_gpu.hpp"
#include <memory>

namespace gdla::contractions::periodic_detail {

template<class T>
class ResidentGW {
    using Engine=PeriodicDevice<T>;
    using View=typename Engine::View;
    using Stores=std::array<const Store<T>*,5>;
    using PeerKeys=std::map<int,std::set<Key>>;
    enum Slot { Coeff, Screened, Green, Left, Right, Pair, Sigma };
    static constexpr std::array<Stage,7> stages{Stage::LeftCG,Stage::Close22,Stage::Close21,
        Stage::RightCG,Stage::Close12,Stage::Pair11,Stage::Close11};
    static Slot output_slot(Stage s) {
        if (s==Stage::LeftCG) return Left;
        if (s==Stage::RightCG) return Right;
        if (s==Stage::Pair11) return Pair;
        return Sigma;
    }
    static Slot input_slot(Field f,Stage s) {
        if (f==X) return s==Stage::Close12 ? Right : Left;
        if (f==H) return Pair;
        return static_cast<Slot>(f);
    }
    static Field field(Slot s) {
        if (s==Left || s==Right) return X;
        if (s==Pair) return H;
        if (s==Sigma) return G;
        return static_cast<Field>(s);
    }
    struct Route {
        std::set<Key> local;
        PeerKeys send,recv;
        void add(const Key& k,int from,int dest,int rank) {
            if (from==dest) {
                if (dest==rank) local.insert(k);
            } else {
                if (rank==from) send[dest].insert(k);
                if (rank==dest) recv[from].insert(k);
            }
        }
    };
    struct Arena {
        struct Block { std::size_t offset; RI::Shape_Vector dims; int size; };
        ddla::vector<T> values;
        std::map<Key,Block> blocks;
        std::size_t length=0;
        explicit Arena(gpu::Queue q):values(q) {}
        void add(const Key& k,RI::Shape_Vector dims,int layouts=1) {
            const int n=count(dims);
            if (std::size_t(n)>(values.max_size()-length)/layouts)
                throw std::length_error("Resident GW arena exceeds addressable storage");
            blocks.emplace(k,Block{length,std::move(dims),n});
            length+=std::size_t(layouts)*n;
        }
        View view(const Key& k,int layout=0) {
            const auto& b=blocks.at(k);
            return {values.data()+b.offset+std::size_t(layout)*b.size,b.dims};
        }
        std::vector<T> download() const {
            std::vector<T> host(length);
            gpu::download(length,values.data(),host.data(),values.handle());
            gpu::sync(values.handle());
            return host;
        }
    };
    struct Packet {
        std::vector<T> data;
        std::map<Key,std::size_t> offsets;
    };
    Engine& engine_;
    MPI_Comm comm_;
    int rank_;
    Cell period_;
    Basis ao_,aux_;
    const std::size_t limit_;
    std::array<Directory,7> owners_;
    std::array<Route,6> routes_;
    std::array<std::vector<Term>,7> work_;
    std::array<bool,7> streaming_{};
    std::array<const Store<T>*,3> sources_{};
    std::array<std::unique_ptr<Arena>,3> inputs_;
    std::unique_ptr<Arena> sigma_;
    bool planned_=false;
    std::unique_ptr<Arena> arena() { return std::make_unique<Arena>(engine_.queue()); }

    template<class Emit> void walk(Stage s,Emit emit) const {
        const auto src=input_slot(operands(s).field[0],s);
        visit(s,owners_[Coeff],owners_[Screened],owners_[Green],owners_[src],period_,emit);
    }

    // Pack each peer's unique blocks once. Chunk large messages at the MPI int
    // boundary. All buffers passed to MPI are host pointers, also on HIP systems.
    // Every rank agrees on its packing before any message is posted.
    template<class Source> Packet exchange(Slot s,Source source,Verdict& verdict) const {
        const auto& route=routes_[s];
        std::vector<std::vector<T>> send;
        std::vector<MPI_Request> requests;
        Packet recv;
        std::map<int,std::pair<std::size_t,std::size_t>> spans;
        auto chunks=[](std::size_t n){ return n/INT_MAX+(n%INT_MAX!=0); };
        verdict.run([&] {
            send.reserve(route.send.size());
            std::size_t size=0,messages=0;
            for (const auto& [peer,keys]:route.recv) {
                const auto begin=size;
                for (const auto& k:keys) {
                    recv.offsets.emplace(k,size);
                    size+=count(shape(field(s),k,ao_,aux_));
                }
                spans[peer]={begin,size-begin};
                messages+=chunks(size-begin);
            }
            recv.data.resize(size);
            for (const auto& [peer,keys]:route.send) {
                auto& packet=send.emplace_back();
                for (const auto& k:keys) {
                    const auto n=count(shape(field(s),k,ao_,aux_));
                    const T* ptr=source(k);
                    packet.insert(packet.end(),ptr,ptr+n);
                }
                messages+=chunks(packet.size());
            }
            requests.reserve(messages);
        });
        verdict.agree();
        auto post=[&](T* p,std::size_t n,int peer,bool receiving) {
            while (n) {
                const int chunk=int(std::min<std::size_t>(n,INT_MAX));
                auto& request=requests.emplace_back();
                if (receiving) MPI_Irecv(p,chunk,datatype<T>(),peer,1,comm_,&request);
                else MPI_Isend(p,chunk,datatype<T>(),peer,1,comm_,&request);
                p+=chunk; n-=chunk;
            }
        };
        for (auto [peer,span]:spans)
            post(recv.data.data()+span.first,span.second,peer,true);
        std::size_t i=0;
        for (const auto& peers:route.send) {
            auto& packet=send[i++];
            post(packet.data(),packet.size(),peers.first,false);
        }
        for (std::size_t j=0;j<requests.size();) {
            int n=int(std::min<std::size_t>(requests.size()-j,INT_MAX));
            MPI_Waitall(n,requests.data()+j,MPI_STATUSES_IGNORE);
            j+=n;
        }
        return recv;
    }
    void load_input(Slot s,const Store<T>& store,Verdict& verdict) {
        if (sources_[s]==&store) return;
        auto local=[&](const Key& k){return store.local.at(k).ptr();};
        auto received=exchange(s,local,verdict);
        verdict.run([&] {
            auto next=arena();
            const auto f=field(s);
            int layouts=f==C ? 3 : 1;
            for (const auto& k:routes_[s].local) next->add(k,shape(f,k,ao_,aux_),layouts);
            for (const auto& kv:received.offsets) next->add(kv.first,shape(f,kv.first,ao_,aux_),layouts);
            std::vector<T> packed(next->length);
            for (const auto& [k,b]:next->blocks) {
                auto r=received.offsets.find(k);
                const T* src=r==received.offsets.end() ? local(k) : received.data.data()+r->second;
                T* dst=packed.data()+b.offset;
                Engine::pack(dst,src,b.dims,Stage::LeftCG,f);
                if (f==C) {
                    Engine::pack(dst+b.size,src,b.dims,Stage::Close22,C);
                    Engine::pack(dst+2*std::size_t(b.size),src,b.dims,Stage::Close21,C);
                }
            }
            engine_.upload(packed,next->values);
            gpu::sync(engine_.queue());
            inputs_[s]=std::move(next); sources_[s]=&store;
        });
    }
    std::unique_ptr<Arena> zero_output(Slot s) {
        auto out=arena();
        for (const auto& [k,r]:owners_[s])
            if (r==rank_) out->add(k,shape(field(s),k,ao_,aux_));
        out->values.resize(out->length);
        if (out->length) ddla::DDLA_CHECK(ddla::ddlaMemset(engine_.queue(),out->values.data(),
                                                          0,gpu::bytes<T>(out->length)));
        return out;
    }
    std::unique_ptr<Arena> exchange_intermediate(Slot s,const Arena& local,Verdict& verdict) {
        std::vector<T> host;
        verdict.run([&]{ if (!routes_[s].send.empty()) host=local.download(); });
        auto packet=exchange(s,[&](const Key& k){return host.data()+local.blocks.at(k).offset;},verdict);
        std::unique_ptr<Arena> halo;
        verdict.run([&] {
            halo=arena();
            for (const auto& [k,offset]:packet.offsets) {
                auto dims=shape(field(s),k,ao_,aux_);
                halo->blocks.emplace(k,typename Arena::Block{offset,dims,count(dims)});
            }
            halo->length=packet.data.size();
            engine_.upload(packet.data,halo->values);
            if (!packet.data.empty()) gpu::sync(engine_.queue());
        });
        return halo;
    }
public:
    ResidentGW(Engine& engine,MPI_Comm comm,int rank,Cell period,
               const Basis& ao,const Basis& aux,std::size_t limit)
        :engine_(engine),comm_(comm),rank_(rank),period_(period),ao_(ao),aux_(aux),limit_(limit) {}
    bool matches(const Stores& stores) const {
        return planned_ && owners_[Coeff]==stores[C]->owner && owners_[Screened]==stores[W]->owner
                        && owners_[Green]==stores[G]->owner;
    }
    void discard(const Store<T>* store) {
        for (std::size_t i=0;i<sources_.size();++i) if (sources_[i]==store) {
            inputs_[i].reset(); sources_[i]=nullptr;
        }
    }
    void clear_result() { sigma_.reset(); }
    void plan(const Stores& stores,Directory left,Directory right,Directory h,Directory sigma) {
        planned_=false;
        for (auto& input:inputs_) input.reset();
        sources_.fill(nullptr);
        owners_={stores[C]->owner,stores[W]->owner,stores[G]->owner,std::move(left),
                 std::move(right),std::move(h),std::move(sigma)};
        routes_={}; work_={}; streaming_.fill(false);
        // Cache small topologies. For larger stages regenerate local work by
        // visiting the sparse directories, retaining at most one numerical panel.
        constexpr std::size_t max_cached_stage_terms=65536;
        for (auto s:stages) {
            const auto ops=operands(s);
            const auto& dest=owners_[output_slot(s)];
            auto index=static_cast<std::size_t>(s);
            walk(s,[&](const Term& t) {
                auto it=dest.find(t.out);
                if (it==dest.end()) return;
                for (int i=0;i<ops.count;++i) {
                    auto slot=input_slot(ops.field[i],s);
                    routes_[slot].add(t.input[i],owners_[slot].at(t.input[i]),it->second,rank_);
                }
                if (it->second!=rank_ || streaming_[index]) return;
                if (work_[index].size()==max_cached_stage_terms) {
                    std::vector<Term>().swap(work_[index]); streaming_[index]=true;
                } else work_[index].push_back(t);
            });
        }
        planned_=true;
    }
    // Collective. A failure on any rank throws on every rank and drops the
    // cached plan and inputs, so the next call rebuilds them consistently.
    void run(const Stores& stores,Verdict& verdict) {
        try {
            for (auto s:{Coeff,Screened,Green}) load_input(s,*stores[field(s)],verdict);
            verdict.run([&]{ sigma_=zero_output(Sigma); });
            std::unique_ptr<Arena> intermediate,halo;
            for (auto s:stages) {
                auto dest=output_slot(s);
                verdict.run([&] {
                    if (dest!=Sigma) {
                        halo.reset(); intermediate.reset();
                        intermediate=zero_output(dest);
                    }
                    Arena& output=dest==Sigma ? *sigma_ : *intermediate;
                    auto target=[&](const Key& k){return output.view(k);};
                    auto input=[&](Field f,const Key& k)->View {
                        auto slot=input_slot(f,s);
                        if (slot<=Green) {
                            int layout=f!=C ? 0 : s==Stage::Close22 ? 1 :
                                       (s==Stage::Close21 || s==Stage::Close12) ? 2 : 0;
                            return inputs_[slot]->view(k,layout);
                        }
                        return owners_[slot].at(k)==rank_ ? intermediate->view(k) : halo->view(k);
                    };
                    std::map<Key,std::vector<const Term*>> groups;
                    std::size_t jobs=0;
                    auto flush=[&] {
                        engine_.products(s,groups,jobs,input,target,true);
                        groups.clear(); jobs=0;
                    };
                    auto add=[&](const Term& t) {
                        groups[t.out].push_back(&t);
                        if (++jobs==limit_) flush();
                    };
                    auto index=static_cast<std::size_t>(s);
                    if (streaming_[index]) {
                        std::vector<Term> panel;
                        panel.reserve(limit_);
                        walk(s,[&](const Term& t) {
                            auto it=owners_[dest].find(t.out);
                            if (it==owners_[dest].end() || it->second!=rank_) return;
                            panel.push_back(t); add(panel.back());
                            if (!jobs) panel.clear();
                        });
                        flush();
                    } else {
                        for (const auto& t:work_[index]) add(t);
                        flush();
                    }
                });
                if (dest!=Sigma) {
                    verdict.agree();
                    halo=exchange_intermediate(dest,*intermediate,verdict);
                }
            }
            verdict.run([&]{ gpu::sync(engine_.queue()); });
            verdict.agree();
        } catch (...) {
            planned_=false;
            for (auto& input:inputs_) input.reset();
            sources_.fill(nullptr);
            sigma_.reset();
            throw;
        }
    }
    template<class Visit> void visit_result(Visit visit) const {
        if (!sigma_) return;
        for (const auto& [k,b]:sigma_->blocks)
            visit(k[0],k[1],cell(k),b.dims,static_cast<const T*>(sigma_->values.data()+b.offset));
    }
    Native<T> download_result() const {
        Native<T> result;
        if (!sigma_) return result;
        auto data=sigma_->download();
        for (const auto& [k,b]:sigma_->blocks) {
            RI::Tensor<T> tile(b.dims);
            std::copy_n(data.data()+b.offset,b.size,tile.ptr());
            result[k[0]].emplace(std::make_pair(k[1],cell(k)),std::move(tile));
        }
        return result;
    }
};
} // namespace gdla::contractions::periodic_detail
