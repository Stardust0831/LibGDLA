// Backend-independent support planning for periodic C-G products.
#pragma once
#include "periodic_distribution.hpp"

namespace gdla::contractions::periodic_detail {

inline Key reversed_key(const Key& k,Cell period) {
    return key(k[1],k[0],displacement({},{},cell(k),period));
}

// Only use canonical, unique input keys (after folding and screening).
// A run is one atom pair. Keep iterators rather than copying all G tiles.
template<class Green>
class CGSupport {
    using Iterator=typename Green::const_iterator;
    struct Run { int partner; Iterator first,last; std::size_t size; };
    std::map<int,std::vector<Run>> by_atom_;
    Cell period_;
    bool reverse_;
    std::size_t volume_=1;
public:
    CGSupport(const Green& gs,Cell period,bool reverse,const std::set<int>* partners=nullptr)
        :period_(period),reverse_(reverse) {
        for (auto n:period) {
            if (volume_>std::numeric_limits<std::size_t>::max()/n) {
                volume_=std::numeric_limits<std::size_t>::max();
                break;
            }
            volume_*=n;
        }
        for (auto it=gs.begin();it!=gs.end();) {
            const auto first=it;
            const auto& g=first->first;
            std::size_t n=0;
            do { ++it; ++n; }
            while (it!=gs.end() && it->first[0]==g[0] && it->first[1]==g[1]);
            const int partner=g[reverse?0:1];
            if (!partners || partners->count(partner))
                by_atom_[g[reverse?1:0]].push_back({partner,first,it,n});
        }
    }

    bool empty() const { return by_atom_.empty(); }

    // Visit support only. Numerical execution still enumerates every
    // contributing term in its original order. Emit may see duplicates.
    template<class Range,class GetKey,class Emit>
    void visit(const Range& cs,GetKey get,Emit emit) const {
        std::set<int> complete;
        for (auto it=cs.begin();it!=cs.end();) {
            const auto first=it;
            const auto& c=get(*first);
            std::size_t n=0;
            do { ++it; ++n; }
            while (it!=cs.end() && get(*it)[0]==c[0] && get(*it)[1]==c[1]);
            const auto found=by_atom_.find(c[1]);
            if (found!=by_atom_.end()) for (const auto& run:found->second) {
                if (complete.count(run.partner)) continue;
                // For any V, C intersects V +/- G if |C|+|G| exceeds
                // the group order. Equality is insufficient for coverage.
                if (n>volume_-run.size) {
                    complete.insert(run.partner);
                    const Cell lo{-period_[0]/2,-period_[1]/2,-period_[2]/2};
                    for (int i=lo[0];i<lo[0]+period_[0];++i)
                        for (int j=lo[1];j<lo[1]+period_[1];++j)
                            for (int k=lo[2];k<lo[2]+period_[2];++k)
                                emit(key(c[0],run.partner,{i,j,k}));
                } else {
                    for (auto a=first;a!=it;++a) for (auto g=run.first;g!=run.last;++g) {
                        const auto t=cell(get(*a)),r=cell(g->first);
                        emit(key(c[0],run.partner,reverse_?displacement(t,{},r,period_):
                                                            displacement(t,r,{},period_)));
                    }
                }
            }
            if (it==cs.end() || get(*it)[0]!=c[0]) complete.clear();
        }
    }
};

template<class Emit>
void visit_cg_support(const Directory& cs,const Directory& gs,Cell period,bool reverse,Emit emit) {
    CGSupport(gs,period,reverse).visit(cs,[](const auto& e)->const Key& { return e.first; },emit);
}

// The executor chooses locality. Placement and its deterministic tie
// breaking are shared by intermediates and outputs on either backend.
enum class Placement { ByBytes, AtomGrid, Translations };

template<class Range,class Weight>
Directory place_periodic(const Range& keys,int ranks,Placement policy,Weight bytes) {
    if (policy==Placement::ByBytes) return place(keys,ranks,bytes);
    if (policy==Placement::AtomGrid) return place_3d(keys,ranks,bytes);
    Directory owners;
    int rank=0;
    for (const auto& k:keys) {
        owners.emplace_hint(owners.end(),k,rank);
        if (++rank==ranks) rank=0;
    }
    return owners;
}

// Workspace sizes are in scalar elements. An indivisible tile can be
// larger than a soft limit, but must then occupy a round on its own.
inline bool fits_words(std::size_t limit,std::size_t held,std::size_t add) {
    return held<=limit && add<=limit-held;
}

} // namespace gdla::contractions::periodic_detail
