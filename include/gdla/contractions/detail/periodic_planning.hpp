// Backend-independent support planning for periodic C-G products.
#pragma once
#include "periodic_distribution.hpp"

namespace gdla::contractions::periodic_detail {

// One plan per solver. The setup fixes the bases, period and communicator.
// Exact ownership equality also detects screening and redistribution.
struct PeriodicPlanKey {
    Directory c, first, second;
    bool matches(const Directory& cs,const Directory& a,const Directory& b) const {
        return c==cs && first==a && second==b;
    }
};

// Rank-local, without an extra synchronization or numerical work.
struct PeriodicPlanStats {
    bool reused=false;
    std::size_t outputs=0; // global, before mirror reconstruction
    double seconds=0;      // ownership and dependency planning, including lookup
};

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

enum class GwLayout { Auto, Grid, Row };
inline constexpr std::size_t gw_slice_bytes = std::size_t(2) << 30;

// Keep each first-atom row on a disjoint rank group. Within a row, consecutive
// (partner, cell) keys share a rank, limiting the X/H rows and W columns that
// must cross the network. The input is the same ordered key set on every rank.
template<class Range, class Weight>
Directory place_gw_rows(const Range& keys, int ranks, Weight bytes) {
    std::map<int, std::size_t> lengths;
    for (const auto& k : keys) ++lengths[k[0]];
    if (lengths.empty() || lengths.size() > std::size_t(ranks))
        return place_3d(keys, ranks, bytes);

    const int rows = int(lengths.size());
    Directory owners;
    auto it = keys.begin();
    int first = 0, row = 0;
    double total = 0, peak = 0;
    for (const auto& entry : lengths) {
        const int group = ranks / rows + int(row++ < ranks % rows);
        const auto n = entry.second;
        if (n < std::size_t(group)) return place_3d(keys, ranks, bytes);
        // Distribute the remainder without multiplying two large sizes.
        for (int i = 0; i < group; ++i) {
            const auto count = n / group + std::size_t(i < int(n % group));
            double local = 0;
            for (std::size_t j = 0; j < count; ++j, ++it) {
                owners.emplace_hint(owners.end(), *it, first + i);
                local += double(bytes(*it));
            }
            total += local;
            peak = std::max(peak, local);
        }
        first += group;
    }
    // Uneven atom sizes or sparse rows can defeat the locality gain.
    if (peak * ranks > 1.25 * total) return place_3d(keys, ranks, bytes);
    return owners;
}

// Model the bytes each rank would need if it used complete intermediate
// rows. Close22/21 read X(A,*), Close11 reads H(A,*), and the reversed
// Close12 reads X(B,*). Count each distinct row once per rank and field.
// This is a dense support estimate. The resident plan still checks the
// exact peer routes before combining any slices.
template<class T>
bool select_gw_rows(const std::set<Key>& outputs, Directory& grid, int ranks,
                    Cell period, const Basis& ao, const Basis& aux,
                    std::size_t green, std::size_t screened) {
    const auto n = ao.size();
    if (n < 2 || n > std::size_t(ranks) || outputs.size() != green ||
        outputs.size() != screened || grid.size() != outputs.size()) return false;
    // The canonical directories contain unique keys. Test full coverage
    // by division so a large sparse supercell cannot overflow the product.
    auto cells = outputs.size();
    for (auto d : {n,n,std::size_t(period[0]),std::size_t(period[1]),std::size_t(period[2])}) {
        if (!d || cells % d) return false;
        cells /= d;
    }
    if (cells != 1) return false;
    cells = outputs.size() / n / n;
    double orbitals = 0, weighted = 0;
    for (const auto& [a,m] : ao) {
        orbitals += double(m);
        weighted += double(m) * aux.at(a);
    }
    // Use the same placement across paired and individual calls.
    const double scale = 2.0 * sizeof(T) * cells;
    if (scale * orbitals * weighted <= gw_slice_bytes) return false;
    std::map<int,double> x,h;
    for (const auto& [a,m] : ao) {
        x[a] = scale * m * aux.at(a) * orbitals;
        h[a] = scale * m * weighted;
        if (std::max(x[a],h[a]) > gw_slice_bytes) return false;
    }
    auto rows = place_gw_rows(outputs,ranks,[&](const Key& k) {
        return sizeof(T) * ao.at(k[0]) * ao.at(k[1]);
    });
    if (rows == grid) return false;
    auto footprint = [&](const Directory& owners) {
        std::vector<double> bytes(ranks);
        std::set<std::pair<int,int>> left, right;
        for (const auto& [k,r] : owners) {
            if (left.emplace(r,k[0]).second) bytes[r] += x.at(k[0]) + h.at(k[0]);
            if (right.emplace(r,k[1]).second) bytes[r] += x.at(k[1]);
        }
        double total = 0, peak = 0;
        for (double b : bytes) { total += b; peak = std::max(peak,b); }
        return std::make_pair(total,peak);
    };
    const auto before = footprint(grid), after = footprint(rows);
    if (after.first >= before.first || after.second >= before.second) return false;
    grid.swap(rows);
    return true;
}

// The executor chooses locality. Placement and its deterministic tie
// breaking are shared by intermediates and outputs on either backend.
enum class Placement { ByBytes, AtomGrid, Translations, GwRows };

template<class Range,class Weight>
Directory place_periodic(const Range& keys,int ranks,Placement policy,Weight bytes) {
    if (policy==Placement::GwRows) return place_gw_rows(keys,ranks,bytes);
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
