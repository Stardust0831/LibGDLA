// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Grid.h"
#include <numeric>

namespace gdla::contractions::detail {
namespace Pair2D {
namespace detail {

struct CWCGPeakLoad {
    long double work = 0, w = 0, x = 0, h = 0;
};

// Dense estimates for the W-dependent GEMMs. Summing the basis dimensions
// along each process axis avoids constructing an atom-pair cost matrix.
inline CWCGPeakLoad cwcg_peak_load(const Pair2D_Grid::Atoms& order, int nr, int nc,
                                   const std::map<int,std::size_t>& ao,
                                   const std::map<int,std::size_t>& aux) {
    struct Axis {
        long double n = 0, m = 0, f = 0;
        void add(long double orbitals, long double auxiliary) {
            n += orbitals; m += auxiliary; f += orbitals * auxiliary;
        }
    };
    std::vector<Axis> rows(nr), cols(nc);
    Axis total;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto n = ao.at(order[i]), m = aux.at(order[i]);
        rows[i % nr].add(n,m);
        cols[i % nc].add(n,m);
        total.add(n,m);
    }
    CWCGPeakLoad peak;
    for (const auto& r : rows) for (const auto& c : cols) {
        // Count multiply-adds: direct term 22, the C-W-G part of H, then W^T X and W Y.
        const auto direct = total.n * (r.f * c.m + r.n * c.f);
        const auto folded = r.n * (total.f * c.m + total.n * c.f);
        peak.work = std::max(peak.work, direct + folded + 2 * r.f * c.f);
        peak.w = std::max(peak.w, r.m * c.m);
        peak.x = std::max(peak.x, r.f * c.n);
        peak.h = std::max(peak.h, r.n * c.f);
    }
    return peak;
}

// The slot fixes both process coordinates. Fill the existing cyclic slots,
// placing large AO x auxiliary blocks first. Run once on the communicator root.
inline Pair2D_Grid::Atoms cwcg_atom_order(const Pair2D_Grid::Atoms& atoms, int nr, int nc,
                                        const std::map<int,std::size_t>& ao,
                                        const std::map<int,std::size_t>& aux) {
    if (atoms.size() <= 2 || (nr == 1 && nc == 1)) return atoms;
    const int first = atoms.front();
    if (std::all_of(atoms.begin(),atoms.end(),[&](int a) {
        return ao.at(a) == ao.at(first) && aux.at(a) == aux.at(first);
    })) return atoms;

    auto weight = [&](int a) { return static_cast<long double>(ao.at(a)) * aux.at(a); };
    auto largest_first = atoms;
    std::stable_sort(largest_first.begin(),largest_first.end(),[&](int a, int b) {
        return weight(a) > weight(b);
    });
    // Slots with the same residue have identical row and column owners.
    const std::size_t stride = std::lcm(nr,nc); // at most the communicator size
    std::vector<std::size_t> next(std::min(stride,atoms.size()));
    std::iota(next.begin(),next.end(),std::size_t{0});
    std::vector<long double> row_load(nr), col_load(nc);
    auto balanced = atoms;
    for (int atom : largest_first) {
        std::size_t best = 0;
        long double lowest = std::numeric_limits<long double>::infinity();
        for (std::size_t i = 0; i < next.size(); ++i) {
            if (next[i] >= atoms.size()) continue;
            const auto load = nr * row_load[i % nr] + nc * col_load[i % nc];
            if (load < lowest) { best = i; lowest = load; }
        }
        balanced[next[best]] = atom;
        next[best] += stride;
        row_load[best % nr] += weight(atom);
        col_load[best % nc] += weight(atom);
    }
    const auto original = cwcg_peak_load(atoms,nr,nc,ao,aux);
    const auto proposed = cwcg_peak_load(balanced,nr,nc,ao,aux);
    if (proposed.work < original.work && proposed.w <= original.w &&
        proposed.x <= original.x && proposed.h <= original.h) return balanced;
    return atoms;
}

} // namespace detail
} // namespace Pair2D
} // namespace gdla::contractions::detail
