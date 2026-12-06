// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include "Pair2D_Contraction.h"
#include <ddla/ddla.h>

namespace gdla::contractions::detail::Pair2D {
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative);
void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma);
// Returns false before touching sigma if the data require the general block-cyclic route.
bool try_contract_dense_fixed_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                     const Map &c, const Map &w, const Map &g, Map &sigma,
                                     ddla::DdlaHandle_t queue);
} // namespace gdla::contractions::detail::Pair2D
