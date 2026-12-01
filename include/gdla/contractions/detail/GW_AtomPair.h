// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once
#include "AtomPair_Inputs.h"
#include "CWCG_AtomOrder.h"
#include "Pair2D_Contraction.h"

namespace gdla::contractions::detail {
class GW_AtomPair : public Pair2D::AtomPairInputs {
public:
    Native Sigmas;
    // Selected at setup for either real period-one CWCG backend.
    void use_basis_reordering(bool enabled) {
        if (grid_) throw std::logic_error("Select the CWCG atom order before set_parallel");
        balance_ = enabled;
    }
    bool uses_reordered_pairs() const { return bool(output_grid_); }

    void set_parallel(const MPI_Comm& comm, const std::map<int,Position>& positions,
                      const std::array<Position,3>& lattice, const Cell& period) {
        output_grid_.reset();
        AtomPairInputs::set_parallel(comm, positions, lattice, period);
        Pair2D::detail::check_basis(*grid_,ao_,aux_);
        if (grid_->size() == 1) return;
        int enabled = balance_;
        MPI_Allreduce(MPI_IN_PLACE,&enabled,1,MPI_INT,MPI_SUM,grid_->comm());
        if (enabled == 0) return;
        if (enabled != grid_->size())
            throw std::invalid_argument("Inconsistent CWCG atom reordering selection");
        Pair2D_Grid::Atoms order;
        int count = 0;
        if (grid_->rank() == 0) {
            order = Pair2D::detail::cwcg_atom_order(grid_->atoms(),grid_->nrows(),grid_->ncols(),ao_,aux_);
            if (order != grid_->atoms()) count = static_cast<int>(order.size());
        }
        MPI_Bcast(&count,1,MPI_INT,0,grid_->comm());
        if (!count) return;
        order.resize(count);
        MPI_Bcast(order.data(),count,MPI_INT,0,grid_->comm());
        auto work = std::make_shared<Pair2D_Grid>(comm,order,Pair2D_Grid::AtomOrder::AsGiven);
        output_grid_ = std::move(grid_);
        grid_ = std::move(work);
    }

    void set_Ws(const Native &m, double threshold, const std::string &suffix = "") {
        store("Ws_", suffix, m, threshold, 2);
    }
    void set_Gs(const Native &m, double threshold, const std::string &suffix = "") {
        store("Gs_", suffix, m, threshold, 2);
    }
    void free_Ws(const std::string &suffix = "") {
        inputs_.erase("Ws_" + suffix);
    }
    void free_Gs(const std::string &suffix = "") {
        inputs_.erase("Gs_" + suffix);
    }
    void cal_Sigmas(const std::array<std::string,3> &suffix = {"","",""}) {
        Tiles out;
        const auto& c = field("Cs_" + suffix[0]);
        const auto& w = field("Ws_" + suffix[1]);
        const auto& g = field("Gs_" + suffix[2]);
        Pair2D::contract(*grid_, ao_, aux_, c, w, g, out);
        Sigmas = gw_output(std::move(out));
    }
protected:
    Native gw_output(Tiles tiles) const {
        if (output_grid_) tiles = output_grid_->to_owners(tiles);
        return native_output(std::move(tiles));
    }

private:
    bool balance_ = true;
    std::shared_ptr<Pair2D_Grid> output_grid_;
};
} // namespace gdla::contractions::detail
