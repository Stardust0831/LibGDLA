// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Grid.h"
#include <array>
#include <climits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdla::contractions::detail {
namespace Pair2D {

class AtomPairInputs {
public:
    using Basis = std::map<int, std::size_t>;
    using Cell = std::array<int, 3>;
    using Position = std::array<double, 3>;
    using Native = std::map<int, std::map<std::pair<int, Cell>, Tensor<double>>>;
    using Tiles = Pair2D_Grid::Map;

    // Configure before set_parallel. Basis sizes are part of the replicated
    // geometry and may differ by species.
    void use_atom_pairs(Basis ao, Basis aux) {
        if (grid_)
            throw std::logic_error("Select the atom-pair backend before set_parallel");
        ao_ = std::move(ao);
        aux_ = std::move(aux);
    }

    void set_parallel(const MPI_Comm &comm, const std::map<int, Position> &positions,
                      const std::array<Position, 3> &lattice, const Cell &period) {
        (void)lattice;
        const int requested = !ao_.empty() && period == Cell{1, 1, 1};
        int participants = 0, ranks = 0;
        MPI_Allreduce(&requested, &participants, 1, MPI_INT, MPI_SUM, comm);
        MPI_Comm_size(comm, &ranks);
        if (participants != 0 && participants != ranks)
            throw std::invalid_argument("MPI ranks selected different atom-pair backends");
        if (!participants) throw std::invalid_argument("2D contractions require an explicit basis and period {1,1,1}");
        std::vector<int> atoms;
        bool valid = !positions.empty() && positions.size() == ao_.size() && positions.size() == aux_.size();
        for (const auto &entry : positions) {
            atoms.push_back(entry.first);
            const auto n = ao_.find(entry.first), m = aux_.find(entry.first);
            valid = valid && n != ao_.end() && m != aux_.end() && n->second && m->second
                    && n->second <= INT_MAX && m->second <= INT_MAX;
        }
        int local = int(valid), all_valid = 0;
        MPI_Allreduce(&local, &all_valid, 1, MPI_INT, MPI_MIN, comm);
        if (!all_valid) throw std::invalid_argument("Invalid atom list or dimensions for the 2D basis");
        grid_ = std::make_shared<Pair2D_Grid>(comm, atoms);
        positions_ = positions;
        inputs_.clear();
    }

    bool uses_atom_pairs() const { return bool(grid_); }

    void set_symmetry(bool active, const std::map<std::pair<int,int>, std::set<Cell>> &sectors) {
        (void)sectors;
        if (active) throw std::invalid_argument("The 2D atom-pair backend requires unrestricted output sectors");
    }
    void set_Cs(const Native &input, double threshold, const std::string &suffix = "") {
        store("Cs_", suffix, input, threshold, 3);
    }
    void free_Cs(const std::string &suffix = "") {
        inputs_.erase("Cs_" + suffix);
    }

protected:
    Basis ao_, aux_;
    std::shared_ptr<Pair2D_Grid> grid_;
    std::map<int, Position> positions_;
    std::map<std::string, Tiles> inputs_;

    // dimensions: C = (aux_i,ao_i,ao_j), W = (aux_i,aux_j), G = (ao_i,ao_j).
    void store(const std::string &role, const std::string &suffix,
               const Native &input, double threshold, int dimensions) {
        inputs_[role + suffix] = screened_tiles(role, input, threshold, dimensions);
    }

    Tiles screened_tiles(const std::string &role, const Native &input, double threshold, int dimensions) const {
        if (!grid_) throw std::logic_error("Call set_parallel before setting tensor inputs");
        bool valid = true;
        for (const auto &row : input) for (const auto &element : row.second) {
            const auto i = ao_.find(row.first), j = ao_.find(element.first.first);
            const auto &tile = element.second;
            if (tile.empty()) continue;
            if (i == ao_.end() || j == ao_.end() || tile.shape.size() != static_cast<std::size_t>(dimensions)) {
                valid = false;
                continue;
            }
            if (dimensions == 3)
                valid = valid && tile.shape[0] == aux_.at(i->first) && tile.shape[1] == i->second && tile.shape[2] == j->second;
            else if (role == "Ws_")
                valid = valid && tile.shape[0] == aux_.at(i->first) && tile.shape[1] == aux_.at(j->first);
            else
                valid = valid && tile.shape[0] == i->second && tile.shape[1] == j->second;
        }
        int local = int(valid), global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!global) throw std::invalid_argument("Invalid atom index or tensor shape in 2D " + role);
        return grid_->distribute(input, threshold);
    }

    const Tiles& field(const std::string& name) const {
        if (!grid_) throw std::logic_error("Call set_parallel before contracting");
        const auto it = inputs_.find(name);
        int present = it != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!present) throw std::invalid_argument("Missing 2D contraction input " + name);
        return it->second;
    }

    static Native native_output(Tiles tiles) {
        Native result;
        for (auto &item : tiles)
            result[item.first.first].emplace(std::make_pair(item.first.second, Cell{}), std::move(item.second));
        return result;
    }
};
} // namespace Pair2D
} // namespace gdla::contractions::detail
