#include <gdla/contractions.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using gdla::contractions::Basis;
using gdla::contractions::Cell;
using gdla::contractions::GW;
using gdla::contractions::Native;
using gdla::contractions::Polarizability;
using RI::Tensor;

namespace {

using Position = std::array<double, 3>;

struct DiamondCell {
    std::map<int, Position> pos;
    std::array<Position, 3> lattice;
};

// Build a diamond cubic supercell of n_atoms (8 atoms per conventional cell, truncated if needed).
DiamondCell make_diamond_supercell(int n_atoms) {
    const double a0 = 3.567; // Diamond C lattice constant (Angstrom)
    const double basis[8][3] = {
        {0.00, 0.00, 0.00}, {0.50, 0.50, 0.00}, {0.50, 0.00, 0.50}, {0.00, 0.50, 0.50},
        {0.25, 0.25, 0.25}, {0.75, 0.75, 0.25}, {0.75, 0.25, 0.75}, {0.25, 0.75, 0.75},
    };
    const int ncells = std::max(1, (n_atoms + 7) / 8);
    int nx = 1, ny = 1, nz = 1;
    while (nx * ny * nz < ncells) {
        if (nx <= ny && nx <= nz) ++nx;
        else if (ny <= nz) ++ny;
        else ++nz;
    }
    DiamondCell out;
    out.lattice = {{{nx * a0, 0.0, 0.0}, {0.0, ny * a0, 0.0}, {0.0, 0.0, nz * a0}}};
    int id = 0;
    for (int ix = 0; ix < nx && id < n_atoms; ++ix) {
        for (int iy = 0; iy < ny && id < n_atoms; ++iy) {
            for (int iz = 0; iz < nz && id < n_atoms; ++iz) {
                for (int b = 0; b < 8 && id < n_atoms; ++b) {
                    out.pos[id++] = {(ix + basis[b][0]) * a0, (iy + basis[b][1]) * a0, (iz + basis[b][2]) * a0};
                }
            }
        }
    }
    return out;
}

double min_image_dist2(const Position &a, const Position &b, const std::array<Position, 3> &lat) {
    double d2 = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        double d = a[axis] - b[axis];
        const double L = lat[axis][axis];
        d -= L * std::round(d / L);
        d2 += d * d;
    }
    return d2;
}

double choose_rcut2(const DiamondCell &cell, double target_density) {
    if (target_density >= 0.999) return 1e30;
    const int n = static_cast<int>(cell.pos.size());
    std::vector<double> d2s;
    d2s.reserve(size_t(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            d2s.push_back(min_image_dist2(cell.pos.at(i), cell.pos.at(j), cell.lattice));
        }
    }
    std::sort(d2s.begin(), d2s.end());
    size_t idx = static_cast<size_t>(std::floor(target_density * static_cast<double>(d2s.size())));
    if (idx >= d2s.size()) idx = d2s.size() - 1;
    return d2s[idx] + 1e-6;
}

inline double synth_val(int tag, int a, int b, size_t k) {
    // Fast deterministic non-trivial values without trig overhead on large supercells
    uint64_t h = uint64_t(tag) * 2654435761ULL ^ uint64_t(a + 1) * 2246822519ULL ^
                 uint64_t(b + 1) * 3266489917ULL ^ uint64_t(k + 1) * 668265263ULL;
    h ^= h >> 15;
    h *= 2246822519ULL;
    h ^= h >> 13;
    return (static_cast<double>(h & 0xFFFFULL) / 32768.0 - 1.0) * 0.05;
}

double max_diff_native(MPI_Comm comm, const Native &a, const Native &b) {
    auto flatten = [](const Native &m) {
        std::map<std::pair<int, int>, const Tensor<double> *> flat;
        for (const auto &row : m)
            for (const auto &col : row.second)
                if (!col.second.empty()) flat[{row.first, col.first.first}] = &col.second;
        return flat;
    };
    const auto fa = flatten(a), fb = flatten(b);
    double local_err = 0.0;
    for (const auto &kv : fa) {
        auto it = fb.find(kv.first);
        const auto &ta = *kv.second;
        const size_t sz = ta.shape.get_shape_all();
        if (it == fb.end()) {
            for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(ta.ptr()[k]));
        } else {
            const auto &tb = *it->second;
            for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(ta.ptr()[k] - tb.ptr()[k]));
        }
    }
    for (const auto &kv : fb) {
        if (fa.count(kv.first)) continue;
        const auto &tb = *kv.second;
        const size_t sz = tb.shape.get_shape_all();
        for (size_t k = 0; k < sz; ++k) local_err = std::max(local_err, std::abs(tb.ptr()[k]));
    }
    double global_err = 0.0;
    MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, comm);
    return global_err;
}

std::vector<int> parse_ints(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int n_atoms = 128;
    size_t ao_dim = 13, aux_dim = 61;
    double target_density = 0.60;
    std::vector<int> clusters = {0, 4, 8, 16};
    std::string mode = "all";
    int iters = 2;
    bool dummy_coords = false;
    bool check_err = true;
    bool sym_g = false;
    int chi0_batch = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--atoms" && i + 1 < argc) n_atoms = std::stoi(argv[++i]);
        else if (arg == "--ao" && i + 1 < argc) ao_dim = std::stoull(argv[++i]);
        else if (arg == "--aux" && i + 1 < argc) aux_dim = std::stoull(argv[++i]);
        else if (arg == "--density" && i + 1 < argc) target_density = std::stod(argv[++i]);
        else if (arg == "--clusters" && i + 1 < argc) clusters = parse_ints(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--dummy-coords") dummy_coords = true;
        else if (arg == "--no-check") check_err = false;
        else if (arg == "--sym-g") sym_g = true;
        else if (arg == "--batch" && i + 1 < argc) chi0_batch = std::stoi(argv[++i]);
    }

    const DiamondCell cell = make_diamond_supercell(n_atoms);
    const double rcut2 = choose_rcut2(cell, target_density);

    std::map<int, Position> passed_pos = cell.pos;
    if (dummy_coords) {
        for (auto &kv : passed_pos) kv.second = {0.0, 0.0, 0.0};
    }

    Basis ao, aux;
    for (int i = 0; i < n_atoms; ++i) {
        ao[i] = ao_dim;
        aux[i] = aux_dim;
    }

    // Count exact atom-level C nonzeros & populate local shards across ranks
    std::vector<unsigned char> c_mask(size_t(n_atoms) * n_atoms, 0);
    size_t nnz_c = 0;
    for (int a = 0; a < n_atoms; ++a) {
        for (int b = 0; b < n_atoms; ++b) {
            if (min_image_dist2(cell.pos.at(a), cell.pos.at(b), cell.lattice) <= rcut2) {
                c_mask[size_t(a) * n_atoms + b] = 1;
                ++nnz_c;
            }
        }
    }
    const double actual_density = static_cast<double>(nnz_c) / (static_cast<double>(n_atoms) * n_atoms);

    // Exact atom-level FLOP counts (assuming dense G and W, sparse C with density d):
    // For chi0 (2 signed passes):
    //   Per pass:
    //     X = C*G: 2 * nnz_c * N * u * a^2
    //     Y = G*C^T: 2 * nnz_c * N * u * a^2
    //     cross: 2 * N^2 * u^2 * a^2
    //     direct: 2 * nnz_c * N * (u * a^3 + u^2 * a^2)
    //   Total chi0 (2 passes): 2 * [ 2*N^2*u^2*a^2 + 2*nnz_c*N*(2*u*a^2 + u*a^3 + u^2*a^2) ]
    // For single GW (CWCG):
    //   X = C*G: 2 * nnz_c * N * u * a^2
    //   Term 22: 2 * nnz_c * N * (u^2 * a^2 + u * a^3)
    //   RightPartner: 2 * N^2 * u^2 * a^2
    //   LeftPartner: 2 * nnz_c * N * (u^2 * a^2 + u * a^3)
    //   HC: 2 * nnz_c * N * u * a^2
    //   Y = G*C^T: 2 * nnz_c * N * u * a^2
    //   weight_y: 2 * N^2 * u^2 * a^2
    //   CT: 2 * nnz_c * N * u * a^2
    //   Total single GW: 4*N^2*u^2*a^2 + 2*nnz_c*N*(4*u*a^2 + 2*u^2*a^2 + 2*u*a^3)
    const double dN = static_cast<double>(n_atoms);
    const double dC = static_cast<double>(nnz_c);
    const double da = static_cast<double>(ao_dim);
    const double du = static_cast<double>(aux_dim);
    const double chi0_flops = 2.0 * (2.0 * dN * dN * du * du * da * da +
                                     2.0 * dC * dN * (2.0 * du * da * da + du * da * da * da + du * du * da * da));
    const double gw_flops = 4.0 * dN * dN * du * du * da * da +
                            2.0 * dC * dN * (4.0 * du * da * da + 2.0 * du * du * da * da + 2.0 * du * da * da * da);

    Native C_loc, W_loc, G0_loc, G1_loc;
    const Cell zero{0, 0, 0};
    for (int a = rank; a < n_atoms; a += nprocs) {
        for (int b = 0; b < n_atoms; ++b) {
            if (c_mask[size_t(a) * n_atoms + b]) {
                Tensor<double> tc({aux_dim, ao_dim, ao_dim});
                const size_t sz = tc.shape.get_shape_all();
                for (size_t k = 0; k < sz; ++k) tc.ptr()[k] = synth_val(1, a, b, k);
                C_loc[a].emplace(std::make_pair(b, zero), std::move(tc));
            }
            if (mode == "all" || mode == "gw" || mode == "gw_pair") {
                Tensor<double> tw({aux_dim, aux_dim});
                const size_t sz = tw.shape.get_shape_all();
                for (size_t k = 0; k < sz; ++k) tw.ptr()[k] = synth_val(2, a, b, k);
                W_loc[a].emplace(std::make_pair(b, zero), std::move(tw));
            }
            {
                Tensor<double> tg0({ao_dim, ao_dim});
                Tensor<double> tg1({ao_dim, ao_dim});
                const size_t sz = tg0.shape.get_shape_all();
                if (sym_g) {
                    const int lo = std::min(a, b), hi = std::max(a, b);
                    for (size_t r = 0; r < ao_dim; ++r) {
                        for (size_t c = 0; c < ao_dim; ++c) {
                            const size_t rc = (a < b || (a == b && r <= c)) ? (r * ao_dim + c) : (c * ao_dim + r);
                            tg0.ptr()[r * ao_dim + c] = synth_val(3, lo, hi, rc);
                            tg1.ptr()[r * ao_dim + c] = synth_val(4, lo, hi, rc);
                        }
                    }
                } else {
                    for (size_t k = 0; k < sz; ++k) {
                        tg0.ptr()[k] = synth_val(3, a, b, k);
                        tg1.ptr()[k] = synth_val(4, a, b, k);
                    }
                }
                G0_loc[a].emplace(std::make_pair(b, zero), std::move(tg0));
                G1_loc[a].emplace(std::make_pair(b, zero), std::move(tg1));
            }
        }
    }

    if (rank == 0) {
        std::printf("=== Super-Atom Benchmark: N=%d ao=%zu aux=%zu ranks=%d C_dens=%.3f coords=%s sym_g=%d ===\n",
                    n_atoms, ao_dim, aux_dim, nprocs, actual_density, dummy_coords ? "dummy_graph" : "spatial_3d", int(sym_g));
        std::printf("Exact atom-level FLOPs: chi0=%.3f TFLOPs, single_GW=%.3f TFLOPs, pair_GW=%.3f TFLOPs\n",
                    chi0_flops * 1e-12, gw_flops * 1e-12, 2.0 * gw_flops * 1e-12);
        std::fflush(stdout);
    }

    const Cell period{1, 1, 1};
    auto bench_timer = [](auto fn) {
        MPI_Barrier(MPI_COMM_WORLD);
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        MPI_Barrier(MPI_COMM_WORLD);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    };

    // 1. CHI0 Benchmark
    if (mode == "all" || mode == "chi0") {
        Native ref_chi0;
        double base_warm = 0.0;
        for (int g : clusters) {
            Polarizability rpa;
            rpa.use_atom_pairs(ao, aux);
            rpa.use_gpu(true);
            rpa.use_superatom_clusters(g);
            rpa.set_parallel(MPI_COMM_WORLD, passed_pos, cell.lattice, period);
            rpa.set_Cs(C_loc, 0.0);
            rpa.set_Gs_pos(G0_loc, 0.0);
            rpa.set_Gs_neg(G1_loc, 0.0);

            double t_cold = bench_timer([&] { rpa.cal_chi0s(); });
            double t_warm = t_cold;
            if (iters > 1) {
                double sum = 0.0;
                for (int it = 1; it < iters; ++it) sum += bench_timer([&] { rpa.cal_chi0s(); });
                t_warm = sum / static_cast<double>(iters - 1);
            }
            double err = 0.0;
            if (g == clusters.front()) {
                if (check_err) ref_chi0 = rpa.chi0s;
                base_warm = t_warm;
            } else if (check_err && !ref_chi0.empty()) {
                err = max_diff_native(MPI_COMM_WORLD, ref_chi0, rpa.chi0s);
            }
            const double tflops_per_dcu = (chi0_flops * 1e-12) / (t_warm * nprocs);
            if (rank == 0) {
                std::printf("[CHI0]    g=%2d | cold=%7.3fs | warm=%7.3fs | speedup=%5.2fx | eff_TFLOP/s/DCU=%5.3f | max_err=%.2e\n",
                            g, t_cold, t_warm, base_warm / t_warm, tflops_per_dcu, err);
                std::fflush(stdout);
            }
        }
    }

    // 2. Single GW Benchmark
    if (mode == "all" || mode == "gw") {
        Native ref_sig;
        double base_warm = 0.0;
        for (int g : clusters) {
            GW gw;
            gw.use_atom_pairs(ao, aux);
            gw.use_gpu(true);
            gw.use_superatom_clusters(g);
            gw.set_parallel(MPI_COMM_WORLD, passed_pos, cell.lattice, period);
            gw.set_Cs(C_loc, 0.0);
            gw.set_Ws(W_loc, 0.0);
            gw.set_Gs(G0_loc, 0.0, "pos");

            double t_cold = bench_timer([&] { gw.cal_Sigmas({"", "", "pos"}); });
            double t_warm = t_cold;
            if (iters > 1) {
                double sum = 0.0;
                for (int it = 1; it < iters; ++it) sum += bench_timer([&] { gw.cal_Sigmas({"", "", "pos"}); });
                t_warm = sum / static_cast<double>(iters - 1);
            }
            double err = 0.0;
            if (g == clusters.front()) {
                if (check_err) ref_sig = gw.Sigmas;
                base_warm = t_warm;
            } else if (check_err && !ref_sig.empty()) {
                err = max_diff_native(MPI_COMM_WORLD, ref_sig, gw.Sigmas);
            }
            const double tflops_per_dcu = (gw_flops * 1e-12) / (t_warm * nprocs);
            if (rank == 0) {
                std::printf("[GW_1x]   g=%2d | cold=%7.3fs | warm=%7.3fs | speedup=%5.2fx | eff_TFLOP/s/DCU=%5.3f | max_err=%.2e\n",
                            g, t_cold, t_warm, base_warm / t_warm, tflops_per_dcu, err);
                std::fflush(stdout);
            }
        }
    }

    // 3. Paired +/-tau GW Benchmark (compares baseline 2x single cal_Sigmas vs super-atom try_cal_Sigmas_pair!)
    if (mode == "all" || mode == "gw_pair") {
        std::array<Native, 2> ref_pair;
        double base_warm = 0.0;
        for (int g : clusters) {
            GW gw;
            gw.use_atom_pairs(ao, aux);
            gw.use_gpu(true);
            gw.use_superatom_clusters(g);
            gw.set_parallel(MPI_COMM_WORLD, passed_pos, cell.lattice, period);
            gw.set_Cs(C_loc, 0.0);
            gw.set_Ws(W_loc, 0.0);
            gw.set_Gs(G0_loc, 0.0, "pos");
            gw.set_Gs(G1_loc, 0.0, "neg");

            std::array<Native, 2> out;
            auto run_once = [&] {
                if (gw.can_try_Sigmas_pair() && gw.try_cal_Sigmas_pair("", "", {"pos", "neg"}, out))
                    return;
                gw.cal_Sigmas({"", "", "pos"});
                out[0] = gw.Sigmas;
                gw.cal_Sigmas({"", "", "neg"});
                out[1] = gw.Sigmas;
            };
            double t_cold = bench_timer(run_once);
            double t_warm = t_cold;
            if (iters > 1) {
                double sum = 0.0;
                for (int it = 1; it < iters; ++it) sum += bench_timer(run_once);
                t_warm = sum / static_cast<double>(iters - 1);
            }
            double err = 0.0;
            if (g == clusters.front()) {
                if (check_err) ref_pair = out;
                base_warm = t_warm;
            } else if (check_err && !ref_pair[0].empty()) {
                err = std::max(max_diff_native(MPI_COMM_WORLD, ref_pair[0], out[0]),
                               max_diff_native(MPI_COMM_WORLD, ref_pair[1], out[1]));
            }
            const double tflops_per_dcu = (2.0 * gw_flops * 1e-12) / (t_warm * nprocs);
            if (rank == 0) {
                std::printf("[GW_PAIR] g=%2d | cold=%7.3fs | warm=%7.3fs | speedup=%5.2fx | eff_TFLOP/s/DCU=%5.3f | max_err=%.2e\n",
                            g, t_cold, t_warm, base_warm / t_warm, tflops_per_dcu, err);
                std::fflush(stdout);
            }
        }
    }

    // 4. Multi-tau Batched CHI0 Benchmark (--batch B or --mode chi0_batch)
    if (chi0_batch >= 2 || mode == "chi0_batch") {
        const int B = std::max(2, chi0_batch);
        std::vector<Native> Gp_list(B), Gn_list(B);
        for (int t = 0; t < B; ++t) {
            for (int a = rank; a < n_atoms; a += nprocs) {
                for (int b = 0; b < n_atoms; ++b) {
                    Tensor<double> tp({ao_dim, ao_dim}), tn({ao_dim, ao_dim});
                    for (size_t k = 0; k < ao_dim * ao_dim; ++k) {
                        tp.ptr()[k] = 0.05 * std::sin(0.11 * (t + 1) + 0.07 * (a * 13 + b * 7 + k + 1));
                        tn.ptr()[k] = 0.05 * std::cos(0.19 * (t + 1) + 0.05 * (a * 11 + b * 17 + k + 1));
                    }
                    Gp_list[t][a][{b, {0, 0, 0}}] = std::move(tp);
                    Gn_list[t][a][{b, {0, 0, 0}}] = std::move(tn);
                }
            }
        }
        std::vector<Native> ref_batch;
        double base_warm = 0.0;
        for (int g : clusters) {
            Polarizability rpa;
            rpa.use_atom_pairs(ao, aux);
            rpa.use_gpu(true);
            rpa.use_superatom_clusters(g);
            rpa.set_parallel(MPI_COMM_WORLD, passed_pos, cell.lattice, period);
            rpa.set_Cs(C_loc, 0.0);
            std::vector<std::array<std::string, 3>> sfxs;
            for (int t = 0; t < B; ++t) {
                std::string sp = "bp" + std::to_string(t);
                std::string sn = "bn" + std::to_string(t);
                rpa.set_Gs_pos(Gp_list[t], 0.0, sp);
                rpa.set_Gs_neg(Gn_list[t], 0.0, sn);
                sfxs.push_back({"", sp, sn});
            }
            std::vector<Native> outs;
            auto run_once = [&] { outs = rpa.cal_chi0s_batch(sfxs); };
            double t_cold = bench_timer(run_once);
            double t_warm = t_cold;
            if (iters > 1) {
                double sum = 0.0;
                for (int it = 1; it < iters; ++it) sum += bench_timer(run_once);
                t_warm = sum / static_cast<double>(iters - 1);
            }
            double err = 0.0;
            if (g == clusters.front()) {
                if (check_err) ref_batch = outs;
                base_warm = t_warm;
            } else if (check_err && ref_batch.size() == outs.size()) {
                for (int t = 0; t < B; ++t)
                    err = std::max(err, max_diff_native(MPI_COMM_WORLD, ref_batch[t], outs[t]));
            }
            const double per_tau_warm = t_warm / static_cast<double>(B);
            const double tflops_per_dcu = (static_cast<double>(B) * chi0_flops * 1e-12) / (t_warm * nprocs);
            if (rank == 0) {
                std::printf("[CHI0_B%d] g=%2d | cold=%7.3fs | warm=%7.3fs (%.3fs/tau) | speedup=%5.2fx | eff_TFLOP/s/DCU=%5.3f | max_err=%.2e\n",
                            B, g, t_cold, t_warm, per_tau_warm, base_warm / t_warm, tflops_per_dcu, err);
                std::fflush(stdout);
            }
        }
    }

    MPI_Finalize();
    return 0;
}
