// A rank-local allocation failure during periodic GW must throw on every rank,
// rather than leave peers waiting in an exchange, and a later call must succeed.
#include <gdla/contractions/periodic_gw.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <set>
#include <string>

namespace {
std::atomic<std::size_t> fail_bytes{0};
std::atomic<bool> failed{false};

using namespace gdla::contractions;
using Point = std::array<double, 3>;
using Input = PeriodicGW<double>::Native;
using Basis = PeriodicGW<double>::Basis;
using Cell = PeriodicGW<double>::Cell;
const Basis ao{{3, 5}, {8, 7}}, aux{{3, 3}, {8, 4}};
const std::map<int, Point> positions{{3, {0, 0, 0}}, {8, {.5, .5, .5}}};
const std::array<Point, 3> lattice{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
const Cell period{2, 1, 1};

Input fixture(int field, int rank, int ranks) {
    Input result;
    int id = 0;
    for (auto [a, p] : ao)
        for (auto [b, q] : ao)
            for (int x = 0; x < period[0]; ++x, ++id) {
                if (id % ranks != rank) continue;
                RI::Shape_Vector shape{p, q};
                if (field == 0) shape = {aux.at(a), p, q};
                if (field == 1) shape = {aux.at(a), aux.at(b)};
                RI::Tensor<double> t(shape);
                for (std::size_t i = 0; i < shape.get_shape_all(); ++i)
                    t.ptr()[i] = double((id * 7 + i * 3 + field) % 11 + 1) / 13;
                result[a][{b, Cell{x, 0, 0}}] = std::move(t);
            }
    return result;
}

void require_all(bool condition, const char* message) {
    int ok = condition;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok) throw std::runtime_error(message);
}

std::vector<double> flatten(const Input& sigma) {
    std::vector<double> out;
    for (const auto& row : sigma)
        for (const auto& [key, tile] : row.second)
            out.insert(out.end(), tile.ptr(), tile.ptr() + tile.shape.get_shape_all());
    return out;
}
} // namespace

void* operator new(std::size_t count) {
    std::size_t armed = count;
    if (count && fail_bytes.compare_exchange_strong(armed, 0)) {
        failed = true;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(count ? count : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        if (argc > 2 || (argc == 2 && mode != "--gpu" && mode != "--resident"))
            throw std::runtime_error("usage: periodic_failure_test [--gpu|--resident]");
        // The solver, including any GPU context, ends before MPI_Finalize.
        {
            // Two terms per batch give many exchanges for a failure to interrupt.
            PeriodicGW<double> gw(ao, aux, 2);
            gw.use_gpu(!mode.empty());
            gw.use_device_residency(mode == "--resident");
            gw.set_parallel(MPI_COMM_WORLD, positions, lattice, period);
            gw.set_Cs(fixture(0, rank, ranks), 0, "c");
            gw.set_Ws(fixture(1, rank, ranks), 0, "w");
            gw.set_Gs(fixture(2, rank, ranks), 0, "g");
            gw.cal_Sigmas({"c", "w", "g"});
            const auto expected = flatten(gw.Sigmas);
            // Tile payload sizes of the inputs, intermediates and Sigma.
            std::set<std::size_t> sizes;
            for (auto [a, p] : ao)
                for (auto [b, q] : ao)
                    for (auto n : {p * q, aux.at(a) * p * q, aux.at(a) * aux.at(b), p * aux.at(b) * q})
                        sizes.insert(n * sizeof(double));
            int fired = 0;
            for (auto bytes : sizes)
                for (int victim = 0; victim < ranks; ++victim) {
                    failed = false;
                    if (rank == victim) fail_bytes = bytes;
                    bool caught = false;
                    try {
                        gw.cal_Sigmas({"c", "w", "g"});
                    } catch (const std::exception&) {
                        caught = true;
                    }
                    fail_bytes = 0;
                    int any = failed;
                    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                    require_all(caught == bool(any), "A local failure did not reach every rank");
                    fired += any;
                }
            require_all(fired > 0, "No injected allocation failure was reached");
            gw.cal_Sigmas({"c", "w", "g"});
            require_all(flatten(gw.Sigmas) == expected, "Recomputed Sigma differs after failures");
            if (!rank)
                std::printf("Periodic GW failure agreement passed (%s, %d failures)\n",
                            mode.empty() ? "CPU" : mode.c_str() + 2, fired);
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
