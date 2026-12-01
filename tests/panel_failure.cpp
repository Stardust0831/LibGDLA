// Rank-local failures during panel preparation and unpacking must reach every
// caller, preserve the previous C, and permit the next collective multiplication.
#include <gdla/pgemm.hpp>
#include "detail/panels.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> fail_packet{false};
std::atomic<bool> packet_failed{false};
constexpr std::size_t packet_bytes = sizeof(int) + 16 * sizeof(double);

void require_all(bool condition, MPI_Comm comm, const char* message) {
    int passed = condition;
    MPI_Allreduce(MPI_IN_PLACE, &passed, 1, MPI_INT, MPI_MIN, comm);
    if (!passed) throw std::runtime_error(message);
}
}

void* operator new(std::size_t count) {
    if (count == packet_bytes && fail_packet.exchange(false)) {
        packet_failed = true;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(count ? count : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    ddla::DdlaHandle_t handle = nullptr;
    try {
        int size;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        if (size < 2) throw std::runtime_error("This test requires at least two MPI ranks");
        ddla::DDLA_CHECK(ddla::ddlaInit(handle, ddla::DdlaBackend::CPU));
        ddla::DDLA_CHECK(ddla::ddlaSet(handle, MPI_COMM_WORLD, 1, size));
        {
            gdla::Grid grid(handle);
            auto axis = gdla::Axis::fixed(4, 4);
            gdla::Matrix<double> a(grid, gdla::Format::Tiled, axis, axis);
            gdla::Matrix<double> c(grid, gdla::Format::Tiled, axis, axis);
            const bool owner = grid.rank() == a.owner(0, 0);
            if (owner) {
                auto tile = gdla::make_tile<double>(4, 4);
                tile(0,0) = 2;
                a.set_tile(0, 0, tile);
                tile(0,0) = 99;
                c.set_tile(0, 0, tile);
            }
            fail_packet = owner;
            bool caught = false;
            try {
                gdla::pgemm('N', 'N', 1., a, a, 1., c);
            } catch (const std::exception&) {
                caught = true;
            }
            fail_packet = false;
            require_all(caught && (packet_failed.load() == owner), grid.comm(),
                        "Panel allocation failure failed to propagate");
            require_all(!owner || c.local_tile(0,0)(0,0) == 99., grid.comm(),
                        "Failed multiplication modified the output");

            // Every root contributes one byte. The first decode fails on one
            // rank while other roots still have payloads to broadcast.
            gdla::detail::PanelGrid routing(grid);
            int decoded = 0;
            caught = false;
            try {
                routing.share(true, [&](gdla::detail::PanelGrid::Mail& mail) {
                    mail[grid.rank()].push_back(1);
                }, [&](const gdla::detail::PanelGrid::Bytes&) {
                    ++decoded;
                    if (grid.rank() == 0) throw std::bad_alloc();
                });
            } catch (const std::exception&) {
                caught = true;
            }
            require_all(caught && decoded == (grid.rank() == 0 ? 1 : size),
                        grid.comm(), "Panel decode failure failed to propagate");

            gdla::pgemm('N', 'N', 1., a, a, 1., c);
            require_all(!owner || c.local_tile(0,0)(0,0) == 103., grid.comm(),
                        "Multiplication after failure returned an incorrect result");
            if (grid.rank() == 0) std::puts("Distributed panel failure recovery passed");
        }
        ddla::DDLA_CHECK(ddla::ddlaDestroy(handle));
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
