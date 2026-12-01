#pragma once

#include "panels.hpp"
#include <tuple>

namespace gdla::detail {

// Every rank constructs the same routing schedule from tile presence. Only the
// owner and members of the destination process row/column allocate payloads.
template <class T> struct DevicePanel {
    std::vector<std::pair<int, const T *>> tiles;
    std::vector<ddla::vector<T>> buffers;
};

struct PanelTile {
    int outer, row, col, rows, cols;
    bool transpose, conjugate;
};

template <class T> void pack_device_tile(const Matrix<T> &a, const PanelTile &tile, T *dst) {
    const bool dense = a.format() == Format::Dense;
    const int i = tile.row, j = tile.col;
    const int nr = a.rows().width(i), nc = a.cols().width(j);
    const int rows = tile.transpose ? nc : nr, cols = tile.transpose ? nr : nc;
    const int ld = dense ? a.descriptor()[ddla::DDLA_LLD_] : a.physical_cols(j);
    const T *src = dense ? a.dense_data() + a.local_dense_offset(i, j) : a.tile_data(i, j);
    const auto h = a.grid().handle();
    if (tile.rows != rows || tile.cols != cols)
        ddla::DDLA_CHECK(ddla::ddlaMemset(h, dst, 0, std::size_t(tile.rows) * tile.cols * sizeof(T)));
    // Row-major destination is viewed as its column-major transpose by BLAS.
    const bool transpose = tile.transpose != dense;
    if (!transpose && !tile.conjugate) {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(h, dst, tile.cols * sizeof(T), src, ld * sizeof(T),
                                            cols * sizeof(T), rows));
    } else if (!transpose && tile.conjugate) {
        ddla::vector<T> temporary(h, std::size_t(rows) * cols);
        ddla::geam<T>(h, 'C', 'N', rows, cols, T(1), src, ld, T{}, nullptr, 1, temporary.data(), rows);
        ddla::geam<T>(h, 'T', 'N', cols, rows, T(1), temporary.data(), rows, T{}, nullptr, 1, dst,
                      tile.cols);
    } else {
        ddla::geam<T>(h, tile.conjugate ? 'C' : 'T', 'N', cols, rows, T(1), src, ld, T{}, nullptr, 1,
                      dst, tile.cols);
    }
}

// DDLA's public distributed copy honors the handle's MPI, staged MPI or CCL
// selection. One contiguous packet carries every tile with the same route.
template <class T>
void send_device_packet(const Grid &g, int sr, int sc, int dr, int dc, T *packet, std::size_t count,
                        T *dummy) {
    const bool source = g.myrow() == sr && g.mycol() == sc;
    const bool dest = g.myrow() == dr && g.mycol() == dc;
    const auto h = g.handle();
    const int limit = INT_MAX / std::max(g.nrows(), g.ncols());
    while (count) {
        const int n = static_cast<int>(std::min<std::size_t>(count, limit));
        std::array<int, ddla::DDLA_DLEN_> a{}, c{};
        ddla::DDLA_CHECK(ddla::ddlaDescInit(a.data(), h, n, 1, n, 1, sr, sc));
        ddla::DDLA_CHECK(ddla::ddlaDescInit(c.data(), h, n, 1, n, 1, dr, dc));
        ddla::pgeadd<T>(h, 'N', 'N', n, 1, T(1), source ? packet : dummy, 1, 1, a.data(), T{}, dummy, 1,
                        1, c.data(), dest ? packet : dummy, 1, 1, c.data());
        if (source || dest)
            packet += n;
        count -= n;
    }
}

template <class T>
DevicePanel<T> device_panel(const Matrix<T> &a, char op, bool left, int k, int inner,
                            const Matrix<T> &out, T *dummy) {
    const auto &g = a.grid();
    const int outer = left ? out.rows().blocks() : out.cols().blocks();
    std::vector<int> present;
    std::vector<PanelTile> layout;
    collective_try(g, [&] {
        present.resize(outer);
        layout.reserve(outer);
        for (int i = 0; i < outer; ++i) {
            int row = left ? i : k, col = left ? k : i;
            bool transpose = op != 'N', conjugate = op == 'C';
            if (transpose)
                std::swap(row, col);
            const bool mirror = !a.stored_side(row, col);
            if (mirror && a.structure() == Structure::Hermitian) {
                std::swap(row, col);
                transpose = !transpose;
                conjugate = !conjugate;
            }
            layout.push_back({i, row, col, left ? out.physical_rows(i) : inner,
                              left ? inner : out.physical_cols(i), transpose, conjugate});
            present[i] = a.has_local(row, col);
        }
    });
    MPI_Allreduce(MPI_IN_PLACE, present.data(), outer, MPI_INT, MPI_MAX, g.comm());

    struct Packet {
        std::vector<PanelTile> tiles;
        std::size_t count = 0;
        T *data = nullptr;
    };
    DevicePanel<T> panel;
    std::map<std::tuple<int, int, int>, Packet> packets;
    collective_try(g, [&] {
        for (const auto &t : layout) {
            if (!present[t.outer])
                continue;
            const int sr = t.row % g.nrows(), sc = t.col % g.ncols();
            const int group = t.outer % (left ? g.nrows() : g.ncols());
            const bool owner = g.myrow() == sr && g.mycol() == sc;
            // With no remote consumer the original row-major device tile can
            // be passed straight to GEMM, including its zero-padded edges.
            const bool local_only = (left ? g.ncols() : g.nrows()) == 1 && (left ? sr : sc) == group;
            if (local_only && a.format() != Format::Dense && !t.transpose && !t.conjugate &&
                t.rows == a.physical_rows(t.row) && t.cols == a.physical_cols(t.col)) {
                if (owner)
                    panel.tiles.emplace_back(t.outer, a.tile_data(t.row, t.col));
                continue;
            }
            auto &packet = packets[{sr, sc, group}];
            const std::size_t size = std::size_t(t.rows) * t.cols;
            if (size > std::numeric_limits<std::size_t>::max() / sizeof(T) - packet.count)
                throw std::length_error("GPU panel exceeds addressable memory");
            packet.count += size;
            packet.tiles.push_back(t);
        }
        for (auto &[route, p] : packets) {
            auto [sr, sc, group] = route;
            const bool owner = g.myrow() == sr && g.mycol() == sc;
            const bool member = (left ? g.myrow() : g.mycol()) == group;
            if (!owner && !member)
                continue;
            p.data = panel.buffers.emplace_back(g.handle(), p.count).data();
            std::size_t offset = 0;
            for (const auto &t : p.tiles) {
                if (owner)
                    pack_device_tile(a, t, p.data + offset);
                if (member)
                    panel.tiles.emplace_back(t.outer, p.data + offset);
                offset += std::size_t(t.rows) * t.cols;
            }
        }
    });
    for (auto &[route, p] : packets) {
        auto [sr, sc, group] = route;
        for (int q = 0; q < (left ? g.ncols() : g.nrows()); ++q) {
            const int dr = left ? group : q, dc = left ? q : group;
            if (dr != sr || dc != sc)
                send_device_packet(g, sr, sc, dr, dc, p.data, p.count, dummy);
        }
    }
    return panel;
}
} // namespace gdla::detail
