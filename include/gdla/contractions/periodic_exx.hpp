// Raw periodic exchange. Physical exchange signs, spin factors and volume
// normalization belong to the application, as for raw_exchange().
#pragma once
#include "periodic_loop3.hpp"

namespace gdla::contractions {

template<class T = double>
class PeriodicEXX {
    using Loop = PeriodicLoop3<T>;
    using Link = periodic_detail::Link;
    using P = periodic_detail::Pattern;
    using Store = periodic_detail::Store<T>;
    using Verdict = periodic_detail::Verdict;
    using Tile = RI::Tensor<T>;
    using Key = periodic_detail::Key;
    static constexpr P p11 = P::a0b0_a1b1, p12 = P::a0b0_a1b2;
    static constexpr P p21 = P::a0b0_a2b1, p22 = P::a0b0_a2b2;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    using Gradient = std::array<Native, 3>;
    using Strain = std::array<Gradient, 3>;

    explicit PeriodicEXX(Basis ao, Basis aux)
        : ao_(std::move(ao)), aux_(std::move(aux)), loop_(ao_, aux_) {}

    void use_gpu(bool enabled = true) { loop_.use_gpu(enabled); }
    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        Verdict v(comm);
        auto next = periodic_detail::duplicate_comm(comm, v);
        loop_.set_parallel(comm, positions, lattice, period);
        comm_ = std::move(next);
        MPI_Comm_rank(comm, &rank_);
        MPI_Comm_size(comm, &ranks_);
        period_ = period;
        raw_ = {};
        effective_.clear();
        Hs.clear();
        energy = T{};
        force = {};
        stress = Tile{};
        dHs = {};
        dHRs = {};
        valid_ = pending_ = have_density_ = false;
    }

    void set_Cs(const Native& c, double threshold = 0) {
        loop_.set_AB(c, threshold);
        invalidate();
    }
    void set_Vs(const Native& v, double threshold = 0) {
        loop_.set_tensor(Link::a0b0, v, threshold);
        invalidate();
    }
    void set_Ds(const Native& d, double threshold = 0) {
        check_threshold(threshold);
        auto raw = collect(d, -1);
        auto screened = local_map(raw, threshold);
        set_links(screened, "");
        raw_ = std::move(raw);
        effective_ = std::move(screened);
        have_density_ = true;
        invalidate();
    }

    // The argument is the new *total* density. The difference is measured
    // against the accumulated screened density, including removed keys.
    void set_Ds_delta(const Native& d, double threshold = 0) {
        if (!valid_ || pending_) throw std::logic_error("Compute Hs with the current C, V and D before a delta");
        check_threshold(threshold);
        auto raw = collect(d, -1);
        auto difference = combine(local_map(raw, -1), effective_, -1);
        auto step = local_map(collect(difference, threshold), -1);
        auto total = local_map(collect(combine(effective_, step, 1), 0), -1);
        set_links(step, "delta");
        set_links(total, "");
        raw_ = std::move(raw);
        effective_ = std::move(total);
        pending_ = true;
    }

    void set_dCs(const Gradient& x, double threshold = 0) { derivatives(x, threshold, true); }
    void set_dVs(const Gradient& x, double threshold = 0) { derivatives(x, threshold, false); }
    void set_dCRs(const Strain& x, double threshold = 0) { derivatives(x, threshold, true); }
    void set_dVRs(const Strain& x, double threshold = 0) { derivatives(x, threshold, false); }

    void cal_Hs() {
        check_density();
        Native next;
        Verdict v(comm());
        v.run([&] { if (pending_) next = Hs; });
        v.agree();
        add(next, {p11, p12, p21, p22}, 1, "", "", "", pending_ ? "delta" : "");
        const auto e = inner(next, raw_);
        Hs.swap(next);
        energy = e;
        valid_ = true;
        if (pending_) loop_.free_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, "delta");
        pending_ = false;
    }

    // Keep dH only on request. Each endpoint uses its own output atom.
    void cal_force(bool save = false) {
        check_density();
        compute_force(raw_, save);
    }

    // Only this call uses outer. Keep the Loop3 links and raw D intact.
    void cal_force(const Native& outer, bool save = false) {
        check_density();
        compute_force(collect(outer, -1), save);
    }

private:
    void compute_force(const Store& outer, bool save) {
        decltype(force) result;
        decltype(dHs) saved;
        for (int i = 0; i < 3; ++i) {
            const auto tag = component(i);
            Native h;
            add(h, {p11, p12}, -1, tag, "", "");
            add(h, {p21, p22},  1, tag, "", "");
            add(h, {p22, p21},  1, "", "", tag);
            inner(h, outer, &result[i], 0);
            if (save) saved[i][0].swap(h);
            h.clear();
            add(h, {p22, p12}, -1, "", "", tag);
            add(h, {p11, p21}, -1, "", tag, "");
            add(h, {p12, p22},  1, "", tag, "");
            inner(h, outer, &result[i], 1);
            if (save) saved[i][1].swap(h);
        }
        force.swap(result);
        dHs.swap(saved);
    }

public:
    void cal_stress(bool save = false) {
        check_density();
        Tile result;
        Verdict v(comm());
        v.run([&] { result = Tile({3, 3}); });
        v.agree();
        Strain saved;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
            const auto tag = component(i, j);
            Native h;
            add(h, {p11, p21}, 1, tag, "", "");
            add(h, {p11, p21}, 1, "", "", tag);
            add(h, {p11, p21}, 1, "", tag, "");
            result(i, j) = inner(h, raw_);
            if (save) saved[i][j].swap(h);
        }
        stress = std::move(result);
        dHRs.swap(saved);
    }

    Native Hs;
    T energy{};
    std::array<std::map<int, T>, 3> force;
    Tile stress;
    std::array<std::array<Native, 2>, 3> dHs;
    Strain dHRs;

private:
    Basis ao_, aux_;
    Loop loop_;
    std::unique_ptr<periodic_detail::Comm> comm_;
    int rank_ = 0, ranks_ = 1;
    Cell period_{};
    Store raw_;
    Native effective_;
    bool valid_ = false, pending_ = false, have_density_ = false;

    MPI_Comm comm() const {
        if (!comm_) throw std::logic_error("PeriodicEXX requires set_parallel");
        return comm_->value;
    }
    void check_density() const {
        if (!have_density_) throw std::logic_error("PeriodicEXX requires set_Ds");
    }
    void invalidate() {
        if (pending_) loop_.free_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, "delta");
        valid_ = pending_ = false;
    }
    void set_links(const Native& d, const std::string& tag) {
        loop_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, d, 0, tag);
    }
    Store collect(const Native& d, double threshold) const {
        return periodic_detail::distribute(comm(), rank_, ranks_, period_, ao_, aux_, periodic_detail::G, d, threshold);
    }
    void check_threshold(double threshold) const {
        double ref = threshold;
        MPI_Bcast(&ref, 1, MPI_DOUBLE, 0, comm());
        periodic_detail::require(comm(), threshold >= 0 && threshold == ref, "Invalid or inconsistent exchange screening");
    }
    Native local_map(const Store& s, double threshold) const {
        Native result;
        Verdict v(comm());
        v.run([&] {
            for (const auto& [k, t] : s.local)
                if (threshold < 0 || t.norm(std::numeric_limits<double>::max()) > threshold)
                    result[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), t);
        });
        v.agree();
        return result;
    }
    // RI tensors share storage on copy. Form a fresh tile for every update.
    Native combine(const Native& a, const Native& b, int sign) const {
        Native result;
        Verdict v(comm());
        v.run([&] {
            result = a;
            for (const auto& [i, row] : b) for (const auto& [jr, t] : row) {
                auto& old = result[i][jr];
                Tile next(t.shape);
                if (!old.empty()) next += old;
                if (sign > 0) next += t;
                else next -= t;
                old = std::move(next);
            }
        });
        v.agree();
        return result;
    }
    static std::string component(int i, int j = -1) {
        return std::to_string(j < 0 ? i : 3 + i * 3 + j);
    }
    template<class Derivatives>
    void derivatives(const Derivatives& x, double threshold, bool coeff) {
        auto put = [&](const Native& a, const std::string& name) {
            if (coeff) loop_.set_AB(a, threshold, name);
            else loop_.set_tensor(Link::a0b0, a, threshold, name);
        };
        for (int i = 0; i < 3; ++i) {
            if constexpr (std::is_same_v<Derivatives, Gradient>) put(x[i], component(i));
            else for (int j = 0; j < 3; ++j) put(x[i][j], component(i, j));
        }
    }
    void add(Native& h, std::initializer_list<P> terms, double factor,
             const std::string& a, const std::string& b, const std::string& w, const std::string& d = "") {
        std::vector<P> labels;
        std::map<Link, std::string> names;
        Verdict v(comm());
        v.run([&] {
            labels = terms;
            names = {{Link::a, a}, {Link::b, b}, {Link::a0b0, w}};
            if (!d.empty())
                for (auto link : {Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}) names[link] = d;
        });
        v.agree();
        loop_.cal_loop3(labels, h, factor, names);
    }

    T inner(const Native& h, const Store& outer, std::map<int, T>* atoms = nullptr, int end = 0) const {
        using namespace periodic_detail;
        auto aligned = distribute_shaped(comm(), rank_, ranks_, period_, [&](const Key& k) {
            return shape(G, k, ao_, aux_);
        }, h, -1, &outer.owner);
        Verdict v(comm());
        std::vector<T> sums;
        v.run([&] {
            sums.resize(atoms ? ao_.size() : 1);
            std::map<int, std::size_t> offsets;
            if (atoms) for (const auto& a : ao_) offsets.emplace(a.first, offsets.size());
            for (const auto& [k, t] : aligned.local) {
                const auto& d = outer.local.at(k);
                T part{};
                for (int i = 0, n = count(t.shape); i < n; ++i) {
                    if constexpr (std::is_same_v<T, double>) part += d.ptr()[i] * t.ptr()[i];
                    else part += std::conj(d.ptr()[i]) * t.ptr()[i];
                }
                sums[atoms ? offsets.at(k[end]) : 0] += part;
            }
        });
        v.agree();
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), int(sums.size()), datatype<T>(), MPI_SUM, comm());
        if (atoms) {
            v.run([&] {
                std::size_t i = 0;
                for (const auto& [a, n] : ao_) (*atoms)[a] += sums[i++];
            });
            v.agree();
        }
        return sums[0];
    }
};

} // namespace gdla::contractions
