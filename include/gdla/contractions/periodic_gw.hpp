// Image-resolved, single-owner periodic CWCG, real or complex BLAS.
// Unified on top of the 5-topology PeriodicLoop3 engine.
#pragma once
#include "periodic_loop3.hpp"
#include "detail/periodic_calibration.hpp"

namespace gdla::contractions {

template<class T = double>
class PeriodicGW {
    using Link = periodic_detail::Link;
    using Pattern = periodic_detail::Pattern;
    using RoleNames = typename PeriodicLoop3<T>::RoleNames;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    static constexpr bool supports_output_sectors = true;
    using XStars = periodic_detail::ChiXStars;
    using CostWeights = periodic_detail::GwCostWeights;
    using PlacementCost = periodic_detail::GwCost;
    Native Sigmas;

    // The panel limit counts terms per rank and batch on CPU and GPU.
    // All ranks must use the same setup, field names, thresholds and call order.
    PeriodicGW(Basis ao, Basis aux) : ao_(std::move(ao)), aux_(std::move(aux)), engine_(ao_, aux_) {}
    PeriodicGW(Basis ao, Basis aux, std::size_t panel_terms)
        : ao_(std::move(ao)), aux_(std::move(aux)), engine_(ao_, aux_, panel_terms) {}

    void use_gpu(bool enabled = true) { engine_.use_gpu(enabled); }

    void prefer_compact_gpu(bool enabled = true) {
        if (engine_.comm_handle() != MPI_COMM_NULL)
            throw std::logic_error("Select the periodic layout before set_parallel");
        prefer_compact_ = enabled;
    }
    bool uses_compact_gpu() const { return compact_; }
#if DDLA_HAS_GPU
    periodic_detail::ResidentGWProfile compact_profile() const {
        return engine_.compact_gw_ ? engine_.compact_gw_->profile() : periodic_detail::ResidentGWProfile{};
    }
#endif
    bool can_try_Sigmas_pair() const { return paired_; }

    // Collective setup option. Check the folded inputs before releasing
    // their host storage. Only paired GPU calls on complete rows can
    // restore adjoint mirrors. Other calls retain direct evaluation.
    void check_spinor_pairs() {
        if (engine_.comm_handle()!=MPI_COMM_NULL)
            throw std::logic_error("Select spinor checks before set_parallel");
        engine_.check_spinor_=true;
    }

    // Kept as an alias for callers that explicitly selected device residency.
    void use_device_residency(bool enabled = true) { engine_.use_device_residency(enabled); }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>&, Cell period) {
        using namespace periodic_detail;
        Verdict verdict(comm);
        std::vector<int> spec;
        verdict.run([&] {
            for (const auto& [a, n] : ao_) {
                const auto m = aux_.count(a) ? aux_.at(a) : 0;
                spec.insert(spec.end(), {a, int(n), int(m)});
            }
        });
        verdict.agree();
        const char* mode = engine_.using_gpu() ? std::getenv("LIBGDLA_PERIODIC_GW_COMPACT") : nullptr;
        const bool compact = mode ? std::string_view(mode) == "1"
                                  : engine_.using_gpu() && prefer_compact_ && GDLA_HAS_CHI0_KERNELS;
        require(comm, !mode || compact || std::string_view(mode) == "0",
                "LIBGDLA_PERIODIC_GW_COMPACT must be 0 or 1");
        require(comm, !compact || GDLA_HAS_CHI0_KERNELS, "Compact GW requires device kernels");
        const bool can_pair = !engine_.using_gpu() || compact;
        const char* pair = can_pair ? std::getenv("LIBGDLA_PERIODIC_GW_PAIR") : nullptr;
        const bool paired = can_pair && (!pair || std::string_view(pair) == "1");
        require(comm, !pair || paired || std::string_view(pair) == "0",
                "LIBGDLA_PERIODIC_GW_PAIR must be 0 or 1");
        int flags = int(compact) + 2 * int(paired) + 4 * int(engine_.check_spinor_), root = flags;
        MPI_Bcast(&root, 1, MPI_INT, 0, comm);
        require(comm, flags == root, "Inconsistent periodic GW setup across ranks");
        engine_.setup(comm, positions, period, compact, paired);
        engine_.cache_gw_host_ = !engine_.using_gpu();
        compact_ = compact;
        paired_ = paired;
        Sigmas.clear();
        host_sigma_valid_ = false;
    }

    // Collective after set_parallel. Use measured seconds per FLOP and
    // per transferred, owned and imported byte on the selected backend.
    void set_cost_model(CostWeights weights) {
        const auto comm = engine_.comm_handle();
        if (comm == MPI_COMM_NULL) throw std::logic_error("Set up periodic parallelism before GW costs");
        const std::array<double,4> spec{weights.flop, weights.transfer_byte,
                                        weights.local_byte, weights.remote_byte};
        auto root = spec;
        MPI_Bcast(root.data(), int(root.size()), MPI_DOUBLE, 0, comm);
        periodic_detail::require(comm, root == spec &&
            std::all_of(spec.begin(), spec.end(), [](double v) { return std::isfinite(v) && v >= 0; }) &&
            std::any_of(spec.begin(), spec.end(), [](double v) { return v > 0; }),
            "Invalid or inconsistent GW cost weights");
        engine_.gw_weights_ = weights;
        invalidate_plan();
    }
    // Collective. One probe per explicit request, outside the contraction.
    // The resulting weights persist across time points until setup changes.
    CostWeights calibrate_cost_model() {
        const auto comm=engine_.comm_handle();
        if (comm==MPI_COMM_NULL) throw std::logic_error("Set up periodic parallelism before calibration");
        const auto weights=periodic_detail::calibrate_gw<T>(comm
#if DDLA_HAS_GPU
            ,engine_.device_.get(),engine_.transport_.get()
#endif
        );
        set_cost_model(weights);
        return weights;
    }
    const periodic_detail::PeriodicPlanStats& last_plan() const { return engine_.plan_stats_; }
    const std::optional<PlacementCost>& placement_cost() const { return engine_.gw_cost_; }

    void set_symmetry(bool active, const periodic_detail::OutputSectors::Map& sectors) {
        engine_.sectors_.set(engine_.comm_handle(), engine_.period_, ao_, active, sectors);
        engine_.gw_stars_ = {};
        invalidate_plan();
    }

    // Collective. Supply the same (auxiliary, partner, local) axes as chi0.
    // Both signed Green functions and C must respect the supplied rotations.
    void set_x_stars(XStars stars) {
        if (!engine_.sectors_.active()) throw std::logic_error("Enable GW sectors before X stars");
        stars.validate(engine_.comm_handle(),engine_.period_,ao_,aux_,std::is_same_v<T,std::complex<double>>);
        engine_.gw_stars_ = std::move(stars);
    }
    std::size_t restored_x_blocks() const { return engine_.restored_x_; }

    void set_Cs(const Native& v, double t, const std::string& s = "") { engine_.set_AB(v, t, s); }
    void set_Ws(const Native& v, double t, const std::string& s = "") { engine_.set_tensor(Link::a0b0, v, t, s); }
    void set_Ws(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensor(Link::a0b0, m, t, s, cell);
    }
    // Keep each G block of the previous set_Gs with the same name even when it is now below
    // the threshold. The G directory then only grows, so repeated calls on a slowly changing
    // density (an SCF loop) reuse the execution plan. Off by default.
    void retain_screened_Gs(bool enabled = true) { engine_.retain_screened(enabled); }
    void set_Gs(const Native& v, double t, const std::string& s = "") {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, v, t, s);
    }
    void set_Gs(const Matrix<T>& m, double t = 0.0, const std::string& s = "", Cell cell = {0, 0, 0}) {
        engine_.set_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, m, t, s, cell);
    }
    // The joint setter permits screened, zero-filled blocks in either
    // output. Existing individual setters retain their strict semantics.
    void set_Gs_pair(const Native& plus, const Native& minus, double threshold,
                     const std::array<std::string,2>& names) {
        if (paired_ && compact_) return engine_.set_signed_g(plus,minus,threshold,names);
        set_Gs(plus,threshold,names[0]);
        set_Gs(minus,threshold,names[1]);
    }
    void free_Cs(const std::string& s = "") { engine_.free_AB(s); }
    void free_Ws(const std::string& s = "") { engine_.free_tensor(Link::a0b0, s); }
    void free_Gs(const std::string& s = "") {
        engine_.free_tensors({Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2}, s);
    }

    std::size_t local_input_bytes() const { return engine_.local_input_bytes(); }

    void cal_Sigmas(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        // On CPU a failed call keeps the previous Sigma on every rank; on GPU
        // Sigma is cleared before running so a failure leaves every rank empty.
        if (engine_.using_gpu()) {
            Sigmas.clear();
            host_sigma_valid_ = false;
        }
        engine_.cal_loop3_replace(gw_patterns.data(), gw_patterns.size(), Sigmas, gw_role_names(suffix));
        host_sigma_valid_ = true;
    }

    // A declined pair does not change either output. The screened G
    // directories have to agree so the two signs can share every route.
    bool try_cal_Sigmas_pair(const std::string& c, const std::string& w,
                             const std::array<std::string, 2>& names, std::array<Native, 2>& out) {
        if (!paired_) return false;
        auto roles = gw_role_names(c, w, names[0]);
        const auto* first = engine_.find_input(Link::a1b1, roles);
        auto other = roles;
        other[PeriodicLoop3<T>::link_index(Link::a1b1)] = names[1];
        const auto* second = engine_.find_input(Link::a1b1, other);
        int ok = first && second && !first->store.owner.empty() && first->store.owner == second->store.owner;
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, engine_.comm_handle());
        if (!ok) return false;
        std::array<Native, 2> staged;
        engine_.execute(gw_patterns.data(), gw_patterns.size(), roles, 1.0, false, true,
                        &staged[0], second, &staged[1]);
        out.swap(staged);
        return true;
    }

    void cal_Sigmas(Matrix<T>& out, const std::array<std::string, 3>& suffix = {"", "", ""},
                    Cell cell = {0, 0, 0}) {
        if (out.on_device()) {
            cal_Sigmas_device(suffix);
            export_Sigmas(out, cell);
        } else {
            cal_Sigmas(suffix);
            export_Sigmas(out, cell);
        }
    }

    // Leave the completed owner-local Sigma on the device for GPU consumers.
    void cal_Sigmas_device(const std::array<std::string, 3>& suffix = {"", "", ""}) {
        Sigmas.clear();
        host_sigma_valid_ = false;
        engine_.cal_loop3_device(gw_patterns.data(), gw_patterns.size(), gw_role_names(suffix));
    }

    void export_Sigmas(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        if (out.on_device()) {
            engine_.export_result(out, cell);
        } else {
            const MPI_Comm comm = engine_.comm_handle();
            if (comm == MPI_COMM_NULL) {
                throw std::logic_error("Run periodic GW before exporting Sigma to a CPU Matrix");
            }
            int host_ready = host_sigma_valid_ ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &host_ready, 1, MPI_INT, MPI_LAND, comm);
            if (!host_ready) {
                throw std::logic_error(
                    "Host Sigma is not available; run cal_Sigmas() or download_Sigmas() before exporting to a CPU Matrix");
            }
            engine_.export_result(Sigmas, out, cell);
        }
    }

    // Collective and transactional: all ranks download into a staging Native and
    // agree before publishing Sigmas, so a rank-local allocation failure cannot
    // split host Sigma availability across ranks.
    void download_Sigmas() {
        const MPI_Comm comm = engine_.comm_handle();
        if (comm == MPI_COMM_NULL) {
            throw std::logic_error("Periodic GW needs set_parallel before downloading Sigma");
        }
        periodic_detail::Verdict verdict(comm);
        Native next;
        verdict.run([&] { next = engine_.download_result(); });
        verdict.agree();
        Sigmas.swap(next);
        host_sigma_valid_ = true;
    }

    // Borrowed, read-only pointers. Finish external device work before the next
    // calculation, set_parallel or solver destruction. Empty ranks get no callback.
    template<class Visit>
    void for_each_device_sigma(Visit visit) const {
        engine_.for_each_device_result(visit);
    }

private:
    void invalidate_plan() {
        engine_.plan_stats_ = {};
        engine_.gw_cost_.reset();
        engine_.gw_host_plan_.reset();
#if DDLA_HAS_GPU
        engine_.clear_gpu_plan();
        if (engine_.compact_gw_) engine_.compact_gw_->invalidate_plan();
#endif
    }
    static constexpr std::array<Pattern, 4> gw_patterns{
        Pattern::a0b0_a2b2,
        Pattern::a0b0_a2b1,
        Pattern::a0b0_a1b2,
        Pattern::a0b0_a1b1,
    };

    static RoleNames gw_role_names(const std::array<std::string, 3>& suffix) noexcept {
        return gw_role_names(suffix[0], suffix[1], suffix[2]);
    }

    static RoleNames gw_role_names(std::string_view c, std::string_view w, std::string_view g) noexcept {
        RoleNames names{};
        names[PeriodicLoop3<T>::link_index(Link::a)] = c;
        names[PeriodicLoop3<T>::link_index(Link::b)] = c;
        names[PeriodicLoop3<T>::link_index(Link::a0b0)] = w;
        names[PeriodicLoop3<T>::link_index(Link::a1b1)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a1b2)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a2b1)] = g;
        names[PeriodicLoop3<T>::link_index(Link::a2b2)] = g;
        return names;
    }

    Basis ao_, aux_;
    PeriodicLoop3<T> engine_;
    bool prefer_compact_ = false, compact_ = false, paired_ = false;
    bool host_sigma_valid_ = false;
};

} // namespace gdla::contractions
