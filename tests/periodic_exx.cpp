#include <gdla/contractions/periodic_exx.hpp>
#include <RI/physics/Exx.h>
#include <cmath>
#include <iostream>

namespace {
using namespace gdla::contractions;
using namespace periodic_detail;
using Point = std::array<double, 3>;
const Basis ao{{0, 2}, {1, 1}}, aux{{0, 1}, {1, 2}};
const std::map<int, Point> positions{{0, {}}, {1, {.4, 0, 0}}};
const std::array<Point, 3> lattice{{{1,0,0}, {0,1,0}, {0,0,1}}};
const Cell period{3, 1, 1};

template<class T>
Native<T> field(Field f, int seed, int rank, int ranks) {
    Native<T> data;
    int seq = 0;
    for (int i : {0,1}) for (int j : {0,1}) for (int x = -1; x <= 1; ++x, ++seq) {
        if ((seq + seed) % 8 == 1 || (seq + seed) % ranks != rank) continue;
        Cell r{x, 0, 0};
        RI::Tensor<T> t(shape(f, key(i, j, r), ao, aux));
        for (int n = 0; n < count(t.shape); ++n) {
            double v = ((seq + seed * 3 + n) % 13 - 6) / 11.;
            if constexpr (std::is_same_v<T,double>) t.ptr()[n] = v;
            else t.ptr()[n] = T(v, ((seq + seed + n * 5) % 7 - 3) / 8.);
        }
        data[i][{j, r}] = t;
    }
    return data;
}

template<class T>
void compare(const Native<T>& got, const Native<T>& ref, double& err) {
    for (int i : {0,1}) for (int j : {0,1}) for (int x = -1; x <= 1; ++x) {
        const auto jr = std::make_pair(j, Cell{x,0,0});
        const auto find = [&](const Native<T>& h) -> const T* {
            return h.count(i) && h.at(i).count(jr) ? h.at(i).at(jr).ptr() : nullptr;
        };
        std::vector<T> value(ao.at(i) * ao.at(j));
        if (auto* p = find(got)) std::copy_n(p, value.size(), value.data());
        MPI_Allreduce(MPI_IN_PLACE, value.data(), value.size(), datatype<T>(), MPI_SUM, MPI_COMM_WORLD);
        auto* expected = find(ref);
        for (std::size_t n = 0; n < value.size(); ++n) {
            double e = std::abs(value[n] - (expected ? expected[n] : T{}));
            if (!std::isfinite(e)) throw std::runtime_error("non-finite exchange");
            err = std::max(err, e);
        }
    }
}

template<class T>
void verify(int rank, int ranks, bool gpu) {
    PeriodicEXX<T> solver(ao, aux);
    solver.use_gpu(gpu);
    RI::Exx<int,int,3,T> ref;
    ref.flag_save_result.dHs = ref.flag_save_result.dHRs = true;
    auto setup = [&](auto& s, MPI_Comm comm, int r, int nr) {
        s.set_parallel(comm, positions, lattice, period);
        s.set_Cs(field<T>(C, 2, r, nr), 0);
        s.set_Vs(field<T>(W, 4, r, nr), 0);
        s.set_Ds(field<T>(G, 5, r, nr), .22);
        typename PeriodicEXX<T>::Gradient dc, dv;
        typename PeriodicEXX<T>::Strain dcr, dvr;
        for (int i = 0; i < 3; ++i) {
            dc[i] = field<T>(C, 7+i, r, nr);
            dv[i] = field<T>(W, 10+i, r, nr);
            for (int j = 0; j < 3; ++j) {
                dcr[i][j] = field<T>(C, 14+3*i+j, r, nr);
                dvr[i][j] = field<T>(W, 25+3*i+j, r, nr);
            }
        }
        s.set_dCs(dc, 0); s.set_dVs(dv, 0);
        s.set_dCRs(dcr, 0); s.set_dVRs(dvr, 0);
        s.cal_Hs();
    };
    setup(ref, MPI_COMM_SELF, 0, 1);
    setup(solver, MPI_COMM_WORLD, rank, ranks);
    double err = 0;
    auto check = [&] {
        compare(solver.Hs, ref.Hs, err);
        err = std::max(err, std::abs(solver.energy - ref.energy));
    };
    check();
    ref.cal_force(); ref.cal_stress();
    solver.cal_force(true); solver.cal_stress(true);
    for (int i = 0; i < 3; ++i) {
        for (int j : {0,1}) {
            compare(solver.dHs[i][j], ref.dHs[i][j], err);
            err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
        }
        for (int j = 0; j < 3; ++j) {
            compare(solver.dHRs[i][j], ref.dHRs[i][j], err);
            err = std::max(err, std::abs(solver.stress(i,j) - ref.stress(i,j)));
        }
    }
    // Contract the same screened dH with a different unscreened sparse
    // density, distributed independently of the inner density.
    const auto outer = field<T>(G, 19, 0, 1);
    const auto original = ref.post_2D.saves.at("Ds_");
    ref.post_2D.saves["Ds_"] = ref.post_2D.set_tensors_map2(outer);
    ref.cal_force();
    solver.cal_force(field<T>(G, 19, rank, ranks), true);
    for (int i = 0; i < 3; ++i) for (int j : {0,1}) {
        compare(solver.dHs[i][j], ref.dHs[i][j], err);
        err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
    }
    ref.post_2D.saves["Ds_"] = original;
    ref.cal_force();
    solver.cal_force();
    solver.cal_stress();
    for (int i = 0; i < 3; ++i) {
        for (int j : {0,1})
            err = std::max(err, std::abs(solver.force[i].at(j) - ref.force[i].at(j)));
        for (int j = 0; j < 3; ++j)
            err = std::max(err, std::abs(solver.stress(i,j) - ref.stress(i,j)));
    }
    for (int i : {6, 9, 10}) {
        double tol = i == 9 ? .35 : 0;
        ref.set_Ds_delta(field<T>(G, i, 0, 1), tol);
        solver.set_Ds_delta(field<T>(G, i, rank, ranks), tol);
        ref.cal_Hs();
        solver.cal_Hs();
        check();
    }
    // Repeating a calculation must not apply the same delta twice.
    solver.cal_Hs();
    check();
    solver.set_Ds(field<T>(G, 10, rank, ranks), 0);
    solver.cal_Hs();
    check();
    if (!rank) std::cout << "EXX H/energy/delta/force/stress scalar=" << sizeof(T)
                         << " ranks=" << ranks << " gpu=" << gpu << " error=" << err << std::endl;
    if (!(err < 1e-10)) throw std::runtime_error("EXX reference mismatch");
}

// For symmetric D and V the two equivalent density legs contribute equally
// to d<D,H>. LibRI's raw derivatives contain one leg (no physical EXX sign).
void finite_difference(int rank, bool gpu) {
    Basis b{{0,1},{1,1}};
    PeriodicEXX<> s(b,b);
    s.use_gpu(gpu);
    s.set_parallel(MPI_COMM_WORLD, positions, lattice, {1,1,1});
    Native<double> d;
    PeriodicEXX<>::Gradient dc, dv;
    PeriodicEXX<>::Strain dcr, dvr;
    auto set = [&](double displacement, double strain) {
        Native<double> c, v;
        if (!rank) for (int i : {0,1}) for (int j : {0,1}) {
            const auto jr = std::make_pair(j, Cell{});
            const auto put = [&](Native<double>& data, bool coefficient, double x) {
                RI::Tensor<double> t = coefficient ? RI::Tensor<double>({1,1,1}) : RI::Tensor<double>({1,1});
                t.ptr()[0] = x;
                data[i][jr] = std::move(t);
            };
            const double u = .12 + .21*i - .04*j, w = .16*(j-i);
            const double p = .2 - .07*i + .03*j, q = .08*(i+j+1);
            put(d, false, .3 + .11*(i+j));
            put(dc[0], true, i==j ? 0 : u);
            put(dv[0], false, w);
            put(dcr[0][1], true, p);
            put(dvr[0][1], false, q);
            put(c, true, .24 + .13*i - .16*j + displacement*(j-i)*u + strain*p);
            put(v, false, .33 + .09*(i+j) + displacement*(j-i)*w + strain*q);
        }
        s.set_Cs(c);
        s.set_Vs(v);
    };
    set(0,0);
    s.set_Ds(d);
    s.set_dCs(dc);
    s.set_dVs(dv);
    s.set_dCRs(dcr);
    s.set_dVRs(dvr);
    s.cal_force();
    s.cal_stress();
    const double f = s.force[0].at(0), g = s.stress(0,1);
    auto energy = [&](double x, double y) { set(x,y); s.cal_Hs(); return s.energy; };
    const double h = 1e-5;
    const double fx = (energy(h,0)-energy(-h,0))/(4*h);
    const double gy = (energy(0,h)-energy(0,-h))/(4*h);
    if (!rank) std::cout << "EXX finite differences force=" << f << "/" << fx
                         << " stress=" << g << "/" << gy << std::endl;
    if (!(std::abs(f-fx)<1e-9 && std::abs(f+s.force[0].at(1))<1e-9 && std::abs(g-gy)<1e-9))
        throw std::runtime_error("EXX finite difference mismatch");
}
} // namespace

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < MPI_THREAD_MULTIPLE) throw std::runtime_error("LibRI oracle requires MPI_THREAD_MULTIPLE");
        bool gpu = argc == 2 && std::string(argv[1]) == "--gpu";
        finite_difference(rank, gpu);
        verify<double>(rank, ranks, gpu);
        verify<std::complex<double>>(rank, ranks, gpu);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
