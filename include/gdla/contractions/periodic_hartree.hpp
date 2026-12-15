#pragma once
#include "detail/periodic_fourier.hpp"

namespace gdla::contractions {

// C is uniquely distributed. Density (including k weights), V(q=0) and
// returned AO matrices are replicated, in atom order and row-major storage.
// The caller supplies the mesh origin phase in C for a shifted mesh.
class PeriodicHartree {
    using Mesh = periodic_detail::FourierMesh;
    using Z = Mesh::Z;
public:
    using Tile = Mesh::Tile;
    using Point = Mesh::Point;
    using Blocks = Mesh::Blocks;
    using Basis = periodic_detail::Basis;

    static std::vector<Tile> compute(MPI_Comm comm, const Basis& ao, const Basis& aux,
        const std::vector<Point>& k, const Blocks& cs, const Tile& metric,
        const std::vector<Tile>& density, bool gpu=false) {
        using namespace periodic_detail;
        Mesh mesh(comm,ao,aux,k,gpu);
        mesh.validate(cs,C);
        Verdict v(comm);
        Tile charge, potential;
        const std::size_t n=mesh.nao, m=mesh.naux;
        v.run([&] {
            if (density.size()!=k.size() || !has_valid_shape_and_storage(metric,{m,m}))
                throw std::invalid_argument("Invalid Hartree density count or metric");
            for (const auto& d : density)
                if (!has_valid_shape_and_storage(d,{n,n}))
                    throw std::invalid_argument("Invalid Hartree AO density");
            charge = Tile({m});
            potential = Tile({m});
            // Sum over k before multiplying by C. Two columns encode both
            // endpoints, without forming a replicated C(k) or assuming real C.
            std::vector<Z> pair, rho;
            for (const auto& [i,row] : cs) for (const auto& [jr,c] : row) {
                const auto [j,r] = jr;
                const int p=ao.at(i), q=ao.at(j), b=aux.at(i);
                pair.assign(2ull*p*q,Z{});
                rho.resize(2ull*b);
                for (std::size_t l=0; l<k.size(); ++l) {
                    const Z phase = Mesh::phase(k[l],r);
                    for (int s=0; s<p; ++s) for (int t=0; t<q; ++t) {
                        const int x=mesh.a.at(i)+s, y=mesh.a.at(j)+t;
                        auto* z = pair.data()+2ull*(s*q+t);
                        z[0] += phase*density[l](y,x);
                        z[1] += phase*std::conj(density[l](x,y));
                    }
                }
                mesh.product(false,false,b,2,p*q,c.ptr(),pair.data(),rho.data());
                for (int mu=0; mu<b; ++mu)
                    charge.ptr()[mesh.u.at(i)+mu] += rho[2*mu]+std::conj(rho[2*mu+1]);
            }
        });
        v.agree();
        mesh.sum(charge);
        std::vector<Tile> out;
        v.run([&] {
            mesh.product(false,false,m,1,m,metric.ptr(),charge.ptr(),potential.ptr());
            for (std::size_t l=0; l<k.size(); ++l) out.emplace_back(RI::Shape_Vector{n,n});
            std::vector<Z> fields, pair;
            for (const auto& [i,row] : cs) {
                const int b=aux.at(i), p=ao.at(i);
                fields.resize(2ull*b);
                for (int mu=0; mu<b; ++mu) {
                    fields[2*mu] = potential.ptr()[mesh.u.at(i)+mu];
                    fields[2*mu+1] = std::conj(fields[2*mu]);
                }
                for (const auto& [jr,c] : row) {
                    const auto [j,r] = jr;
                    const int q=ao.at(j);
                    pair.resize(2ull*p*q);
                    mesh.product(true,false,p*q,2,b,c.ptr(),fields.data(),pair.data());
                    for (std::size_t l=0; l<k.size(); ++l) {
                        const Z phase = Mesh::phase(k[l],r);
                        for (int s=0; s<p; ++s) for (int t=0; t<q; ++t) {
                            const int x=mesh.a.at(i)+s, y=mesh.a.at(j)+t;
                            const auto* z = pair.data()+2ull*(s*q+t);
                            out[l](x,y) += phase*z[0];
                            out[l](y,x) += std::conj(phase*z[1]);
                        }
                    }
                }
            }
        });
        v.agree();
        for (auto& h : out) mesh.sum(h);
        return out;
    }
};
} // namespace gdla::contractions
