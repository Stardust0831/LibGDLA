// Distributed real-space atom-pair blocks. Only key directories are replicated.
#pragma once
#include <RI/global/Tensor.hpp>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <climits>
#include <complex>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gdla::contractions::periodic_detail {
using Cell = std::array<int, 3>;
using Key = std::array<int, 5>; // central atom, partner atom, three relative cell coordinates
using Basis = std::map<int, std::size_t>;
using Directory = std::map<Key, int>;
enum Field { C, W, G, X, H };
template<class T> using Native = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<T>>>;

inline Key key(int a, int b, Cell r) { return {a,b,r[0],r[1],r[2]}; }
inline Cell cell(const Key& k) { return {k[2],k[3],k[4]}; }
inline Cell displacement(Cell r, Cell plus, Cell minus, Cell period) {
    for (int d=0; d<3; ++d) {
        const std::int64_t n = period[d];
        auto t = (std::int64_t(r[d]) + plus[d] - minus[d] + n/2) % n;
        r[d] = static_cast<int>((t < 0 ? t+n : t) - n/2);
    }
    return r;
}
inline void require(MPI_Comm comm, bool valid, const char* message) {
    int ok = valid;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) throw std::invalid_argument(message);
}
// A local failure, such as a device allocation, must not leave peers waiting
// in a point-to-point exchange. Local work runs through run(). agree() before
// each exchange makes every rank throw together.
class Verdict {
public:
    explicit Verdict(MPI_Comm comm) : comm_(comm) {}
    template<class F> void run(F&& f) {
        if (error_) return;
        try { f(); } catch (...) { error_ = std::current_exception(); }
    }
    void agree() {
        int failed = error_ ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm_);
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        if (failed) throw std::runtime_error("Periodic contraction failed on another MPI rank");
    }
private:
    MPI_Comm comm_;
    std::exception_ptr error_;
};
template<class T> MPI_Datatype datatype() {
    static_assert(std::is_same_v<T,double> || std::is_same_v<T,std::complex<double>>);
    if constexpr (std::is_same_v<T,double>) return MPI_DOUBLE;
    else return MPI_CXX_DOUBLE_COMPLEX;
}
inline RI::Shape_Vector shape(Field f, const Key& k, const Basis& ao, const Basis& aux) {
    if (f == C || f == X) return {aux.at(k[0]), ao.at(k[0]), ao.at(k[1])};
    if (f == H) return {ao.at(k[0]), aux.at(k[1]), ao.at(k[1])};
    if (f == W) return {aux.at(k[0]), aux.at(k[1])};
    return {ao.at(k[0]), ao.at(k[1])};
}
// Each individual tile and each flattened BLAS dimension must fit an MPI/BLAS int.
inline int count(const RI::Shape_Vector& s) {
    int n = 1;
    for (size_t i=0; i<s.size(); ++i) {
        if (!s[i] || s[i] > std::size_t(INT_MAX/n)) throw std::length_error("Periodic GW tile too large");
        n *= int(s[i]);
    }
    return n;
}
template<class Range, class Weight>
Directory place(const Range& keys, int ranks, Weight weight) {
    using Load = std::pair<std::uint64_t,int>;
    std::vector<std::pair<std::size_t, Key>> order;
    for (const auto& k : keys) order.emplace_back(weight(k),k);
    std::sort(order.begin(),order.end(),[](const auto& a,const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::priority_queue<Load,std::vector<Load>,std::greater<Load>> next;
    for (int r=0; r<ranks; ++r) next.emplace(0,r);
    Directory owners;
    for (const auto& [bytes,k] : order) {
        const auto [load,r] = next.top();
        next.pop();
        owners.emplace(k,r);
        next.emplace(load+bytes,r);
    }
    return owners;
}
// Exchange keys only. Chunk broadcasts to avoid a global MPI int displacement limit.
template<class Visit>
void visit_keys(MPI_Comm comm, int rank, int ranks, const std::vector<Key>& local, Visit visit) {
    for (int root=0; root<ranks; ++root) {
        unsigned long long n = rank == root ? local.size() : 0;
        MPI_Bcast(&n,1,MPI_UNSIGNED_LONG_LONG,root,comm);
        std::array<Key,256> page;
        for (unsigned long long i=0; i<n; i+=page.size()) {
            auto len = std::min<unsigned long long>(n-i,page.size());
            if (rank==root) std::copy_n(local.begin()+i,len,page.begin());
            MPI_Bcast(page[0].data(),int(5*len),MPI_INT,root,comm);
            for (size_t j=0; j<len; ++j) visit(page[j],root);
        }
    }
}
template<class T>
struct Store {
    Directory owner;
    std::map<Key,RI::Tensor<T>> local;
};

template<class T>
Store<T> distribute(MPI_Comm comm,int rank,int ranks,Cell period,const Basis& ao,const Basis& aux,
                    Field f,const Native<T>& input,double threshold) {
    using Tile = RI::Tensor<T>;
    std::map<Key,std::vector<const Tile*>> aliases;
    bool valid = true;
    for (const auto& [a,row] : input) for (const auto& [br,t] : row) {
        if (t.empty()) continue;
        auto k = key(a,br.first,displacement(br.second,{},{},period));
        if (!ao.count(a) || !ao.count(br.first)) { valid=false; continue; }
        auto expected = shape(f,k,ao,aux);
        if (!std::equal(t.shape.begin(),t.shape.end(),expected.begin(),expected.end())) valid=false;
        else aliases[k].push_back(&t);
    }
    require(comm,valid,"Invalid periodic GW input atom or shape");
    std::vector<Key> keys;
    for (const auto& it : aliases) keys.push_back(it.first);
    std::map<Key,std::vector<int>> senders;
    visit_keys(comm,rank,ranks,keys,[&](auto k,int r){ senders[k].push_back(r); });
    keys.clear();
    for (const auto& it : senders) keys.push_back(it.first);
    auto weight = [&](const Key& k){return sizeof(T)*std::size_t(count(shape(f,k,ao,aux)));};
    auto first = place(keys,ranks,weight);
    std::map<Key,Tile> combined;
    for (const auto& [k,contributors] : senders) {
        int owner = first.at(k);
        if (rank!=owner && !aliases.count(k)) continue;
        auto dims = shape(f,k,ao,aux);
        int n = count(dims);
        Tile sum;
        if (rank==owner) sum = Tile(dims);
        for (int r : contributors) {
            if (rank==r) {
                const auto& parts = aliases.at(k);
                if (rank==owner) {
                    for (auto part : parts) sum += *part;
                } else if (parts.size()==1) {
                    MPI_Send(parts.front()->ptr(),n,datatype<T>(),owner,0,comm);
                } else {
                    Tile partial(dims);
                    for (auto part : parts) partial += *part;
                    MPI_Send(partial.ptr(),n,datatype<T>(),owner,0,comm);
                }
            } else if (rank==owner) {
                Tile partial(dims);
                MPI_Recv(partial.ptr(),n,datatype<T>(),r,0,comm,MPI_STATUS_IGNORE);
                sum += partial;
            }
        }
        if (rank==owner && sum.norm(std::numeric_limits<double>::max()) > threshold)
            combined.emplace(k,std::move(sum));
    }
    keys.clear();
    for (const auto& it : combined) keys.push_back(it.first);
    std::vector<Key> retained;
    visit_keys(comm,rank,ranks,keys,[&](auto k,int){retained.push_back(k);});
    Store<T> result;
    result.owner = place(retained,ranks,weight);
    for (const auto& [k,to] : result.owner) {
        int from = first.at(k);
        if (rank!=from && rank!=to) continue;
        if (from==to) {
            result.local.insert(combined.extract(k));
        } else if (rank==from) {
            auto node = combined.extract(k);
            MPI_Send(node.mapped().ptr(),count(node.mapped().shape),datatype<T>(),to,0,comm);
        } else {
            Tile tile(shape(f,k,ao,aux));
            MPI_Recv(tile.ptr(),count(tile.shape),datatype<T>(),from,0,comm,MPI_STATUS_IGNORE);
            result.local.emplace(k,std::move(tile));
        }
    }
    return result;
}
} // namespace gdla::contractions::periodic_detail
