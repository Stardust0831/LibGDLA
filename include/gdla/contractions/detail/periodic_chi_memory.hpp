// Byte ledger for the periodic chi0 buffers. It counts the bytes each buffer
// class holds, their high-water marks and a timeline of phase marks, so a run
// can report peaks that a sampled node monitor misses. Counting is always on
// and costs one relaxed atomic update per allocation; reports are printed only
// when LIBGDLA_CHI0_MEMORY is set.
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <mutex>
#include <string>
#include <vector>

namespace gdla::contractions::periodic_detail {
enum class ChiBuffer : int {
    CFetch,      // C tiles fetched from their owners before packing
    CLeft,       // packed C, (aux, ao, partner AO) layout
    CRight,      // packed C, (aux, partner AO, ao) layout
    G,           // fetched G tiles
    XRound,      // host X round buffer
    Y,           // host Y tiles (crossed right half)
    Output,      // chi0 output tiles held by the solver during the call
    Scratch,     // per-thread host GEMM scratch
    DeviceC,     // device copies of C
    DeviceX,     // device X arenas or rounds
    DeviceY,     // device Y arenas
    DeviceOut,   // device output arena
    DeviceScratch,
    Count
};
// Wall-time phases summed on each rank over one call.
enum class ChiPhase : int { Pack, XProduce, XExchange, YBuild, Close, Count };
inline const char* name(ChiPhase p) {
    static const char* names[]={"pack_c","x_produce","x_exchange","y_build","close"};
    return names[int(p)];
}
inline const char* name(ChiBuffer b) {
    static const char* names[]={"c_fetch","c_left","c_right","g","x_round","y","output",
                                "thread_scratch","dev_c","dev_x","dev_y","dev_out","dev_scratch"};
    return names[int(b)];
}

class ChiMemoryLedger {
public:
    static constexpr int n=int(ChiBuffer::Count);
    struct Mark { std::string label; double seconds; long long host,device,host_peak,device_peak; };
    static ChiMemoryLedger& instance() { static ChiMemoryLedger ledger; return ledger; }
    void add(ChiBuffer b,long long bytes) {
        if (!bytes) return;
        const int i=int(b);
        raise(peak_[i],current_[i].fetch_add(bytes,std::memory_order_relaxed)+bytes);
        auto& total=device(b) ? device_ : host_;
        auto& peak=device(b) ? device_peak_ : host_peak_;
        raise(peak,total.fetch_add(bytes,std::memory_order_relaxed)+bytes);
    }
    void sub(ChiBuffer b,long long bytes) {
        if (!bytes) return;
        current_[int(b)].fetch_sub(bytes,std::memory_order_relaxed);
        (device(b) ? device_ : host_).fetch_sub(bytes,std::memory_order_relaxed);
    }
    // Restart the high-water marks from the bytes held now.
    void reset_peaks() {
        for (int i=0;i<n;++i) peak_[i].store(current_[i].load());
        host_peak_.store(host_.load()); device_peak_.store(device_.load());
        std::lock_guard<std::mutex> lock(mutex_);
        marks_.clear();
        seconds_.fill(0.0);
        start_=std::chrono::steady_clock::now();
    }
    void mark(const char* label) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start_).count();
        marks_.push_back({label,t,host_.load(),device_.load(),host_peak_.load(),device_peak_.load()});
    }
    void time(ChiPhase p,double seconds) {
        std::lock_guard<std::mutex> lock(mutex_);
        seconds_[int(p)]+=seconds;
    }
    static bool enabled() {
        static const bool on=std::getenv("LIBGDLA_CHI0_MEMORY")!=nullptr;
        return on;
    }
    // Collective over comm. Rank 0 prints per-class maxima over ranks, and
    // the mark timeline of the rank with the largest host peak.
    void report(MPI_Comm comm,const char* label) {
        if (!enabled()) return;
        int rank=0,ranks=1;
        MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&ranks);
        std::array<long long,n+2> mine{},high{},low{};
        for (int i=0;i<n;++i) mine[i]=peak_[i].load();
        mine[n]=host_peak_.load(); mine[n+1]=device_peak_.load();
        MPI_Allreduce(mine.data(),high.data(),n+2,MPI_LONG_LONG,MPI_MAX,comm);
        MPI_Allreduce(mine.data(),low.data(),n+2,MPI_LONG_LONG,MPI_MIN,comm);
        struct { long v; int r; } top{long(mine[n]),rank},who{};
        MPI_Allreduce(&top,&who,1,MPI_LONG_INT,MPI_MAXLOC,comm);
        const double gib=1024.0*1024.0*1024.0;
        if (!rank) {
            std::fprintf(stderr,"CHI0_MEMORY %s ranks=%d host_peak_gib max=%.3f min=%.3f device_peak_gib max=%.3f min=%.3f\n",
                         label,ranks,high[n]/gib,low[n]/gib,high[n+1]/gib,low[n+1]/gib);
            for (int i=0;i<n;++i) if (high[i])
                std::fprintf(stderr,"CHI0_MEMORY %s class=%s peak_gib max=%.3f min=%.3f\n",
                             label,name(ChiBuffer(i)),high[i]/gib,low[i]/gib);
        }
        constexpr int phases=int(ChiPhase::Count);
        std::array<double,phases> spent{},most{},least{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            spent=seconds_;
        }
        MPI_Allreduce(spent.data(),most.data(),phases,MPI_DOUBLE,MPI_MAX,comm);
        MPI_Allreduce(spent.data(),least.data(),phases,MPI_DOUBLE,MPI_MIN,comm);
        if (!rank) for (int i=0;i<phases;++i) if (most[i]>0)
            std::fprintf(stderr,"CHI0_MEMORY %s phase=%s seconds max=%.3f min=%.3f\n",
                         label,name(ChiPhase(i)),most[i],least[i]);
        // Send the timeline of the rank with the largest host peak to rank 0.
        std::string text;
        if (rank==who.r) {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& m:marks_) {
                char line[256];
                std::snprintf(line,sizeof line,"CHI0_MEMORY %s rank=%d t=%.3f mark=%s host_gib=%.3f host_peak_gib=%.3f dev_gib=%.3f dev_peak_gib=%.3f\n",
                              label,rank,m.seconds,m.label.c_str(),m.host/gib,m.host_peak/gib,m.device/gib,m.device_peak/gib);
                text+=line;
            }
        }
        int len=int(text.size());
        MPI_Bcast(&len,1,MPI_INT,who.r,comm);
        text.resize(std::size_t(len));
        MPI_Bcast(text.data(),len,MPI_CHAR,who.r,comm);
        if (!rank) std::fputs(text.c_str(),stderr);
        std::fflush(stderr);
    }
private:
    static bool device(ChiBuffer b) { return int(b)>=int(ChiBuffer::DeviceC); }
    static void raise(std::atomic<long long>& peak,long long value) {
        auto seen=peak.load(std::memory_order_relaxed);
        while (value>seen && !peak.compare_exchange_weak(seen,value,std::memory_order_relaxed)) {}
    }
    std::array<std::atomic<long long>,n> current_{},peak_{};
    std::atomic<long long> host_{0},device_{0},host_peak_{0},device_peak_{0};
    std::mutex mutex_;
    std::vector<Mark> marks_;
    std::array<double,int(ChiPhase::Count)> seconds_{};
    std::chrono::steady_clock::time_point start_=std::chrono::steady_clock::now();
};

// Charges the ledger for the lifetime of a buffer. set() moves the charge to a
// new size, so a growable buffer can follow its capacity.
class ChiCharge {
public:
    ChiCharge()=default;
    ChiCharge(ChiBuffer b,std::size_t bytes) : buffer_(b),bytes_((long long)bytes) {
        ChiMemoryLedger::instance().add(buffer_,bytes_);
    }
    ChiCharge(const ChiCharge&)=delete;
    ChiCharge& operator=(const ChiCharge&)=delete;
    ChiCharge(ChiCharge&& o) noexcept : buffer_(o.buffer_),bytes_(o.bytes_) { o.bytes_=0; }
    ChiCharge& operator=(ChiCharge&& o) noexcept {
        if (this!=&o) { release(); buffer_=o.buffer_; bytes_=o.bytes_; o.bytes_=0; }
        return *this;
    }
    ~ChiCharge() { release(); }
    // Resizes the charge in place: release first, so a buffer that grows
    // is never counted twice.
    void set(ChiBuffer b,std::size_t bytes) {
        auto& ledger=ChiMemoryLedger::instance();
        ledger.sub(buffer_,bytes_);
        ledger.add(b,(long long)bytes);
        buffer_=b; bytes_=(long long)bytes;
    }
    void set(std::size_t bytes) { set(buffer_,bytes); }
    void release() { ChiMemoryLedger::instance().sub(buffer_,bytes_); bytes_=0; }
private:
    ChiBuffer buffer_=ChiBuffer::Scratch;
    long long bytes_=0;
};

// Adds the wall time of its scope to a phase.
class ChiTimer {
public:
    explicit ChiTimer(ChiPhase p) : phase_(p),start_(std::chrono::steady_clock::now()) {}
    ChiTimer(const ChiTimer&)=delete;
    ChiTimer& operator=(const ChiTimer&)=delete;
    ~ChiTimer() {
        ChiMemoryLedger::instance().time(phase_,
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start_).count());
    }
private:
    ChiPhase phase_;
    std::chrono::steady_clock::time_point start_;
};

template<class Map> std::size_t tile_bytes(const Map& tiles) {
    std::size_t bytes=0;
    for (const auto& kv:tiles) {
        std::size_t n=1;
        for (auto d:kv.second.shape) n*=d;
        bytes+=n*sizeof(*kv.second.ptr());
    }
    return bytes;
}
} // namespace gdla::contractions::periodic_detail
