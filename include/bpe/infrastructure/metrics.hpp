#pragma once
#include <atomic>
#include <chrono>
#include <algorithm>

namespace bpe {
namespace infrastructure {

class MetricsRegistry {
public:
    static MetricsRegistry& instance() {
        static MetricsRegistry reg;
        return reg;
    }

    void record_encode(size_t tokens, long long ns) {
        total_tokens += tokens;
        total_encode_ns += ns;
        encode_count++;
    }

    void record_cache_hit() { cache_hits++; }
    void record_cache_miss() { cache_misses++; }

    struct Snapshot {
        long long total_tokens;
        double avg_ms_per_doc;
        double throughput_tps;
        double cache_hit_rate;
    };

    Snapshot get_snapshot() const {
        Snapshot s;
        s.total_tokens = total_tokens.load();
        long long count = encode_count.load();
        long long total_ns = total_encode_ns.load();
        s.avg_ms_per_doc = count > 0 ? (static_cast<double>(total_ns) / 1e6) / count : 0;
        s.throughput_tps = total_ns > 0 ? (static_cast<double>(s.total_tokens) * 1e9) / total_ns : 0;
        
        long long hits = cache_hits.load();
        long long misses = cache_misses.load();
        long long total_attempts = hits + misses;
        s.cache_hit_rate = total_attempts > 0 ? static_cast<double>(hits) / total_attempts : 0;
        return s;
    }

private:
    MetricsRegistry() = default;
    std::atomic<long long> total_tokens{0};
    std::atomic<long long> total_encode_ns{0};
    std::atomic<long long> encode_count{0};
    std::atomic<long long> cache_hits{0};
    std::atomic<long long> cache_misses{0};
};

} // namespace infrastructure
} // namespace bpe
