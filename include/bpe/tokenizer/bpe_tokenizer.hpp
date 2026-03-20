#pragma once

#include "bpe/core/itokenizer.hpp"
#include <unordered_map>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>

namespace bpe {
namespace tokenizer {

class BpeTokenizer : public core::ITokenizer {
public:
    BpeTokenizer() = default;
    ~BpeTokenizer() override = default;

    // Loaders
    void load_vocab(const std::string& path);
    void load_merges(const std::string& path);

    // ITokenizer implementation
    std::vector<int> encode(const std::string& text) const override;
    std::string decode(const std::vector<int>& ids) const override;
    std::vector<std::vector<int>> encode_batch(const std::vector<std::string>& texts, int num_threads = -1) const override;

    // Cache statistics
    long long get_cache_hits() const;
    long long get_cache_misses() const;
    void reset_cache_stats();

private:
    std::vector<int> encode_chunk(const std::string& chunk) const;
    std::vector<int> encode_chunk_cached(const std::string& chunk) const;
    
    std::vector<std::string> simple_split_text(const std::string& text) const;
    std::vector<std::string> apply_bpe(const std::vector<std::string>& symbols) const;

    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> inv_vocab;
    std::unordered_map<std::string, int> merge_ranks;

    mutable std::atomic<long long> cache_hits{0};
    mutable std::atomic<long long> cache_misses{0};
};

} // namespace tokenizer
} // namespace bpe
