#include "bpe/tokenizer/bpe_tokenizer.hpp"
#include "bpe/utils/byte_encoder.hpp"
#include "bpe/utils/thread_pool.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <climits>
#include <sstream>
#include <queue>
#include <memory>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <thread>
#include <unordered_map>
#include <vector>
#include <stdexcept>

namespace bpe {
namespace tokenizer {

// Thread-local cache for BPE chunks
static thread_local std::unordered_map<std::string, std::vector<int>> g_chunk_cache;

void BpeTokenizer::load_vocab(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Could not open vocab file: " + path);
    
    // Very simple JSON-like parser for the specific format used (key: int)
    // In a real production system, use a proper JSON library like nlohmann/json
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line.find('{') != std::string::npos || line.find('}') != std::string::npos) continue;
        
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        
        std::string key = line.substr(0, colon);
        // Remove quotes and whitespace
        key.erase(std::remove(key.begin(), key.end(), '\"'), key.end());
        key.erase(std::remove(key.begin(), key.end(), ' '), key.end());
        key.erase(std::remove(key.begin(), key.end(), ','), key.end());

        std::string val_s = line.substr(colon + 1);
        val_s.erase(std::remove(val_s.begin(), val_s.end(), ' '), val_s.end());
        val_s.erase(std::remove(val_s.begin(), val_s.end(), ','), val_s.end());
        
        if (key.empty() || val_s.empty()) continue;

        try {
            int val = std::stoi(val_s);
            vocab[key] = val;
            inv_vocab[val] = key;
        } catch (const std::exception& e) {
            std::cerr << "[Tokenizer] Skipping malformed vocab line: " << line << " (" << e.what() << ")" << std::endl;
        }
    }
}

void BpeTokenizer::load_merges(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Could not open merges file: " + path);
    
    std::string line;
    int rank = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        merge_ranks[line] = rank++;
    }
}

#include "bpe/infrastructure/metrics.hpp"
#include <chrono>

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::string> chunks = simple_split_text(text);
    std::vector<int> result;
    for (const auto& chunk : chunks) {
        std::vector<int> ids = encode_chunk_cached(chunk);
        result.insert(result.end(), ids.begin(), ids.end());
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    infrastructure::MetricsRegistry::instance().record_encode(
        result.size(), 
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
    );
    
    return result;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string result;
    for (int id : ids) {
        auto it = inv_vocab.find(id);
        if (it != inv_vocab.end()) {
            result += it->second;
        }
    }
    // Mapping back from unicode private use areas to bytes if necessary
    // (GPT-2 byte-level BPE specific)
    // For now, simple concatenation as the symbols themselves are strings
    return result; 
}

std::vector<std::vector<int>> BpeTokenizer::encode_batch(const std::vector<std::string>& texts, int num_threads) const {
    if (texts.empty()) return {};
    if (num_threads <= 0) num_threads = std::thread::hardware_concurrency();

    std::vector<std::vector<int>> results(texts.size());
    utils::ThreadPool pool(num_threads);

    for (size_t i = 0; i < texts.size(); ++i) {
        pool.enqueue([this, &texts, &results, i]() {
            results[i] = this->encode(texts[i]);
        });
    }
    pool.wait_for_all();
    return results;
}

std::vector<int> BpeTokenizer::encode_chunk(const std::string& chunk) const {
    std::vector<int> bytes = utils::text_to_bytes(chunk);
    std::vector<std::string> symbols = utils::bytes_to_symbols(bytes);
    std::vector<std::string> merged = apply_bpe(symbols);
    
    std::vector<int> ids;
    for (const auto& s : merged) {
        auto it = vocab.find(s);
        if (it != vocab.end()) ids.push_back(it->second);
    }
    return ids;
}

std::vector<int> BpeTokenizer::encode_chunk_cached(const std::string& chunk) const {
    auto it = g_chunk_cache.find(chunk);
    if (it != g_chunk_cache.end()) {
        cache_hits.fetch_add(1, std::memory_order_relaxed);
        return it->second;
    }
    cache_misses.fetch_add(1, std::memory_order_relaxed);
    std::vector<int> ids = encode_chunk(chunk);
    g_chunk_cache[chunk] = ids;
    return ids;
}

std::vector<std::string> BpeTokenizer::simple_split_text(const std::string& text) const {
    std::vector<std::string> result;
    const char* pattern = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    
    int err_num;
    PCRE2_SIZE err_off;
    pcre2_code* re = pcre2_compile((PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &err_num, &err_off, NULL);
    if (!re) return {text};

    pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(re, NULL);
    PCRE2_SIZE offset = 0;
    PCRE2_SIZE len = text.size();

    while (offset < len) {
        int rc = pcre2_match(re, (PCRE2_SPTR)text.c_str(), len, offset, 0, match_data, NULL);
        if (rc < 0) break;
        PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
        result.push_back(text.substr(ovector[0], ovector[1] - ovector[0]));
        offset = ovector[1];
    }

    pcre2_match_data_free(match_data);
    pcre2_code_free(re);
    return result;
}

struct SymbolNode {
    std::string text;
    SymbolNode *prev, *next;
    int id; // For stable tie-breaking
    bool deleted = false;
};

std::vector<std::string> BpeTokenizer::apply_bpe(const std::vector<std::string>& symbols) const {
    if (symbols.size() <= 1) return symbols;

    // 1. Initialize Doubly Linked List
    std::vector<std::unique_ptr<SymbolNode>> nodes;
    int next_id = 0;
    for (const auto& s : symbols) {
        auto node = std::make_unique<SymbolNode>();
        node->text = s;
        node->id = next_id++;
        nodes.push_back(std::move(node));
    }

    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i]->prev = (i > 0) ? nodes[i-1].get() : nullptr;
        nodes[i]->next = (i < nodes.size() - 1) ? nodes[i+1].get() : nullptr;
    }

    // 2. Priority Queue for Merges (Deterministic Tie-breaking)
    struct MergePair {
        int rank;
        int left_id; // Stable tie-breaker
        SymbolNode* left;

        bool operator>(const MergePair& other) const {
            if (rank != other.rank) return rank > other.rank;
            return left_id > other.left_id;
        }
    };
    std::priority_queue<MergePair, std::vector<MergePair>, std::greater<MergePair>> pq;

    auto add_pair = [this, &pq](SymbolNode* a, SymbolNode* b) {
        if (!a || !b) return;
        std::string pair_key = a->text + " " + b->text;
        auto it = merge_ranks.find(pair_key);
        if (it != merge_ranks.end()) {
            pq.push({it->second, a->id, a});
        }
    };

    for (size_t i = 0; i < nodes.size() - 1; ++i) {
        add_pair(nodes[i].get(), nodes[i+1].get());
    }

    // 3. Iterative Merge
    while (!pq.empty()) {
        auto best = pq.top();
        pq.pop();

        SymbolNode* left = best.second;
        if (left->deleted || !left->next || left->next->deleted) continue;

        // Verify the rank hasn't changed (though in BPE it's static)
        std::string current_pair = left->text + " " + left->next->text;
        auto it = merge_ranks.find(current_pair);
        if (it == merge_ranks.end() || it->second != best.first) continue;

        // Perform Merge
        SymbolNode* right = left->next;
        left->text = left->text + right->text;
        left->next = right->next;
        if (right->next) right->next->prev = left;
        right->deleted = true;

        // Check new pairs created by the merge
        add_pair(left->prev, left);
        add_pair(left, left->next);
    }

    // 4. Collect results
    std::vector<std::string> result;
    SymbolNode* curr = nodes[0].get();
    while (curr) {
        if (!curr->deleted) result.push_back(curr->text);
        curr = curr->next;
    }
    return result;
}

long long BpeTokenizer::get_cache_hits() const { return cache_hits.load(); }
long long BpeTokenizer::get_cache_misses() const { return cache_misses.load(); }
void BpeTokenizer::reset_cache_stats() { cache_hits = 0; cache_misses = 0; }

} // namespace tokenizer
} // namespace bpe
