#include "bpe/trainer/streaming_trainer.hpp"
#include "bpe/utils/byte_encoder.hpp"
#include "bpe/utils/thread_pool.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <map>
#include <mutex>
#include <functional>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

namespace bpe {
namespace trainer {

void StreamingBpeTrainer::train(const std::filesystem::path& input_path, int vocab_size) {
    std::cout << "[Trainer] Starting Parallel BPE Training..." << std::endl;
    
    // 1. Parallel word frequency counting (Streaming)
    std::unordered_map<std::string, int> word_counts = count_words_parallel(input_path);
    std::cout << "[Trainer] Unique words found: " << word_counts.size() << std::endl;

    // 2. Initialize words represented as sequences of symbols
    std::unordered_map<std::string, std::vector<std::string>> word_to_symbols;
    std::vector<std::string> words;
    for (const auto& [word, count] : word_counts) {
        std::vector<int> bytes = utils::text_to_bytes(word);
        word_to_symbols[word] = utils::bytes_to_symbols(bytes);
        words.push_back(word);
    }

    int current_vocab_size = 256;
    merges.clear();
    int num_threads = std::thread::hardware_concurrency();
    utils::ThreadPool pool(num_threads);

    // 3. Iterative Merging
    while (current_vocab_size < vocab_size) {
        std::unordered_map<std::pair<std::string, std::string>, int, PairHash> pair_counts;
        std::mutex pair_mutex;

        // Parallel Pair Counting
        size_t actual_chunk = (words.size() + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            pool.enqueue([&, t, actual_chunk]() {
                size_t start = t * actual_chunk;
                size_t end = std::min(start + actual_chunk, words.size());
                std::unordered_map<std::pair<std::string, std::string>, int, PairHash> local_pairs;

                for (size_t i = start; i < end; ++i) {
                    const std::string& word = words[i];
                    int count = word_counts.at(word);
                    const auto& symbols = word_to_symbols.at(word);
                    for (size_t j = 0; j < symbols.size() - 1; ++j) {
                        local_pairs[{symbols[j], symbols[j+1]}] += count;
                    }
                }

                std::lock_guard<std::mutex> lock(pair_mutex);
                for (auto const& [p, c] : local_pairs) pair_counts[p] += c;
            });
        }
        pool.wait_for_all();

        // Find the best pair (most frequent)
        int best_freq = 0;
        std::pair<std::string, std::string> best_pair;
        for (const auto& [pair, freq] : pair_counts) {
            if (freq > best_freq) {
                best_freq = freq;
                best_pair = pair;
            } else if (freq == best_freq) {
                if (pair.first + pair.second < best_pair.first + best_pair.second) {
                    best_pair = pair;
                }
            }
        }

        if (best_freq == 0) break;

        std::string merge_str = best_pair.first + " " + best_pair.second;
        merges.push_back(merge_str);
        current_vocab_size++;

        if (current_vocab_size % 100 == 0) {
            std::cout << "[Trainer] Vocab Size: " << current_vocab_size << " | Latest Merge: " << merge_str << " (freq: " << best_freq << ")" << std::endl;
        }

        // Parallelize merge application across all words
        std::string merged_symbol = best_pair.first + best_pair.second;
        for (int t = 0; t < num_threads; ++t) {
            pool.enqueue([&, t, actual_chunk, merged_symbol, best_pair]() {
                size_t start = t * actual_chunk;
                size_t end = std::min(start + actual_chunk, words.size());
                for (size_t i = start; i < end; ++i) {
                    auto& symbols = word_to_symbols[words[i]];
                    std::vector<std::string> next_syms;
                    for (size_t j = 0; j < symbols.size(); ++j) {
                        if (j < symbols.size() - 1 && symbols[j] == best_pair.first && symbols[j+1] == best_pair.second) {
                            next_syms.push_back(merged_symbol);
                            j++;
                        } else {
                            next_syms.push_back(symbols[j]);
                        }
                    }
                    symbols = std::move(next_syms);
                }
            });
        }
        pool.wait_for_all();
    }
    std::cout << "[Trainer] Training complete. Final Vocab Size: " << current_vocab_size << std::endl;
}

std::unordered_map<std::string, int> StreamingBpeTrainer::count_words_in_text(const std::string& text) {
    std::unordered_map<std::string, int> local_counts;
    const char* pattern = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    int err_num;
    PCRE2_SIZE err_off;
    pcre2_code* re = pcre2_compile((PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &err_num, &err_off, NULL);
    if (!re) return {};

    pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(re, NULL);
    PCRE2_SIZE offset = 0;
    PCRE2_SIZE len = text.size();
    while (offset < len) {
        int rc = pcre2_match(re, (PCRE2_SPTR)text.c_str(), len, offset, 0, match_data, NULL);
        if (rc < 0) break;
        PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
        local_counts[text.substr(ovector[0], ovector[1] - ovector[0])]++;
        offset = ovector[1];
    }
    pcre2_match_data_free(match_data);
    pcre2_code_free(re);
    return local_counts;
}

std::unordered_map<std::string, int> StreamingBpeTrainer::count_words_parallel(const std::filesystem::path& path) {
    const size_t NUM_SHARDS = 64;
    std::vector<std::unordered_map<std::string, int>> sharded_counts(NUM_SHARDS);
    std::vector<std::unique_ptr<std::mutex>> shard_mutexes;
    for (size_t i = 0; i < NUM_SHARDS; ++i) shard_mutexes.push_back(std::make_unique<std::mutex>());

    std::ifstream f(path);
    if (!f.is_open()) return {};

    const char* pattern = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    int err_num;
    PCRE2_SIZE err_off;
    pcre2_code* re = pcre2_compile((PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &err_num, &err_off, NULL);
    
    int num_threads = std::thread::hardware_concurrency();
    utils::ThreadPool pool(num_threads);
    std::vector<std::string> chunk;
    const size_t CHUNK_SIZE = 5000;
    std::hash<std::string> hasher;

    auto process_chunk = [re, &sharded_counts, &shard_mutexes, &hasher, NUM_SHARDS](std::vector<std::string> lines) {
        std::unordered_map<std::string, int> local_counts;
        pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(re, NULL);
        for (const auto& line : lines) {
            PCRE2_SIZE offset = 0;
            PCRE2_SIZE len = line.size();
            while (offset < len) {
                int rc = pcre2_match(re, (PCRE2_SPTR)line.c_str(), len, offset, 0, match_data, NULL);
                if (rc < 0) break;
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                local_counts[line.substr(ovector[0], ovector[1] - ovector[0])]++;
                offset = ovector[1];
            }
        }
        pcre2_match_data_free(match_data);
        
        for (auto const& [word, count] : local_counts) {
            size_t shard = hasher(word) % NUM_SHARDS;
            std::lock_guard<std::mutex> lock(*shard_mutexes[shard]);
            sharded_counts[shard][word] += count;
        }
    };

    std::string line;
    while (std::getline(f, line)) {
        chunk.push_back(std::move(line));
        if (chunk.size() >= CHUNK_SIZE) {
            pool.enqueue(std::bind(process_chunk, std::move(chunk)));
            chunk.clear();
        }
    }
    if (!chunk.empty()) pool.enqueue(std::bind(process_chunk, std::move(chunk)));
    
    pool.wait_for_all();
    pcre2_code_free(re);

    // Merge shards into final map
    std::unordered_map<std::string, int> global_counts;
    for (auto& shard : sharded_counts) {
        global_counts.insert(shard.begin(), shard.end());
    }
    return global_counts;
}

void StreamingBpeTrainer::save(const std::filesystem::path& output_dir) const {
    std::filesystem::create_directories(output_dir);
    
    std::ofstream mf(output_dir / "merges.txt");
    mf << "#version: 0.2" << std::endl;
    for (const auto& m : merges) mf << m << std::endl;

    std::ofstream vf(output_dir / "vocab.json");
    vf << "{" << std::endl;
    
    std::vector<int> initial_bytes;
    for(int i=0; i<256; ++i) initial_bytes.push_back(i);
    std::vector<std::string> initial_symbols = utils::bytes_to_symbols(initial_bytes);
    
    std::map<std::string, int> full_vocab;
    for(size_t i=0; i<initial_symbols.size(); ++i) full_vocab[initial_symbols[i]] = i;

    int next_id = 256;
    for (const auto& m : merges) {
        size_t space = m.find(' ');
        std::string combined = m.substr(0, space) + m.substr(space + 1);
        if (full_vocab.find(combined) == full_vocab.end()) full_vocab[combined] = next_id++;
    }

    bool first = true;
    for (const auto& [token, id] : full_vocab) {
        if (!first) vf << "," << std::endl;
        vf << "  \"" << token << "\": " << id;
        first = false;
    }
    vf << "\n}" << std::endl;
}

} // namespace trainer
} // namespace bpe
