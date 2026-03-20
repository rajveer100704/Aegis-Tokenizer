#pragma once

#include "bpe/core/itrainer.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <filesystem>
#include <mutex>

namespace bpe {
namespace trainer {

struct PairHash {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const {
        auto h1 = std::hash<T1>{}(p.first);
        auto h2 = std::hash<T2>{}(p.second);
        return h1 ^ (h2 << 1);
    }
};

class StreamingBpeTrainer : public core::ITrainer {
public:
    StreamingBpeTrainer() = default;
    ~StreamingBpeTrainer() override = default;

    void train(const std::filesystem::path& input_path, int vocab_size) override;
    void save(const std::filesystem::path& output_dir) const override;

    // Distributed Scaling Methods
    std::unordered_map<std::string, int> count_words_in_text(const std::string& text);

private:
    std::unordered_map<std::string, int> count_words_parallel(const std::filesystem::path& path);
    std::vector<std::string> merges;
};

} // namespace trainer
} // namespace bpe
