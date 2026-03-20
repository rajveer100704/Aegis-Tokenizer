#pragma once

#include <string>
#include <vector>
#include <filesystem>

namespace bpe {
namespace core {

/**
 * @brief Interface for BPE Training.
 * Supports streaming and incremental training for large datasets.
 */
class ITrainer {
public:
    virtual ~ITrainer() = default;

    /**
     * @brief Trains a BPE model from a file path.
     * Supports streaming if the implementation allows.
     */
    virtual void train(const std::filesystem::path& input_path, int vocab_size) = 0;

    /**
     * @brief Saves the trained model to the specified directory.
     */
    virtual void save(const std::filesystem::path& output_dir) const = 0;
};

} // namespace core
} // namespace bpe
