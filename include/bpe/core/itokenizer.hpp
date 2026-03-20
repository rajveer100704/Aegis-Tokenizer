#pragma once

#include <string>
#include <vector>

namespace bpe {
namespace core {

/**
 * @brief Interface for Tokenization logic.
 * Follows SOLID principles by allowing different tokenization strategies.
 */
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    /**
     * @brief Encodes text into a list of token IDs.
     */
    virtual std::vector<int> encode(const std::string& text) const = 0;

    /**
     * @brief Decodes a list of token IDs back into text.
     */
    virtual std::string decode(const std::vector<int>& ids) const = 0;

    /**
     * @brief Encodes a batch of texts in parallel.
     */
    virtual std::vector<std::vector<int>> encode_batch(const std::vector<std::string>& texts, int num_threads = -1) const = 0;
};

} // namespace core
} // namespace bpe
