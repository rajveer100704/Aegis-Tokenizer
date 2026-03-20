#pragma once

#include "bpe/core/itokenizer.hpp"
#include "bpe/core/itrainer.hpp"
#include "bpe/tokenizer/bpe_tokenizer.hpp"
#include "bpe/utils/byte_encoder.hpp"
#include "bpe/utils/thread_pool.hpp"

namespace bpe {

/**
 * @brief Factory function or structured API entry point.
 */
inline std::unique_ptr<core::ITokenizer> create_tokenizer() {
    return std::make_unique<tokenizer::BpeTokenizer>();
}

} // namespace bpe
