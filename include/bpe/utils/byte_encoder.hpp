#pragma once

#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bpe {
namespace utils {

std::vector<int> text_to_bytes(const std::string& text);
std::vector<std::string> bytes_to_symbols(const std::vector<int>& bytes);

} // namespace utils
} // namespace bpe
