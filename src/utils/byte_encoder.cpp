#include "bpe/utils/byte_encoder.hpp"
#include "bpe/utils/cpu_features.hpp"
#include <unordered_map>
#include <vector>
#include <string>
#include <immintrin.h>

namespace bpe {
namespace utils {

std::string utf8_encode(int cp) {
    if (cp < 0x80) return std::string(1, (char)cp);
    if (cp < 0x800) {
        return { (char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F)) };
    }
    if (cp < 0x10000) {
        return { (char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F)) };
    }
    return { (char)(0xF0 | (cp >> 18)), (char)(0x80 | ((cp >> 12) & 0x3F)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F)) };
}

static std::unordered_map<int, std::string> create_byte_to_unicode() {
    std::unordered_map<int, std::string> b2u;
    auto insert_range = [&](int start, int end) {
        for (int i = start; i <= end; ++i) {
            b2u[i] = std::string(1, (char)i);
        }
    };
    insert_range((int)'!', (int)'~');
    insert_range((int)0xA1, (int)0xAC);
    insert_range((int)0xAE, (int)0xFF);
    int n = 0;
    for (int i = 0; i < 256; ++i) {
        if (b2u.find(i) == b2u.end()) {
            b2u[i] = utf8_encode(256 + n);
            n++;
        }
    }
    return b2u;
}

std::vector<int> text_to_bytes_scalar(const std::string& text) {
    size_t n = text.size();
    std::vector<int> res(n);
    for (size_t i = 0; i < n; ++i) {
        res[i] = (unsigned char)text[i];
    }
    return res;
}

#if defined(__AVX2__) || defined(_MSC_VER)
std::vector<int> text_to_bytes_avx2(const std::string& text) {
    size_t n = text.size();
    std::vector<int> res(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i bytes = _mm_loadu_si128((const __m128i*)&text[i]);
        __m256i ints = _mm256_cvtepu8_epi32(bytes);
        _mm256_storeu_si256((__m256i*)&res[i], ints);
    }
    for (; i < n; ++i) {
        res[i] = (unsigned char)text[i];
    }
    return res;
}
#endif

std::vector<int> text_to_bytes(const std::string& text) {
#if defined(__AVX2__) || defined(_MSC_VER)
    if (CPUFeatures::has_avx2()) {
        return text_to_bytes_avx2(text);
    }
#endif
    return text_to_bytes_scalar(text);
}

std::vector<std::string> bytes_to_symbols(const std::vector<int>& bytes) {
    static const auto b2u = create_byte_to_unicode();
    std::vector<std::string> res;
    res.reserve(bytes.size());
    for (int b : bytes) {
        res.push_back(b2u.at(b));
    }
    return res;
}

} // namespace utils
} // namespace bpe
