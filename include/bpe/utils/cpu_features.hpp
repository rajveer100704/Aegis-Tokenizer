#pragma once

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace bpe {
namespace utils {

class CPUFeatures {
public:
    static bool has_avx2() {
        static bool supported = check_avx2();
        return supported;
    }

private:
    static bool check_avx2() {
#ifdef _MSC_VER
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#else
        unsigned int eax, ebx, ecx, edx;
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
        return (ebx & (1 << 5)) != 0;
#endif
    }
};

} // namespace utils
} // namespace bpe
