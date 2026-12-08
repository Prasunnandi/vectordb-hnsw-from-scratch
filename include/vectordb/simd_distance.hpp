#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define VECTORDB_X86 1
#include <immintrin.h>
#else
#define VECTORDB_X86 0
#endif

namespace vectordb::simd {

enum class Metric : uint32_t {
    L2 = 0,
    InnerProduct = 1,
    Cosine = 2,
};

inline bool has_avx2_fma() noexcept {
#if VECTORDB_X86 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported =
        (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
    return supported;
#elif VECTORDB_X86 && defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

inline const char* active_backend() noexcept {
    return has_avx2_fma() ? "avx2-fma" : "scalar-f32";
}

inline void prefetch_l1(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#elif VECTORDB_X86 && defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

inline float l2_squared_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    const std::size_t n = a.size();
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float d0 = a[i] - b[i];
        const float d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2];
        const float d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

inline float inner_product_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    const std::size_t n = a.size();
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

inline float norm_squared_scalar(std::span<const float> a) noexcept {
    const std::size_t n = a.size();
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        sum0 += a[i] * a[i];
        sum1 += a[i + 1] * a[i + 1];
    }
    float total = sum0 + sum1;
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

#if VECTORDB_X86
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float hsum_avx2(__m256 v) noexcept {
    const __m128 low = _mm256_castps256_ps128(v);
    const __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float l2_squared_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    const float* pa = a.data();
    const float* pb = b.data();
    const std::size_t n = a.size();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;

    for (; i + 16 <= n; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pa + i + 8), _mm256_loadu_ps(pb + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }
    float total = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        const float d = pa[i] - pb[i];
        total += d * d;
    }
    return total;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float inner_product_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    const float* pa = a.data();
    const float* pb = b.data();
    const std::size_t n = a.size();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;

    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i + 8), _mm256_loadu_ps(pb + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i), acc0);
    }
    float total = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        total += pa[i] * pb[i];
    }
    return total;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float norm_squared_avx2(std::span<const float> a) noexcept {
    const float* pa = a.data();
    const std::size_t n = a.size();
    __m256 acc0 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(pa + i);
        acc0 = _mm256_fmadd_ps(v, v, acc0);
    }
    float total = hsum_avx2(acc0);
    for (; i < n; ++i) {
        total += pa[i] * pa[i];
    }
    return total;
}
#endif

inline float l2_squared(std::span<const float> a, std::span<const float> b) noexcept {
#if VECTORDB_X86
    if (has_avx2_fma()) {
        return l2_squared_avx2(a, b);
    }
#endif
    return l2_squared_scalar(a, b);
}

inline float inner_product(std::span<const float> a, std::span<const float> b) noexcept {
#if VECTORDB_X86
    if (has_avx2_fma()) {
        return inner_product_avx2(a, b);
    }
#endif
    return inner_product_scalar(a, b);
}

inline float norm_squared(std::span<const float> a) noexcept {
#if VECTORDB_X86
    if (has_avx2_fma()) {
        return norm_squared_avx2(a);
    }
#endif
    return norm_squared_scalar(a);
}

inline float cosine_distance(std::span<const float> a, std::span<const float> b) noexcept {
    const float dot = inner_product(a, b);
    const float na = norm_squared(a);
    const float nb = norm_squared(b);
    const float denom = std::sqrt(std::max(1e-24f, na * nb));
    const float cos_sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - cos_sim;
}

inline float distance(Metric metric, std::span<const float> a, std::span<const float> b) noexcept {
    switch (metric) {
        case Metric::L2:
            return l2_squared(a, b);
        case Metric::InnerProduct:
            return -inner_product(a, b);
        case Metric::Cosine:
            return cosine_distance(a, b);
    }
    return l2_squared(a, b);
}

inline float adc_lut_accumulate(
    const float* lut,
    const uint8_t* codes,
    uint32_t num_subspaces,
    uint32_t codebook_stride = 256) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    uint32_t m = 0;
    for (; m + 4 <= num_subspaces; m += 4) {
        const uint32_t base = m * codebook_stride;
        s0 += lut[base + codes[m]];
        s1 += lut[base + codebook_stride + codes[m + 1]];
        s2 += lut[base + 2U * codebook_stride + codes[m + 2]];
        s3 += lut[base + 3U * codebook_stride + codes[m + 3]];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; m < num_subspaces; ++m) {
        total += lut[m * codebook_stride + codes[m]];
    }
    return total;
}

}  // namespace vectordb::simd
