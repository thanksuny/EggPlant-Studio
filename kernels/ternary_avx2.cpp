#include <immintrin.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <vector>

static inline int32_t horizontal_sum(__m256i value) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    sum = _mm_add_epi32(sum, high);
    high = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, high));
}

extern "C" __declspec(dllexport) void ternary_gemm_i2_avx2(
    const uint8_t* weights,
    const int8_t* activations,
    int32_t* output,
    int32_t m,
    int32_t n,
    int32_t k
) {
    const __m256i mask = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    const int32_t groups = k / 128;
    for (int32_t row = 0; row < m; ++row) {
        const int8_t* activation = activations + row * k;
        int32_t activation_sum = 0;
        for (int32_t index = 0; index < k; ++index) {
            activation_sum += activation[index];
        }
        for (int32_t column = 0; column < n; ++column) {
            const uint8_t* packed = weights + column * groups * 32;
            __m256i accumulator = _mm256_setzero_si256();
            for (int32_t group = 0; group < groups; ++group) {
                const uint8_t* block = packed + group * 32;
                __m256i packed_values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block));
                __m256i codes0 = _mm256_and_si256(_mm256_srli_epi16(packed_values, 6), mask);
                __m256i codes1 = _mm256_and_si256(_mm256_srli_epi16(packed_values, 4), mask);
                __m256i codes2 = _mm256_and_si256(_mm256_srli_epi16(packed_values, 2), mask);
                __m256i codes3 = _mm256_and_si256(packed_values, mask);
                const int8_t* input = activation + group * 128;
                __m256i values0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
                __m256i values1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + 32));
                __m256i values2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + 64));
                __m256i values3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + 96));
#if defined(__AVXVNNI__)
                accumulator = _mm256_dpbusd_epi32(accumulator, codes0, values0);
                accumulator = _mm256_dpbusd_epi32(accumulator, codes1, values1);
                accumulator = _mm256_dpbusd_epi32(accumulator, codes2, values2);
                accumulator = _mm256_dpbusd_epi32(accumulator, codes3, values3);
#else
                __m256i sums0 = _mm256_maddubs_epi16(codes0, values0);
                __m256i sums1 = _mm256_maddubs_epi16(codes1, values1);
                __m256i sums2 = _mm256_maddubs_epi16(codes2, values2);
                __m256i sums3 = _mm256_maddubs_epi16(codes3, values3);
                __m256i pair_sums = _mm256_add_epi16(_mm256_add_epi16(sums0, sums1), _mm256_add_epi16(sums2, sums3));
                accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(pair_sums, ones));
#endif
            }
            output[row * n + column] = horizontal_sum(accumulator) - activation_sum;
        }
    }
}


extern "C" __declspec(dllexport) void ternary_gemm_i2_float_avx2(
    const uint8_t* weights,
    const float* activations,
    float* output,
    int32_t m,
    int32_t n,
    int32_t k,
    float weight_scale
) {
    std::vector<int8_t> quantized(static_cast<size_t>(m) * k);
    std::vector<int32_t> integer_output(static_cast<size_t>(m) * n);
    std::vector<float> scales(m);
    for (int32_t row = 0; row < m; ++row) {
        const float* input = activations + row * k;
        float maximum = 0.0f;
        for (int32_t index = 0; index < k; ++index) {
            maximum = std::max(maximum, std::fabs(input[index]));
        }
        const float scale = std::max(maximum / 127.0f, 1e-8f);
        scales[row] = scale;
        int8_t* destination = quantized.data() + row * k;
        for (int32_t index = 0; index < k; ++index) {
            const long value = std::lrint(input[index] / scale);
            destination[index] = static_cast<int8_t>(std::clamp<long>(value, -128, 127));
        }
    }
    ternary_gemm_i2_avx2(weights, quantized.data(), integer_output.data(), m, n, k);
    for (int32_t row = 0; row < m; ++row) {
        const float scale = scales[row] * weight_scale;
        for (int32_t column = 0; column < n; ++column) {
            output[row * n + column] = integer_output[row * n + column] * scale;
        }
    }
}
