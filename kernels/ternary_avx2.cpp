#include <immintrin.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <vector>

__attribute__((target("avx2"))) static inline int32_t horizontal_sum(__m256i value) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    sum = _mm_add_epi32(sum, high);
    high = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, high));
}

extern "C" __declspec(dllexport) void ternary_gemm_i2_scalar(
    const uint8_t* weights,
    const int8_t* activations,
    int32_t* output,
    int32_t m,
    int32_t n,
    int32_t k
) {
    const int32_t groups = k / 128;
    for (int32_t row = 0; row < m; ++row) {
        const int8_t* activation = activations + row * k;
        int32_t activation_sum = 0;
        for (int32_t index = 0; index < k; ++index) {
            activation_sum += activation[index];
        }
        for (int32_t column = 0; column < n; ++column) {
            const uint8_t* packed = weights + column * groups * 32;
            int32_t accumulator = 0;
            for (int32_t group = 0; group < groups; ++group) {
                const uint8_t* block = packed + group * 32;
                const int8_t* input = activation + group * 128;
                for (int32_t index = 0; index < 32; ++index) {
                    const uint8_t value = block[index];
                    accumulator += ((value >> 6) & 3) * input[index * 4];
                    accumulator += ((value >> 4) & 3) * input[index * 4 + 1];
                    accumulator += ((value >> 2) & 3) * input[index * 4 + 2];
                    accumulator += (value & 3) * input[index * 4 + 3];
                }
            }
            output[row * n + column] = accumulator - activation_sum;
        }
    }
}

__attribute__((target("avx2"))) static void ternary_gemm_i2_avx2_impl(
    const uint8_t* weights,
    const int8_t* activations,
    int32_t* output,
    int32_t m,
    int32_t n,
    int32_t k
) {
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
                uint8_t unpacked0[32];
                uint8_t unpacked1[32];
                uint8_t unpacked2[32];
                uint8_t unpacked3[32];
                for (int32_t index = 0; index < 32; ++index) {
                    const uint8_t value = block[index];
                    unpacked0[index] = (value >> 6) & 3;
                    unpacked1[index] = (value >> 4) & 3;
                    unpacked2[index] = (value >> 2) & 3;
                    unpacked3[index] = value & 3;
                }
                __m256i codes0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unpacked0));
                __m256i codes1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unpacked1));
                __m256i codes2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unpacked2));
                __m256i codes3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unpacked3));
                const int8_t* input = activation + group * 128;
                int8_t activations0[32];
                int8_t activations1[32];
                int8_t activations2[32];
                int8_t activations3[32];
                for (int32_t index = 0; index < 32; ++index) {
                    activations0[index] = input[index * 4];
                    activations1[index] = input[index * 4 + 1];
                    activations2[index] = input[index * 4 + 2];
                    activations3[index] = input[index * 4 + 3];
                }
                __m256i values0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations0));
                __m256i values1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations1));
                __m256i values2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations2));
                __m256i values3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations3));
                __m256i sums0 = _mm256_maddubs_epi16(codes0, values0);
                __m256i sums1 = _mm256_maddubs_epi16(codes1, values1);
                __m256i sums2 = _mm256_maddubs_epi16(codes2, values2);
                __m256i sums3 = _mm256_maddubs_epi16(codes3, values3);
                __m256i pair_sums = _mm256_add_epi16(_mm256_add_epi16(sums0, sums1), _mm256_add_epi16(sums2, sums3));
                accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(pair_sums, ones));
            }
            output[row * n + column] = horizontal_sum(accumulator) - activation_sum;
        }
    }
}

extern "C" __declspec(dllexport) void ternary_gemm_i2_avx2(
    const uint8_t* weights,
    const int8_t* activations,
    int32_t* output,
    int32_t m,
    int32_t n,
    int32_t k
) {
    if (__builtin_cpu_supports("avx2")) {
        ternary_gemm_i2_avx2_impl(weights, activations, output, m, n, k);
    } else {
        ternary_gemm_i2_scalar(weights, activations, output, m, n, k);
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
