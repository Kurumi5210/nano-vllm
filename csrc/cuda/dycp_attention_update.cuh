#pragma once

#include "dycp_attention_update_core.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace dycp::cuda {

// Views share the same address calculation in both layouts. For example,
// packed LSE starts at values + D and its head stride is D + 1.
template <class T>
struct View {
    T *data;
    int64_t rank, token, head, dim;

    __device__ T *at(int64_t t, int64_t h) const { return data + t * token + h * head; }
};

struct Rows {
    const void *indices;
    int64_t step, tokens, heads, dim;
    bool wide;

    __device__ int64_t operator[](int64_t t) const {
        return wide ? static_cast<const int64_t *>(indices)[t * step]
                    : static_cast<const int32_t *>(indices)[t * step];
    }
};

// Use a whole number of 128-bit transactions on *both* sides, including
// conversions such as float -> bfloat16 (two uint4 loads, one uint4 store).
template <class In, class Out>
constexpr int pack_size = 16 / (sizeof(In) < sizeof(Out) ? sizeof(In) : sizeof(Out));

template <class In, class Out>
__device__ bool vectorizable(const In *src, Out *dst, View<In> input, View<Out> output,
                             int64_t dim) {
    // Check the actual head, not just the allocation. A packed D + 1 stride
    // shifts successive heads by four bytes even when D is a multiple of 8.
    return dim >= 64 && dim % pack_size<In, Out> == 0 &&
           input.dim == 1 && output.dim == 1 && input.rank % (16 / sizeof(In)) == 0 &&
           (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 16 == 0;
}

template <int N, class T>
__device__ __forceinline__ void read_chunk(const T *src, T (&values)[N]) {
    if constexpr (N == 1) {
        values[0] = *src;
    } else {
        static_assert(sizeof(values) % 16 == 0);
        #pragma unroll
        for (int i = 0; i < int(sizeof(values) / 16); ++i) {
            const uint4 word = reinterpret_cast<const uint4 *>(src)[i];
            memcpy(values + i * (16 / sizeof(T)), &word, 16);
        }
    }
}

template <int N, class T>
__device__ __forceinline__ void write_chunk(T *dst, const T (&values)[N]) {
    if constexpr (N == 1) {
        *dst = values[0];
    } else {
        static_assert(sizeof(values) % 16 == 0);
        #pragma unroll
        for (int i = 0; i < int(sizeof(values) / 16); ++i) {
            uint4 word;
            memcpy(&word, values + i * (16 / sizeof(T)), 16);
            reinterpret_cast<uint4 *>(dst)[i] = word;
        }
    }
}

template <int N, class In, class Out>
__device__ __forceinline__ void pack_head(const In *src, int64_t si, Out *dst, int64_t so,
                                           int64_t dim) {
    for (int64_t d = threadIdx.x * N; d < dim; d += blockDim.x * N) {
        In values[N];
        Out result[N];
        if (src) read_chunk(src + d * si, values);
        #pragma unroll
        for (int j = 0; j < N; ++j)
            result[j] = src ? static_cast<Out>(static_cast<float>(values[j])) : static_cast<Out>(0.f);
        write_chunk(dst + d * so, result);
    }
}

template <class In, class Out>
__global__ void pack_for_gather_kernel(View<In> input, View<float> lse, Rows rows,
                                       const int32_t *lengths, int64_t length_step,
                                       View<Out> output, View<float> packed_lse) {
    const int64_t t = blockIdx.x / rows.heads, h = blockIdx.x % rows.heads;
    const int64_t row = rows[t];
    const bool valid = row >= 0 && row < rows.tokens &&
                       (!lengths || lengths[row * length_step] > 0);
    const float x = valid ? attention::normalize_lse(*lse.at(row, h)) : -INFINITY;
    if (threadIdx.x == 0) *packed_lse.at(t, h) = x;
    const In *src = x > -INFINITY ? input.at(row, h) : nullptr;
    Out *dst = output.at(t, h);
    if (vectorizable(src, dst, input, output, rows.dim))
        pack_head<pack_size<In, Out>>(src, input.dim, dst, output.dim, rows.dim);
    else
        pack_head<1>(src, input.dim, dst, output.dim, rows.dim);
}

// A block owns one (token, head). The warp-uniform LSE reads use broadcast
// loads. For P=2,4,8 the unrolled values stay in registers across both
// reductions. P=0 streams the small LSE array for arbitrary team sizes.
// In either case every non-empty value vector is consumed exactly once.
template <int P>
struct Softmax {
    const float *lse;
    int64_t step, shards;
    float maximum = -INFINITY, denom = 0.f;
    float weights[P ? P : 1];

    __device__ Softmax(const float *ptr, int64_t stride, int64_t size)
        : lse(ptr), step(stride), shards(size) {
        if constexpr (P != 0) {
            #pragma unroll
            for (int r = 0; r < P; ++r) {
                weights[r] = attention::normalize_lse(lse[r * step]);
                maximum = fmaxf(maximum, weights[r]);
            }
            if (maximum == -INFINITY) return;

            #pragma unroll
            for (int r = 0; r < P; ++r) {
                if (weights[r] == -INFINITY) continue;
                weights[r] = attention::weight(weights[r], maximum);
                denom += weights[r];
            }
            #pragma unroll
            for (int r = 0; r < P; ++r)
                if (weights[r] > -INFINITY && denom > 0.f) weights[r] /= denom;
        } else {
            for (int64_t r = 0; r < shards; ++r)
                maximum = fmaxf(maximum, attention::normalize_lse(lse[r * step]));
            if (maximum == -INFINITY) return;

            for (int64_t r = 0; r < shards; ++r) {
                const float x = attention::normalize_lse(lse[r * step]);
                if (x > -INFINITY) denom += attention::weight(x, maximum);
            }
        }
    }

    __device__ float operator[](int64_t r) const {
        if constexpr (P != 0) {
            return weights[r];
        } else {
            const float x = attention::normalize_lse(lse[r * step]);
            return x > -INFINITY ? attention::weight(x, maximum) / denom : -INFINITY;
        }
    }
};

template <int N, class In>
__device__ __forceinline__ void accumulate_shard(float (&acc)[N], const In *src, float w) {
    // Empty is distinct from an underflowed, finite-LSE weight.
    // Branch before the vector load to exclude poisoned shards.
    if (w == -INFINITY) return;
    In values[N];
    read_chunk(src, values);
    #pragma unroll
    for (int j = 0; j < N; ++j) acc[j] += w * static_cast<float>(values[j]);
}

template <int N, int P, class In, class Out>
__device__ __forceinline__ void merge_head(const Softmax<P> &sm, const In *src, int64_t rank,
                                            int64_t si, Out *dst, int64_t so, int64_t dim) {
    for (int64_t d = threadIdx.x * N; d < dim; d += blockDim.x * N) {
        float acc[N] = {};
        if (sm.denom > 0.f) {
            if constexpr (P != 0) {
                #pragma unroll
                for (int r = 0; r < P; ++r)
                    accumulate_shard(acc, src + r * rank + d * si, sm[r]);
            } else {
                for (int64_t r = 0; r < sm.shards; ++r)
                    accumulate_shard(acc, src + r * rank + d * si, sm[r]);
            }
        }
        Out result[N];
        #pragma unroll
        for (int j = 0; j < N; ++j) result[j] = static_cast<Out>(acc[j]);
        write_chunk(dst + d * so, result);
    }
}

template <int P, class In, class Out>
__global__ void attention_update_kernel(View<In> input, View<float> lse, Rows rows, int64_t shards,
                                        View<Out> output, View<float> output_lse) {
    const int64_t t = blockIdx.x / rows.heads, h = blockIdx.x % rows.heads;
    const int64_t row = rows[t];
    if (row < 0 || row >= rows.tokens) return;
    const Softmax<P> sm(lse.at(t, h), lse.rank, shards);
    if (threadIdx.x == 0 && output_lse.data)
        *output_lse.at(row, h) = attention::merged_lse(sm.maximum, sm.denom);
    const In *src = input.at(t, h);
    Out *dst = output.at(row, h);
    if (vectorizable(src, dst, input, output, rows.dim))
        merge_head<pack_size<In, Out>>(sm, src, input.rank, input.dim, dst, output.dim, rows.dim);
    else
        merge_head<1>(sm, src, input.rank, input.dim, dst, output.dim, rows.dim);
}

}  // namespace dycp::cuda
