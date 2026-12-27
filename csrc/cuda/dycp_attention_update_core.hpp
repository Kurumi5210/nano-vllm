#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define DYCP_HD __host__ __device__
#else
#define DYCP_HD
#endif

namespace dycp::attention {

// FA2 can report +inf for empty shards. Ordered comparisons also reject NaN.
DYCP_HD inline float normalize_lse(float x) {
    return x > -INFINITY && x < INFINITY ? x : -INFINITY;
}

DYCP_HD inline float weight(float lse, float maximum) {
    return lse > -INFINITY ? expf(lse - maximum) : 0.0f;
}

DYCP_HD inline float merged_lse(float maximum, float denom) {
    return denom > 0.0f ? maximum + logf(denom) : -INFINITY;
}

#undef DYCP_HD

// Host reference. Strides are in elements. A packed buffer is just a pair
// of views with the LSE view offset by D elements and matching outer strides.
template <typename T, std::size_t N>
struct View {
    T *data;
    std::array<int64_t, N> shape, stride;

    template <typename... I>
    T &operator()(I... index) const {
        static_assert(sizeof...(I) == N);
        const int64_t coords[] = {index...};
        int64_t offset = 0;
        for (std::size_t i = 0; i < N; ++i) offset += coords[i] * stride[i];
        return data[offset];
    }
};

template <typename Src, typename Dst, typename Index>
void pack_for_gather(View<Src, 3> local, View<float, 2> lse, View<Index, 1> indices,
                     View<int32_t, 1> lengths, View<Dst, 3> out, View<float, 2> out_lse) {
    const auto [rows, heads, dim] = local.shape;
    for (int64_t t = 0; t < indices.shape[0]; ++t) {
        const int64_t row = indices(t);
        const bool visible = row >= 0 && row < rows && (!lengths.data || lengths(row) > 0);
        for (int64_t h = 0; h < heads; ++h) {
            const float x = visible ? normalize_lse(lse(row, h)) : -INFINITY;
            out_lse(t, h) = x;
            for (int64_t d = 0; d < dim; ++d)
                out(t, h, d) = x > -INFINITY ? Dst(local(row, h, d)) : Dst(0.0f);
        }
    }
}

template <typename Src, typename Dst, typename Index>
void attention_update(View<Src, 4> gathered, View<float, 3> lse, View<Index, 1> indices,
                      View<Dst, 3> out, View<float, 2> out_lse = {}) {
    const auto [ranks, tokens, heads, dim] = gathered.shape;
    std::vector<float> scores(ranks), acc(dim);
    for (int64_t t = 0; t < tokens; ++t) {
        const int64_t row = indices(t);
        if (row < 0 || row >= out.shape[0]) continue;
        for (int64_t h = 0; h < heads; ++h) {
            float maximum = -INFINITY;
            for (int64_t r = 0; r < ranks; ++r) {
                scores[r] = normalize_lse(lse(r, t, h));
                maximum = std::max(maximum, scores[r]);
            }

            std::fill(acc.begin(), acc.end(), 0.0f);
            float denom = 0.0f;
            if (maximum > -INFINITY) {
                for (float &x : scores) {
                    if (x == -INFINITY) continue;
                    x = weight(x, maximum);
                    denom += x;
                }
            }
            if (denom > 0.0f) {
                for (int64_t r = 0; r < ranks; ++r) {
                    // Never load the value of an empty shard, even at weight zero.
                    if (scores[r] == -INFINITY) continue;
                    const float w = scores[r] / denom;
                    for (int64_t d = 0; d < dim; ++d)
                        acc[d] += w * float(gathered(r, t, h, d));
                }
            }
            for (int64_t d = 0; d < dim; ++d) out(row, h, d) = Dst(acc[d]);
            if (out_lse.data) out_lse(row, h) = merged_lse(maximum, denom);
        }
    }
}

}  // namespace dycp::attention
