#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "dycp_attention_update.cuh"

#include <limits>
#include <optional>
#include <type_traits>

namespace dycp::cuda {
namespace {

using at::Tensor;

// at::Half and at::BFloat16 provide device conversions via __half and
// __nv_bfloat16. Dispatch input and destination independently for split mode.
template <class Fn>
void dispatch_values(at::ScalarType type, Fn fn) {
    AT_DISPATCH_SWITCH(type, "dycp_attention",
        AT_DISPATCH_CASE(at::ScalarType::Float, [&] { fn(scalar_t{}); })
        AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] { fn(scalar_t{}); }));
}

template <class T>
View<T> values(const Tensor &x) {
    return {x.data_ptr<T>(), x.dim() == 4 ? x.stride(0) : 0,
            x.stride(-3), x.stride(-2), x.stride(-1)};
}

View<float> scores(const Tensor &x) {
    return {x.data_ptr<float>(), x.dim() == 3 ? x.stride(0) : 0,
            x.stride(-2), x.stride(-1), 0};
}

void check_tensor(const Tensor &x, at::Device device, int ndim, const char *name) {
    TORCH_CHECK(x.device() == device && x.layout() == at::kStrided && x.dim() == ndim,
                name, " must be a ", ndim, "D strided tensor on ", device);
}

Rows check_rows(const Tensor &x, const Tensor &idx) {
    TORCH_CHECK(x.is_cuda(), "expected CUDA tensors");
    check_tensor(x, x.device(), 3, "local values");
    check_tensor(idx, x.device(), 1, "merge_indices");
    TORCH_CHECK(idx.scalar_type() == at::kLong || idx.scalar_type() == at::kInt,
                "merge_indices must be int32 or int64");
    TORCH_CHECK(x.size(2) > 0, "expected a positive head dimension");
    TORCH_CHECK(x.size(1) == 0 || idx.size(0) <= std::numeric_limits<int>::max() / x.size(1),
                "too many token-head pairs for a CUDA grid");
    return {idx.data_ptr(), idx.stride(0), x.size(0), x.size(1), x.size(2),
            idx.scalar_type() == at::kLong};
}

void check_lse(const Tensor &x, const Tensor &lse) {
    check_tensor(lse, x.device(), x.dim() - 1, "LSE");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.sizes() == x.sizes().slice(0, x.dim() - 1),
                "LSE must be float32 with shape matching the leading value dimensions");
}

int threads(int64_t dim) {
    return dim <= 128 ? 32 : (dim <= 256 ? 64 : 128);
}

py::object dycp_pack_for_gather_cuda(const Tensor &local_out, const Tensor &local_lse,
                                     const Tensor &merge_indices,
                                     const std::optional<Tensor> &local_kv_lens, bool packed) {
    const Rows rows = check_rows(local_out, merge_indices);
    check_lse(local_out, local_lse);
    if (local_kv_lens) {
        check_tensor(*local_kv_lens, local_out.device(), 1, "local_kv_lens");
        TORCH_CHECK(local_kv_lens->scalar_type() == at::kInt &&
                    local_kv_lens->size(0) == rows.tokens,
                    "local_kv_lens must be int32 with shape [T]");
    }

    c10::cuda::CUDAGuard guard(local_out.device());
    const int64_t tg = merge_indices.size(0);
    const auto fp32 = local_out.options().dtype(at::kFloat);
    auto out = at::empty({tg, rows.heads, rows.dim + packed}, packed ? fp32 : local_out.options());
    auto lse = packed ? out.select(-1, rows.dim) : at::empty({tg, rows.heads}, fp32);
    const int blocks = int(tg * rows.heads);
    dispatch_values(local_out.scalar_type(), [&](auto type) {
        if (!blocks) return;
        const auto input = values<decltype(type)>(local_out);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const auto launch = [&](auto dst) {
            pack_for_gather_kernel<<<blocks, threads(rows.dim), 0, stream>>>(
                input, scores(local_lse), rows,
                local_kv_lens ? local_kv_lens->data_ptr<int32_t>() : nullptr,
                local_kv_lens ? local_kv_lens->stride(0) : 0, dst, scores(lse));
        };
        if (packed) launch(values<float>(out));
        else launch(values<decltype(type)>(out));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    if (packed) return py::cast(out);
    return py::make_tuple(out, lse);
}

Tensor dycp_attention_update_cuda(const Tensor &gathered_out, const Tensor &gathered_lse,
                                  const Tensor &merge_indices, const Tensor &output,
                                  const std::optional<Tensor> &output_lse) {
    const Rows rows = check_rows(output, merge_indices);
    check_tensor(gathered_out, output.device(), 4, "gathered_out");
    check_lse(gathered_out, gathered_lse);
    if (output_lse) check_lse(output, *output_lse);
    const int64_t shards = gathered_out.size(0);
    TORCH_CHECK(shards > 0 && gathered_out.size(1) == merge_indices.size(0) &&
                gathered_out.size(2) == rows.heads && gathered_out.size(3) == rows.dim,
                "gathered_out must have shape [P, T_g, H, D] with P > 0");

    c10::cuda::CUDAGuard guard(output.device());
    const int blocks = int(merge_indices.size(0) * rows.heads);
    dispatch_values(gathered_out.scalar_type(), [&](auto in_type) {
        dispatch_values(output.scalar_type(), [&](auto out_type) {
            if (!blocks) return;
            const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
            const auto launch = [&](auto tag) {
                constexpr int P = decltype(tag)::value;
                attention_update_kernel<P><<<blocks, threads(rows.dim), 0, stream>>>(
                    values<decltype(in_type)>(gathered_out), scores(gathered_lse), rows, shards,
                    values<decltype(out_type)>(output),
                    output_lse ? scores(*output_lse) : View<float>{});
            };
            switch (shards) {
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 4: launch(std::integral_constant<int, 4>{}); break;
                case 8: launch(std::integral_constant<int, 8>{}); break;
                default: launch(std::integral_constant<int, 0>{}); break;
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    });
    return output;
}

Tensor dycp_attention_update_packed_cuda(const Tensor &packed, const Tensor &merge_indices,
                                         const Tensor &output,
                                         const std::optional<Tensor> &output_lse) {
    check_tensor(packed, output.device(), 4, "gathered_packed");
    TORCH_CHECK(packed.scalar_type() == at::kFloat && packed.size(-1) >= 2,
                "gathered_packed must be float32 with shape [P, T_g, H, D + 1]");
    return dycp_attention_update_cuda(packed.narrow(-1, 0, packed.size(-1) - 1),
                                      packed.select(-1, -1), merge_indices, output, output_lse);
}

}  // namespace
}  // namespace dycp::cuda

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace dycp::cuda;
    using py::arg;
    m.def("dycp_pack_for_gather_cuda", &dycp_pack_for_gather_cuda,
          arg("local_out"), arg("local_lse"), arg("merge_indices"),
          arg("local_kv_lens") = py::none(), arg("packed") = true);
    m.def("dycp_attention_update_cuda", &dycp_attention_update_cuda,
          arg("gathered_out"), arg("gathered_lse"), arg("merge_indices"),
          arg("output"), arg("output_lse") = py::none());
    m.def("dycp_attention_update_packed_cuda", &dycp_attention_update_packed_cuda,
          arg("gathered_packed"), arg("merge_indices"), arg("output"),
          arg("output_lse") = py::none());
}
