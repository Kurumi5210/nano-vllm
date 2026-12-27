#pragma once

#include "cuda/dycp_attention_update_core.hpp"

// Header-only scalar conversions. Tensor ownership stays in Python and the
// standalone scheduler extension has no dependency on ATen or libtorch.
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <type_traits>

namespace dycp::attention {
namespace py = pybind11;

template <std::size_t N>
using Shape = std::array<int64_t, N>;

template <typename T>
constexpr const char *scalar_name() {
    if constexpr (std::is_same_v<T, c10::Half>) return "float16";
    if constexpr (std::is_same_v<T, c10::BFloat16>) return "bfloat16";
    if constexpr (std::is_same_v<T, int32_t>) return "int32";
    if constexpr (std::is_same_v<T, int64_t>) return "int64";
    return "float32";
}

template <typename T, std::size_t N>
View<T, N> view(py::handle tensor) {
    auto torch = py::module_::import("torch");
    if (!py::isinstance(tensor, torch.attr("Tensor")) ||
        !tensor.attr("layout").is(torch.attr("strided")) ||
        !tensor.attr("dtype").is(torch.attr(scalar_name<T>())) ||
        tensor.attr("device").attr("type").cast<std::string>() != "cpu" ||
        tensor.attr("is_neg")().cast<bool>() || tensor.attr("ndim").cast<size_t>() != N)
        throw py::value_error("expected a strided CPU tensor of the required dtype and rank");
    return {reinterpret_cast<T *>(tensor.attr("data_ptr")().cast<uintptr_t>()),
            tensor.attr("shape").cast<Shape<N>>(), tensor.attr("stride")().cast<Shape<N>>()};
}

template <std::size_t N, typename F>
void with_values(py::handle tensor, F visit) {
    auto torch = py::module_::import("torch");
    if (tensor.attr("dtype").is(torch.attr("float16"))) visit(view<c10::Half, N>(tensor));
    else if (tensor.attr("dtype").is(torch.attr("bfloat16"))) visit(view<c10::BFloat16, N>(tensor));
    else visit(view<float, N>(tensor));
}

template <typename F>
void with_indices(py::handle indices, F visit) {
    if (indices.attr("dtype").is(py::module_::import("torch").attr("int32")))
        visit(view<int32_t, 1>(indices));
    else
        visit(view<int64_t, 1>(indices));
}

inline py::object pack_ref(py::handle local_out, py::handle local_lse, py::handle merge_indices,
                           py::handle local_kv_lens, bool packed) {
    auto lse = view<float, 2>(local_lse);
    const int64_t rows = lse.shape[0], heads = lse.shape[1];
    View<int32_t, 1> lens{};
    if (!local_kv_lens.is_none()) {
        lens = view<int32_t, 1>(local_kv_lens);
        if (lens.shape[0] != rows) throw py::value_error("invalid local_kv_lens shape");
    }

    py::object result;
    with_values<3>(local_out, [&](auto local) {
        using T = std::remove_pointer_t<decltype(local.data)>;
        if (local.shape[0] != rows || local.shape[1] != heads)
            throw py::value_error("local_out and local_lse shapes disagree");
        const int64_t dim = local.shape[2];
        with_indices(merge_indices, [&](auto indices) {
            const int64_t count = indices.shape[0];
            if (packed) {
                result = local_lse.attr("new_empty")(py::make_tuple(count, heads, dim + 1));
                auto out = view<float, 3>(result.attr("narrow")(2, 0, dim));
                auto last = view<float, 2>(result.attr("select")(2, dim));
                pack_for_gather(local, lse, indices, lens, out, last);
            } else {
                auto out = local_out.attr("new_empty")(py::make_tuple(count, heads, dim));
                auto last = local_lse.attr("new_empty")(py::make_tuple(count, heads));
                pack_for_gather(local, lse, indices, lens, view<T, 3>(out), view<float, 2>(last));
                result = py::make_tuple(out, last);
            }
        });
    });
    return result;
}

inline py::object update_ref(py::handle gathered_out, py::handle gathered_lse,
                             py::handle merge_indices, py::object output, py::handle output_lse) {
    const auto lse = view<float, 3>(gathered_lse);
    const int64_t ranks = lse.shape[0], count = lse.shape[1], heads = lse.shape[2];
    with_values<3>(output, [&](auto out) {
        const int64_t rows = out.shape[0], dim = out.shape[2];
        View<float, 2> last{};
        if (!output_lse.is_none()) {
            last = view<float, 2>(output_lse);
            if (last.shape != Shape<2>{rows, heads})
                throw py::value_error("invalid output_lse shape");
        }
        with_indices(merge_indices, [&](auto indices) {
            with_values<4>(gathered_out, [&](auto gathered) {
                if (ranks == 0 || out.shape[1] != heads || count != indices.shape[0] ||
                    gathered.shape != Shape<4>{ranks, count, heads, dim})
                    throw py::value_error("incompatible attention_update shapes");
                attention_update(gathered, lse, indices, out, last);
            });
        });
    });
    return output;
}

inline void bind_reference(py::module_ &m) {
    m.def("dycp_pack_for_gather_ref", &pack_ref, py::arg("local_out"), py::arg("local_lse"),
          py::arg("merge_indices"), py::arg("local_kv_lens") = py::none(), py::arg("packed") = true);
    m.def("dycp_attention_update_ref", &update_ref, py::arg("gathered_out"),
          py::arg("gathered_lse"), py::arg("merge_indices"), py::arg("output"),
          py::arg("output_lse") = py::none());
}

}  // namespace dycp::attention
