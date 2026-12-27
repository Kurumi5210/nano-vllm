#pragma once

#include "abi_layout.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace dycp {

inline void bind_abi(pybind11::module_ &m) {
    namespace py = pybind11;
    m.def("chain_block_hash",
          [](uint64_t parent, const std::vector<uint32_t> &tokens, int block_size) {
              py::gil_scoped_release release;
              return chain_block_hash(parent, tokens, block_size);
          },
          py::arg("previous_hash"), py::arg("token_ids"), py::arg("block_size"));

    m.def("roundtrip_plan", [](py::bytes frame) {
        std::string owned = frame;
        {
            py::gil_scoped_release release;
            owned = pack_step_plan(unpack_step_plan(owned));
        }
        return py::bytes(owned);
    }, py::arg("data"), "Decode, validate and re-encode an owned Plan v1 frame in C++.");
}

}  // namespace dycp
