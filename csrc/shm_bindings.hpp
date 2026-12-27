#pragma once

#include "shm_broadcast.hpp"
#include <pybind11/pybind11.h>

namespace dycp {

inline void bind_shm(pybind11::module_& m) {
    namespace py = pybind11;
    using Ring = ShmBroadcast;
    constexpr int timeout = 5000;
    py::register_local_exception<ShmTimeout>(m, "ShmTimeout", PyExc_TimeoutError);
    py::class_<Ring>(m, "ShmBroadcast",
                     "SPMC byte ring with one reader per rank. Timeouts abort the cohort.")
        .def_static("create", &Ring::create, py::arg("num_readers"),
                    py::arg("capacity") = 1 << 20, py::call_guard<py::gil_scoped_release>(),
                    "Create a unique cohort. Capacity includes 8 bytes per frame.")
        .def_static("attach", &Ring::attach, py::arg("name"), py::arg("rank"),
                    py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("name", &Ring::name)
        .def_property_readonly("aborted", &Ring::aborted)
        .def("abort", &Ring::abort)
        .def("close", &Ring::close)
        .def("ack", &Ring::ack, py::arg("tick"))
        .def("completion", &Ring::completion, py::arg("rank"),
             "Highest execution tick acknowledged by rank, initially -1.")
        // Take a mapping reference and own the input before releasing the GIL.
        .def("unlink_name", [](Ring ring, int ms) {
            py::gil_scoped_release release;
            ring.unlink_name(ms);
        }, py::arg("timeout_ms") = timeout, "Wait for all readers then unlink the name.")
        .def("send", [](Ring ring, py::bytes data, int ms) {
            std::string owned = data;
            py::gil_scoped_release release;
            ring.send(owned, ms);
        }, py::arg("data"), py::arg("timeout_ms") = timeout)
        .def("recv", [](Ring ring, int ms) {
            std::string data;
            {
                py::gil_scoped_release release;
                data = ring.recv(ms);
            }
            return py::bytes(data);
        }, py::arg("timeout_ms") = timeout);
}

}  // namespace dycp
