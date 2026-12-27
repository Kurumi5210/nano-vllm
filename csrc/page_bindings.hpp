#pragma once

#include "block_prefix.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace dycp {
namespace py = pybind11;

template <typename T>
inline py::tuple page_tuple(const std::vector<T> &values) {
    py::tuple result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = py::cast(values[i]);
    return result;
}

inline py::object page_snapshot(const PageSnapshot &snapshot) {
    py::module_ memory = py::module_::import("nano_dycp.memory.page_manager");
    py::object handle = memory.attr("RequestHandle");
    py::object lease = memory.attr("LeaseSnapshot");
    py::tuple pools(snapshot.pools.size()), leases(snapshot.leases.size());
    for (size_t i = 0; i < snapshot.pools.size(); ++i) pools[i] = page_tuple(snapshot.pools[i]);
    for (size_t i = 0; i < snapshot.leases.size(); ++i) {
        const auto &s = snapshot.leases[i];
        leases[i] = lease(handle(s.handle.first, s.handle.second), page_tuple(s.team),
                          s.frontier, page_tuple(s.pages), page_tuple(s.sources), page_tuple(s.staged));
    }
    return memory.attr("PageSnapshot")(snapshot.block_size, pools, leases);
}

// Cast each page separately. pybind11 reuses the Python identity of the stable
// physical address and keeps the enclosing domain alive through its parent.
inline py::tuple block_views(const Blocks &blocks, py::handle parent) {
    py::tuple result(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i)
        result[i] = py::cast(blocks[i], py::return_value_policy::reference_internal, parent);
    return result;
}

inline py::dict block_views(const BlockMap &blocks, py::handle parent) {
    py::dict result;
    for (auto [index, page] : blocks)
        result[py::int_(index)] = py::cast(page, py::return_value_policy::reference_internal, parent);
    return result;
}

inline py::int_ mask_value(const RankMask &mask) {
    py::int_ bits(0);
    for (auto it = mask.words.rbegin(); it != mask.words.rend(); ++it)
        bits = bits.attr("__lshift__")(64).attr("__or__")(*it);
    return bits;
}

// Directory entries may be evicted while callers retain their views. Resolve
// by name and insertion sequence so a reinserted key is a different entry.
struct PrefixEntryView {
    py::object owner;
    std::string prefix_key;
    uint64_t prefix_hash, sequence;

    const PrefixEntry &current() const {
        const auto &entries = owner.cast<const PrefixDirectory &>().entries;
        auto it = entries.find(prefix_key);
        static const PrefixEntry evicted{};
        if (it == entries.end() || it->second.sequence != sequence) return evicted;
        return it->second;
    }
};

inline void bind_pages(py::module_ &m) {
    py::class_<PhysicalBlock>(m, "PhysicalBlock")
        .def_readonly("rank", &PhysicalBlock::rank)
        .def_readonly("block_id", &PhysicalBlock::block_id)
        .def_readonly("generation", &PhysicalBlock::generation)
        .def_readonly("logical_ref_count", &PhysicalBlock::logical_ref_count)
        .def_readonly("io_pin_count", &PhysicalBlock::io_pin_count)
        .def_readonly("migration_pin_count", &PhysicalBlock::migration_pin_count)
        .def_readonly("outstanding_compute_fences", &PhysicalBlock::outstanding_compute_fences)
        .def_readonly("quarantined", &PhysicalBlock::quarantined)
        .def_property_readonly("recyclable", &PhysicalBlock::recyclable);

    py::class_<RankBlockPool>(m, "RankBlockPool")
        .def_readonly("rank", &RankBlockPool::rank)
        .def_property_readonly("free_count", [](const RankBlockPool &pool) {
            py::gil_scoped_release release;
            return pool.free_count();
        })
        .def_property_readonly("blocks", [](py::object self) {
            auto &blocks = self.cast<RankBlockPool &>().blocks;
            py::tuple result(blocks.size());
            for (size_t i = 0; i < blocks.size(); ++i)
                result[i] = py::cast(&blocks[i], py::return_value_policy::reference_internal, self);
            return result;
        });

    py::class_<DomainPageManager>(m, "DomainPageManager")
        .def_readonly("block_size", &DomainPageManager::block_size)
        .def_property_readonly("registry", [](const DomainPageManager &pages) {
            return py::module_::import("nano_dycp.core.collective")
                .attr("BuddyGroupRegistry")(pages.registry.world_size);
        })
        .def_property_readonly("pools", [](py::object self) {
            auto &pools = self.cast<DomainPageManager &>().pools;
            py::tuple result(pools.size());
            for (size_t i = 0; i < pools.size(); ++i)
                result[i] = py::cast(&pools[i], py::return_value_policy::reference_internal, self);
            return result;
        })
        .def("active_owner", &DomainPageManager::active_owner,
             py::call_guard<py::gil_scoped_release>())
        .def("resident_mask", [](const DomainPageManager &pages, RequestHandle handle, int index) {
            RankMask mask;
            {
                py::gil_scoped_release release;
                mask = pages.resident_mask(handle, index);
            }
            return mask_value(mask);
        })
        .def("block_table", [](const DomainPageManager &pages, RequestHandle handle, int rank) {
            std::vector<int> table;
            {
                py::gil_scoped_release release;
                table = pages.block_table(handle, rank);
            }
            return page_tuple(table);
        })
        .def("blocks", [](py::object self, RequestHandle handle) {
            return block_views(self.cast<DomainPageManager &>().blocks(handle), self);
        })
        .def("snapshot", [](const DomainPageManager &pages) {
            PageSnapshot result;
            {
                py::gil_scoped_release release;
                result = pages.snapshot();
            }
            return page_snapshot(result);
        });

    py::class_<PrefixEntryView>(m, "PrefixEntry")
        .def_readonly("prefix_key", &PrefixEntryView::prefix_key)
        .def_readonly("prefix_hash", &PrefixEntryView::prefix_hash)
        .def_property_readonly("l1_rank_mask", [](const PrefixEntryView &view) {
            return mask_value(view.current().l1_rank_mask);
        })
        .def_property_readonly("l1_blocks", [](const PrefixEntryView &view) {
            return block_views(view.current().l1_blocks, view.owner);
        })
        .def_property_readonly("l2_state", [](const PrefixEntryView &view) {
            return view.current().l2_state;
        });

    py::class_<PrefixDirectory>(m, "PrefixDirectory")
        .def_readonly("model_ver", &PrefixDirectory::model_ver)
        .def_readonly("block_size", &PrefixDirectory::block_size)
        .def_readonly("dtype", &PrefixDirectory::dtype)
        .def_property_readonly("entries", [](py::object self) {
            const auto &entries = self.cast<PrefixDirectory &>().entries;
            // Only owned metadata crosses back into Python. An entry can be
            // evicted while the caller retains the resulting view.
            std::vector<std::tuple<uint64_t, std::string, uint64_t>> ordered;
            {
                py::gil_scoped_release release;
                ordered.reserve(entries.size());
                for (const auto &[name, e] : entries)
                    ordered.emplace_back(e.sequence, name, e.prefix_hash);
                std::sort(ordered.begin(), ordered.end());
            }
            py::dict result;
            for (const auto &[sequence, name, hash] : ordered)
                result[py::str(name)] = PrefixEntryView{self, name, hash, sequence};
            return result;
        })
        .def("keys", [](const PrefixDirectory &directory, const Tokens &tokens, int64_t frontier) {
            std::vector<std::string> keys;
            {
                py::gil_scoped_release release;
                keys = directory.keys(tokens, frontier);
            }
            return page_tuple(keys);
        })
        .def("available", &PrefixDirectory::available, py::call_guard<py::gil_scoped_release>())
        .def("local", &PrefixDirectory::local, py::return_value_policy::reference_internal,
             py::call_guard<py::gil_scoped_release>())
        .def("score", &PrefixDirectory::score, py::call_guard<py::gil_scoped_release>())
        .def("covers", &PrefixDirectory::covers, py::call_guard<py::gil_scoped_release>());
}

}  // namespace dycp
