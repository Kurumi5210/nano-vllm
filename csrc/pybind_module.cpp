#include "abi_bindings.hpp"
#include "cuda_ref_bindings.hpp"
#include "page_bindings.hpp"
#include "scheduler_core.hpp"
#include "shm_bindings.hpp"

#include <chrono>

namespace dycp {
namespace {

// Convert dataclasses and named tuples while holding the GIL. Only owned
// values enter the scheduler, including the token arrays and prefix strings.
template <typename T>
T field(py::handle object, const char *name) {
    return object.attr(name).cast<T>();
}

ModelSpec read_model(py::handle s) {
    return {field<int>(s, "num_layers"), field<int>(s, "hidden_size"),
            field<int>(s, "num_heads"), field<int>(s, "kv_lora_rank"),
            field<int>(s, "qk_rope_head_dim"), field<int>(s, "v_head_dim"),
            field<int>(s, "top_k"), field<int>(s, "vocab_size"), field<int>(s, "block_size"),
            field<std::string>(s, "dtype")};
}

RequestSpec read_spec(py::handle s) {
    return {field<int64_t>(s, "request_id"), field<Tokens>(s, "prompt_token_ids"),
            field<int64_t>(s, "max_new_tokens"), field<std::optional<int>>(s, "home_rank"),
            field<std::optional<Team>>(s, "target_team"), field<std::string>(s, "moe_mode"),
            field<int>(s, "draft_tokens"), field<std::optional<int>>(s, "eos_token_id"),
            field<int64_t>(s, "rng_seed")};
}

RequestKey read_key(py::handle key) {
    return {field<int64_t>(key, "request_id"), field<int64_t>(key, "incarnation"),
            field<int64_t>(key, "placement_epoch"), field<int64_t>(key, "prev_tick"),
            field<std::string>(key, "model_role")};
}

std::vector<Completion> read_completions(py::handle events) {
    std::vector<Completion> result;
    for (auto c : events)
        result.push_back({read_key(c.attr("key")), field<int>(c, "rank"),
                          field<int>(c, "accepted_count"), field<Tokens>(c, "token_ids"),
                          field<Tokens>(c, "draft_tokens"), field<std::string>(c, "status")});
    return result;
}

std::vector<TransferReceipt> read_receipts(py::handle events) {
    std::vector<TransferReceipt> result;
    for (auto r : events)
        result.push_back({read_key(r.attr("key")), field<int64_t>(r, "ticket"),
                          field<int64_t>(r, "expected_bytes"), field<int64_t>(r, "actual_bytes"),
                          field<std::string>(r, "status"), field<int64_t>(r, "dst_generation"),
                          field<std::string>(r, "prefix_key")});
    return result;
}

EventBatch read_events(py::handle batch) {
    EventBatch events;
    events.completions = read_completions(batch.attr("completions"));
    events.receipts = read_receipts(batch.attr("receipts"));
    events.pool_receipts = read_receipts(batch.attr("pool_receipts"));
    events.peer_receipts = read_receipts(batch.attr("peer_receipts"));
    for (auto lookup : batch.attr("lookups"))
        events.lookups.push_back({read_key(lookup.attr("key")),
                                  field<std::vector<std::string>>(lookup, "names"),
                                  field<std::vector<bool>>(lookup, "hits")});
    return events;
}

py::object handle_value(RequestHandle h) {
    return py::module_::import("nano_dycp.core.types").attr("RequestHandle")(h.first, h.second);
}

py::object key_value(const RequestKey &k) {
    return py::module_::import("nano_dycp.core.types").attr("RequestKey")(
        k.request_id, k.incarnation, k.placement_epoch, k.prev_tick, k.model_role);
}

py::object placement_value(const Placement &p) {
    return py::module_::import("nano_dycp.core.types").attr("Placement")(
        p.epoch, p.home_rank, page_tuple(p.target_team), page_tuple(p.draft_team), p.moe_mode);
}

py::object query_value(const std::optional<LogicalQueryPlan> &query) {
    if (!query) return py::none();
    const auto &q = *query;
    return py::module_::import("nano_dycp.core.types").attr("LogicalQueryPlan")(
        key_value(q.key), placement_value(q.placement), page_tuple(q.token_ids),
        q.committed_kv_frontier, q.reserved_kv_frontier, q.is_padding, q.is_prefill, q.sample,
        q.draft_width, q.remaining_tokens, q.eos_token_id, q.rng_seed,
        q.remap_key ? key_value(*q.remap_key) : py::none(), q.read_only_kv);
}

py::object command_value(const PeerCopyCmd &c) {
    return py::module_::import("nano_dycp.core.types").attr("PeerCopyCmd")(
        key_value(c.key), c.src_rank, c.src_block, c.src_generation,
        c.dst_rank, c.dst_block, c.dst_generation, c.expected_bytes);
}

py::object command_value(const TransferPutCmd &c) {
    return py::module_::import("nano_dycp.core.types").attr("TransferPutCmd")(
        key_value(c.key), c.prefix_key, c.src_rank, c.src_block, c.src_generation, c.expected_bytes);
}

py::object command_value(const TransferGetCmd &c) {
    return py::module_::import("nano_dycp.core.types").attr("TransferGetCmd")(
        key_value(c.key), c.prefix_key, c.dst_rank, c.dst_block, c.dst_generation, c.expected_bytes);
}

py::tuple action_value(const Action &action) {
    return std::visit([](const auto &item) -> py::tuple {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, TransferCmd>) {
            auto cmd = std::visit([](const auto &c) { return command_value(c); }, item);
            return py::make_tuple("transfer", cmd);
        } else if constexpr (std::is_same_v<T, CheckFence>) {
            return py::make_tuple("fence", key_value(item.key));
        } else if constexpr (std::is_same_v<T, CheckRoute>) {
            return py::make_tuple("route", item.src, item.dst);
        } else if constexpr (std::is_same_v<T, Cancel>) {
            return py::make_tuple("cancel", item.ticket);
        } else {
            return py::make_tuple("forget", handle_value(item.handle));
        }
    }, action);
}

py::object snapshot_value(const CanonicalState &state) {
    auto api = py::module_::import("nano_dycp.scheduler.interface");
    py::tuple requests(state.requests.size());
    for (size_t i = 0; i < state.requests.size(); ++i) {
        const auto &s = state.requests[i];
        const auto &r = s.spec;
        py::object spec = api.attr("RequestSpec")(
            r.request_id, page_tuple(r.prompt_token_ids), r.max_new_tokens, r.home_rank,
            r.target_team ? py::object(page_tuple(*r.target_team)) : py::none(), r.moe_mode,
            r.draft_tokens, r.eos_token_id, r.rng_seed);
        py::tuple handoff(s.handoff.size());
        for (size_t j = 0; j < s.handoff.size(); ++j) handoff[j] = command_value(s.handoff[j]);
        requests[i] = api.attr("RequestState")(
            handle_value(s.handle), spec, placement_value(s.placement), page_tuple(s.decode_team),
            s.committed_kv_frontier, s.reserved_kv_frontier, page_tuple(s.generated),
            page_tuple(s.draft_tokens), query_value(s.pending), handoff, s.aborted, s.status,
            query_value(s.following), s.prefix_blocks);
    }
    py::tuple incarnations(state.incarnations.size()), outputs(state.outputs.size());
    size_t index = 0;
    for (auto [id, count] : state.incarnations) incarnations[index++] = py::make_tuple(id, count);
    index = 0;
    for (const auto &[handle, tokens] : state.outputs)
        outputs[index++] = py::make_tuple(handle_value(handle), page_tuple(tokens));
    return api.attr("CanonicalState")(state.tick, requests, incarnations, outputs,
                                      page_snapshot(state.pages));
}

// The view may outlive the request or even the driver. Retain the domain
// behind its physical page pointers, and the transaction behind its history.
struct MigrationView {
    py::object owner;
    std::shared_ptr<MigrationTransaction> txn;
    py::object compute_fence = py::none();
};

void bind_migration(py::module_ &m) {
    using View = MigrationView;
    py::class_<View>(m, "MigrationTransaction")
        .def_readwrite("compute_fence", &View::compute_fence)
        .def_property_readonly("handle", [](const View &v) { return handle_value(v.txn->handle); })
        .def_property_readonly("team", [](const View &v) { return page_tuple(v.txn->team); })
        .def_property_readonly("channel", [](const View &v) {
            return py::module_::import("nano_dycp.core.types").attr("MigrationChannel")(v.txn->channel);
        })
        .def_property_readonly("also_persist_l2", [](const View &v) { return v.txn->also_persist_l2; })
        .def_property_readonly("failed", [](const View &v) { return v.txn->failed; })
        .def_property_readonly("state", [](const View &v) {
            return py::module_::import("nano_dycp.memory.migration").attr("MigrationState")(v.txn->state);
        })
        .def_property_readonly("history", [](const View &v) {
            auto state = py::module_::import("nano_dycp.memory.migration").attr("MigrationState");
            py::list result;
            for (const auto &item : v.txn->history) result.append(state(item));
            return result;
        })
        .def_property_readonly("frontier", [](const View &v) { return v.txn->frontier; })
        .def_property_readonly("kept", [](const View &v) { return page_tuple(v.txn->kept); })
        .def_property_readonly("generations", [](const View &v) { return page_tuple(v.txn->generations); })
        .def_property_readonly("sources", [](const View &v) { return block_views(v.txn->sources, v.owner); })
        .def_property_readonly("destinations", [](const View &v) {
            return block_views(v.txn->destinations, v.owner);
        });
}

std::unique_ptr<SchedulerCore> make_core(
    int world, py::object model, int blocks, int budget, int threshold, int width,
    bool pre_w_uv, bool zos, bool has_pool, bool has_peer, bool prefix, bool write_through,
    std::string channel, std::optional<int64_t> promote_threshold, std::optional<int64_t> max_seqs,
    bool persist, std::optional<std::pair<double, double>> cost, std::string model_ver) {
    auto spec = read_model(model);
    py::gil_scoped_release release;
    SchedulerConfig cfg{world, blocks, budget, threshold, width, pre_w_uv, zos, has_pool,
                        has_peer, prefix, write_through, std::move(channel), promote_threshold,
                        max_seqs, persist, cost, std::move(model_ver)};
    return std::make_unique<SchedulerCore>(std::move(spec), std::move(cfg));
}

void bind_scheduler(py::module_ &m) {
    using Core = SchedulerCore;
    using IO = TransferCoordinator;
    using Release = py::call_guard<py::gil_scoped_release>;
    bind_migration(m);
    py::class_<IO>(m, "TransferCoordinator", py::dynamic_attr())
        .def_readonly("block_bytes", &IO::block_bytes)
        .def_property_readonly("pending", &IO::pending)
        .def_property_readonly("stalled", [](const IO &io) {
            py::gil_scoped_release release;
            return io.stalled();
        })
        .def("tickets", &IO::tickets, Release());

    py::class_<Core>(m, "SchedulerCore")
        .def(py::init(&make_core), py::arg("world_size"), py::arg("spec"), py::kw_only(),
             py::arg("blocks_per_rank"), py::arg("max_tokens_per_rank"),
             py::arg("long_threshold"), py::arg("long_width"), py::arg("pre_w_uv"),
             py::arg("zos_enabled"), py::arg("has_pool"), py::arg("has_peer"),
             py::arg("prefix_caching"), py::arg("write_through_l2"), py::arg("migration_channel"),
             py::arg("promote_threshold"), py::arg("max_num_seqs"), py::arg("also_persist_l2"),
             py::arg("promotion_cost"), py::arg("model_ver"))
        .def_readonly("pages", &Core::pages)
        .def_readonly("prefix_dir", &Core::prefix_dir)
        .def_readonly("io", &Core::io)
        .def_readonly("tick", &Core::tick)
        .def_property_readonly("has_pending", &Core::has_pending)
        .def_property_readonly("waiting", [](const Core &core) {
            py::gil_scoped_release release;
            return core.waiting();
        })
        .def_property_readonly("outputs", [](const Core &core) {
            py::dict result;
            for (const auto &[handle, tokens] : core.outputs)
                result[handle_value(handle)] = page_tuple(tokens);
            return result;
        })
        .def("submit", [](Core &core, py::handle request) {
            auto spec = read_spec(request);
            std::pair<RequestHandle, std::vector<std::string>> result;
            {
                py::gil_scoped_release release;
                result = core.submit(std::move(spec));
            }
            return py::make_tuple(handle_value(result.first), page_tuple(result.second));
        })
        .def("abort", &Core::abort, Release())
        .def("abort_all", &Core::abort_all, Release())
        .def("record_fence", [](Core &core, py::handle value) {
            auto key = read_key(value);
            py::gil_scoped_release release;
            return core.record_fence(key);
        })
        .def("promote", &Core::promote, Release())
        .def("take_migrations", [](py::object self) {
            auto &updates = self.cast<Core &>().new_migrations;
            py::dict result;
            for (const auto &txn : updates)
                result[handle_value(txn->handle)] = MigrationView{self, txn};
            updates.clear();
            return result;
        })
        .def("actions", [](const Core &core) {
            const auto &actions = core.io.actions;
            py::tuple result(actions.size());
            for (size_t i = 0; i < actions.size(); ++i) result[i] = action_value(actions[i]);
            return result;
        })
        .def("acknowledge", [](Core &core, const std::vector<int64_t> &responses) {
            py::gil_scoped_release release;
            core.io.acknowledge(responses);
        })
        .def("retire", [](Core &core, py::handle batch, bool begin_tick) {
            auto events = read_events(batch);
            py::gil_scoped_release release;
            core.retire(events, begin_tick);
        })
        .def("progress_prefixes", &Core::progress_prefixes, Release())
        // Benchmark a synchronous, I/O-free trace. Leave event conversion,
        // encoding and destruction of the returned plan outside the interval.
        .def("_measure_advance_ns", [](Core &core, py::handle batch) {
            using Clock = std::chrono::steady_clock;
            auto events = read_events(batch);
            py::gil_scoped_release release;
            const auto start = Clock::now();
            core.retire(events, true);
            core.begin_window({});
            auto plan = core.advance_plan();
            const auto elapsed = Clock::now() - start;
            if (!plan) throw std::logic_error("benchmark trace requires I/O");
            return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        })
        .def("advance_bytes", [](Core &core, py::object overlap) -> py::object {
            bool start = !overlap.is_none();
            std::vector<Completion> hints;
            if (start) hints = read_completions(overlap);
            std::optional<std::string> frame;
            {
                py::gil_scoped_release release;
                if (start) core.begin_window(std::move(hints));
                frame = core.advance_bytes();
            }
            if (!frame) return py::none();
            return py::bytes(*frame);
        }, py::arg("overlap") = py::none())
        .def("snapshot", [](const Core &core) {
            CanonicalState state;
            {
                py::gil_scoped_release release;
                state = core.snapshot();
            }
            return snapshot_value(state);
        });
}

}  // namespace
}  // namespace dycp

PYBIND11_MODULE(_C, m) {
    m.doc() = "Standalone CPU scheduler, Plan v1 codec and shared-memory broadcast";
    dycp::bind_abi(m);
    dycp::attention::bind_reference(m);
    dycp::bind_pages(m);
    dycp::bind_shm(m);
    dycp::bind_scheduler(m);
}
