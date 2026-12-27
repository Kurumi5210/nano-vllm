#pragma once

#include "block_prefix.hpp"

#include <memory>

namespace dycp {

struct TransferReceipt {
    RequestKey key;
    int64_t ticket, expected_bytes, actual_bytes;
    std::string status;
    int64_t dst_generation;
    std::string prefix_key;
};

// The driver services these requests *between* native transitions. In
// particular, no continuation holds a Python object or calls a Python API.
struct CheckFence { RequestKey key; };
struct CheckRoute { int src, dst; };
struct Cancel { int64_t ticket; };
struct Forget { RequestHandle handle; };
using Action = std::variant<TransferCmd, CheckFence, CheckRoute, Cancel, Forget>;

class TransferCoordinator {
    using Done = std::function<void(bool)>;
    struct Transfer {
        RequestKey key;
        std::string prefix;
        PhysicalBlock *src, *dst;
        uint64_t generation;
        Done done;
        bool timed_out = false;

        void release() {
            if (src) src->unpin(Pin::io);
            if (dst) {
                dst->unpin(Pin::io);
                if (timed_out) dst->quarantined = false;
            }
        }
    };
    struct Upload {
        PhysicalBlock *source;
        std::vector<Done> listeners;
    };

    std::map<std::string, Upload> uploads;
    std::map<std::pair<bool, int64_t>, Transfer> transfers;
    std::vector<std::function<void(int64_t)>> callbacks;

    void submit(TransferCmd cmd, Transfer t) {
        if (t.src) t.src->pin(Pin::io);
        if (t.dst) t.dst->pin(Pin::io);
        bool peer = std::holds_alternative<PeerCopyCmd>(cmd);
        enqueue(std::move(cmd), [this, peer, t = std::move(t)](int64_t ticket) mutable {
            if (ticket < 0) {
                t.release();
                t.done(false);
            } else if (!transfers.try_emplace({peer, ticket}, std::move(t)).second) {
                throw std::runtime_error("backend reused an outstanding ticket");
            }
        });
    }

public:
    PrefixDirectory &directory;
    const bool has_pool, has_peer;
    const uint64_t block_bytes;
    std::vector<Action> actions;

    TransferCoordinator(PrefixDirectory &directory, bool pool, bool peer, uint64_t bytes)
        : directory(directory), has_pool(pool), has_peer(peer), block_bytes(bytes) {}

    template <class T>
    void enqueue(T a, std::function<void(int64_t)> callback = {}) {
        actions.emplace_back(std::move(a));
        callbacks.push_back(std::move(callback));
    }

    void acknowledge(const std::vector<int64_t> &results) {
        if (results.size() != actions.size())
            throw std::invalid_argument("backend response count mismatch");
        // A route result or a relay completion can issue another wave.
        actions.clear();
        auto wave = std::exchange(callbacks, {});
        for (size_t i = 0; i < results.size(); ++i)
            if (wave[i]) wave[i](results[i]);
    }

    bool pending() const { return !transfers.empty(); }
    bool stalled() const {
        return pending() && std::all_of(transfers.begin(), transfers.end(),
            [](const auto &item) { return item.second.timed_out; });
    }
    std::vector<std::pair<bool, int64_t>> tickets() const {
        std::vector<std::pair<bool, int64_t>> ids;
        for (const auto &item : transfers) ids.push_back(item.first);
        return ids;
    }

    void put(RequestKey key, const std::string &name, PhysicalBlock *src,
             Done done = {}, bool publish = true) {
        if (!has_pool) {
            if (done) done(false);
            return;
        }
        auto [it, inserted] = uploads.try_emplace(name, Upload{src, {}});
        auto &upload = it->second;
        if (!inserted && upload.source != src) {
            src->pin(Pin::io);
            upload.listeners.push_back([src, done](bool ok) {
                if (done) done(ok);
                src->unpin(Pin::io);
            });
        } else if (done) {
            upload.listeners.push_back(std::move(done));
        }
        if (!inserted) return;
        if (publish) directory.set_l2(name, "PUTTING");
        auto uploaded = [this, name, publish](bool ok) {
            auto completed = uploads.extract(name);
            if (publish) directory.set_l2(name, ok ? "AVAILABLE" : "UNKNOWN");
            for (auto &notify : completed.mapped().listeners) notify(ok);
        };
        submit(TransferPutCmd{key, name, src->rank, src->block_id, src->generation, block_bytes},
               {key, name, src, nullptr, src->generation, std::move(uploaded)});
    }

    void get(RequestKey key, const std::string &name, PhysicalBlock *dst, Done done) {
        auto fetched = [this, name, done = std::move(done)](bool ok) {
            if (!ok && name.rfind("migration/", 0) != 0) directory.set_l2(name, "UNKNOWN");
            done(ok);
        };
        if (!has_pool) return fetched(false);
        submit(TransferGetCmd{key, name, dst->rank, dst->block_id, dst->generation, block_bytes},
               {key, name, nullptr, dst, dst->generation, std::move(fetched)});
    }

    void copy(RequestKey key, PhysicalBlock *src, PhysicalBlock *dst, Done done) {
        if (!has_peer) return done(false);
        submit(PeerCopyCmd{key, src->rank, src->block_id, src->generation,
                           dst->rank, dst->block_id, dst->generation, block_bytes},
               {key, "", src, dst, dst->generation, std::move(done)});
    }

    void cancel_staging(const RequestKey &key) {
        for (const auto &[id, t] : transfers)
            if (!id.first && t.key == key && t.prefix.rfind("migration/", 0) == 0)
                enqueue(Cancel{id.second});
    }

    void receive(bool peer, const TransferReceipt &r) {
        auto it = transfers.find({peer, r.ticket});
        if (it == transfers.end()) return;
        auto &t = it->second;
        if (t.key != r.key || t.prefix != r.prefix_key) return;
        bool generation_ok = r.dst_generation >= 0 && uint64_t(r.dst_generation) == t.generation;
        if (t.timed_out) {
            if (r.status == "quiesced" && generation_ok) {
                t.release();
                transfers.erase(it);
            }
            return;
        }
        auto done = std::move(t.done);
        // Logical failure and physical quiescence are independent events.
        if (r.status == "timeout" || r.status == "unquiesced") {
            t.timed_out = true;
            if (t.dst) t.dst->quarantined = true;
            done(false);
            return;
        }
        auto *endpoint = t.dst ? t.dst : t.src;
        bool ok = r.status == "ok" && r.actual_bytes == r.expected_bytes &&
                  r.expected_bytes >= 0 && uint64_t(r.expected_bytes) == block_bytes &&
                  generation_ok && endpoint->generation == t.generation;
        t.release();
        transfers.erase(it);
        done(ok);
    }
};

}  // namespace dycp
