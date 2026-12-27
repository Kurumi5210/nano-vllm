#pragma once

#include "transfers.hpp"

namespace dycp {

// Keep the DP lease active while a second set of pages is being prepared.
// Transfer callbacks can outlive an aborted request, so they own a reference
// to the transaction and never capture the scheduler's request record.
class MigrationTransaction : public std::enable_shared_from_this<MigrationTransaction> {
    struct Move {
        int index;
        bool warm, direct;
    };

    int64_t epoch_ = 0;
    std::vector<std::string> prefixes_;
    std::vector<int> stage_order_, persist_;
    std::optional<RequestKey> staging_key_;
    std::vector<Move> moves_;
    size_t routes_pending_ = 0, remaining_ = 0;

    void enter(const char *next) {
        state = next;
        history.push_back(state);
    }

    template <class RequestState>
    void snapshot(RequestState &s, DomainPageManager &pages, const PrefixDirectory &directory) {
        const int home = s.placement.home_rank;
        const auto &registry = pages.registry;
        if (team.size() <= 1 || registry.members(registry.group_id_for_team(team)) != team ||
            !std::binary_search(team.begin(), team.end(), home) ||
            s.placement.target_team != Team{home})
            throw std::invalid_argument("promotion requires DP and a Buddy team containing home");

        epoch_ = s.placement.epoch;
        frontier = s.committed_kv_frontier;
        const auto &active = pages.blocks(handle);
        const int b = pages.block_size;
        if (active.size() != size_t((frontier + b - 1) / b))
            throw std::invalid_argument("speculative pages remain after draining");
        if (frontier % b && active.back()->logical_ref_count != 1)
            throw std::invalid_argument("a mutable partial tail requires exclusive ownership");

        Tokens tokens = s.spec.prompt_token_ids;
        tokens.insert(tokens.end(), s.generated.begin(), s.generated.end());
        prefixes_ = directory.keys(tokens, frontier);
        sources = active;
        for (size_t i = 0; i < sources.size(); ++i) {
            if (team[i % team.size()] == home) kept.push_back(i);
            generations.push_back(sources[i]->generation);
        }
        for (auto *src : sources) src->pin(Pin::migration);
        s.draft_tokens.clear();
        enter("SNAPSHOT");
    }

    MissingPages reserve(DomainPageManager &pages, const PrefixDirectory &directory) {
        BlockMap hits;
        MissingPages misses;
        for (size_t i = 0; i < sources.size(); ++i) {
            int rank = team[i % team.size()];
            if (rank == sources[i]->rank) continue;
            auto *hit = i < prefixes_.size() ? directory.local(prefixes_[i], rank) : nullptr;
            if (hit) hits[i] = hit;
            else misses[i] = rank;
        }
        // Protect every hit before first-fit allocation, then retain the
        // canonical insertion order (hits first) in the staged snapshot.
        auto allocated = pages.allocate_with_hits(hits, misses);
        for (auto [i, block] : hits) stage_order_.push_back(i);
        for (auto [i, block] : allocated) stage_order_.push_back(i);
        destinations = std::move(hits);
        destinations.merge(allocated);
        for (auto [i, dst] : destinations) dst->pin(Pin::migration);
        return misses;
    }

    void received(bool ok) {
        --remaining_;
        if (!ok) failed = true;
    }

    void transfer(Move move, const RequestKey &key, TransferCoordinator &io) {
        const auto [i, warm, direct] = move;
        auto *src = sources[i];
        auto *dst = destinations.at(i);
        const bool full = size_t(i) < prefixes_.size();
        auto self = shared_from_this();
        if (direct) {
            if (full && !warm && also_persist_l2 && io.has_pool && io.has_peer)
                persist_.push_back(i);
            io.copy(key, src, dst, [self](bool ok) { self->received(ok); });
            return;
        }
        if (!io.has_pool) return received(false);

        // A private relay key lets a partial tail travel through the pool
        // without ever publishing it as a reusable prefix.
        std::string name = full ? prefixes_[i] :
            "migration/" + std::to_string(key.request_id) + "/" +
            std::to_string(key.incarnation) + "/" + std::to_string(key.placement_epoch) +
            "/" + std::to_string(key.prev_tick) + "/" + std::to_string(i);

        // The coordinator pins each DMA endpoint. Hold the opposite page
        // for that hop too, even for a warm GET with no preceding PUT.
        auto fetch = [self, &io, key, name, src, dst] {
            src->pin(Pin::io);
            io.get(key, name, dst, [self, src](bool ok) {
                src->unpin(Pin::io);
                self->received(ok);
            });
        };
        if (warm) return fetch();
        if (!full) staging_key_ = key;
        dst->pin(Pin::io);
        io.put(key, name, src, [self, dst, fetch = std::move(fetch)](bool ok) {
            dst->unpin(Pin::io);
            if (ok && self->state == "TRANSFERRING") fetch();
            else self->received(false);
        }, full);
    }

    void dispatch(const RequestKey &key, TransferCoordinator &io) {
        if (state != "TRANSFERRING") return;
        for (auto move : moves_) transfer(move, key, io);
        moves_.clear();
    }

    void start(const MissingPages &misses, const RequestKey &key, TransferCoordinator &io) {
        enter("TRANSFERRING");
        remaining_ = misses.size();
        // Resolve AUTO routes in one wave, then submit in global block
        // order so that a relay fallback preserves pool access order.
        for (auto [i, rank] : misses) {
            bool warm = io.has_pool && size_t(i) < prefixes_.size() &&
                        io.directory.available(prefixes_[i]);
            size_t pos = moves_.size();
            moves_.push_back({i, warm, channel == "p2p_direct"});
            if (channel != "auto" || warm || !io.has_peer) continue;
            ++routes_pending_;
            io.enqueue(CheckRoute{sources[i]->rank, rank},
                       [self = shared_from_this(), &io, key, pos](int64_t direct) {
                self->moves_[pos].direct = direct > 0;
                if (--self->routes_pending_ == 0) self->dispatch(key, io);
            });
        }
        if (!routes_pending_) dispatch(key, io);
    }

    void finish(DomainPageManager &pages) {
        if (failed && state == "EPOCH_COMMIT") pages.stage(handle, {});
        for (auto [i, dst] : destinations) {
            dst->unpin(Pin::migration);
            (failed ? dst : sources[i])->unpin(Pin::logical);
        }
        for (auto *src : sources) src->unpin(Pin::migration);
        enter("RUNNING");
    }

public:
    const RequestHandle handle;
    const Team team;
    const std::string channel;
    const bool also_persist_l2;
    std::string state = "DRAINING";
    std::vector<std::string> history{state};
    bool failed = false;
    int64_t frontier = 0;
    std::vector<int> kept;
    std::vector<uint64_t> generations;
    Blocks sources;
    BlockMap destinations;

    MigrationTransaction(RequestHandle handle, Team team, std::string channel, bool persist)
        : handle(handle), team(std::move(team)), channel(std::move(channel)),
          also_persist_l2(persist) {
        if (this->channel != "auto" && this->channel != "p2p_direct" &&
            this->channel != "kv_pool_relay")
            throw std::invalid_argument("unknown migration channel");
    }

    void rollback(DomainPageManager &pages, TransferCoordinator &io) {
        if (state == "RUNNING") return;
        failed = true;
        if (staging_key_) io.cancel_staging(*staging_key_);
        finish(pages);
    }

    // The scheduler checks pending writers and the compute fence before
    // advancing. Each call crosses at most one transaction boundary.
    template <class RequestState>
    void advance(RequestState &s, DomainPageManager &pages, TransferCoordinator &io, int64_t tick) {
        if (state == "RUNNING") return;
        if (state == "DRAINING") return snapshot(s, pages, io.directory);

        RequestKey key{handle.first, handle.second, epoch_, tick};
        if (state == "SNAPSHOT") {
            MissingPages misses;
            try {
                misses = reserve(pages, io.directory);
            } catch (const std::bad_alloc &) {
                return rollback(pages, io);
            }
            return start(misses, key, io);
        }
        if (state == "TRANSFERRING") {
            if (remaining_) return;
            if (failed) return finish(pages);
            pages.stage(handle, destinations, stage_order_);
            enter("EPOCH_COMMIT");
            return;
        }

        // Verify the entire old lease before changing the active placement.
        if (s.placement.epoch != epoch_ || int64_t(s.committed_kv_frontier) != frontier)
            return rollback(pages, io);
        for (size_t i = 0; i < sources.size(); ++i)
            if (sources[i]->generation != generations[i]) return rollback(pages, io);
        Blocks blocks = sources;
        for (auto [i, dst] : destinations) blocks[i] = dst;
        pages.install(handle, team, frontier, blocks);
        for (size_t i = 0; i < prefixes_.size(); ++i) io.directory.publish(prefixes_[i], blocks[i]);
        for (int i : persist_) io.put(key, prefixes_[i], sources[i]);
        finish(pages);
        s.placement.epoch = epoch_ + 1;
        s.placement.target_team = team;
        s.decode_team = team;
    }
};

}  // namespace dycp
