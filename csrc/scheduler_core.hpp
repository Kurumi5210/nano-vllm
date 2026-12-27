#pragma once

#include "migration.hpp"
#include "planning.hpp"

#include <list>

namespace dycp {

struct SchedulerConfig {
    int world_size, blocks_per_rank, max_tokens_per_rank, long_threshold, long_width;
    bool pre_w_uv, zos_enabled, has_pool, has_peer, prefix_caching, write_through_l2;
    std::string migration_channel;
    std::optional<int64_t> promote_threshold, max_num_seqs;
    bool also_persist_l2;
    // DP minus CP step time and the pause for the configured migration channel.
    std::optional<std::pair<double, double>> promotion_cost;
    std::string model_ver;
};

struct RequestSpec {
    int64_t request_id;
    Tokens prompt_token_ids;
    int64_t max_new_tokens;
    std::optional<int> home_rank;
    std::optional<Team> target_team;
    std::string moe_mode;
    int draft_tokens;
    std::optional<int> eos_token_id;
    int64_t rng_seed;
};

struct Completion {
    RequestKey key;
    int rank, accepted_count;
    Tokens token_ids, draft_tokens;
    std::string status;
};

struct PrefixLookup {
    RequestKey key;
    std::vector<std::string> names;
    std::vector<bool> hits;
};

struct EventBatch {
    std::vector<Completion> completions;
    std::vector<TransferReceipt> receipts, pool_receipts, peer_receipts;
    std::vector<PrefixLookup> lookups;
};

struct RequestState {
    RequestHandle handle;
    RequestSpec spec;
    Placement placement;
    Team decode_team;
    int64_t committed_kv_frontier = 0, reserved_kv_frontier = 0;
    Tokens generated, draft_tokens;
    std::optional<LogicalQueryPlan> pending;
    std::vector<PeerCopyCmd> handoff;
    bool aborted = false;
    std::string status = "RUNNING";
    std::optional<LogicalQueryPlan> following;
    int prefix_blocks = 0;
};

struct CanonicalState {
    int64_t tick;
    std::vector<RequestState> requests;
    std::map<int64_t, int64_t> incarnations;
    std::map<RequestHandle, Tokens> outputs;
    PageSnapshot pages;
};

// The scheduler is a single writer. Neither the state nor a continuation
// between action waves owns Python objects or calls into a transport.
class SchedulerCore {
    using Transaction = std::shared_ptr<MigrationTransaction>;
    struct Request : RequestState {
        bool admitted = false;
        std::optional<RequestKey> lookup, fence;
        std::shared_ptr<PrefixLoad> load;
        int64_t load_tick = 0;
        Transaction migration;
    };
    using Requests = std::list<Request>;
    using Footprint = std::map<int, int64_t>;
    using Usage = std::vector<int64_t>;

    // A wave can interrupt migration or prefix admission. Keep the cursor
    // and budget so resuming never repeats a transition or reorders requests.
    struct Window {
        Requests::iterator next;
        std::map<RequestKey, Completion> hints;
        std::vector<int> budget;
        Usage usage;
        std::vector<LogicalQueryPlan> queries;
        std::vector<PeerCopyCmd> copies;

        Window(Requests::iterator start, const SchedulerConfig &cfg, std::vector<Completion> overlap)
            : next(start), budget(cfg.world_size, cfg.max_tokens_per_rank) {
            for (auto &hint : overlap) hints[hint.key] = std::move(hint);
        }
    };

    const ModelSpec spec;
    const SchedulerConfig cfg;
    Requests requests;
    std::map<RequestHandle, Requests::iterator> active;
    std::map<int64_t, int64_t> incarnations;
    std::map<RequestKey, Blocks> compute;
    int64_t admitted = 0;
    std::optional<Window> window;

    void require_idle() const {
        if (window) throw std::logic_error("cannot mutate a suspended scheduler window");
    }

    Team buddy(int home, int width) const {
        Team team(width);
        std::iota(team.begin(), team.end(), home / width * width);
        return team;
    }

    void place(Request &s, const std::vector<std::string> &keys) const {
        const auto &r = s.spec;
        const auto &registry = pages.registry;
        if (r.target_team) registry.group_id_for_team(*r.target_team);
        Team team = r.target_team.value_or(Team{});
        int width = int64_t(r.prompt_token_ids.size()) >= cfg.long_threshold ? cfg.long_width : 1;
        int home;
        if (r.home_rank) {
            home = *r.home_rank;
            registry.group_id_for_team({home});
        } else {
            std::vector<int> load(cfg.world_size);
            for (const auto &state : requests) ++load[state.placement.home_rank];
            auto least_loaded = [&](const Team &members) {
                return *std::min_element(members.begin(), members.end(),
                                         [&](int a, int b) { return load[a] < load[b]; });
            };
            if (team.empty() && cfg.prefix_caching) {
                std::pair<int, int> best{-1, 0};
                for (const auto &candidate : registry.groups) {
                    if (int(candidate.size()) != width) continue;
                    auto score = std::make_pair(prefix_dir.score(keys, candidate),
                                                -load[least_loaded(candidate)]);
                    if (score > best) {
                        team = candidate;
                        best = score;
                    }
                }
            }
            home = least_loaded(team.empty() ? registry.groups.back() : team);
        }
        if (team.empty()) team = buddy(home, width);
        if (!std::binary_search(team.begin(), team.end(), home))
            throw std::invalid_argument("home rank must be a member of the decode team");
        s.placement = Placement(0, home, {home}, {}, r.moe_mode);
        s.decode_team = std::move(team);
    }

    Request *find(RequestHandle handle) {
        auto it = active.find(handle);
        return it == active.end() ? nullptr : &*it->second;
    }

    void release(Request &s) {
        if (s.migration) s.migration->rollback(pages, io);
        if (s.lookup || s.fence) io.enqueue(Forget{s.handle});
        if (s.admitted) --admitted;
        pages.release(s.handle);
        auto node = active.extract(s.handle);
        requests.erase(node.mapped());
    }

    void publish(const Request &s, const RequestKey &key, int64_t frontier,
                 const std::vector<int> &moved) {
        if (!cfg.prefix_caching && !cfg.write_through_l2) return;
        size_t start = s.committed_kv_frontier / spec.block_size;
        if (size_t(frontier / spec.block_size) <= start && moved.empty()) return;
        Tokens tokens = s.spec.prompt_token_ids;
        tokens.insert(tokens.end(), s.generated.begin(), s.generated.end());
        auto names = prefix_dir.keys(tokens, frontier);
        const auto &blocks = pages.blocks(s.handle);
        for (int i : moved)
            if (size_t(i) < start) prefix_dir.publish(names[i], blocks[i]);
        for (size_t i = start; i < names.size(); ++i) {
            prefix_dir.publish(names[i], blocks[i]);
            if (cfg.write_through_l2 && !prefix_dir.available(names[i]))
                io.put(key, names[i], blocks[i]);
        }
    }

    static void verify(const LogicalQueryPlan &q, const Completion &event) {
        if (event.status != "ok")
            throw std::runtime_error("worker failed for request " + std::to_string(q.key.request_id));
        int emitted = event.token_ids.size(), accepted = event.accepted_count;
        if (q.sample) {
            int limit = q.is_prefill ? 1 : std::min<uint64_t>(q.remaining_tokens, q.q_len());
            int drafts = q.is_prefill ? 0 : q.q_len() - 1;
            if (emitted < 1 || emitted > limit || accepted < 0 || accepted > drafts)
                throw std::invalid_argument("invalid verification result");
            if (emitted != accepted + 1 &&
                !(emitted == accepted && event.token_ids.back() == q.eos_token_id))
                throw std::invalid_argument("emitted length disagrees with accepted draft count");
            if (!std::equal(event.token_ids.begin(), event.token_ids.begin() + accepted,
                            q.token_ids.begin() + 1))
                throw std::invalid_argument("invalid accepted draft prefix");
        } else if (emitted || accepted) {
            throw std::invalid_argument("partial prefill cannot sample");
        }
        if (int(event.draft_tokens.size()) > q.draft_width)
            throw std::invalid_argument("completion exceeds draft width");
    }

    void complete(const Completion &event) {
        auto *s = find(event.key.handle());
        if (!s || !s->pending || s->pending->key != event.key ||
            event.rank != s->placement.home_rank) return;
        const auto &q = *s->pending;
        if (!s->aborted) verify(q, event);
        for (auto *page : compute.at(q.key)) page->unpin(Pin::compute);
        compute.erase(q.key);
        auto moved = pages.finish_redistribution(s->handle);
        if (s->aborted) {
            // The following window can still be writing the old incarnation.
            if (!s->following) return release(*s);
            s->pending = std::exchange(s->following, std::nullopt);
            return;
        }

        s->generated.insert(s->generated.end(), event.token_ids.begin(), event.token_ids.end());
        int64_t frontier = s->committed_kv_frontier +
                           (q.is_prefill ? q.q_len() : int64_t(event.token_ids.size()));
        publish(*s, q.key, frontier, moved);
        if (int64_t(s->generated.size()) == s->spec.max_new_tokens ||
            (!s->generated.empty() && s->generated.back() == s->spec.eos_token_id)) {
            outputs.emplace(s->handle, std::move(s->generated));
            return release(*s);
        }

        // Rebase the already launched window on the accepted prefix.
        s->pending = std::exchange(s->following, std::nullopt);
        int64_t reserved = frontier;
        if (s->pending) {
            reserved += s->pending->q_len();
            s->pending->committed_kv_frontier = frontier;
            s->pending->reserved_kv_frontier = reserved;
            s->pending->remap_key.reset();
        }
        pages.rollback(s->handle, reserved);
        s->committed_kv_frontier = frontier;
        s->reserved_kv_frontier = reserved;
        s->draft_tokens = event.draft_tokens;
    }

    void finish_copy(const TransferReceipt &r) {
        auto *s = find(r.key.handle());
        if (!s || r.dst_generation < 0) return;
        auto &moves = s->handoff;
        auto it = std::find_if(moves.begin(), moves.end(), [&](const auto &c) {
            return c.key == r.key && c.src_block == r.ticket &&
                   c.dst_generation == uint64_t(r.dst_generation);
        });
        if (it == moves.end()) return;
        if (r.status != "ok" || r.expected_bytes < 0 || r.actual_bytes != r.expected_bytes ||
            uint64_t(r.expected_bytes) != it->expected_bytes)
            throw std::runtime_error("incomplete synchronous handoff");
        moves.erase(it);
        if (!moves.empty()) return;
        auto moved = pages.finish_redistribution(s->handle);
        if (s->aborted) return release(*s);
        if (cfg.prefix_caching) {
            auto keys = prefix_dir.keys(s->spec.prompt_token_ids, s->committed_kv_frontier);
            const auto &blocks = pages.blocks(s->handle);
            for (int i : moved)
                if (size_t(i) < keys.size()) prefix_dir.publish(keys[i], blocks[i]);
        }
    }

    std::vector<std::string> prompt_keys(const Request &s) const {
        const auto &tokens = s.spec.prompt_token_ids;
        return prefix_dir.keys(tokens, tokens.size());
    }

    // Include the largest future DP and striped footprints so admitting a
    // prompt cannot strand the whole domain at the next page boundary.
    Footprint peak_pages(const Request &s, const Team &team) const {
        int64_t b = spec.block_size, n = s.spec.prompt_token_ids.size();
        int64_t cached = s.prefix_blocks;
        if (cfg.prefix_caching && !cached && s.generated.empty()) {
            if (s.load) cached = s.load->keys.size();
            else if (!s.admitted && n % b <= 1) {
                auto keys = prompt_keys(s);
                if (prefix_dir.covers(keys, team)) cached = keys.size();
            }
        }
        Footprint peak;
        if ((s.generated.empty() || s.placement.target_team != team) &&
            (!cached || cached * b < n - 1))
            peak[s.placement.home_rank] = (n + b - 1) / b;
        if (s.spec.max_new_tokens > 1 || cfg.prefix_caching) {
            // The last sample never becomes a model input.
            uint64_t tokens = uint64_t(s.spec.max_new_tokens - 1) + n;
            uint64_t blocks = (tokens + b - 1) / b;
            for (size_t i = 0; i < team.size(); ++i) {
                uint64_t count = blocks / team.size() + (i < blocks % team.size());
                // Counts above capacity are equivalent for admission, including
                // a generation limit too large for signed frontier arithmetic.
                int64_t needed = std::min(count, uint64_t(cfg.blocks_per_rank) + 1);
                auto &total = peak[team[i]];
                total = std::max(total, needed);
            }
        }
        return peak;
    }

    static void add(Usage &usage, const Footprint &peak) {
        for (auto [rank, count] : peak) usage[rank] += count;
    }

    Usage usage(const Request *exclude = nullptr) const {
        Usage total(cfg.world_size);
        for (const auto &s : requests)
            if (s.admitted && &s != exclude) add(total, peak_pages(s, s.decode_team));
        return total;
    }

    bool fits(const Footprint &peak, const Usage &used) const {
        // A failed striped load can increase the DP peak at one home.
        // Only check the ranks touched by this candidate.
        for (auto [rank, count] : peak)
            if (count > cfg.blocks_per_rank - used[rank]) return false;
        return true;
    }

    void start_migration(Request &s, const Team &team, const std::string &channel, bool persist) {
        const auto &registry = pages.registry;
        if (registry.members(registry.group_id_for_team(team)) != team || team.size() <= 1 ||
            !std::binary_search(team.begin(), team.end(), s.placement.home_rank) ||
            s.placement.target_team.size() != 1 || s.status != "RUNNING" || s.aborted ||
            (s.generated.empty() && !(s.pending && s.pending->sample)))
            throw std::invalid_argument(
                "promotion requires an active DP decode and a Buddy team containing home");
        s.migration = std::make_shared<MigrationTransaction>(s.handle, team, channel, persist);
        new_migrations.push_back(s.migration);
        s.status = s.migration->state;
    }

    void progress_migration(Request &s) {
        if (s.aborted) return;
        if (!s.migration && (cfg.promote_threshold || cfg.promotion_cost) && cfg.long_width > 1 &&
            !s.generated.empty() && s.decode_team.size() == 1 &&
            s.committed_kv_frontier >= cfg.promote_threshold.value_or(0)) {
            auto remaining = s.spec.max_new_tokens - int64_t(s.generated.size());
            if (!cfg.promotion_cost ||
                remaining * cfg.promotion_cost->first > cfg.promotion_cost->second)
                start_migration(s, buddy(s.placement.home_rank, cfg.long_width),
                                cfg.migration_channel, cfg.also_persist_l2);
        }
        auto &txn = s.migration;
        if (!txn || txn->state == "RUNNING" || s.pending || !s.handoff.empty()) return;
        if (txn->state == "EPOCH_COMMIT" && !fits(peak_pages(s, txn->team), usage(&s)))
            txn->rollback(pages, io);

        auto step = [this, &s](int64_t ready) {
            if (ready) s.migration->advance(s, pages, io, tick);
            s.status = s.migration->state;
        };
        if (txn->state == "DRAINING" && s.fence) io.enqueue(CheckFence{*s.fence}, step);
        else step(1);
    }

    void loaded(Request &s) {
        auto load = std::move(s.load);
        s.prefix_blocks = load->verified();
        int64_t frontier = int64_t(s.prefix_blocks) * spec.block_size;
        pages.rollback(s.handle, frontier);
        const auto &blocks = pages.blocks(s.handle);
        for (int i = 0; i < s.prefix_blocks; ++i) prefix_dir.publish(load->keys[i], blocks[i]);
        // Even an exact hit needs the last prompt row to produce logits.
        s.committed_kv_frontier = std::min(frontier, int64_t(s.spec.prompt_token_ids.size()) - 1);
        s.reserved_kv_frontier = frontier;
        s.status = "RUNNING";
    }

    void start_prefix(Request &s) {
        auto load = std::make_shared<PrefixLoad>(
            prefix_dir.load(s.handle, prompt_keys(s), s.decode_team, pages, io.has_pool));
        if (load->keys.empty()) return;
        s.load = load;
        s.load_tick = tick;
        s.status = "LOADING_KV";
        s.placement.target_team = s.decode_team;
        s.reserved_kv_frontier = int64_t(load->keys.size()) * spec.block_size;
        RequestKey key{s.handle.first, s.handle.second, s.placement.epoch, tick};
        const auto &blocks = pages.blocks(s.handle);
        for (size_t i = 0; i < load->keys.size(); ++i) {
            if (load->results[i].has_value()) continue;
            // Aborting a load drops the request, but its DMA may still retire.
            io.get(key, load->keys[i], blocks[i], [load, i](bool ok) { load->received(i, ok); });
        }
    }

    std::optional<LogicalQueryPlan> candidate(const Request &s, const Window &w) const {
        const auto &r = s.spec;
        int64_t frontier = s.committed_kv_frontier;
        int64_t generated = s.generated.size();
        const Tokens *last = &s.generated, *drafts = &s.draft_tokens;
        LogicalQueryPlan q;
        if (s.pending) {
            const auto &prev = *s.pending;
            const auto it = w.hints.find(prev.key);
            if (!cfg.zos_enabled || s.following || it == w.hints.end()) return std::nullopt;
            const auto &hint = it->second;
            if (hint.rank != s.placement.home_rank || hint.key.prev_tick != tick - 1 ||
                hint.status != "ok") return std::nullopt;
            generated += hint.token_ids.size();
            if (!hint.token_ids.empty()) last = &hint.token_ids;
            drafts = &hint.draft_tokens;
            if (generated >= r.max_new_tokens || (generated && last->back() == r.eos_token_id))
                return std::nullopt;
            if (prev.is_prefill) frontier += prev.q_len();
            else q.remap_key = prev.key;
        }
        int64_t n = r.prompt_token_ids.size();
        int64_t remaining = r.max_new_tokens - generated;
        q.read_only_kv = !generated && int64_t(s.prefix_blocks) * spec.block_size == n;
        if (!generated) {
            if (frontier >= n) return std::nullopt;  // Incomplete overlap feedback.
            int64_t end = std::min(n, frontier + cfg.max_tokens_per_rank);
            q.token_ids.assign(r.prompt_token_ids.begin() + frontier, r.prompt_token_ids.begin() + end);
            q.sample = end == n;
            q.is_prefill = !(s.prefix_blocks && n - frontier == 1);
        } else {
            int64_t width = std::min<int64_t>(remaining, cfg.max_tokens_per_rank) - 1;
            q.token_ids.push_back(last->back());
            q.token_ids.insert(q.token_ids.end(), drafts->begin(),
                               drafts->begin() + std::min<int64_t>(width, drafts->size()));
        }
        q.placement = s.placement;
        Team team = q.is_prefill ? Team{s.placement.home_rank} : s.decode_team;
        if (team != q.placement.target_team) {
            if (s.pending) return std::nullopt;  // Never move pages under a pending writer.
            ++q.placement.epoch;
            q.placement.target_team = std::move(team);
        }
        q.key = {s.handle.first, s.handle.second, q.placement.epoch, tick};
        q.committed_kv_frontier = frontier;
        q.reserved_kv_frontier = frontier + q.q_len() + (q.remap_key ? s.pending->q_len() : 0);
        q.draft_width = r.draft_tokens;
        q.remaining_tokens = remaining;
        q.eos_token_id = r.eos_token_id;
        q.rng_seed = r.rng_seed;
        return q;
    }

    BlockMap replicas(const Request &s, const Team &team) const {
        BlockMap reuse;
        if (!cfg.prefix_caching || s.placement.target_team == team) return reuse;
        auto keys = prefix_dir.keys(s.spec.prompt_token_ids, s.committed_kv_frontier);
        for (size_t i = 0; i < keys.size(); ++i) {
            int rank = team[i % team.size()];
            if (pages.active_owner(s.handle, i) == rank) continue;
            if (auto *block = prefix_dir.local(keys[i], rank)) reuse[i] = block;
        }
        return reuse;
    }

    void handoff(const LogicalQueryPlan &q, const BlockMap &reuse, std::vector<PeerCopyCmd> &out) {
        auto moves = pages.redistribute(q.key.handle(), q.placement.target_team, reuse);
        for (auto [src, old, dst, next] : moves)
            out.push_back({q.key, src, old, pages.pools[src].blocks[old].generation,
                           dst, next, pages.pools[dst].blocks[next].generation, io.block_bytes});
    }

    void schedule(Request &s, Window &w) {
        Footprint peak;
        auto admit = [&] {
            add(w.usage, peak);
            ++admitted;
            s.admitted = true;
        };
        if (!s.admitted) {
            if (cfg.max_num_seqs && admitted >= *cfg.max_num_seqs) return;
            peak = peak_pages(s, s.decode_team);
            if (!fits(peak, w.usage)) return;
            if (cfg.prefix_caching) {
                try {
                    start_prefix(s);
                } catch (const std::bad_alloc &) {
                    return;
                }
                if (s.load) {
                    admit();
                    if (!s.load->complete()) return;
                    loaded(s);
                }
            }
        }

        auto query = candidate(s, w);
        if (!query) return;
        auto &q = *query;
        const auto &team = q.placement.target_team;
        for (int rank : team)
            if (w.budget[rank] < q.q_len()) return;
        // A timed-out source read can outlive a logical rollback.
        auto frontier = s.committed_kv_frontier;
        if (!s.pending && frontier % spec.block_size && !q.read_only_kv &&
            pages.blocks(s.handle).at(frontier / spec.block_size)->io_pin_count) return;

        auto reuse = replicas(s, team);
        if (!pages.can_reserve(s.handle, team, q.reserved_kv_frontier, reuse)) {
            // A copy-only tick may free the only page available for decode.
            if (team.size() == 1 || s.placement.target_team == team ||
                !pages.can_reserve(s.handle, team, q.committed_kv_frontier, reuse)) return;
            handoff(q, reuse, s.handoff);
            s.placement = q.placement;
            w.copies.insert(w.copies.end(), s.handoff.begin(), s.handoff.end());
            if (!s.handoff.empty() || !pages.can_reserve(s.handle, team, q.reserved_kv_frontier))
                return;
        }
        if (!s.admitted) admit();
        if (s.placement.target_team != team) handoff(q, reuse, w.copies);
        pages.reserve_to_frontier(s.handle, team, q.reserved_kv_frontier);
        // Pin the exact table for this tick. A following reservation can
        // extend the lease before this window reaches retirement.
        auto &blocks = compute[q.key];
        blocks = pages.blocks(s.handle);
        for (auto *block : blocks) block->pin(Pin::compute);
        for (int rank : team) w.budget[rank] -= q.q_len();
        s.placement = q.placement;
        s.reserved_kv_frontier = q.reserved_kv_frontier;
        if (s.pending) s.following = q;
        else s.pending = q;
        w.queries.push_back(std::move(q));
    }

public:
    DomainPageManager pages;
    PrefixDirectory prefix_dir;
    TransferCoordinator io;
    int64_t tick = 0;
    std::map<RequestHandle, Tokens> outputs;
    std::vector<Transaction> new_migrations;

    SchedulerCore(ModelSpec model, SchedulerConfig config)
        : spec(std::move(model)), cfg(std::move(config)),
          pages(cfg.world_size, cfg.blocks_per_rank, spec.block_size),
          prefix_dir(cfg.model_ver, spec.block_size, spec.dtype),
          io(prefix_dir, cfg.has_pool, cfg.has_peer,
             uint64_t(spec.num_layers) * spec.block_size *
             (uint64_t(spec.kv_lora_rank) + spec.qk_rope_head_dim) * 4) {
        if (cfg.long_width < 1 || cfg.long_width > cfg.world_size ||
            (cfg.long_width & (cfg.long_width - 1)))
            throw std::invalid_argument("invalid Buddy team");
        if (cfg.max_tokens_per_rank < 1) throw std::invalid_argument("token budget must be positive");
        if (spec.dtype != "float32")
            throw std::invalid_argument("the reference worker uses float32");
        if (cfg.max_num_seqs && *cfg.max_num_seqs < 1)
            throw std::invalid_argument("max_num_seqs must be positive");
    }

    bool has_pending() const { return !requests.empty(); }
    bool waiting() const {
        return io.pending() || std::any_of(requests.begin(), requests.end(), [](const auto &s) {
            return s.lookup || s.load || s.status != "RUNNING";
        });
    }

    std::pair<RequestHandle, std::vector<std::string>> submit(RequestSpec request) {
        require_idle();
        int64_t id = request.request_id;
        auto it = incarnations.find(id);
        int64_t prev = it == incarnations.end() ? 0 : it->second;
        if (auto *old = find({id, prev}); old && !old->aborted)
            throw std::invalid_argument("request id is already active");
        if (request.prompt_token_ids.empty() || request.max_new_tokens < 1 ||
            request.draft_tokens < 0 || request.draft_tokens > 3)
            throw std::invalid_argument("invalid request");
        for (int token : request.prompt_token_ids)
            if (token < 0 || token >= spec.vocab_size)
                throw std::invalid_argument("prompt token outside vocabulary");

        Request s;
        s.spec = std::move(request);
        s.handle = {id, prev + 1};
        std::vector<std::string> keys;
        if (cfg.prefix_caching) keys = prompt_keys(s);
        place(s, keys);
        if (!io.has_pool) keys.clear();
        if (!keys.empty()) s.lookup = RequestKey{id, prev + 1, 0, tick};
        auto added = requests.insert(requests.end(), std::move(s));
        active.emplace(added->handle, added);
        incarnations[id] = prev + 1;
        return {added->handle, std::move(keys)};
    }

    void abort(RequestHandle handle) {
        require_idle();
        auto *s = find(handle);
        if (!s) return;
        if (!s->pending && s->handoff.empty()) release(*s);
        else s->aborted = true;
    }

    void abort_all() {
        for (auto it = requests.begin(); it != requests.end();) abort((it++)->handle);
    }

    bool record_fence(const RequestKey &key) {
        require_idle();
        auto *s = find(key.handle());
        if (!s || !compute.count(key)) return false;
        s->fence = key;
        return true;
    }

    void promote(RequestHandle handle, const Team &team, const std::string &channel, bool persist) {
        require_idle();
        auto *s = find(handle);
        if (!s) throw std::out_of_range("unknown request handle");
        start_migration(*s, team, channel, persist);
    }

    void retire(const EventBatch &events, bool begin_tick = false) {
        require_idle();
        for (const auto &result : events.lookups) {
            auto *s = find(result.key.handle());
            if (!s || s->lookup != result.key) continue;
            s->lookup.reset();
            if (result.names.size() != result.hits.size())
                throw std::invalid_argument("incomplete lookup");
            for (size_t i = 0; i < result.names.size(); ++i) {
                const auto &name = result.names[i];
                auto it = prefix_dir.entries.find(name);
                if (it == prefix_dir.entries.end() || it->second.l2_state != "PUTTING")
                    prefix_dir.set_l2(name, result.hits[i] ? "AVAILABLE" : "UNKNOWN");
            }
        }
        for (const auto &r : events.pool_receipts) io.receive(false, r);
        for (const auto &r : events.peer_receipts) io.receive(true, r);
        for (const auto &r : events.receipts) finish_copy(r);
        for (const auto &event : events.completions) complete(event);
        if (begin_tick) ++tick;
    }

    void progress_prefixes() {
        require_idle();
        // A later submission may have bypassed an earlier one. Publish
        // simultaneous completions in load order, as the directory is shared.
        std::vector<Request *> ready;
        for (auto &s : requests)
            if (s.load && s.load->complete()) ready.push_back(&s);
        std::stable_sort(ready.begin(), ready.end(), [](const Request *a, const Request *b) {
            return a->load_tick < b->load_tick;
        });
        for (auto *s : ready) loaded(*s);
    }

    void begin_window(std::vector<Completion> overlap) {
        if (window) throw std::logic_error("unfinished scheduler window");
        progress_prefixes();
        window.emplace(requests.begin(), cfg, std::move(overlap));
    }

    // A null result suspends this tick only until the driver has serviced
    // the queued actions. Async receipts themselves are polled on later ticks.
    std::optional<StepPlan> advance_plan() {
        if (!window || !io.actions.empty()) throw std::logic_error("scheduler not ready");
        auto &w = *window;
        if (w.usage.empty()) {
            while (w.next != requests.end()) {
                progress_migration(*w.next++);
                if (!io.actions.empty()) return std::nullopt;
            }
            w.usage = usage();
            w.next = requests.begin();
        }
        while (w.next != requests.end()) {
            auto &s = *w.next;
            // A failed GET submission may have completed the load immediately.
            if (s.load && s.load->complete()) loaded(s);
            if (s.status == "RUNNING" && s.handoff.empty() && !s.aborted && !s.lookup)
                schedule(s, w);
            if (!io.actions.empty()) return std::nullopt;
            ++w.next;
        }
        auto plan = build_plan(tick, w.queries, w.copies, pages, spec, cfg.pre_w_uv);
        window.reset();
        return plan;
    }

    std::optional<std::string> advance_bytes() {
        auto plan = advance_plan();
        if (!plan) return std::nullopt;
        return pack_step_plan(*plan, pages.registry);
    }

    CanonicalState snapshot() const {
        CanonicalState state{tick, {}, incarnations, outputs, pages.snapshot()};
        state.requests.reserve(requests.size());
        for (const auto &request : requests) state.requests.push_back(request);
        return state;
    }
};

}  // namespace dycp
