#pragma once

#include "abi_layout.hpp"

#include <charconv>
#include <functional>
#include <map>
#include <new>

namespace dycp {

// The scheduler is the only writer. Physical addresses stay stable for the
// lifetime of a domain, even when a page is reassigned to a new generation.
enum class Pin { logical, io, migration, compute };

struct PhysicalBlock {
    int rank, block_id;
    uint64_t generation = 0;
    int logical_ref_count = 0, io_pin_count = 0, migration_pin_count = 0;
    int outstanding_compute_fences = 0;
    bool quarantined = false;
    std::function<void()> evict;

    PhysicalBlock(int rank, int id) : rank(rank), block_id(id) {}

    bool recyclable() const {
        return !logical_ref_count && !io_pin_count && !migration_pin_count &&
               !outstanding_compute_fences && !quarantined;
    }

    void allocate() {
        if (!recyclable()) throw std::bad_alloc();
        if (evict) {
            evict();
            evict = {};
        }
        ++generation;
        pin(Pin::logical);
    }

    void pin(Pin kind) { ++counter(kind); }

    void unpin(Pin kind) {
        int &count = counter(kind);
        if (!count) throw std::invalid_argument("unbalanced page unpin");
        --count;
    }

private:
    int &counter(Pin kind) {
        switch (kind) {
            case Pin::logical: return logical_ref_count;
            case Pin::io: return io_pin_count;
            case Pin::migration: return migration_pin_count;
            case Pin::compute: return outstanding_compute_fences;
        }
        throw std::invalid_argument("invalid pin kind");
    }
};

using Blocks = std::vector<PhysicalBlock *>;
using BlockMap = std::map<int, PhysicalBlock *>;
using MissingPages = std::map<int, int>;  // Global block index -> required rank.

struct RankBlockPool {
    int rank;
    std::vector<PhysicalBlock> blocks;

    RankBlockPool(int rank, int count) : rank(rank) {
        if (rank < 0 || count < 0) throw std::invalid_argument("negative rank or pool size");
        blocks.reserve(count);
        for (int i = 0; i < count; ++i) blocks.emplace_back(rank, i);
    }

    int free_count() const {
        return std::count_if(blocks.begin(), blocks.end(),
                             [](const PhysicalBlock &b) { return b.recyclable(); });
    }

    bool has_free(int count) const {
        for (const auto &b : blocks)
            if (b.recyclable() && --count == 0) return true;
        return count == 0;
    }

    // Prefer an uncached block, then reclaim weak L1 entries in physical order.
    Blocks candidates(int count) {
        Blocks free;
        for (bool cached : {false, true}) {
            for (auto &b : blocks) {
                if (bool(b.evict) != cached || !b.recyclable()) continue;
                free.push_back(&b);
                if (--count == 0) return free;
            }
        }
        throw std::bad_alloc();
    }
};

// Multiple words keep the inspection API valid for domains wider than 64 ranks.
struct RankMask {
    std::vector<uint64_t> words;
    void set(int rank) {
        size_t i = rank / 64;
        if (i >= words.size()) words.resize(i + 1);
        words[i] |= uint64_t(1) << (rank % 64);
    }
    void clear(int rank) { words[rank / 64] &= ~(uint64_t(1) << (rank % 64)); }
    bool test(int rank) const {
        return rank >= 0 && size_t(rank / 64) < words.size() &&
               (words[rank / 64] & (uint64_t(1) << (rank % 64)));
    }
};

using BlockSnapshot = std::tuple<uint64_t, int, int, int, int, bool>;

struct LeaseSnapshot {
    RequestHandle handle;
    Team team;
    int64_t frontier;
    std::vector<std::pair<int, int>> pages;
    std::vector<std::tuple<int, int, int>> sources, staged;
};

struct PageSnapshot {
    int block_size;
    std::vector<std::vector<BlockSnapshot>> pools;
    std::vector<LeaseSnapshot> leases;
};

class DomainPageManager {
    struct Lease {
        Team team;
        int64_t frontier = 0;
        Blocks pages;
        // Old owners may be read by synchronous copies. Staged destinations
        // are inactive until promotion commits the new placement epoch.
        BlockMap sources;
        std::vector<std::pair<int, PhysicalBlock *>> staged;
    };

    std::map<RequestHandle, Lease> leases_;

    int page_count(int64_t frontier) const {
        if (frontier < 0) throw std::invalid_argument("negative page frontier");
        int64_t count = frontier / block_size + (frontier % block_size != 0);
        if (count > std::numeric_limits<int>::max()) throw std::bad_alloc();
        return static_cast<int>(count);
    }

    MissingPages missing(const Lease *lease, const Team &team, int64_t frontier) const {
        if (lease && frontier < lease->frontier)
            throw std::invalid_argument("use rollback to decrease the frontier");
        if (registry.members(registry.group_id_for_team(team)) != team)
            throw std::invalid_argument("team must be canonical");
        int n = page_count(frontier);
        int current = lease ? static_cast<int>(lease->pages.size()) : 0;
        int start = lease && lease->team == team ? current : 0;
        MissingPages result;
        for (int i = start; i < n; ++i) {
            int rank = team[i % team.size()];
            if (i >= current || lease->pages[i]->rank != rank) result.emplace_hint(result.end(), i, rank);
        }
        return result;
    }

public:
    const int block_size;
    const BuddyGroupRegistry registry;
    std::vector<RankBlockPool> pools;

    DomainPageManager(int world_size, int blocks_per_rank, int block_size)
        : block_size(block_size), registry(world_size) {
        if (block_size < 1) throw std::invalid_argument("block_size must be positive");
        pools.reserve(world_size);
        for (int rank = 0; rank < world_size; ++rank) pools.emplace_back(rank, blocks_per_rank);
    }
    DomainPageManager(const DomainPageManager &) = delete;
    DomainPageManager &operator=(const DomainPageManager &) = delete;

    bool can_reserve(RequestHandle handle, const Team &team, int64_t frontier,
                     const BlockMap &reuse = {}) const {
        auto it = leases_.find(handle);
        auto delta = missing(it == leases_.end() ? nullptr : &it->second, team, frontier);
        // Recyclable hits still consume capacity once pinned.
        for (auto [index, block] : reuse)
            if (!block->recyclable()) delta.erase(index);
        std::map<int, int> need;
        for (auto [index, rank] : delta) ++need[rank];
        for (auto [rank, count] : need)
            if (!pools[rank].has_free(count)) return false;
        return true;
    }

    BlockMap allocate_pages(const MissingPages &delta) {
        // Preflight every rank and construct the entire result before changing
        // any generation, pin count or directory entry.
        std::map<int, int> counts;
        for (auto [index, rank] : delta) ++counts[rank];
        std::map<int, Blocks> candidates;
        for (auto &[rank, count] : counts) {
            candidates[rank] = pools.at(rank).candidates(count);
            count = 0;
        }
        BlockMap result;
        for (auto [index, rank] : delta)
            result.emplace_hint(result.end(), index, candidates[rank][counts[rank]++]);
        for (auto [index, block] : result) block->allocate();
        return result;
    }

    // Pin all cache hits first, so a later miss never reclaims a hit from
    // the same request. Undo these pins if the full reservation cannot fit.
    BlockMap allocate_with_hits(const BlockMap &hits, const MissingPages &misses) {
        for (auto [i, block] : hits) block->pin(Pin::logical);
        try {
            return allocate_pages(misses);
        } catch (...) {
            for (auto [i, block] : hits) block->unpin(Pin::logical);
            throw;
        }
    }

    void reserve_to_frontier(RequestHandle handle, const Team &team, int64_t frontier) {
        auto [it, inserted] = leases_.try_emplace(handle);
        auto &lease = it->second;
        try {
            if (inserted) lease.team = team;
            if (lease.team != team) throw std::invalid_argument("use redistribute to change team");
            auto delta = missing(&lease, team, frontier);
            if (!delta.empty()) {
                lease.pages.reserve(lease.pages.size() + delta.size());
                for (auto [i, block] : allocate_pages(delta)) lease.pages.push_back(block);
            }
            lease.frontier = frontier;
        } catch (...) {
            if (inserted) leases_.erase(it);
            throw;
        }
    }

    using Move = std::tuple<int, int, int, int>;
    std::vector<Move> redistribute(RequestHandle handle, const Team &team,
                                    const BlockMap &reuse = {}) {
        Lease &lease = leases_.at(handle);
        if (!lease.sources.empty()) throw std::invalid_argument("prior handoff still pending");
        auto misses = missing(&lease, team, lease.frontier);
        for (auto [index, block] : reuse) {
            auto it = misses.find(index);
            if (it == misses.end() || block->rank != it->second || block->quarantined)
                throw std::invalid_argument("invalid handoff replica");
            misses.erase(it);
        }
        std::vector<Move> copies;
        copies.reserve(misses.size());
        BlockMap sources;
        for (auto [i, rank] : misses) sources[i] = lease.pages[i];
        auto changes = allocate_with_hits(reuse, misses);
        for (auto [i, block] : reuse) {
            lease.pages[i]->unpin(Pin::logical);
            lease.pages[i] = block;
        }
        for (auto [i, dst] : changes) {
            auto *src = lease.pages[i];
            src->pin(Pin::migration);
            src->unpin(Pin::logical);
            dst->pin(Pin::migration);
            dst->pin(Pin::io);
            lease.pages[i] = dst;
            copies.emplace_back(src->rank, src->block_id, dst->rank, dst->block_id);
        }
        lease.sources = std::move(sources);
        lease.team = team;
        return copies;
    }

    std::vector<int> finish_redistribution(RequestHandle handle) {
        auto &lease = leases_.at(handle);
        std::vector<int> moved;
        moved.reserve(lease.sources.size());
        for (auto [index, src] : lease.sources) {
            src->unpin(Pin::migration);
            lease.pages[index]->unpin(Pin::migration);
            lease.pages[index]->unpin(Pin::io);
            moved.push_back(index);
        }
        lease.sources.clear();
        return moved;
    }

    void rollback(RequestHandle handle, int64_t frontier) {
        auto &lease = leases_.at(handle);
        if (frontier < 0 || frontier > lease.frontier)
            throw std::invalid_argument("rollback must shrink a reservation");
        int keep = page_count(frontier);
        if (!lease.sources.empty() && lease.sources.rbegin()->first >= keep)
            throw std::invalid_argument("handoff still pending on discarded pages");
        while (lease.pages.size() > size_t(keep)) {
            lease.pages.back()->unpin(Pin::logical);
            lease.pages.pop_back();
        }
        lease.frontier = frontier;
    }

    void release(RequestHandle handle) {
        auto it = leases_.find(handle);
        if (it == leases_.end()) return;
        finish_redistribution(handle);
        rollback(handle, 0);
        leases_.erase(it);
    }

    const Blocks &blocks(RequestHandle handle) const { return leases_.at(handle).pages; }

    std::vector<int> block_table(RequestHandle handle, int rank) const {
        std::vector<int> table;
        for (const auto *b : blocks(handle))
            if (b->rank == rank) table.push_back(b->block_id);
        return table;
    }

    // The caller transfers an already pinned set, including any retained
    // same-rank blocks. No pin count changes during the epoch swap.
    void install(RequestHandle handle, const Team &team, int64_t frontier, Blocks pages) {
        registry.group_id_for_team(team);
        if (pages.size() != size_t(page_count(frontier)))
            throw std::invalid_argument("incorrect page count");
        for (size_t i = 0; i < pages.size(); ++i) {
            auto *b = pages[i];
            if (!b || b->rank != team[i % team.size()] || !b->logical_ref_count || b->quarantined)
                throw std::invalid_argument("invalid page-table binding");
        }
        leases_[handle] = Lease{team, frontier, std::move(pages), {}, {}};
    }

    int active_owner(RequestHandle handle, int index) const {
        return blocks(handle).at(index)->rank;
    }

    void stage(RequestHandle handle, const BlockMap &destinations,
               const std::vector<int> &order = {}) {
        // Python inserts the L1 hits before the misses. Retain that order in
        // the canonical snapshot even when hits lie at larger block indices.
        auto &staged = leases_.at(handle).staged;
        staged.clear();
        if (order.empty()) {
            staged.assign(destinations.begin(), destinations.end());
        } else {
            for (int index : order) staged.emplace_back(index, destinations.at(index));
        }
    }

    RankMask resident_mask(RequestHandle handle, int index) const {
        const auto &lease = leases_.at(handle);
        RankMask mask;
        mask.set(lease.pages.at(index)->rank);
        auto src = lease.sources.find(index);
        if (src != lease.sources.end()) {
            mask.set(src->second->rank);
        } else {
            for (auto [i, dst] : lease.staged)
                if (i == index) mask.set(dst->rank);
        }
        return mask;
    }

    PageSnapshot snapshot() const {
        PageSnapshot state{block_size, {}, {}};
        for (const auto &pool : pools) {
            auto &rank = state.pools.emplace_back();
            rank.reserve(pool.blocks.size());
            for (const auto &b : pool.blocks)
                rank.emplace_back(b.generation, b.logical_ref_count, b.io_pin_count,
                                  b.migration_pin_count, b.outstanding_compute_fences, b.quarantined);
        }
        for (const auto &[handle, lease] : leases_) {
            LeaseSnapshot current{handle, lease.team, lease.frontier, {}, {}, {}};
            for (const auto *b : lease.pages) current.pages.emplace_back(b->rank, b->block_id);
            for (auto [i, b] : lease.sources) current.sources.emplace_back(i, b->rank, b->block_id);
            for (auto [i, b] : lease.staged) current.staged.emplace_back(i, b->rank, b->block_id);
            state.leases.push_back(std::move(current));
        }
        return state;
    }
};

struct PrefixLoad {
    std::vector<std::string> keys;
    std::vector<std::optional<bool>> results;

    void received(int index, bool ok) { results.at(index) = ok; }
    bool complete() const {
        return std::all_of(results.begin(), results.end(),
                           [](const auto &r) { return r.has_value(); });
    }
    int verified() const {
        int n = 0;
        for (auto result : results) {
            if (!result.value_or(false)) break;
            ++n;
        }
        return n;
    }
};

struct PrefixEntry {
    uint64_t prefix_hash;
    std::string prefix_key;
    RankMask l1_rank_mask;
    BlockMap l1_blocks;  // Here the index is a rank.
    std::string l2_state = "UNKNOWN";
    uint64_t sequence;
};

class PrefixDirectory {
    uint64_t next_sequence_ = 0;

    PrefixEntry &entry(const std::string &name) {
        auto it = entries.find(name);
        if (it != entries.end()) return it->second;
        uint64_t hash;
        const auto *end = name.data() + name.size();
        const auto *start = name.data() + (name.rfind('/') + 1);
        auto [pos, err] = std::from_chars(start, end, hash, 16);
        if (err != std::errc() || pos != end) throw std::invalid_argument("invalid prefix hash");
        PrefixEntry value{hash, name, {}, {}, "UNKNOWN", next_sequence_++};
        return entries.emplace(name, std::move(value)).first->second;
    }

public:
    std::string model_ver;
    int block_size;
    std::string dtype;
    std::map<std::string, PrefixEntry> entries;

    PrefixDirectory(std::string model_ver = "tiny", int block_size = 4,
                    std::string dtype = "float32")
        : model_ver(std::move(model_ver)), block_size(block_size), dtype(std::move(dtype)) {}
    PrefixDirectory(const PrefixDirectory &) = delete;
    PrefixDirectory &operator=(const PrefixDirectory &) = delete;

    std::vector<std::string> keys(const Tokens &tokens, int64_t frontier) const {
        return committed_prefix_keys(model_ver, block_size, dtype, tokens, frontier);
    }

    void set_l2(const std::string &name, const std::string &state) {
        if (state != "UNKNOWN" && state != "PUTTING" && state != "AVAILABLE")
            throw std::invalid_argument("invalid L2 state");
        auto &e = entry(name);
        e.l2_state = state;
        if (state == "UNKNOWN" && e.l1_blocks.empty()) entries.erase(name);
    }

    bool available(const std::string &name) const {
        auto it = entries.find(name);
        return it != entries.end() && it->second.l2_state == "AVAILABLE";
    }

    void publish(const std::string &name, PhysicalBlock *block) {
        if (block->quarantined || !block->logical_ref_count)
            throw std::invalid_argument("cannot publish an unleased or quarantined block");
        auto &e = entry(name);
        int rank = block->rank;
        auto old = e.l1_blocks.find(rank);
        if (old != e.l1_blocks.end() && old->second == block) return;
        if (block->evict)
            throw std::invalid_argument("immutable page already belongs to a different prefix");
        if (old != e.l1_blocks.end()) old->second->evict = {};
        e.l1_blocks[rank] = block;
        e.l1_rank_mask.set(rank);
        // map node addresses are stable. An entry can be erased only after
        // removal of its last L1 binding and the last L2 publication.
        block->evict = [this, &e, rank] {
            e.l1_blocks.erase(rank);
            e.l1_rank_mask.clear(rank);
            if (e.l1_blocks.empty() && e.l2_state == "UNKNOWN") entries.erase(e.prefix_key);
        };
    }

    PhysicalBlock *local(const std::string &name, int rank) const {
        auto it = entries.find(name);
        if (it == entries.end() || !it->second.l1_rank_mask.test(rank)) return nullptr;
        return it->second.l1_blocks.at(rank);
    }

    int score(const std::vector<std::string> &keys, const Team &team) const {
        if (team.empty()) throw std::invalid_argument("empty Buddy team");
        int hits = 0;
        for (size_t i = 0; i < keys.size(); ++i)
            if (local(keys[i], team[i % team.size()])) ++hits;
        return hits;
    }

    bool covers(const std::vector<std::string> &keys, const Team &team) const {
        if (team.empty()) throw std::invalid_argument("empty Buddy team");
        for (size_t i = 0; i < keys.size(); ++i)
            if (!available(keys[i]) && !local(keys[i], team[i % team.size()])) return false;
        return true;
    }

    PrefixLoad load(RequestHandle handle, const std::vector<std::string> &keys,
                    const Team &team, DomainPageManager &pages, bool pool_available) const {
        pages.registry.group_id_for_team(team);
        PrefixLoad load;
        BlockMap hits;
        MissingPages missing;
        for (size_t i = 0; i < keys.size(); ++i) {
            int rank = team[i % team.size()];
            auto *hit = local(keys[i], rank);
            if (hit) hits[i] = hit;
            else if (pool_available && available(keys[i])) missing[i] = rank;
            else break;
            load.keys.push_back(keys[i]);
            load.results.emplace_back(hit ? std::optional<bool>(true) : std::nullopt);
        }
        if (load.keys.empty()) return load;

        Blocks bindings(load.keys.size());
        auto destinations = pages.allocate_with_hits(hits, missing);
        for (auto [i, block] : hits) bindings[i] = block;
        for (auto [i, block] : destinations) bindings[i] = block;
        pages.install(handle, team, int64_t(load.keys.size()) * block_size, std::move(bindings));
        return load;
    }
};

}  // namespace dycp
