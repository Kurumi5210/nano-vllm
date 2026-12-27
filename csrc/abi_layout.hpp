#pragma once

// Plan v1. Values here own their storage. The host struct layout, alignment and
// byte order never appear on the wire (see nano_dycp/core/abi.py).
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace dycp {

using Team = std::vector<int>;
using Tokens = std::vector<int>;
using RequestHandle = std::pair<int64_t, int64_t>;

struct RequestKey {
    int64_t request_id = 0, incarnation = 0, placement_epoch = 0, prev_tick = 0;
    std::string model_role = "target";

    RequestHandle handle() const { return {request_id, incarnation}; }
    auto fields() const {
        return std::tie(request_id, incarnation, placement_epoch, prev_tick, model_role);
    }
    bool operator==(const RequestKey &other) const { return fields() == other.fields(); }
    bool operator!=(const RequestKey &other) const { return !(*this == other); }
    bool operator<(const RequestKey &other) const { return fields() < other.fields(); }
};

struct ModelSpec {
    int num_layers = 3, hidden_size = 64, num_heads = 4, kv_lora_rank = 32;
    int qk_rope_head_dim = 4, v_head_dim = 8, top_k = 2, vocab_size = 127, block_size = 4;
    std::string dtype = "float32";
};

struct BuddyGroupRegistry {
    int world_size;
    std::vector<Team> groups;

    explicit BuddyGroupRegistry(int world) : world_size(world) {
        if (world <= 0 || (world & (world - 1)))
            throw std::invalid_argument("world_size must be a positive power of two");
        for (int width = 1;; width *= 2) {
            for (int start = 0; start < world; start += width) {
                Team &team = groups.emplace_back(width);
                std::iota(team.begin(), team.end(), start);
            }
            if (width == world) break;
        }
    }

    int group_id_for_team(const Team &team) const {
        if (team.empty() || team.size() > groups.back().size())
            throw std::invalid_argument("invalid Buddy team");
        if (!std::is_sorted(team.begin(), team.end())) {
            Team sorted = team;
            std::sort(sorted.begin(), sorted.end());
            return group_id_for_team(sorted);
        }
        // All narrower widths together have 2 * (W - W / width) groups.
        int width = static_cast<int>(team.size());
        if ((width & (width - 1)) || team.front() < 0 || team.front() >= world_size)
            throw std::invalid_argument("invalid Buddy team");
        int id = 2 * (world_size - world_size / width) + team.front() / width;
        if (groups[id] != team) throw std::invalid_argument("invalid Buddy team");
        return id;
    }

    const Team &members(int id) const {
        if (id < 0 || static_cast<size_t>(id) >= groups.size())
            throw std::invalid_argument("invalid Buddy group");
        return groups[id];
    }

    int local_rank(int id, int rank) const {
        const Team &team = members(id);
        if (rank < team.front() || rank > team.back())
            throw std::invalid_argument("rank outside team");
        return rank - team.front();
    }
};

struct Placement {
    int64_t epoch = 0;
    int home_rank = 0;
    Team target_team, draft_team;
    std::string moe_mode = "replicated";

    Placement() = default;
    Placement(int64_t epoch, int home, Team target, Team draft = {},
              std::string mode = "replicated")
        : epoch(epoch), home_rank(home), target_team(std::move(target)),
          draft_team(draft.empty() ? Team{home} : std::move(draft)), moe_mode(std::move(mode)) {
        for (auto *team : {&target_team, &draft_team}) {
            std::sort(team->begin(), team->end());
            if (team->empty() || team->front() < 0 ||
                std::adjacent_find(team->begin(), team->end()) != team->end())
                throw std::invalid_argument("team ranks must be unique and nonnegative");
        }
        if (epoch < 0 || !std::binary_search(target_team.begin(), target_team.end(), home))
            throw std::invalid_argument("invalid epoch or placement home");
        if (moe_mode != "replicated" && moe_mode != "home_only")
            throw std::invalid_argument("unknown MoE mode");
    }
};

struct LogicalQueryPlan {
    RequestKey key;
    Placement placement;
    Tokens token_ids;
    uint64_t committed_kv_frontier = 0, reserved_kv_frontier = 0;
    bool is_padding = false, is_prefill = false, sample = true;
    int draft_width = 0;
    uint64_t remaining_tokens = 1;
    std::optional<int> eos_token_id;
    int64_t rng_seed = 0;
    std::optional<RequestKey> remap_key;
    bool read_only_kv = false;

    int q_len() const { return static_cast<int>(token_ids.size()); }
};

struct PeerCopyCmd {
    RequestKey key;
    int src_rank, src_block;
    uint64_t src_generation;
    int dst_rank, dst_block;
    uint64_t dst_generation, expected_bytes;
};

struct TransferGetCmd {
    RequestKey key;
    std::string prefix_key;
    int dst_rank, dst_block;
    uint64_t dst_generation, expected_bytes;
};

struct TransferPutCmd {
    RequestKey key;
    std::string prefix_key;
    int src_rank, src_block;
    uint64_t src_generation, expected_bytes;
};

using TransferCmd = std::variant<PeerCopyCmd, TransferGetCmd, TransferPutCmd>;

struct RankPlan {
    int rank = 0, world_size = 0;
    std::vector<LogicalQueryPlan> queries;
    std::vector<std::vector<int>> block_tables;
    std::vector<std::pair<int, std::vector<int>>> per_group_merge_indices;
    std::vector<TransferCmd> transfer_cmds;
    int ep_capacity = 0, max_draft_tokens = 0;
    bool pre_w_uv = true;
};

struct CollectiveOp {
    uint64_t tick;
    int phase, layer_id;
    uint32_t group_id, ordinal;
    std::string op_kind;
    std::optional<int> group_src;
    std::vector<int> shape;
    std::string dtype;

    auto order_key() const { return std::tie(tick, phase, layer_id, group_id, ordinal); }
};

struct StepPlan {
    uint64_t tick;
    std::vector<RankPlan> rank_plans;
    std::vector<CollectiveOp> schedule;
};

namespace blake2b {
// RFC 7693, sections 2.6 and 3.1-3.3. The digest length is part of the
// parameter block, so this cannot be computed by truncating BLAKE2b-512.
using Word = uint64_t;
constexpr Word iv[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
    0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};
constexpr uint8_t sigma[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
};

inline Word rotr(Word x, int n) { return (x >> n) | (x << (64 - n)); }

inline void mix(Word &a, Word &b, Word &c, Word &d, Word x, Word y) {
    a = a + b + x;
    d = rotr(d ^ a, 32);
    c += d;
    b = rotr(b ^ c, 24);
    a = a + b + y;
    d = rotr(d ^ a, 16);
    c += d;
    b = rotr(b ^ c, 63);
}

inline void compress(Word *h, const Word *m, Word bytes, bool final) {
    Word v[16];
    std::copy_n(h, 8, v);
    std::copy_n(iv, 8, v + 8);
    v[12] ^= bytes;
    if (final) v[14] = ~v[14];
    for (int round = 0; round < 12; ++round) {
        const auto &s = sigma[round % 10];
        mix(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        mix(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        mix(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        mix(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        mix(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        mix(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        mix(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        mix(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}
}  // namespace blake2b

template <typename Token>
inline uint64_t chain_block_hash(uint64_t previous_hash, const Token *tokens, int block_size) {
    if (block_size <= 0) throw std::invalid_argument("hashing requires one complete block");
    uint64_t h[8];
    std::copy_n(blake2b::iv, 8, h);
    h[0] ^= 0x01010008;  // depth=fanout=1, key length=0, digest length=8
    std::array<uint64_t, 16> message{};
    message[0] = previous_hash;
    uint64_t bytes = 8;
    for (int i = 0; i < block_size; ++i) {
        if (bytes % 128 == 0) {
            blake2b::compress(h, message.data(), bytes, false);
            message.fill(0);
        }
        if constexpr (std::is_signed_v<Token>) {
            if (tokens[i] < 0) throw std::invalid_argument("negative token in block hash");
        }
        // Two little-endian u32 tokens per word.
        message[bytes / 8 % 16] |= uint64_t(tokens[i]) << (8 * (bytes % 8));
        bytes += 4;
    }
    blake2b::compress(h, message.data(), bytes, true);
    return h[0];
}

template <typename Token>
inline uint64_t chain_block_hash(uint64_t previous_hash, const std::vector<Token> &tokens,
                                 int block_size) {
    if (block_size <= 0 || tokens.size() != static_cast<size_t>(block_size))
        throw std::invalid_argument("hashing requires one complete block");
    return chain_block_hash(previous_hash, tokens.data(), block_size);
}

inline std::string prefix_key(const std::string &model_ver, int block_size,
                              const std::string &dtype, uint64_t hash) {
    if (block_size <= 0) throw std::invalid_argument("invalid block size");
    std::string key = "dycp-v1/" + model_ver + "/b" + std::to_string(block_size) +
                      "-pa-" + dtype + "/target/";
    for (int shift = 60; shift >= 0; shift -= 4)
        key += "0123456789abcdef"[(hash >> shift) & 15];
    return key;
}

inline std::vector<std::string> committed_prefix_keys(const std::string &model_ver, int block_size,
                                                       const std::string &dtype, const Tokens &tokens,
                                                       int64_t committed_frontier) {
    if (block_size <= 0 || committed_frontier < 0 ||
        static_cast<size_t>(committed_frontier) > tokens.size())
        throw std::invalid_argument("invalid block size or committed frontier");
    std::vector<std::string> keys;
    keys.reserve(committed_frontier / block_size);
    uint64_t hash = 0;
    for (int64_t end = block_size; end <= committed_frontier; end += block_size) {
        hash = chain_block_hash(hash, tokens.data() + (end - block_size), block_size);
        keys.push_back(prefix_key(model_ver, block_size, dtype, hash));
    }
    return keys;
}

}  // namespace dycp

namespace dycp {
namespace wire {
constexpr uint32_t version = 1;
constexpr size_t header_size = 32;  // <4sIIQIII
constexpr size_t min_rank_size = 29;  // <III? and four u32 counts

inline uint32_t checked_size(size_t size) {
    if (size > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Plan v1 size exceeds u32");
    return static_cast<uint32_t>(size);
}

struct Writer {
    std::string data;

    // Unsigned shifts give explicit little endian even at unaligned offsets.
    template <typename UInt>
    void put_at(size_t at, UInt value) {
        static_assert(std::is_unsigned_v<UInt>);
        for (size_t i = 0; i < sizeof(UInt); ++i)
            data[at + i] = static_cast<char>(value >> (8 * i));
    }

    template <typename UInt>
    void put(UInt value) {
        size_t at = data.size();
        data.resize(at + sizeof(UInt));
        put_at(at, value);
    }

    void byte(uint8_t value) { data.push_back(static_cast<char>(value)); }
    void u32(uint32_t value) { put(value); }
    void u64(uint64_t value) { put(value); }
    void count(size_t value) { u32(checked_size(value)); }

    void vector(const std::vector<int> &items) {
        count(items.size());
        size_t at = data.size();
        data.resize(at + 4 * items.size());
        for (int item : items) {
            put_at<uint32_t>(at, item);
            at += 4;
        }
    }

    void text(const std::string &value) {
        count(value.size());
        data += value;
    }

    void key(const RequestKey &k) {
        u64(k.request_id);
        u64(k.incarnation);
        u64(k.placement_epoch);
        u64(k.prev_tick);
        byte(k.model_role == "draft");
    }

    void query(const LogicalQueryPlan &q, const BuddyGroupRegistry &groups) {
        key(q.key);
        const auto &p = q.placement;
        u64(p.epoch);
        u32(p.home_rank);
        u32(groups.group_id_for_team(p.target_team));
        u32(groups.group_id_for_team(p.draft_team));
        byte(p.moe_mode == "home_only");
        u64(q.committed_kv_frontier);
        u64(q.reserved_kv_frontier);
        byte(q.is_padding);
        byte(q.is_prefill);
        byte(q.sample | (q.read_only_kv << 1));
        u32(q.draft_width);
        u64(q.remaining_tokens);
        byte(q.eos_token_id.has_value());
        u32(q.eos_token_id.value_or(0));
        u64(q.rng_seed);
        byte(q.remap_key.has_value());
        if (q.remap_key) key(*q.remap_key);
        vector(q.token_ids);
    }

    void transfer(const TransferCmd &cmd) {
        std::visit([&](const auto &c) {
            using T = std::decay_t<decltype(c)>;
            key(c.key);
            byte(static_cast<uint8_t>(cmd.index()));  // 0 copy, 1 get, 2 put
            if constexpr (!std::is_same_v<T, TransferGetCmd>) {
                u32(c.src_rank);
                u32(c.src_block);
                u64(c.src_generation);
            }
            if constexpr (!std::is_same_v<T, TransferPutCmd>) {
                u32(c.dst_rank);
                u32(c.dst_block);
                u64(c.dst_generation);
            }
            u64(c.expected_bytes);
            if constexpr (!std::is_same_v<T, PeerCopyCmd>) text(c.prefix_key);
        }, cmd);
    }

    void rank(const RankPlan &r, const BuddyGroupRegistry &groups) {
        u32(r.rank);
        u32(r.ep_capacity);
        u32(r.max_draft_tokens);
        byte(r.pre_w_uv);
        count(r.queries.size());
        for (const auto &q : r.queries) query(q, groups);
        count(r.block_tables.size());
        for (const auto &table : r.block_tables) vector(table);
        count(r.per_group_merge_indices.size());
        for (const auto &[group, rows] : r.per_group_merge_indices) {
            u32(group);
            vector(rows);
        }
        count(r.transfer_cmds.size());
        for (const auto &cmd : r.transfer_cmds) transfer(cmd);
    }

    void op(const CollectiveOp &c) {
        u64(c.tick);
        u32(c.phase);
        u32(c.layer_id);
        u32(c.group_id);
        u32(c.ordinal);
        u32(c.group_src.value_or(-1));
        text(c.op_kind);
        vector(c.shape);
        text(c.dtype);
    }
};

// Reject overlong encodings, truncated continuations, surrogate code points,
// and values above U+10FFFF just as Python's strict UTF-8 decoder does.
inline bool valid_utf8(std::string_view text) {
    for (size_t i = 0; i < text.size();) {
        uint8_t first = text[i++];
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        size_t extra = first < 0xe0 ? 1 : (first < 0xf0 ? 2 : 3);
        if (text.size() - i < extra) return false;
        uint8_t second = text[i];
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second > 0x8f))
            return false;
        for (size_t j = 0; j < extra; ++j)
            if ((text[i++] & 0xc0) != 0x80) return false;
    }
    return true;
}

// Each reader is bounded to one section. No count from the frame can request
// a vector allocation until its encoded length fits inside this section.
struct Reader {
    std::string_view data;

    std::string_view take(size_t length) {
        if (length > data.size()) throw std::invalid_argument("truncated plan section");
        auto slice = data.substr(0, length);
        data.remove_prefix(length);
        return slice;
    }

    template <typename UInt>
    UInt get() {
        auto bytes = take(sizeof(UInt));
        UInt value = 0;
        for (size_t i = 0; i < sizeof(UInt); ++i)
            value |= UInt(static_cast<uint8_t>(bytes[i])) << (8 * i);
        return value;
    }

    uint8_t byte() { return get<uint8_t>(); }
    uint32_t u32() { return get<uint32_t>(); }
    uint64_t u64() { return get<uint64_t>(); }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    int64_t i64() { return static_cast<int64_t>(u64()); }

    void finish() const {
        if (!data.empty()) throw std::invalid_argument("trailing data in plan section");
    }

    std::vector<int> vector() {
        uint32_t n = u32();
        if (n > data.size() / 4) throw std::invalid_argument("truncated plan vector");
        std::vector<int> values(n);
        for (auto &v : values) v = i32();
        return values;
    }

    std::string text() {
        auto value = take(u32());
        if (!valid_utf8(value)) throw std::invalid_argument("invalid UTF-8 in plan");
        return std::string(value);
    }

    RequestKey key() {
        RequestKey k{i64(), i64(), i64(), i64()};
        uint8_t role = byte();
        if (role > 1) throw std::invalid_argument("invalid model role");
        if (role) k.model_role = "draft";
        return k;
    }

    LogicalQueryPlan query(const BuddyGroupRegistry &groups) {
        LogicalQueryPlan q;
        q.key = key();
        auto epoch = i64();
        int home = i32(), target = i32(), draft = i32();
        uint8_t mode = byte();
        if (mode > 1) throw std::invalid_argument("invalid MoE mode");
        q.placement = Placement(epoch, home, groups.members(target), groups.members(draft),
                                mode ? "home_only" : "replicated");
        q.committed_kv_frontier = u64();
        q.reserved_kv_frontier = u64();
        q.is_padding = byte();
        q.is_prefill = byte();
        uint8_t flags = byte();
        if (flags > 3) throw std::invalid_argument("unknown query flags");
        q.sample = flags & 1;
        q.read_only_kv = flags & 2;
        q.draft_width = i32();
        q.remaining_tokens = u64();
        bool has_eos = byte();
        int eos = i32();
        if (has_eos) q.eos_token_id = eos;
        q.rng_seed = i64();
        if (byte()) q.remap_key = key();
        q.token_ids = vector();
        return q;
    }

    TransferCmd transfer() {
        auto k = key();
        uint8_t tag = byte();
        if (tag == 0)
            return PeerCopyCmd{k, i32(), i32(), u64(), i32(), i32(), u64(), u64()};
        if (tag > 2) throw std::invalid_argument("unknown transfer type");
        int rank = i32(), block = i32();
        uint64_t generation = u64(), bytes = u64();
        if (tag == 1) return TransferGetCmd{k, text(), rank, block, generation, bytes};
        return TransferPutCmd{k, text(), rank, block, generation, bytes};
    }

    RankPlan rank(const BuddyGroupRegistry &groups) {
        RankPlan r;
        r.rank = i32();
        r.world_size = groups.world_size;
        r.ep_capacity = i32();
        r.max_draft_tokens = i32();
        r.pre_w_uv = byte();
        for (auto n = u32(); n; --n) r.queries.push_back(query(groups));
        for (auto n = u32(); n; --n) r.block_tables.push_back(vector());
        for (auto n = u32(); n; --n) {
            int group = i32();
            r.per_group_merge_indices.emplace_back(group, vector());
        }
        for (auto n = u32(); n; --n) r.transfer_cmds.push_back(transfer());
        finish();
        return r;
    }

    CollectiveOp op() {
        CollectiveOp c;
        c.tick = u64();
        c.phase = i32();
        c.layer_id = i32();
        c.group_id = u32();
        c.ordinal = u32();
        int src = i32();
        if (src != -1) c.group_src = src;
        c.op_kind = text();
        c.shape = vector();
        c.dtype = text();
        for (int d : c.shape)
            if (d < 0) throw std::invalid_argument("negative collective extent");
        return c;
    }
};
}  // namespace wire

inline std::string pack_step_plan(const StepPlan &plan, const BuddyGroupRegistry &groups) {
    if (plan.rank_plans.size() != static_cast<size_t>(groups.world_size))
        throw std::invalid_argument("plan world size mismatch");
    wire::Writer out;
    out.data = "DYCP";
    out.u32(wire::version);
    out.u32(0);  // total bytes, patched once the schedule is complete
    out.u64(plan.tick);
    out.u32(groups.world_size);
    out.u32(wire::header_size);
    out.u32(0);  // absolute schedule offset
    out.data.resize(wire::header_size + 4 * plan.rank_plans.size());
    for (size_t i = 0; i < plan.rank_plans.size(); ++i) {
        const auto &rank = plan.rank_plans[i];
        if (rank.rank != static_cast<int>(i) || rank.world_size != groups.world_size)
            throw std::invalid_argument("rank plan order or world size mismatch");
        out.put_at(wire::header_size + 4 * i, wire::checked_size(out.data.size()));
        out.rank(rank, groups);
    }
    out.put_at(28, wire::checked_size(out.data.size()));
    out.count(plan.schedule.size());
    for (const auto &op : plan.schedule) out.op(op);
    out.put_at(8, wire::checked_size(out.data.size()));
    return std::move(out.data);
}

inline std::string pack_step_plan(const StepPlan &plan) {
    return pack_step_plan(plan, BuddyGroupRegistry(wire::checked_size(plan.rank_plans.size())));
}

inline StepPlan unpack_step_plan(std::string_view frame) {
    wire::Reader in{frame};
    if (in.take(4) != "DYCP" || in.u32() != wire::version || in.u32() != frame.size())
        throw std::invalid_argument("invalid plan header");
    StepPlan plan;
    plan.tick = in.u64();
    uint32_t world = in.u32();
    if (!world || (world & (world - 1)) || in.u32() != wire::header_size ||
        world > frame.size() / (wire::min_rank_size + 4))
        throw std::invalid_argument("invalid plan directory or world size");

    uint32_t schedule = in.u32();
    std::vector<uint32_t> offsets(world + 1);
    for (uint32_t i = 0; i < world; ++i) offsets[i] = in.u32();
    offsets[world] = schedule;
    if (offsets.front() != wire::header_size + 4 * world || schedule >= frame.size() ||
        std::adjacent_find(offsets.begin(), offsets.end(), std::greater_equal<>()) != offsets.end())
        throw std::invalid_argument("invalid plan section offsets");

    BuddyGroupRegistry groups(world);
    plan.rank_plans.reserve(world);
    for (uint32_t i = 0; i < world; ++i) {
        wire::Reader section{frame.substr(offsets[i], offsets[i + 1] - offsets[i])};
        auto rank = section.rank(groups);
        if (rank.rank != static_cast<int>(i))
            throw std::invalid_argument("rank section order mismatch");
        plan.rank_plans.push_back(std::move(rank));
    }
    wire::Reader ops{frame.substr(schedule)};
    for (auto n = ops.u32(); n; --n) {
        auto op = ops.op();
        if (!plan.schedule.empty() && plan.schedule.back().order_key() >= op.order_key())
            throw std::invalid_argument("collective order must be strictly increasing");
        plan.schedule.push_back(std::move(op));
    }
    ops.finish();
    return plan;
}
}  // namespace dycp
