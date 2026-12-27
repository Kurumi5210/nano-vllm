#pragma once

#include "abi_layout.hpp"
#include "block_prefix.hpp"

#include <map>

namespace dycp {

// Traverse requests once in admission order. Each rank sees that same order
// restricted to its own teams, including the interleaved DP rows between CP
// queries. The global collective program counts a CP query only once.
inline StepPlan build_plan(int64_t tick, const std::vector<LogicalQueryPlan> &queries,
                           const std::vector<PeerCopyCmd> &copies, const DomainPageManager &pages,
                           const ModelSpec &spec, bool pre_w_uv) {
    const auto &registry = pages.registry;
    const int world = registry.world_size;
    StepPlan plan{static_cast<uint64_t>(tick), std::vector<RankPlan>(world), {}};
    std::vector<int> offsets(world), ep_rows(world);
    std::vector<std::map<int, std::vector<int>>> merge(world);
    std::map<uint32_t, int> merge_counts;
    // Broadcast groups sort first by Buddy id, then by team-local home.
    using Home = std::pair<uint32_t, uint32_t>;
    std::map<Home, int> moe_counts, sample_counts;
    int max_draft = 0;
    for (const auto &q : queries) {
        const auto &p = q.placement;
        const auto &team = p.target_team;
        bool cp = team.size() > 1;
        int gid = registry.group_id_for_team(team);
        max_draft = std::max(max_draft, q.draft_width);
        if (cp) {
            merge_counts[gid] += q.q_len();
            if (!q.is_padding) {
                Home home{gid, registry.local_rank(gid, p.home_rank)};
                if (p.moe_mode == "home_only") moe_counts[home] += q.q_len();
                if (q.sample) ++sample_counts[home];
            }
        }
        for (int rank : team) {
            auto &local = plan.rank_plans[rank];
            local.queries.push_back(q);
            local.block_tables.push_back(pages.block_table(q.key.handle(), rank));
            if (p.moe_mode == "replicated" || rank == p.home_rank)
                ep_rows[rank] += q.q_len();
            if (cp) {
                auto &rows = merge[rank][gid];
                for (int i = 0; i < q.q_len(); ++i) rows.push_back(offsets[rank] + i);
            }
            offsets[rank] += q.q_len();
        }
    }
    int capacity = spec.top_k * *std::max_element(ep_rows.begin(), ep_rows.end());
    for (int rank = 0; rank < world; ++rank) {
        auto &local = plan.rank_plans[rank];
        local.rank = rank;
        local.world_size = world;
        local.ep_capacity = capacity;
        local.max_draft_tokens = max_draft;
        local.pre_w_uv = pre_w_uv;
        for (auto &[gid, rows] : merge[rank])
            local.per_group_merge_indices.emplace_back(gid, std::move(rows));
    }
    for (const auto &cmd : copies)
        plan.rank_plans.at(cmd.dst_rank).transfer_cmds.emplace_back(cmd);
    if (queries.empty()) return plan;

    uint32_t all = registry.group_id_for_team(registry.groups.back());
    int width = pre_w_uv ? spec.v_head_dim : spec.kv_lora_rank;
    auto &ops = plan.schedule;
    for (int layer = 0; layer < spec.num_layers; ++layer) {
        int phase = 3 * layer;
        for (auto [gid, rows] : merge_counts)
            ops.push_back({plan.tick, phase, layer, gid, 0, "all_gather_into", std::nullopt,
                           {rows, spec.num_heads, width + 1}, spec.dtype});
        if (layer == 0) continue;
        for (uint32_t ordinal = 0; ordinal < 2; ++ordinal) {
            int dim = spec.hidden_size + (ordinal == 0);
            ops.push_back({plan.tick, phase + 1, layer, all, ordinal, "all_to_all_v",
                           std::nullopt, {world * capacity, dim}, spec.dtype});
        }
        for (const auto &[home, rows] : moe_counts)
            ops.push_back({plan.tick, phase + 2, layer, home.first, home.second, "broadcast_",
                           home.second, {rows, spec.hidden_size}, spec.dtype});
    }
    for (const auto &[home, count] : sample_counts)
        ops.push_back({plan.tick, 3 * spec.num_layers, spec.num_layers, home.first, home.second,
                       "broadcast_", home.second, {count, max_draft + 1}, "int64"});
    return plan;
}

}  // namespace dycp
