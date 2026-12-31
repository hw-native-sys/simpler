/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
#include "orchestration_api.h"
#include "layout.h"

namespace dsv41::gate::stage {
constexpr unsigned kernel_id(bool c2) { return c2 ? 238 : 252; }

// ── Business Types ────────────────────

// Standalone supplies local X and explicit placement. FFN borrows HC shards and retains selected rows for Combine
// only when keep is set. Each dispatch view stays with its owner through the last expert reader.
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
struct Fields {
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> xffn;
    std::array<Tensor, 8> selection;
    std::array<Tensor, 3> pair, selected;
    std::array<Tensor, 108> dispatch;
    std::array<Tensor, 7> requests;
    unsigned score_group, dispatch_group;
    bool c2_gate = true;
    bool keep = false, standalone = false, remapped = false, borrowed = false;
    std::array<unsigned, 120> placement{};
    std::array<unsigned, 80> sources{};
    std::array<unsigned, 120> scores{};
    unsigned core(unsigned b) const { return standalone || remapped ? placement[b] : owner(b); }
    unsigned score(unsigned b) const {
        if (borrowed) return scores[b];
        return standalone ? (b < 80 ? b : 127) : score_rank(b);
    }
    void place_scores(const std::array<unsigned, 80> &hc) {
        borrowed = true;
        sources = hc;
        scores.fill(127);
        std::array<bool, 144> seen{};
        std::array<bool, 80> local{};
        for (unsigned i = 0; i < 80; ++i) {
            if (hc[i] >= 144 || seen[hc[i]]) throw std::invalid_argument("invalid Gate X source");
            seen[hc[i]] = true;
            for (unsigned b = 0; b < 120; ++b)
                if (core(b) == hc[i]) {
                    scores[b] = i;
                    local[i] = true;
                    break;
                }
        }
        unsigned free = 0;
        for (unsigned i = 0; i < 80; ++i)
            if (!local[i]) {
                while (scores[free] != 127)
                    ++free;
                scores[free++] = i;
            }
    }
    bool remote(unsigned b) const { return borrowed && score(b) < 80 && sources[score(b)] != core(b); }
    unsigned workspace_size(unsigned b) const { return layout(b).bytes + (remote(b) ? HiddenChunkBytes : 0); }

    Work layout(unsigned b) const { return {score(b), up_slot(b), up_lane(b), keep}; }
};

inline uint64_t address(const Tensor &v) { return v.buffer.addr + v.start_offset; }
inline uint32_t addr_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    if (addr < win.base || bytes > win.bytes || addr - win.base > win.bytes - bytes ||
        addr - win.base > UINT32_MAX - bytes)
        throw std::invalid_argument("Gate tensor outside owner SRAM");
    return addr - win.base;
}
inline void check(const Tensor &v, unsigned core, uint32_t bytes, unsigned alignment = 64) {
    if (v.dtype != DataType::UINT8 || !v.is_contiguous || v.nbytes() != bytes || address(v) < v.buffer.addr)
        throw std::invalid_argument("invalid expert tensor");
    if (address(v) % alignment || addr_off(core, address(v), bytes) % alignment)
        throw std::invalid_argument("Gate tensor alignment");
}

// The graph entry checks the aligned column root and exact stride. Dense rows advance by their payload size.
// Dispatch includes a uint64_t count. All rows retain at least eight-byte alignment.
inline void check_row(const Tensor &v, unsigned core, uint32_t bytes) {
    const auto alignment = std::gcd(64u, bytes);
    if (alignment < alignof(uint64_t)) throw std::invalid_argument("Gate column stride");
    check(v, core, bytes, alignment);
}

// The request supplies the shared token permutation once. Each Up rank owns a private dispatch frame.
inline void initialize_shared(const Tensor &target, unsigned core, const Tensor &rows, unsigned owner) {
    check(target, core, 84616, 128);
    check(rows, owner, 64);
    auto *data = reinterpret_cast<uint8_t *>(address(target));
    const uint64_t count = 8;
    std::memset(data, 0, target.nbytes());
    std::memcpy(data + 84480, &count, sizeof(count));
    std::memcpy(data + 84488, reinterpret_cast<const void *>(address(rows)), rows.nbytes());
}

struct GateTables {
    static constexpr unsigned Blocks = 120, capacity = 16;
    const Fields &f;
    const unsigned device;
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<int, 144> core_to_rank;
    std::array<unsigned, 5> roots{};
    std::array<unsigned, 80> shards{};
    std::array<std::vector<unsigned>, 5> slot_members;
    std::array<uint64_t, Blocks> bases{};
    std::array<uint8_t *, Blocks> ws_ptrs{};
    std::array<uint32_t, Blocks> ws_offs{};
    std::array<unsigned, Blocks> cores{};

    std::array<CommHeader, Blocks> comm_hdrs{};
    explicit GateTables(const Fields &fields) :
        f(fields),
        device(rt_wse_device_id()) {}
    void bind_owners();
    void hidden_gathers();
    void selection_exchange();
    void slot_broadcasts();
    void score_reduction();
    void bind_blocks(
        WseLaunchSpec &launch, std::vector<CoreTaskArgs> &blocks, std::vector<std::array<Tensor, 10>> &views
    ) const;
};

// ── Business Orchestration ────────────

inline void orchestrate(const Groups &graph, const Fields &f) {
    static_assert(GateTables::capacity && GateTables::capacity % 8 == 0);
    const auto score_group = f.score_group, dispatch_group = f.dispatch_group;
    if (score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT || score_group == dispatch_group)
        throw std::invalid_argument("invalid gate Group or capacity");

    // One four-PE block per owner. Score ranks without an Up slot still send X to their gather root.
    // Ranks with neither role participate in dispatch barriers.
    GateTables tables(f);
    std::vector<CoreTaskArgs> blocks(144);
    std::vector<std::array<Tensor, 10>> views(144);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};

    // Bind each owner's fields and reset its private counters in the same traversal.
    tables.bind_owners();
    tables.hidden_gathers();
    tables.selection_exchange();
    tables.slot_broadcasts();
    tables.score_reduction();

    tables.bind_blocks(launch, blocks, views);
    graph(score_group, tables.scoring, true);
    graph(dispatch_group, tables.members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(kernel_id(f.c2_gate), invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("Gate submission failed");
}

// ── Leaf Tasks ────────────────────────

inline uint64_t role(const Fields &f, unsigned b) {
    const unsigned slot = up_slot(b), lane = up_lane(b);
    const uint64_t requests = slot && slot <= 3 && !lane ? (slot == 3 ? 1 : 2) : 0;
    return f.core(b) | (f.score(b) << 8) | (slot << 16) | (lane << 19) | (requests << 26);
}

inline void GateTables::bind_owners() {
    std::array<bool, 144> seen{};
    core_to_rank.fill(-1);
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        if (f.core(rank) >= 144) throw std::invalid_argument("invalid Gate core");
        const uint64_t word = role(f, rank);
        const unsigned slot = static_cast<unsigned>((word >> 16) & 7u);
        if (slot > 4) throw std::invalid_argument("invalid gate role slot");
        if (word >> 42) throw std::invalid_argument("invalid gate role word");
        const unsigned core = static_cast<unsigned>(word & 255u);
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cores[rank] = core;
        comm_hdrs[rank].device = device;
        comm_hdrs[rank].local_core = core;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({device, core, pe});
            if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
        }

        const auto &v = f.workspace[rank];
        const auto arena = bases[rank] = address(v);
        const bool is_root = slot && !up_lane(rank);
        const unsigned need_ws = f.workspace_size(rank);
        check(v, core, need_ws);
        const auto win = rt_wse_local_sram(core);
        ws_ptrs[rank] = reinterpret_cast<uint8_t *>(arena);
        ws_offs[rank] = arena - win.base;
        std::memset(ws_ptrs[rank], 0, 64);
        std::memset(ws_ptrs[rank] + NotifyOff, 0, HeaderOff - NotifyOff);
        std::memset(ws_ptrs[rank] + PermOff, 0, 128);
        // A root outside its gather's source set still occupies the first table position.
        if (is_root) {
            std::memset(ws_ptrs[rank] + DummyHiddenSrcOff, 0, HiddenChunkBytes);
            std::memset(ws_ptrs[rank] + DummySelSrcOff, 0, 64);
        }
        const unsigned score = (word >> 8) & 127;
        if (score < 80) {
            shards[score] = rank;

            check(f.models[rank], core, model_size(score));
            check(f.xffn[score], f.borrowed ? f.sources[score] : core, HiddenChunkBytes);
            if (f.remote(rank)) std::memset(ws_ptrs[rank] + InputNotifyOff, 0, 64);
            if (score < 8) check_row(f.selection[score], core, 48);
        }
        if (slot) check_row(f.dispatch[dispatch_index(rank)], core, 84616);
        if (is_root && slot < 4) {
            check(f.pair[slot - 1], core, 128);
            if (f.keep) check(f.selected[slot - 1], core, 384);
            check_row(f.requests[3 * (slot - 1)], core, slot == 3 ? 8 : 16);
            if (slot < 3) {
                check_row(f.requests[3 * (slot - 1) + 1], core, slot * 5120);
                check_row(f.requests[3 * (slot - 1) + 2], core, slot * 160);
            }
        }
        if (slot) {
            slot_members[slot].push_back(rank);
            if (is_root) {
                roots[slot] = rank;
                comm_hdrs[rank].is_slot_root = 1u;
            }
        }
    }
    if (scoring.size() != 80 * 4) throw std::invalid_argument("invalid Gate scoring members");
}

template <size_t N>
inline void write_gate_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

// Each representative gathers twenty 1024-byte shards. A representative outside the shard set
// contributes a dummy source at position zero. The permutation excludes it from the four-way allgather.
inline void GateTables::hidden_gathers() {
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned rep = roots[1 + g];
        comm_hdrs[rep].hidden_rep_slot = g + 1u;
        std::vector<unsigned> order;
        std::vector<uint32_t> src_offs;
        auto find_shard = [&](unsigned r) -> int {
            for (unsigned local = 0; local < 20; ++local)
                if (shards[20 * g + local] == r) return static_cast<int>(local);
            return -1;
        };
        auto shard_src_off = [&](unsigned s_idx) {
            const unsigned r = shards[s_idx];
            const auto x = f.remote(r) ? bases[r] + f.layout(r).bytes : address(f.xffn[s_idx]);
            return addr_off(cores[r], x, HiddenChunkBytes);
        };
        const int rep_local = find_shard(rep);
        order.push_back(rep);
        src_offs.push_back(rep_local >= 0 ? shard_src_off(20 * g + rep_local) : ws_offs[rep] + DummyHiddenSrcOff);
        for (unsigned local = 0; local < 20; ++local) {
            const unsigned r = shards[20 * g + local];
            if (r == rep) continue;
            order.push_back(r);
            src_offs.push_back(shard_src_off(20 * g + local));
        }
        uint8_t perm[20]{};
        for (unsigned local = 0; local < 20; ++local) {
            for (size_t pos = 0; pos < order.size(); ++pos) {
                if (order[pos] == shards[20 * g + local]) {
                    perm[local] = static_cast<uint8_t>(pos);
                    break;
                }
            }
        }
        std::memcpy(ws_ptrs[rep] + PermOff, perm, sizeof(perm));
        auto install_hg = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                grp.members[i] = {device, cores[r]};
                const auto req =
                    wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), HiddenChunkBytes);
                bufs[i] = {
                    src_offs[i],
                    HiddenChunkBytes,
                    i ? 0u : ws_offs[r] + HiddenGatherDstOff,
                    i ? 0u : static_cast<uint32_t>(N) * HiddenChunkBytes,
                    req.scratch_bytes ? ws_offs[r] + HiddenGatherScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[r] + NotifyOff + g * HiddenGatherNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                    throw std::invalid_argument("invalid Gate hidden gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                comm_hdrs[r].hidden_gather_mask |= 1u << g;
                comm_hdrs[r].hidden_gather_n[g] = static_cast<uint32_t>(N);
                write_gate_table(
                    ws_ptrs[r] + HiddenGatherTblBase + g * HiddenGatherTblStride, grp, static_cast<uint32_t>(i), bufs
                );
            }
        };
        if (order.size() == 20) install_hg(std::integral_constant<size_t, 20>{});
        else if (order.size() == 21) install_hg(std::integral_constant<size_t, 21>{});
        else throw std::invalid_argument("unexpected Gate hidden gather size");
    }
    {
        wse::CollectiveGroup<4> ag_grp{};
        std::array<wse::CollectiveBuffer, 4> ag_bufs{};
        for (size_t g = 0; g < 4; ++g) {
            const unsigned rep = roots[1 + g];
            ag_grp.members[g] = {device, cores[rep]};
            const auto req = wse::allgather_requirements(4, static_cast<uint32_t>(g), HiddenRetBytes);
            ag_bufs[g] = {
                ws_offs[rep] + HiddenRetSrcOff,
                HiddenRetBytes,
                ws_offs[rep] + HiddenAgDstOff,
                HiddenFullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[rep] + HiddenAgNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(ag_bufs[g], rt_wse_local_sram(cores[rep]).bytes, false))
                throw std::invalid_argument("invalid Gate hidden allgather buffer");
        }
        for (size_t g = 0; g < 4; ++g)
            write_gate_table(ws_ptrs[roots[1 + g]] + HiddenAgTblOff, ag_grp, static_cast<uint32_t>(g), ag_bufs);
    }
}

// Eight 48-byte choices reach the first routed root. Only the three routed roots receive the 384-byte table.
inline void GateTables::selection_exchange() {
    const unsigned sel_root = roots[1];
    comm_hdrs[sel_root].sel_is_root = 1u;
    std::vector<unsigned> order;
    std::vector<uint32_t> src_offs;
    int root_local = -1;
    for (unsigned i = 0; i < 8; ++i)
        if (shards[i] == sel_root) root_local = static_cast<int>(i);
    order.push_back(sel_root);
    src_offs.push_back(
        root_local >= 0 ? addr_off(cores[sel_root], address(f.selection[f.score(sel_root)]), SelBytes) :
                          ws_offs[sel_root] + DummySelSrcOff
    );
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned r = shards[i];
        if (r == sel_root) continue;
        order.push_back(r);
        src_offs.push_back(addr_off(cores[r], address(f.selection[f.score(r)]), SelBytes));
    }
    uint8_t sel_perm[8]{};
    for (unsigned i = 0; i < 8; ++i) {
        for (size_t pos = 0; pos < order.size(); ++pos) {
            if (order[pos] == shards[i]) {
                sel_perm[i] = static_cast<uint8_t>(pos);
                break;
            }
        }
    }
    std::memcpy(ws_ptrs[sel_root] + PermOff + 32, sel_perm, sizeof(sel_perm));
    auto install_sg = [&](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        wse::CollectiveGroup<N> grp{};
        std::array<wse::CollectiveBuffer, N> bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            grp.members[i] = {device, cores[r]};
            const auto req = wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), SelBytes);
            bufs[i] = {
                src_offs[i],
                SelBytes,
                i ? 0u : ws_offs[r] + SelGatherDstOff,
                i ? 0u : static_cast<uint32_t>(N) * SelBytes,
                req.scratch_bytes ? ws_offs[r] + SelGatherScratchOff : 0u,
                req.scratch_bytes,
                req.counter_count ? ws_offs[r] + SelGatherNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid Gate selection gather buffer");
        }
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            comm_hdrs[r].sel_gather_n = static_cast<uint32_t>(N);
            write_gate_table(ws_ptrs[r] + SelGatherTblOff, grp, static_cast<uint32_t>(i), bufs);
        }
    };
    if (order.size() == 8) install_sg(std::integral_constant<size_t, 8>{});
    else if (order.size() == 9) install_sg(std::integral_constant<size_t, 9>{});
    else throw std::invalid_argument("unexpected Gate selection gather size");

    wse::CollectiveGroup<3> sb_grp{};
    std::array<wse::CollectiveBuffer, 3> sb_bufs{};
    const unsigned targets[3] = {roots[1], roots[2], roots[3]};
    for (size_t i = 0; i < 3; ++i) {
        const unsigned r = targets[i];
        sb_grp.members[i] = {device, cores[r]};
        const auto req = wse::broadcast_requirements(3, static_cast<uint32_t>(i), SelFullBytes);
        sb_bufs[i] = {
            i ? 0u : ws_offs[r] + SelBcastSrcOff,
            i ? 0u : SelFullBytes,
            addr_off(
                cores[r], f.keep ? address(f.selected[up_slot(r) - 1]) : bases[r] + f.layout(r).selected, SelFullBytes
            ),
            SelFullBytes,
            0u,
            0u,
            req.counter_count ? ws_offs[r] + SelBcastNotifyOff : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(sb_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
            throw std::invalid_argument("invalid Gate selection broadcast buffer");
    }
    for (size_t i = 0; i < 3; ++i)
        write_gate_table(ws_ptrs[targets[i]] + SelBcastTblOff, sb_grp, static_cast<uint32_t>(i), sb_bufs);
}

// Each routed group broadcasts its full 84616-byte record. The 36 shared lanes receive 81920 bytes
// of BF16 X instead and pack locally after the dispatch barrier using the preset count and row map.
inline void GateTables::slot_broadcasts() {
    auto write_slot = [&](unsigned slot, auto tag) {
        constexpr size_t N = decltype(tag)::value;
        const auto &members_idx = slot_members[slot];
        if (members_idx.size() != N) throw std::invalid_argument("unexpected Gate slot member count");
        const unsigned leader = roots[slot];
        const bool shared = slot == 4;
        const uint32_t bytes = shared ? HiddenFullBytes : 8u + capacity * 5288u;
        std::vector<unsigned> order;
        order.push_back(leader);
        for (unsigned r : members_idx)
            if (r != leader) order.push_back(r);
        wse::CollectiveGroup<N> b_grp{};
        std::array<wse::CollectiveBuffer, N> b_bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            b_grp.members[i] = {device, cores[r]};
            const auto req = wse::broadcast_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), bytes);
            const uint64_t field = shared ? bases[r] + f.layout(r).full : address(f.dispatch[dispatch_index(r)]);
            b_bufs[i] = {
                i ? 0u : ws_offs[r] + DispBcastSrcOff,
                i ? 0u : bytes,
                addr_off(cores[r], field, bytes),
                bytes,
                0u,
                0u,
                req.counter_count ? ws_offs[r] + DispBcastNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid Gate dispatch broadcast buffer");
        }
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            comm_hdrs[r].disp_bcast_n = static_cast<uint32_t>(N);
            comm_hdrs[r].disp_bcast_bytes = bytes;
            write_gate_table(ws_ptrs[r] + DispBcastTblOff, b_grp, static_cast<uint32_t>(i), b_bufs);
        }
    };
    write_slot(1, std::integral_constant<size_t, 24>{});
    write_slot(2, std::integral_constant<size_t, 24>{});
    write_slot(3, std::integral_constant<size_t, 24>{});
    write_slot(4, std::integral_constant<size_t, 36>{});

    // The seven input words carry the per-owner masks and roles outside the writable table header.
    for (unsigned r = 0; r < Blocks; ++r) {
        auto &hdr = comm_hdrs[r];
        const uint32_t controls[] = {
            f.remote(r) ? f.sources[f.score(r)] + 1 : 0,
            f.remote(r) ? ws_offs[r] + InputNotifyOff : 0,
            hdr.hidden_gather_mask,
            hdr.hidden_rep_slot,
            hdr.sel_gather_n,
            hdr.sel_is_root,
            hdr.disp_bcast_n
        };
        std::memcpy(ws_ptrs[r], controls, sizeof(controls));
        hdr.hidden_gather_mask = hdr.hidden_rep_slot = hdr.sel_gather_n = hdr.sel_is_root = hdr.disp_bcast_n = 0;
        std::memcpy(ws_ptrs[r] + HeaderOff, &hdr, sizeof(hdr));
    }
}

// Score group order follows block traversal. Each owner has separate FP32 input and result regions.
inline void GateTables::score_reduction() {
    wse::CollectiveGroup<80> score_group_tbl{};
    std::array<wse::CollectiveBuffer, 80> score_bufs{};
    std::array<uint8_t *, 80> table_dests{};
    constexpr uint32_t payload = 12288;
    constexpr auto req = wse::uniform_requirements(80, payload, wse::allreduce_requirements<float>);
    constexpr auto scratch = req.scratch_bytes, counters = req.counter_count;
    static_assert(scratch + wse::collective_counter_bytes(counters) <= 24576);
    static_assert(sizeof(wse::CollectiveGroup<80>) + 80 * sizeof(wse::CollectiveBuffer) <= 3264);
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned core = scoring[r * 4].core_id;
        const int owner = core_to_rank[core];
        if (owner < 0) throw std::invalid_argument("invalid Gate score owner");
        const auto win = rt_wse_local_sram(core);

        const auto off = ws_offs[owner];
        const auto l = f.layout(owner);
        score_group_tbl.members[r] = {device, core};
        const auto ws = off + l.collective;
        std::memset(reinterpret_cast<uint8_t *>(win.base + ws + scratch), 0, wse::collective_counter_bytes(counters));
        score_bufs[r] = {off + l.scores, payload, off + l.reduced, payload, ws, scratch, ws + scratch, counters};
        if (!wse::detail::valid_buffers(score_bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Gate AllReduce buffer layout");
        table_dests[r] = reinterpret_cast<uint8_t *>(bases[owner] + l.collective_table);
    }
    for (unsigned r = 0; r < 80; ++r) {
        score_group_tbl.local_rank = r;
        std::memcpy(table_dests[r], &score_group_tbl, sizeof(score_group_tbl));
        std::memcpy(table_dests[r] + sizeof(score_group_tbl), score_bufs.data(), sizeof(score_bufs));
    }
}

// Block arguments borrow both vectors until submit returns. Each role has 9 tensors, or 10 with publication.
inline void GateTables::bind_blocks(
    WseLaunchSpec &launch, std::vector<CoreTaskArgs> &blocks, std::vector<std::array<Tensor, 10>> &views
) const {
    constexpr unsigned extra = 2;
    const auto groups = f.score_group + 8 * f.dispatch_group;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto word = role(f, rank);
        const auto score = f.score(rank), slot = up_slot(rank), lane = up_lane(rank);
        const auto n = field_count(score, slot, lane, f.keep);
        const unsigned cuts = 9 + f.keep - n - (n ? 1 : 0);
        const auto &ws = f.workspace[rank];
        auto &block = blocks[rank];
        auto &v = views[rank];
        unsigned j = 0;
        auto input = [&](const Tensor &t) {
            v[j] = t;
            block.add_input(v[j++]);
        };
        if (n) {
            v[j] = ws.slice(0, control_prefix(cuts), f.layout(rank).bytes);
            block.add_inout(v[j++]);
            if (score < 80) {
                if (f.remote(rank)) {
                    v[j] = ws.slice(0, f.layout(rank).bytes, ws.nbytes());
                    block.add_inout(v[j++]);
                    input(f.models[rank]);
                } else {
                    input(f.models[rank]);
                    input(f.xffn[score]);
                }
                if (score < 8) block.add_output(f.selection[score]);
            }
            if (slot) {
                const auto &dispatch = f.dispatch[dispatch_index(rank)];
                if (slot == 4) block.add_inout(dispatch);
                else block.add_output(dispatch);
                if (slot < 4 && !lane) {
                    block.add_output(f.pair[slot - 1]);
                    if (f.keep) block.add_output(f.selected[slot - 1]);
                    input(f.requests[3 * (slot - 1)]);
                    if (slot < 3) {
                        input(f.requests[3 * (slot - 1) + 1]);
                        input(f.requests[3 * (slot - 1) + 2]);
                    }
                }
            }
        }
        // Control slices precede the writable workspace tail. A barrier-only rank reads just these words.
        for (unsigned i = 0; i < cuts && i < 7; ++i) {
            const unsigned pos = 4 * i;
            if (split_control(n, cuts, i)) {
                input(ws.slice(0, pos, pos + 2));
                input(ws.slice(0, pos + 2, pos + 4));
            } else input(ws.slice(0, pos, pos + 4));
        }
        block.add_scalar(capacity, extra, device, word, groups);
        block.add_scalar(0ull, 0ull, 0ull, 0ull);
        launch.placement.emplace_back(cores[rank]);
        launch.block_args.push_back(&block);
    }
    // Each missing source owns one complete shard and sends once, in ascending physical core order.
    if (!f.borrowed) return;
    for (unsigned src = 0; src < 144; ++src) {
        auto pos = std::find(f.sources.begin(), f.sources.end(), src);
        if (pos == f.sources.end() || core_to_rank[src] >= 0) continue;
        unsigned score = pos - f.sources.begin(), rank = shards[score];
        unsigned index = launch.placement.size();
        auto &block = blocks[index];
        const auto &x = f.xffn[score];
        // Contiguous row pieces cover the exact 1024-byte DMA source in either leaf signature.
        unsigned parts = 9 + f.keep;
        for (unsigned i = 0; i < parts; ++i) {
            auto &view = views[index][i];
            view = x.slice(0, 64 * i, i + 1 == parts ? HiddenChunkBytes : 64 * (i + 1));
            block.add_input(view);
        }
        const uint64_t src_off = addr_off(src, address(x), HiddenChunkBytes);
        const uint64_t dst_off = ws_offs[rank] + f.layout(rank).bytes;
        block.add_scalar(capacity, extra, device, (1ull << 48) | (uint64_t(src) << 40), groups);
        block.add_scalar(
            src_off | (dst_off << 32),
            uint64_t(ws_offs[rank] + InputNotifyOff) | (uint64_t(cores[rank]) << 32) |
                (uint64_t(HiddenChunkBytes) << 40),
            0ull, 0ull
        );
        launch.placement.emplace_back(src);
        launch.block_args.push_back(&block);
    }
}
}  // namespace dsv41::gate::stage
