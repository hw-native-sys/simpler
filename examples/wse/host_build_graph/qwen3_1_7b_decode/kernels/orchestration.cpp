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
#include "layout.h"
#include "orchestration_api.h"
#include <array>
#include <memory>
#include <stdexcept>

namespace {
using namespace qwen;

constexpr unsigned DOWN_RANK_BITS = 6;
constexpr unsigned DOWN_GROUPS_PER_WORD = 2;
static_assert(CORES <= 1u << DOWN_RANK_BITS);
static_assert(PES % DOWN_GROUPS_PER_WORD == 0 && PES * DOWN_GROUPS_PER_WORD * DOWN_RANK_BITS <= 64);

uint64_t down_placement(const ChipTaskArgs &a, unsigned layer, unsigned group) {
    const unsigned word = layer * (PES / DOWN_GROUPS_PER_WORD) + group / DOWN_GROUPS_PER_WORD;
    const unsigned group_shift = (group % DOWN_GROUPS_PER_WORD) * PES * DOWN_RANK_BITS;
    const auto ranks = a.scalar<uint64_t>(7 + CORES + word) >> group_shift;
    const unsigned root = (4 * layer + layer % 4) % CORES;
    uint64_t mask = 0;
    for (unsigned lane = 0; lane < PES; ++lane) {
        const unsigned rank = (ranks >> (lane * DOWN_RANK_BITS)) & ((1u << DOWN_RANK_BITS) - 1);
        if (rank >= CORES) throw std::invalid_argument("invalid Down Core rank");
        mask |= uint64_t(1) << ((root + rank) % CORES);
    }
    return mask;
}

bool assigned(
    unsigned phase, unsigned core, unsigned root, unsigned token, unsigned partition, unsigned layer, uint64_t down_mask
) {
    const unsigned rank = (core + CORES - root) % CORES;
    switch (phase) {
    case EMBED: {
        constexpr unsigned vocab_tiles = VOCAB_SIZE / 32;
        return token / 32 >= vocab_tiles * core / CORES && token / 32 < vocab_tiles * (core + 1) / CORES;
    }
    case QKV:
        return rank / PES == partition;
    case ATTENTION:
        return rank == partition * PES;
    case OUTPUT_PROJECTION:
        for (unsigned lane = 0; lane < PES; ++lane)
            if (rank == output_rank(partition, lane, layer > 0)) return true;
        return false;
    case GATE_UP:
        return core / FFN_COLLECTOR_WIDTH == partition;
    case DOWN:
        return (down_mask & (uint64_t(1) << core)) != 0;
    case GREEDY:
        return core == root;
    case O_FFN_DOWN:
    case VOCAB:
    case LOCAL_BEST:
        return true;
    default:
        throw std::invalid_argument("unknown Qwen stage");
    }
}

TaskId submit_phase(
    const ChipTaskArgs &a, unsigned layer, unsigned phase, unsigned head, const TaskId *predecessors,
    unsigned predecessor_count, unsigned end_layer
) {
    const unsigned root = (4 * layer + layer % 4) % CORES;
    const bool layered = end_layer > a.scalar<unsigned>(1) + 1;
    const unsigned token = a.scalar(3);
    const uint64_t down_mask = phase == DOWN ? down_placement(a, layer, head) : 0;
    WseLaunchSpec launch;
    launch.thread_num = phase == LOCAL_BEST || phase == GREEDY ? 1 : PES;
    for (unsigned core = 0; core < CORES; ++core)
        if (assigned(phase, core, root, token, head, layer, down_mask)) {
            if (layered && phase == GREEDY) launch.placement.emplace_back(core, std::vector<uint32_t>{root % PES});
            else launch.placement.emplace_back(core);
        }
    auto blocks = std::make_unique<CoreTaskArgs[]>(launch.placement.size());

    // The caller supplies static memory windows. The full decoder includes vocabulary projection and selection.
    for (size_t i = 0; i < launch.placement.size(); ++i) {
        const auto core = launch.placement[i].core_id;
        auto &block = blocks[i];
        block.add_scalar(a.scalar(0));
        block.add_scalar(a.scalar(7 + core));
        block.add_scalar(layer);
        block.add_scalar(phase);
        block.add_scalar(2);
        block.add_scalar(token);
        block.add_scalar(a.scalar(4));
        block.add_scalar(end_layer);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs group;
    group.launch_spec.set_block_num(launch.placement.size());
    if (predecessor_count != 0) group.set_dependencies(predecessors, predecessor_count);
    return rt_submit_wse_task(0, group, launch).task_id();
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 1 + 6 + qwen::CORES + qwen::LAYERS * (qwen::PES / DOWN_GROUPS_PER_WORD)};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &a) {
    using namespace qwen;
    const auto start_layer = a.scalar<int64_t>(1), end_layer = a.scalar<int64_t>(2);
    const auto first = a.scalar<int64_t>(5), stop = a.scalar<int64_t>(6);
    if (rt_available_core_count() < CORES || start_layer < 0 || end_layer > LAYERS || start_layer >= end_layer ||
        first < 0 || stop > PHASE_COUNT || (end_layer == start_layer + 1 && first >= stop))
        throw std::invalid_argument("invalid Qwen TP36 placement or stage range");
    std::array<TaskId, KV_HEADS> previous{};
    unsigned predecessor_count = 0;
    if (end_layer > start_layer + 1) {
        std::array<TaskId, PES> prior{};
        prior.front() = submit_phase(a, start_layer, EMBED, 0, nullptr, 0, end_layer);
        unsigned prior_count = 1;
        for (unsigned layer = start_layer; layer < end_layer; ++layer) {
            std::array<TaskId, KV_HEADS> qkv{}, attention{};
            for (unsigned head = 0; head < KV_HEADS; ++head)
                qkv[head] = submit_phase(a, layer, QKV, head, prior.data(), prior_count, end_layer);
            for (unsigned head = 0; head < KV_HEADS; ++head)
                attention[head] = submit_phase(a, layer, ATTENTION, head, &qkv[head], 1, end_layer);
            std::array<TaskId, PES> output{};
            for (unsigned group = 0; group < PES; ++group) {
                const unsigned first_head = OUTPUT_COLUMN_CUTS[group] / (2 * HEAD);
                const unsigned last_head = (OUTPUT_COLUMN_CUTS[group + 1] - 1) / (2 * HEAD);
                std::array<bool, KV_HEADS> waits_attention{}, waits_qkv{};
                if (last_head - first_head == 2) {
                    // The middle Context segment is needed by both projection chunks.
                    waits_attention[first_head + 1] = true;
                } else {
                    for (unsigned head = first_head; head <= last_head; ++head)
                        waits_attention[head] = true;
                }
                for (unsigned lane = 0; lane < PES; ++lane) {
                    const unsigned rank = output_rank(group, lane, layer > 0);
                    if (rank >= QKV_CORES) continue;
                    const unsigned head = rank / PES;
                    // A colocated producer must precede a consumer that can wait inside its Core calendar row.
                    waits_qkv[head] = true;
                    if (rank % PES == 0) waits_attention[head] = true;
                }
                // Remote edge segments have acquire waits in gather_output_context().
                std::array<TaskId, 2 * KV_HEADS> waits{};
                unsigned count = 0;
                for (unsigned head = 0; head < KV_HEADS; ++head) {
                    if (waits_attention[head]) waits[count++] = attention[head];
                    else if (waits_qkv[head]) waits[count++] = qkv[head];
                }
                output[group] = submit_phase(a, layer, OUTPUT_PROJECTION, group, waits.data(), count, end_layer);
            }
            std::array<TaskId, PES> gate{};
            for (unsigned band = 0; band < PES; ++band)
                gate[band] = submit_phase(a, layer, GATE_UP, band, output.data(), output.size(), end_layer);
            constexpr uint64_t band_mask = (uint64_t(1) << FFN_COLLECTOR_WIDTH) - 1;
            for (unsigned group = 0; group < PES; ++group) {
                const auto mask = down_placement(a, layer, group);
                std::array<TaskId, PES> local_gate{};
                unsigned count = 0;
                // The Down PE reuses scratch from its colocated Gate/up, and acquires remote FFN ranges in the kernel.
                for (unsigned band = 0; band < PES; ++band)
                    if (mask & (band_mask << (band * FFN_COLLECTOR_WIDTH))) local_gate[count++] = gate[band];
                prior[group] = submit_phase(a, layer, DOWN, group, local_gate.data(), count, end_layer);
            }
            prior_count = prior.size();
        }
        for (const unsigned phase : {VOCAB, LOCAL_BEST, GREEDY}) {
            prior.front() = submit_phase(a, end_layer - 1, phase, 0, prior.data(), prior_count, end_layer);
            prior_count = 1;
        }
        return;
    }
    for (int64_t phase = first; phase < stop; ++phase) {
        std::array<TaskId, KV_HEADS> submitted{};
        if (phase == QKV || phase == ATTENTION) {
            const bool match_head = phase == ATTENTION && predecessor_count == KV_HEADS;
            for (unsigned head = 0; head < KV_HEADS; ++head) {
                const TaskId *waits = previous.data() + (match_head ? head : 0);
                submitted[head] =
                    submit_phase(a, start_layer, phase, head, waits, match_head ? 1 : predecessor_count, end_layer);
            }
            predecessor_count = KV_HEADS;
        } else {
            submitted[0] = submit_phase(a, start_layer, phase, 0, previous.data(), predecessor_count, end_layer);
            predecessor_count = 1;
        }
        previous = submitted;
    }
}
