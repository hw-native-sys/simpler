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
#include "delivery_order.h"
#include "sram_access.h"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace wse {
namespace {
using Tensor = simpler::hbg::Tensor;
using Range = std::tuple<uint64_t, int32_t, uint64_t, uint64_t>;
using Ranges = std::vector<Range>;

void check(bool ok, const char *message) {
    if (!ok) throw std::invalid_argument(message);
}

void add_runs(Ranges &runs, const Tensor &v, uint64_t rows, uint64_t width, uint64_t pitch) {
    const auto unit = get_element_size(v.dtype);
    const uint64_t base = uint64_t(v.start_offset) * unit;
    if (pitch == width) {
        width *= rows;
        rows = 1;
    }
    for (uint64_t r = 0; r < rows; ++r) {
        const auto start = base + r * pitch;
        runs.emplace_back(v.buffer.addr, v.version, start, start + width);
    }
}

void normalize(Ranges &ranges) {
    std::sort(ranges.begin(), ranges.end());
    size_t n = 0;
    for (const auto &range : ranges) {
        auto [root, version, begin, end] = range;
        if (n && std::get<0>(ranges[n - 1]) == root && std::get<1>(ranges[n - 1]) == version) {
            auto &last = std::get<3>(ranges[n - 1]);
            check(begin >= last, "overlapping WSE arrival contributions");
            if (begin == last) {
                last = end;
                continue;
            }
        }
        ranges[n++] = range;
    }
    ranges.resize(n);
}
}  // namespace

void unique_waits(std::vector<WseWaitRef> &waits) {
    std::sort(waits.begin(), waits.end(), [](auto a, auto b) {
        return std::tie(a.task, a.arrival) < std::tie(b.task, b.arrival);
    });
    waits.erase(
        std::unique(
            waits.begin(), waits.end(),
            [](auto a, auto b) {
                return a.task == b.task && a.arrival == b.arrival;
            }
        ),
        waits.end()
    );
}

void append_arrivals(
    std::vector<WseWaitRef> &waits, const std::vector<WseArrivalRef> &refs, const WseLaunchRecords &records
) {
    for (auto r : refs) {
        check(r.task.is_global(), "foreign WSE arrival task");
        auto prev = records.ordinary.find(r.task.local_id());
        check(
            prev != records.ordinary.end() && prev->second.collective && r.arrival < prev->second.arrival_count,
            "unknown WSE arrival reference"
        );
        waits.push_back({uint32_t(r.task.local_id()), r.arrival});
    }
}

uint32_t AutoSram::owner(const Tensor &v) const { return resolve(v).owner; }

void AutoSram::collective(
    const WseCommTaskSpec &spec, WseKernelLaunch &launch, const WseLaunchRecords &records, int32_t task
) {
    check(active() && !spec.blocks.empty() && spec.blocks.size() <= INT16_MAX, "invalid WSE communication Block count");
    check(!spec.outputs.empty() && spec.outputs.size() < UINT32_MAX, "invalid WSE arrival count");
    append_arrivals(launch.waits, spec.arrivals, records);
    unique_waits(launch.waits);
    launch.collective = true;
    launch.arrival_count = spec.outputs.size();
    std::vector<Ranges> writes(launch.arrival_count);
    std::vector<uint32_t> receivers;
    for (const auto &views : spec.outputs) {
        check(!views.empty(), "empty WSE arrival");
        receivers.push_back(owner(views.front()));
    }
    launch.blocks.resize(spec.blocks.size());
    for (uint32_t b = 0; b < spec.blocks.size(); ++b) {
        const auto &src = spec.blocks[b];
        check(
            src.pe < WSE_PE_PER_CORE && !src.moves.empty() && src.moves.size() <= UINT32_MAX / 2,
            "invalid WSE sender PE or transfer count"
        );
        auto &block = launch.blocks[b];
        auto &plan = block.plan;
        plan.core_id = src.core;
        plan.thread_pes[0] = src.pe;
        plan.thread_num = 1;
        plan.move_count = src.moves.size();
        plan.tensor_count = 2 * plan.move_count;
        block.tensors.reserve(plan.tensor_count);
        append_arrivals(block.waits, src.arrivals, records);
        std::vector<TaskId> deps = src.after;
        for (const auto &m : src.moves) {
            check(m.arrival < launch.arrival_count, "invalid WSE transfer arrival index");
            CoreTaskArgs pair;
            pair.add_input(m.src);
            pair.add_output(m.dst);
            const auto layout = m.layout;
            auto [core, move] = communication(pair, layout, records, true);
            check(core == src.core, "WSE sender does not own transfer source");
            check(move.dst_core == receivers[m.arrival], "WSE arrival spans multiple receivers");
            move.arrival = m.arrival;
            const auto &t = move.transfer;
            add_runs(writes[m.arrival], m.dst, t.rows, t.row_bytes, t.dst_stride_bytes);
            track_block(pair, move, task, b, deps, block.waits, m.arrival);
            block.tensors.push_back(m.src);
            block.tensors.push_back(m.dst);
            launch.moves.push_back(move);
        }
        for (auto dep : deps) {
            check(dep.is_global() && dep.local_id() >= 0 && dep.local_id() < task, "invalid WSE Block dependency");
            block.waits.push_back({uint32_t(dep.local_id()), UINT32_MAX});
        }
        unique_waits(block.waits);
    }
    for (uint32_t i = 0; i < launch.arrival_count; ++i) {
        Ranges expected;
        for (const auto &view : spec.outputs[i]) {
            check(owner(view) == receivers[i] && !view.manual_dep, "invalid WSE arrival view");
            if (view.is_contiguous) add_runs(expected, view, 1, view.nbytes(), view.nbytes());
            else {
                check(view.ndims == 2 && view.strides[1] == 1, "WSE arrival requires dense or row-strided views");
                auto unit = get_element_size(view.dtype);
                add_runs(
                    expected, view, view.shapes[0], uint64_t(view.shapes[1]) * unit, uint64_t(view.strides[0]) * unit
                );
            }
        }
        normalize(expected);
        normalize(writes[i]);
        if (expected != writes[i])
            throw std::invalid_argument(
                "incomplete WSE delivery: task=" + std::to_string(task) + " arrival=" + std::to_string(i) +
                " Core=" + std::to_string(receivers[i])
            );
    }
}

// Slot eligibility depends on every contributing sender, not the first one encountered.
void AutoSram::allocate_counters(DeliveryOrder &order, WseLaunchRecords &records) {
    struct Slot {
        uint64_t address;
        WseWaitRef last;
        uint32_t generation, target;
    };
    std::map<uint32_t, std::vector<Slot>> slots;
    struct Contributions {
        std::vector<uint32_t> blocks;
        std::vector<WseCommPlan *> remote;
        uint32_t bytes{};
    };
    std::vector<uint32_t> ids;
    for (const auto &[id, launch] : records.ordinary)
        if (launch.collective) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    for (const auto id : ids) {
        auto &launch = records.ordinary.at(id);
        std::vector<Contributions> groups(launch.arrival_count);
        size_t next = 0;
        for (uint32_t b = 0; b < launch.blocks.size(); ++b) {
            for (uint32_t m = 0; m < launch.blocks[b].plan.move_count; ++m) {
                auto &move = launch.moves.at(next++);
                if (move.kind != WseCommKind::WRITE_WITH_NOTIFY) continue;
                auto &g = groups[move.arrival];
                check(move.target <= UINT32_MAX - g.bytes, "WSE arrival byte count overflow");
                g.bytes += move.target;
                g.remote.push_back(&move);
                if (g.blocks.empty() || g.blocks.back() != b) g.blocks.push_back(b);
            }
        }
        for (uint32_t i = 0; i < groups.size(); ++i) {
            auto &group = groups[i];
            if (group.remote.empty()) continue;
            auto core = group.remote.front()->dst_core;
            auto &on_core = slots[core];
            auto eligible = [&](const Slot &slot) {
                if (slot.target > UINT32_MAX - group.bytes || slot.last.task == id) return false;
                const auto ready = order.point(slot.last);
                return std::all_of(group.blocks.begin(), group.blocks.end(), [&](uint32_t b) {
                    return order.precedes(ready, order.start(id, b));
                });
            };
            auto it = std::find_if(on_core.begin(), on_core.end(), eligible);
            if (it == on_core.end()) {
                auto &p = pools_.at(core);
                if (p.counter_bytes / 4 >= 4096 || p.bytes - p.counter_bytes < 4)
                    throw std::length_error(
                        "WSE notification slots exhausted: Core=" + std::to_string(core) +
                        " task=" + std::to_string(id) + " arrival=" + std::to_string(i) +
                        " allocated=" + std::to_string(p.counter_bytes / 4)
                    );
                p.counter_bytes += sizeof(uint32_t);
                on_core.push_back({p.base + p.bytes - p.counter_bytes, {UINT32_MAX, 0}, 0, 0});
                it = on_core.end() - 1;
            } else {
                ++it->generation;
                for (auto b : group.blocks)
                    launch.blocks[b].waits.push_back(it->last);
            }
            it->target += group.bytes;
            for (auto *remote : group.remote) {
                remote->transfer.notify_address = it->address;
                remote->target = it->target;
                remote->generation = it->generation;
                remote->previous = it->last.task;
                remote->previous_arrival = it->last.arrival;
            }
            it->last = {id, i};
        }
        for (auto &b : launch.blocks)
            unique_waits(b.waits);
    }
}
}  // namespace wse
