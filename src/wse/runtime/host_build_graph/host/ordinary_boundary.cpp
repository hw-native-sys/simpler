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
#include "ordinary_boundary.h"
#include "sram_access.h"
#include "host_build_graph/host/graph_host_state.h"
#include <algorithm>
#include <iterator>
#include <map>
#include <tuple>
#include <utility>

namespace wse {
// Ordinary task operands or Graph invocation boundaries may use independent home GM.
// Foreign/imported windows, heap and hidden staging memory are not eligible.
void collect_home_gm_view(
    const WseLaunchState &state, const simpler::hbg::Tensor &tensor, TensorArgType tag,
    std::vector<WseBoundaryView> &views
) {
    WseBoundaryView view{};
    if (tag == TensorArgType::INPUT || tag == TensorArgType::INOUT) view.access |= WseBoundaryRead;
    if (tag == TensorArgType::OUTPUT_EXISTING || tag == TensorArgType::INOUT) view.access |= WseBoundaryWrite;
    if (!view.access || !wse::tensor_span(tensor, view.base, view.bytes)) return;
    for (const auto &mapping : state.global_windows) {
        const auto &window = mapping.window;
        if (mapping.domain_id != state.launches.device_id || mapping.mapping_id || mapping.read_only ||
            tensor.buffer.addr < window.base || tensor.buffer.addr - window.base >= window.bytes ||
            tensor.buffer.size > window.bytes - (tensor.buffer.addr - window.base))
            continue;
        wse::tensor_byte_layout(tensor, view);
        views.push_back(view);
        return;
    }
}

// Graph bodies are recorded against virtual parameters, so collect the actual
// invocation's ordinary boundary instead. Each shell has its own real addresses;
// the template contract supplies their roles (including output-only producers).
// This participates in the same task-ordered role inference as direct operands.
bool collect_graph_home_gm_views(GraphHostState &graph_state, WseLaunchState &state) {
    std::vector<WseBoundaryView> views;
    const size_t count = graph_host_upload_count(graph_state);
    for (size_t index = 0; index < count; ++index) {
        const auto upload = graph_host_upload(graph_state, index);
        if (!upload || !upload->outer_slot) return false;
        const auto entry = graph_state.graphs.find(upload->graph_key);
        if (entry == graph_state.graphs.end()) return false;
        const auto &roles = entry->second.boundary_match_info.tensors;
        const auto &payload = upload->outer_slot->to_payload();
        if (payload.tensor_count < 0 || static_cast<size_t>(payload.tensor_count) != roles.size()) return false;
        const auto id = upload->outer_slot->to_descriptor().task_id;
        if (!id.is_global()) return false;
        views.clear();
        for (int32_t i = 0; i < payload.tensor_count; ++i)
            wse::collect_home_gm_view(state, payload.tensor_data()[i], roles[i].tag, views);
        for (const auto &view : views)
            state.independent_gm_views.push_back({view, static_cast<uint32_t>(id.local_id())});
    }
    return true;
}

// Preserve occupied bytes and accepted TaskArgs directions, rather than admitting
// the full backing buffer or requiring a communication-specific declaration.
void record_boundary_views(
    WseLaunchRecords &records, const ChipTaskArgs &args, const PlatformChipArgs &accepted, int32_t pool_count,
    std::vector<WseIndependentGmView> &independent_gm_views
) {
    std::vector<WseBoundaryView> explicit_views;
    for (int i = 0; i < args.tensor_count() - pool_count; ++i) {
        const auto &tensor = args.tensor(i).ref();
        WseBoundaryView view{};
        if (!tensor.is_device_memory() || !wse::tensor_span(tensor, view.base, view.bytes)) continue;
        const auto dir = accepted.tensor(i).direction();
        if (dir == ArgDirection::IN || dir == ArgDirection::INOUT) view.access |= WseBoundaryRead;
        if (dir == ArgDirection::OUT || dir == ArgDirection::INOUT) view.access |= WseBoundaryWrite;
        explicit_views.push_back(view);
        if (!view.access) continue;
        wse::tensor_byte_layout(tensor, view);
        records.boundary_views.push_back(view);
    }
    const auto overlaps = [](const WseBoundaryView &a, const WseBoundaryView &b) {
        return a.base < b.base + b.bytes && b.base < a.base + a.bytes;
    };
    // An independent ordinary task/Graph operand never extends the explicit callable
    // binding, even through a hole or across one of its edges. A later local
    // consumer of an earlier output-only operand likewise cannot prove that
    // those bytes were readable on entry to the run (a passive Read may arrive
    // before that producer runs). Track prior write-only spans conservatively.
    std::sort(independent_gm_views.begin(), independent_gm_views.end(), [](const auto &a, const auto &b) {
        return std::pair{a.task, a.view.access == WseBoundaryWrite} <
               std::pair{b.task, b.view.access == WseBoundaryWrite};
    });
    std::map<uint64_t, uint64_t> prior_outputs;
    const auto independent_begin = records.boundary_views.size();
    for (auto &candidate : independent_gm_views) {
        auto &view = candidate.view;
        const bool explicit_binding = std::any_of(explicit_views.begin(), explicit_views.end(), [&](const auto &bound) {
            return overlaps(view, bound);
        });
        const uint64_t end = view.base + view.bytes;
        auto it = prior_outputs.lower_bound(view.base);
        if (it != prior_outputs.begin() && std::prev(it)->second > view.base) --it;
        if (it != prior_outputs.end() && it->first < end) view.access &= ~WseBoundaryRead;
        if (!view.access) continue;
        if (view.access == WseBoundaryWrite) {
            uint64_t begin = view.base, last = end;
            while (it != prior_outputs.end() && it->first <= last) {
                begin = std::min(begin, it->first);
                last = std::max(last, it->second);
                it = prior_outputs.erase(it);
            }
            prior_outputs.emplace(begin, last);
        }
        if (!explicit_binding) records.boundary_views.push_back(view);
    }
    // Many tasks may use the same ordinary view. Publish each exact geometry
    // once, combining only the proven access bits, not its surrounding buffer.
    auto geometry_less = [](const WseBoundaryView &a, const WseBoundaryView &b) {
        const auto akey = std::tie(a.base, a.bytes, a.dense_bytes, a.dims);
        const auto bkey = std::tie(b.base, b.bytes, b.dense_bytes, b.dims);
        if (akey != bkey) return akey < bkey;
        for (uint32_t i = 0; i < a.dims; ++i) {
            if (a.strides[i] != b.strides[i]) return a.strides[i] < b.strides[i];
            if (a.shapes[i] != b.shapes[i]) return a.shapes[i] < b.shapes[i];
        }
        return false;
    };
    auto first = records.boundary_views.begin() + independent_begin;
    std::sort(first, records.boundary_views.end(), geometry_less);
    auto out = first;
    for (auto it = first; it != records.boundary_views.end(); ++it) {
        if (out != first && !geometry_less(*std::prev(out), *it)) {
            std::prev(out)->access |= it->access;
        } else {
            *out++ = *it;
        }
    }
    records.boundary_views.erase(out, records.boundary_views.end());
}
}  // namespace wse
