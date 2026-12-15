#include "graph_builder.h"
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
#include "submission.h"
#include <set>
#include <cstring>
#include <cstdio>
#include <tuple>
#include "wse/group.h"
#include <memory>
#include <stdexcept>
#include <string>
#include "host_build_graph/host/dep_compute.h"
#include "host_build_graph/host/graph_submit.h"

namespace {
simpler::hbg::Tensor global_tensor(
    OrchContext *ctx, uint32_t domain_id, uint64_t byte_offset, const uint32_t *shape, uint32_t ndims, DataType dtype
) {
    const auto &state = *static_cast<WseLaunchState *>(static_cast<const WseOrchOps *>(ctx->ops)->launch_state);
    const auto width = get_element_size(dtype);
    if (!shape || !ndims || ndims > MAX_TENSOR_DIMS || !width || byte_offset % width) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __func__, "invalid WSE GM tensor geometry or alignment"
        );
        return {};
    }
    uint64_t elements = 1;
    for (uint32_t i = 0; i < ndims; ++i) {
        // TensorData::refresh_row_major_derived accumulates the contiguous extent in uint32_t.
        if (!shape[i] || elements > UINT32_MAX / shape[i]) {
            ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "invalid WSE GM tensor shape");
            return {};
        }
        elements *= shape[i];
    }
    for (const auto &mapping : state.global_windows) {
        if (mapping.domain_id != domain_id) continue;
        const auto &window = mapping.window;
        if (byte_offset > window.bytes || elements * width > window.bytes - byte_offset) break;
        return simpler::hbg::make_tensor_external(
            reinterpret_cast<void *>(window.base + byte_offset), shape, ndims, dtype
        );
    }
    ctx->orchestrator->report_fatal(
        SIMPLER_ERROR_INVALID_ARGS, __func__, "GM %u has no mapped window covering this tensor", domain_id
    );
    return {};
}

void define_group(OrchContext *ctx, uint32_t id, const std::vector<wse::GroupMember> &members) {
    auto &state = *static_cast<WseLaunchState *>(static_cast<const WseOrchOps *>(ctx->ops)->launch_state);
    try {
        if (active_graph_recording(ctx->orchestrator))
            throw std::invalid_argument("WSE groups cannot be defined during Graph recording");
        if (id >= WSE_GROUP_COUNT || members.empty())
            throw std::invalid_argument("WSE group requires nonempty members and ID in [0,8)");
        std::set<std::tuple<uint32_t, uint32_t, uint32_t>> unique;
        for (const auto &m : members) {
            if (m.core_id >= uint32_t(ctx->orchestrator->total_cluster_count) || m.pe_id >= WSE_PE_PER_CORE ||
                !unique.emplace(m.device_id, m.core_id, m.pe_id).second)
                throw std::invalid_argument("WSE group has duplicate or invalid members");
        }
        std::lock_guard lock(state.launches_mutex);
        if (state.launches.groups.size() >= UINT32_MAX)
            throw std::overflow_error("WSE group declaration count overflow");
        state.launches.groups.push_back({id, members});
        state.launches.current_groups[id] = state.launches.groups.size() - 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE group definition rejected: %s\n", e.what());
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", e.what());
    }
}
wse::CounterHandle alloc_counter(OrchContext *ctx, const std::string &key, const WseCounterSpec &requested) {
    auto &state = *static_cast<WseLaunchState *>(static_cast<const WseOrchOps *>(ctx->ops)->launch_state);
    try {
        auto spec = requested;
        if (spec.device_ids.empty()) spec.device_ids.push_back(state.device_id);
        std::sort(spec.device_ids.begin(), spec.device_ids.end());
        if (key.empty() || key.size() > 128 || !spec.wait_timeout_ms ||
            std::adjacent_find(spec.device_ids.begin(), spec.device_ids.end()) != spec.device_ids.end() ||
            !std::binary_search(spec.device_ids.begin(), spec.device_ids.end(), state.device_id))
            throw std::invalid_argument("invalid WSE counter declaration");
        std::lock_guard lock(state.launches_mutex);
        auto &definitions = state.launches.counters;
        for (uint32_t i = 0; i < definitions.size(); ++i)
            if (definitions[i].key == key) {
                const auto &old = definitions[i].spec;
                if (old.initial_value != spec.initial_value || old.device_ids != spec.device_ids ||
                    old.wait_timeout_ms != spec.wait_timeout_ms)
                    throw std::invalid_argument("conflicting WSE counter declaration");
                return {i};
            }
        if (definitions.size() >= UINT32_MAX) throw std::overflow_error("WSE counter binding count overflow");
        definitions.push_back({key, std::move(spec)});
        return {uint32_t(definitions.size() - 1)};
    } catch (const std::exception &error) {
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", error.what());
        return {UINT32_MAX};
    }
}
TaskOutputTensors submit(OrchContext *ctx, int32_t kernel, const CoreTaskArgs &args, const WseLaunchSpec &launch) {
    auto &orch = *ctx->orchestrator;
    auto &state = *static_cast<WseLaunchState *>(static_cast<const WseOrchOps *>(ctx->ops)->launch_state);
    if (orch.is_fatal()) return {};
    try {
        const int32_t count = args.launch_spec.block_num();
        if (orch.total_cluster_count <= 0 || kernel < 0 || args.has_error() || count <= 0 || launch.thread_num < 1 ||
            launch.thread_num > WSE_PE_PER_CORE ||
            (!launch.block_args.empty() && launch.block_args.size() != static_cast<size_t>(count)))
            throw std::invalid_argument("invalid WSE Block count, Thread count or launch table length");
        if (launch.placement.size() != static_cast<size_t>(count))
            throw std::invalid_argument("WSE SS/SPMD requires exactly one explicit Core ID per Block");
        if (count != 1 && args.predicate().op != PredicateOp::NONE)
            throw std::invalid_argument("WSE predicates require a single Block");
        if (!launch.block_args.empty() && (args.tensor_count() || args.scalar_count()))
            throw std::invalid_argument("per-Block arguments require an empty common argument list");
        auto *recording = active_graph_recording(&orch);
        const bool sync_start = args.launch_spec.require_sync_start();
        if (sync_start && count < 2) throw std::invalid_argument("WSE sync_start requires at least two Blocks");
        if (sync_start && recording)
            throw std::invalid_argument("WSE sync_start is supported only for directly submitted SPMD tasks");
        std::vector<int32_t> first_block_on_core;
        if (sync_start) first_block_on_core.assign(orch.total_cluster_count, -1);
        uint32_t group_mask = 0;
        if (recording && !launch.group_ids.empty())
            throw std::invalid_argument("WSE group launches cannot be recorded in a Graph");
        for (auto id : launch.group_ids) {
            if (id >= WSE_GROUP_COUNT || !state.launches.current_groups.count(id) || (group_mask & (1u << id)))
                throw std::invalid_argument("WSE launch group is undefined, duplicated or out of range");
            group_mask |= 1u << id;
        }
        if (group_mask && args.predicate().op != PredicateOp::NONE)
            throw std::invalid_argument("WSE group launches cannot be predicated");
        WseKernelLaunch captured;
        {
            std::lock_guard lock(state.launches_mutex);
            for (auto id : launch.group_ids)
                captured.groups.push_back(state.launches.current_groups.at(id));
            for (auto counter : launch.counters) {
                if (counter.index >= state.launches.counters.size())
                    throw std::invalid_argument("WSE launch binds an unallocated counter");
                captured.counters.push_back(counter.index);
            }
        }
        captured.blocks.resize(count);
        size_t tensor_count = 0;
        for (int32_t b = 0; b < count; ++b) {
            const auto *input = launch.block_args.empty() ? &args : launch.block_args[b];
            if (!input || input->has_error()) throw std::invalid_argument("invalid WSE Block arguments");
            if (!launch.block_args.empty() &&
                (input->explicit_dep_count() || input->predicate().op != PredicateOp::NONE))
                throw std::invalid_argument("dependencies and predicate belong to the Kernel invocation");
            const auto *first = launch.block_args.empty() ? &args : launch.block_args.front();
            if (input->tensor_count() != first->tensor_count() || input->scalar_count() != first->scalar_count())
                throw std::invalid_argument("WSE Blocks must use the same Kernel argument signature");
            auto &block = captured.blocks[b];
            block.plan.group_mask = group_mask;
            const auto &where = launch.placement[b];
            if (where.core_id >= static_cast<uint32_t>(orch.total_cluster_count) ||
                where.thread_pes.size() > WSE_PE_PER_CORE)
                throw std::invalid_argument("WSE Block targets an inactive Core or invalid Thread count");
            if (sync_start) {
                auto &first_block = first_block_on_core[where.core_id];
                if (first_block >= 0)
                    throw std::invalid_argument(
                        "WSE sync_start requires distinct Cores: Blocks " + std::to_string(first_block) + " and " +
                        std::to_string(b) + " target Core " + std::to_string(where.core_id)
                    );
                first_block = b;
            }
            block.plan.core_id = where.core_id;
            block.plan.thread_num = where.thread_pes.empty() ? launch.thread_num : where.thread_pes.size();
            uint32_t mask = 0;
            for (uint32_t t = 0; t < block.plan.thread_num; ++t) {
                const uint32_t pe = where.thread_pes.empty() ? t : where.thread_pes[t];
                if (pe >= WSE_PE_PER_CORE || (mask & (1u << pe)))
                    throw std::invalid_argument("WSE Threads require distinct PEs on their Block's Core");
                mask |= 1u << pe;
                block.plan.thread_pes[t] = pe;
            }
            block.plan.tensor_count = input->tensor_count();
            block.plan.scalar_count = input->scalar_count();
            block.tensors.resize(input->tensor_count());
            block.directions.reserve(input->tensor_count());
            tensor_count += input->tensor_count();
            for (int32_t i = 0; i < input->tensor_count(); ++i) {
                if (input->tag(i) == TensorArgType::OUTPUT)
                    throw std::invalid_argument("WSE Block arguments require preallocated SRAM Tensor views");
                const auto &tensor = input->tensor(i).ref();
                if (tensor.address_space != AddressSpace::DEVICE || tensor.dtype != first->tensor(i).ref().dtype)
                    throw std::invalid_argument("WSE Block Tensor signature or address space mismatch");
                block.tensors[i].copy(tensor);
                block.directions.push_back(input->tag(i));
                if (recording) {
                    if (!graph_classify_tensor(*recording, recording->task_count, tensor))
                        throw std::invalid_argument("WSE Block Tensor is outside the Graph boundary");
                    auto &stored = block.tensors[i];
                    if (tensor.owner_task_id.space() == TaskId::Space::PARAM) {
                        stored.buffer.addr = 0;
                        stored.start_offset -= recording->bound_boundary()
                                                   .params.tensor(tensor.owner_task_id.local_id())
                                                   .ref()
                                                   .start_offset;
                    } else {
                        stored.buffer.addr -= GRAPH_RECORD_BASE + recording->bound_boundary().param_used_heap_size;
                    }
                }
            }
            block.scalars.resize(input->scalar_count());
            input->pack_scalars(block.scalars.data());
            block.scalar_parameters.assign(input->scalar_count(), -1);
            if (recording) {
                const auto &params = recording->bound_boundary().params;
                const auto base = reinterpret_cast<uintptr_t>(params.scalar_slot_base());
                for (int32_t i = 0; i < input->scalar_count(); ++i) {
                    const auto origin = reinterpret_cast<uintptr_t>(input->scalar_origin(i));
                    if (input->scalar_dynamic(i) && origin >= base &&
                        origin - base < params.scalar_count() * sizeof(uint64_t) &&
                        (origin - base) % sizeof(uint64_t) == 0) {
                        block.scalar_parameters[i] = (origin - base) / sizeof(uint64_t);
                        block.scalars[i] = 0;
                    }
                }
            }
        }
        // A common argument list has one access set regardless of the number of Blocks.
        // Per-Block argument lists still contribute every independently bound view.
        if (launch.block_args.empty()) tensor_count = args.tensor_count();
        auto tensors = std::make_unique<TensorRef[]>(tensor_count);
        std::vector<TensorArgType> tags;
        tags.reserve(tensor_count);
        size_t cursor = 0;
        for (int32_t b = 0; b < (launch.block_args.empty() ? 1 : count); ++b) {
            const auto &input = launch.block_args.empty() ? args : *launch.block_args[b];
            for (int32_t i = 0; i < input.tensor_count(); ++i) {
                tensors[cursor++] = &input.tensor(i).ref();
                tags.push_back(input.tag(i));
            }
        }
        const DepInputs dependencies{
            static_cast<int32_t>(tensor_count), tensors.get(), tags.data(),
            static_cast<int32_t>(args.explicit_dep_count()), args.explicit_deps_data()
        };
        const auto result = wse::submit_placed_task(&orch, kernel, args, dependencies);
        if (orch.is_fatal() || !result.task_id().is_valid() || (recording && recording->unsupported)) return result;
        std::lock_guard lock(state.launches_mutex);
        auto &dest = recording ? state.launches.graphs[recording->graph_key] : state.launches.ordinary;
        dest.emplace(result.task_id().local_id(), std::move(captured));
        return result;
    } catch (const std::exception &error) {
        orch.report_fatal(SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "%s", error.what());
        return {};
    }
}
}  // namespace

void wse::bind_ops(OrchContext *ctx, WseOrchOps &ops, WseLaunchState &state) {
    static_cast<OrchOps &>(ops) = *ctx->ops;
    ops.device_id = state.device_id;
    ops.global_tensor = global_tensor;
    ops.define_group = define_group;
    ops.alloc_counter = alloc_counter;
    ops.submit_wse = submit;
    ops.launch_state = &state;
    ctx->ops = &ops;
}
