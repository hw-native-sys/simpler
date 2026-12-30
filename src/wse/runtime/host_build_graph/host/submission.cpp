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
#include "graph_builder.h"
#include "submission.h"
#include <algorithm>
#include <set>
#include <cstdio>
#include <tuple>
#include "wse/group.h"
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include "host_build_graph/host/dep_compute.h"
#include "host_build_graph/host/graph_submit.h"

namespace {
WseLaunchState &launch_state(OrchContext *ctx) {
    return *static_cast<WseLaunchState *>(static_cast<const WseOrchOps *>(ctx->ops)->launch_state);
}

simpler::hbg::Tensor global_tensor(
    OrchContext *ctx, uint32_t domain_id, uint64_t byte_offset, const uint32_t *shape, uint32_t ndims, DataType dtype
) {
    const auto &state = launch_state(ctx);
    const auto width = get_element_size(dtype);
    if (!shape || !ndims || ndims > MAX_TENSOR_DIMS || !width || byte_offset % width) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __func__, "invalid WSE GM tensor geometry or alignment"
        );
        return {};
    }
    uint64_t elements = 1;
    for (uint32_t i = 0; i < ndims; ++i) {
        // TensorData::strides stores per-dimension element strides in uint32_t.
        if (!shape[i] || elements > UINT32_MAX / shape[i]) {
            ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "invalid WSE GM tensor shape");
            return {};
        }
        elements *= shape[i];
    }
    for (const auto &mapping : state.global_windows) {
        if (mapping.domain_id != domain_id || mapping.mapping_id) continue;
        const auto &window = mapping.window;
        if (byte_offset > window.bytes || elements * width > window.bytes - byte_offset) break;
        return simpler::hbg::make_tensor_external(
            reinterpret_cast<void *>(window.base + byte_offset), shape, ndims, dtype
        );
    }
    std::fprintf(stderr, "WSE GM %u has no mapped window covering this tensor\n", domain_id);
    ctx->orchestrator->report_fatal(
        SIMPLER_ERROR_INVALID_ARGS, __func__, "GM %u has no mapped window covering this tensor", domain_id
    );
    return {};
}

uint64_t kernel_sync_address(OrchContext *ctx, uint32_t device, uint64_t byte_offset, uint32_t width) {
    const auto &state = launch_state(ctx);
    if (active_graph_recording(ctx->orchestrator) || (width != 1 && width != 2 && width != 4 && width != 8) ||
        byte_offset % width) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __func__, "invalid WSE Kernel Sync binding or Graph capture"
        );
        return 0;
    }
    for (const auto &mapping : state.sync_windows) {
        if (mapping.device_id != device) continue;
        if (byte_offset <= mapping.window.bytes && width <= mapping.window.bytes - byte_offset)
            return mapping.window.base + byte_offset;
        break;
    }
    ctx->orchestrator->report_fatal(
        SIMPLER_ERROR_INVALID_ARGS, __func__, "Device %u has no application Kernel Sync word covering this binding",
        device
    );
    return 0;
}

void define_group(OrchContext *ctx, uint32_t id, std::vector<wse::GroupEndpoint> members) {
    auto &state = launch_state(ctx);
    try {
        if (active_graph_recording(ctx->orchestrator))
            throw std::invalid_argument("WSE groups cannot be defined during Graph recording");
        if (id >= WSE_GROUP_COUNT || members.empty())
            throw std::invalid_argument("WSE group requires nonempty members and ID in [0,72)");
        std::set<std::tuple<uint32_t, uint32_t, uint32_t>> unique;
        for (const auto &m : members) {
            if (m.core_id >= uint32_t(ctx->orchestrator->total_cluster_count) || m.pe_id >= WSE_PE_PER_CORE ||
                !unique.emplace(m.device_id, m.core_id, m.pe_id).second)
                throw std::invalid_argument("WSE group has duplicate or invalid members");
        }
        std::lock_guard lock(state.launches_mutex);
        if (state.launches.groups.size() >= UINT32_MAX)
            throw std::overflow_error("WSE group declaration count overflow");
        state.launches.groups.push_back({id, std::move(members)});
        state.launches.current_groups[id] = state.launches.groups.size() - 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE group definition rejected: %s\n", e.what());
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", e.what());
    }
}

void require_auto(OrchContext *ctx) {
    if (active_graph_recording(ctx->orchestrator) || ctx->orchestrator->in_manual_scope())
        throw std::invalid_argument("managed WSE SRAM requires direct Auto Scope submission");
}

void bind_sram(OrchContext *ctx, int32_t external_tensors) {
    try {
        require_auto(ctx);
        if (ctx->orchestrator->task_allocator.active_count())
            throw std::invalid_argument("bind WSE SRAM pools before submitting tasks");
        launch_state(ctx).sram.bind(external_tensors);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE SRAM binding rejected: %s\n", e.what());
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", e.what());
    }
}

simpler::hbg::Tensor create_tensor(OrchContext *ctx, uint32_t core, const TensorCreateInfo &info, DepMode mode) {
    try {
        require_auto(ctx);
        return launch_state(ctx).sram.create(core, info, mode);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "WSE Tensor on Core %u rejected: %s\n", core, e.what());
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", e.what());
        return {};
    }
}

TaskOutputTensors submit_impl(
    OrchContext *ctx, int32_t kernel, const CoreTaskArgs &args, const WseLaunchSpec &launch,
    const WseCommPlan *comm = nullptr
) {
    auto &orch = *ctx->orchestrator;
    auto &state = launch_state(ctx);
    if (orch.is_fatal()) return {};
    try {
        const int32_t count = args.launch_spec.block_num();
        const bool per_block = !launch.block_args.empty();
        const bool managed = state.sram.active();
        const bool sync_start = args.launch_spec.require_sync_start();
        if (!comm && (kernel < 0 || static_cast<size_t>(kernel) >= state.kernel_count || !state.registered_modes))
            throw std::invalid_argument("WSE kernel ID is outside the bound callable");
        const auto registered =
            comm ? static_cast<uint64_t>(WseKernelMode::MULTI_THREAD) : state.registered_modes[kernel];
        if (const auto *error = wse::launch_mode_error(launch.mode, registered, sync_start, !launch.group_ids.empty()))
            throw std::invalid_argument(std::string(error) + ": " + wse_kernel_mode_name(launch.mode));
        const bool single_thread = launch.mode == WseKernelMode::SINGLE_THREAD;
        if (orch.total_cluster_count <= 0 || args.has_error() || count <= 0 ||
            (per_block && launch.block_args.size() != static_cast<size_t>(count)))
            throw std::invalid_argument("invalid WSE Block count, Thread count or launch table length");
        if (single_thread) {
            if (launch.thread_num != 1)
                throw std::invalid_argument("WSE SINGLE_THREAD launches require thread_num == 1");
        } else if (launch.thread_num < 1 || launch.thread_num > WSE_PE_PER_CORE) {
            throw std::invalid_argument("invalid WSE Block count, Thread count or launch table length");
        }
        if (launch.placement.size() != static_cast<size_t>(count))
            throw std::invalid_argument("WSE SS/SPMD requires exactly one explicit Core ID per Block");
        if (count != 1 && args.predicate().op != PredicateOp::NONE)
            throw std::invalid_argument("WSE predicates require a single Block");
        if (per_block && (args.tensor_count() || args.scalar_count()))
            throw std::invalid_argument("per-Block arguments require an empty common argument list");
        auto *recording = active_graph_recording(&orch);
        if (sync_start && count < 2) throw std::invalid_argument("WSE sync_start requires at least two Blocks");
        if (sync_start && recording)
            throw std::invalid_argument("WSE sync_start is supported only for directly submitted SPMD tasks");
        std::vector<int32_t> first_block_on_core;
        if (sync_start) first_block_on_core.assign(orch.total_cluster_count, -1);
        if (recording && !launch.group_ids.empty())
            throw std::invalid_argument("WSE group launches cannot be recorded in a Graph");
        WseKernelLaunch captured;
        if (comm) captured.moves.push_back(*comm);
        if (managed) {
            require_auto(ctx);
            if (args.predicate().op != PredicateOp::NONE || args.allow_early_resolve())
                throw std::invalid_argument("managed WSE graphs require unconditional tasks with ordinary completion");
        }
        if (!launch.collective_peers.empty()) {
            std::set<std::pair<uint32_t, uint32_t>> unique;
            for (const auto &peer : launch.collective_peers) {
                if (peer.device_id == state.launches.device_id || peer.core_id >= uint32_t(orch.total_cluster_count) ||
                    !unique.emplace(peer.device_id, peer.core_id).second)
                    throw std::invalid_argument("Invalid or duplicate remote collective Core");
            }
            captured.collective_peers = launch.collective_peers;
        }
        captured.mode = launch.mode;
        captured.shared_arguments = !per_block;
        if (!launch.group_ids.empty()) {
            std::lock_guard lock(state.launches_mutex);
            std::set<uint32_t> ids;
            for (auto id : launch.group_ids) {
                auto found = state.launches.current_groups.find(id);
                if (id >= WSE_GROUP_COUNT || found == state.launches.current_groups.end() || !ids.insert(id).second)
                    throw std::invalid_argument("WSE launch group is undefined, duplicated or out of range");
                captured.groups.push_back(found->second);
            }
        }
        if (!captured.groups.empty() && args.predicate().op != PredicateOp::NONE)
            throw std::invalid_argument("WSE group launches cannot be predicated");
        captured.blocks.resize(count);
        // A common argument list contributes a single access set across all Blocks.
        const auto *first = per_block ? launch.block_args.front() : &args;
        if (!first || first->has_error()) throw std::invalid_argument("invalid WSE Block arguments");
        const size_t tensor_count = static_cast<size_t>(first->tensor_count()) * (per_block ? count : 1);
        auto tensors = std::make_unique<TensorRef[]>(tensor_count);
        std::vector<TensorArgType> tags;
        tags.reserve(tensor_count);
        std::vector<TaskId> deps;
        for (uint32_t i = 0; i < args.explicit_dep_count(); ++i)
            deps.push_back(args.explicit_dep(i));
        for (int32_t b = 0; b < count; ++b) {
            const bool collect_accesses = per_block || b == 0;
            const auto *input = per_block ? launch.block_args[b] : &args;
            if (!input || input->has_error()) throw std::invalid_argument("invalid WSE Block arguments");
            if (per_block && (input->explicit_dep_count() || input->predicate().op != PredicateOp::NONE))
                throw std::invalid_argument("dependencies and predicate belong to the Kernel invocation");
            if (input->tensor_count() != first->tensor_count() || input->scalar_count() != first->scalar_count())
                throw std::invalid_argument("WSE Blocks must use the same Kernel argument signature");
            auto &block = captured.blocks[b];
            block.plan.group_count = captured.groups.size();
            const auto &where = launch.placement[b];
            if (where.core_id >= static_cast<uint32_t>(orch.total_cluster_count) ||
                where.thread_pes.size() > WSE_PE_PER_CORE)
                throw std::invalid_argument(
                    "WSE Block " + std::to_string(b) + " targets an inactive Core or invalid Thread count"
                );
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
            if (single_thread) {
                if (!where.thread_pes.empty())
                    throw std::invalid_argument(
                        "WSE SINGLE_THREAD Block " + std::to_string(b) + " on Core " + std::to_string(where.core_id) +
                        " cannot name PE participants"
                    );
                block.plan.thread_num = 0;
            } else {
                block.plan.thread_num = where.thread_pes.empty() ? launch.thread_num : where.thread_pes.size();
                for (uint32_t t = 0; t < block.plan.thread_num; ++t)
                    block.plan.thread_pes[t] = where.thread_pes.empty() ? t : where.thread_pes[t];
            }
            if (!wse::valid_block_placement(block.plan, launch.mode))
                throw std::invalid_argument(
                    "WSE Threads require distinct PEs on their Block's Core: Block " + std::to_string(b) + " Core " +
                    std::to_string(where.core_id)
                );
            block.plan.tensor_count = input->tensor_count();
            block.plan.scalar_count = input->scalar_count();
            block.tensors.resize(input->tensor_count());
            for (int32_t i = 0; i < input->tensor_count(); ++i) {
                if (input->tag(i) == TensorArgType::OUTPUT)
                    throw std::invalid_argument("WSE Block arguments require preallocated SRAM Tensor views");
                const auto &tensor = input->tensor(i).ref();
                if (tensor.address_space != AddressSpace::DEVICE || tensor.dtype != first->tensor(i).ref().dtype)
                    throw std::invalid_argument("WSE Block Tensor signature or address space mismatch");
                if (input->tag(i) != TensorArgType::INPUT)
                    for (const auto &mapping : state.global_windows) {
                        const auto &window = mapping.window;
                        if (mapping.read_only && tensor.buffer.addr >= window.base &&
                            tensor.buffer.addr - window.base < window.bytes &&
                            tensor.buffer.size <= window.bytes - (tensor.buffer.addr - window.base))
                            throw std::invalid_argument("WSE Block cannot write a read-only GM grant");
                    }
                if (input->tag(i) == TensorArgType::OUTPUT_EXISTING) {
                    static_assert(MAX_TENSOR_ARGS <= 32);
                    block.plan.output_mask |= uint32_t{1} << i;
                }
                block.tensors[i].copy(tensor);
                if (collect_accesses) {
                    // AutoSram tracks exact ranges, including holes in pitched DMA.
                    tensors[tags.size()] = &tensor;
                    tags.push_back(managed && !tensor.manual_dep ? TensorArgType::NO_DEP : input->tag(i));
                }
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
            if (managed && collect_accesses)
                state.sram.track_block(
                    *input, comm ? *comm : WseCommPlan{}, orch.task_allocator.active_count(),
                    !per_block && count > 1 ? WseTensorWait::ALL_BLOCKS : b, sync_start, deps, state.launches
                );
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
        if (managed) {
            std::sort(deps.begin(), deps.end());
            deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        }
        const DepInputs dependencies{
            static_cast<int32_t>(tensor_count), tensors.get(), tags.data(), static_cast<int32_t>(deps.size()),
            deps.data()
        };
        const auto result = wse::submit_placed_task(&orch, kernel, args, dependencies);
        if (orch.is_fatal() || !result.task_id().is_valid() || (recording && recording->unsupported)) return result;
        std::lock_guard lock(state.launches_mutex);
        auto &dest = recording ? state.launches.graphs[recording->graph_key] : state.launches.ordinary;
        dest.emplace(result.task_id().local_id(), std::move(captured));
        return result;
    } catch (const std::exception &error) {
        std::fprintf(
            stderr, "WSE task %d rejected: %s\n", static_cast<int>(orch.task_allocator.active_count()), error.what()
        );
        orch.report_fatal(SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "%s", error.what());
        return {};
    }
}

TaskOutputTensors submit(OrchContext *ctx, int32_t kernel, const CoreTaskArgs &args, const WseLaunchSpec &launch) {
    const auto *end = args.tag_data() + args.tensor_count();
    if (std::find(args.tag_data(), end, TensorArgType::OUTPUT) == end) return submit_impl(ctx, kernel, args, launch);
    auto &state = launch_state(ctx);
    if (!state.sram.active() || args.has_error() || launch.placement.size() != 1 || !launch.block_args.empty()) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __func__,
            "implicit SRAM output requires one placed Block and a pool; use rt_wse_tensor for shared outputs"
        );
        return {};
    }
    // Lower the single-owner creation shorthand to the same logical roots as explicit views.
    CoreTaskArgs converted;
    converted.launch_spec = args.launch_spec;
    std::vector<simpler::hbg::Tensor> roots(args.tensor_count());
    for (int i = 0; i < args.tensor_count(); ++i) {
        switch (args.tag(i)) {
        case TensorArgType::OUTPUT:
            roots[i] = create_tensor(ctx, launch.placement[0].core_id, args.tensor(i).create_info(), DepMode::AUTO);
            if (ctx->orchestrator->is_fatal()) return {};
            converted.add_output(roots[i]);
            break;
        case TensorArgType::OUTPUT_EXISTING:
            converted.add_output(args.tensor(i).ref());
            break;
        case TensorArgType::INPUT:
            converted.add_input(args.tensor(i).ref());
            break;
        case TensorArgType::INOUT:
            converted.add_inout(args.tensor(i).ref());
            break;
        case TensorArgType::NO_DEP:
            converted.add_no_dep(args.tensor(i).ref());
            break;
        }
    }
    for (int i = 0; i < args.scalar_count(); ++i)
        converted.add_scalar(args.scalar(i));
    converted.set_dependencies(args.explicit_deps_data(), args.explicit_dep_count());
    converted.set_predicate(args.predicate());
    converted.set_allow_early_resolve(args.allow_early_resolve());
    if (args.task_timing_slot() >= 0) converted.set_task_timing_slot(args.task_timing_slot());
    auto result = submit_impl(ctx, kernel, converted, launch);
    if (!ctx->orchestrator->is_fatal() && result.task_id().is_valid()) {
        const auto id = result.task_id().local_id();
        // Forwarded scalar handles carry values and origins. Retain the original types and dump selection.
        wse::copy_dump_metadata(ctx->orchestrator->sm_header->tasks.storage_at(id).payload.dump_metadata, args);
        const auto &block = state.launches.ordinary.at(id).blocks.front();
        for (int i = 0; i < args.tensor_count(); ++i)
            if (args.tag(i) == TensorArgType::OUTPUT) result.materialize_output(block.tensors[i]);
    }
    return result;
}

TaskOutputTensors submit_collective(OrchContext *ctx, const WseCommTaskSpec &spec) {
    auto &orch = *ctx->orchestrator;
    try {
        require_auto(ctx);
        auto &state = launch_state(ctx);
        WseKernelLaunch launch;
        auto deps = spec.after;
        state.sram.collective(spec, launch, state.launches, orch.task_allocator.active_count(), deps);
        std::sort(deps.begin(), deps.end());
        deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        CoreTaskArgs args;
        args.launch_spec.set_block_num(launch.blocks.size());
        const DepInputs controls{0, nullptr, nullptr, static_cast<int32_t>(deps.size()), deps.data()};
        auto result = wse::submit_placed_task(&orch, INVALID_KERNEL_ID, args, controls);
        if (orch.is_fatal() || !result.task_id().is_valid()) return {};
        std::lock_guard lock(state.launches_mutex);
        state.launches.ordinary.emplace(result.task_id().local_id(), std::move(launch));
        return result;
    } catch (const std::exception &error) {
        std::fprintf(
            stderr, "WSE collective task %d rejected: %s\n", static_cast<int>(orch.task_allocator.active_count()),
            error.what()
        );
        orch.report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", error.what());
        return {};
    }
}

TaskOutputTensors submit_comm(OrchContext *ctx, const CoreTaskArgs &args, const WseCommSpec &spec) {
    try {
        require_auto(ctx);
        auto &state = launch_state(ctx);
        const auto [source, comm] = state.sram.communication(args, spec, state.launches);
        WseLaunchSpec placement;
        placement.placement.emplace_back(source, std::vector<uint32_t>{spec.pe});
        return submit_impl(ctx, INVALID_KERNEL_ID, args, placement, &comm);
    } catch (const std::exception &e) {
        std::fprintf(
            stderr, "WSE communication task %d rejected (rows=%llu width=%llu): %s\n",
            static_cast<int>(ctx->orchestrator->task_allocator.active_count()),
            static_cast<unsigned long long>(spec.rows), static_cast<unsigned long long>(spec.row_bytes), e.what()
        );
        ctx->orchestrator->report_fatal(SIMPLER_ERROR_INVALID_ARGS, __func__, "%s", e.what());
        return {};
    }
}
}  // namespace

void wse::bind_ops(OrchContext *ctx, WseOrchOps &ops, WseLaunchState &state) {
    static_cast<OrchOps &>(ops) = *ctx->ops;
    ops.device_id = state.launches.device_id;
    ops.global_tensor = global_tensor;
    ops.kernel_sync_address = kernel_sync_address;
    ops.define_group = define_group;
    ops.submit_wse = submit;
    ops.submit_comm = submit_comm;
    ops.submit_collective = submit_collective;
    ops.bind_sram = bind_sram;
    ops.tensor = create_tensor;
    ops.launch_state = &state;
    ctx->ops = &ops;
}
