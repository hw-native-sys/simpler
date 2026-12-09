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

#include "graph_execution.h"

#include <algorithm>
#include <cstring>

#include "graph_image_view.h"
#include "host_build_graph/task_id.h"

namespace {

GraphExecution *acquire_execution_storage(
    uintptr_t storage_addr, int32_t task_count, int32_t edge_count, const GraphExecutionStorageLayout &layout,
    GraphArgumentStorage argument_storage
) {
    // ChipTaskStorage, not GraphExecution: the sub-task array's alignment is the widest
    // the storage carries, and tasks_offset only rounds up relative to this base, so
    // an under-aligned base would leave every alignas(64) sub-task entry misaligned.
    if (storage_addr == 0 || storage_addr % alignof(ChipTaskStorage) != 0) {
        return nullptr;
    }
    auto *execution = new (reinterpret_cast<void *>(storage_addr)) GraphExecution{};
    execution->task_count = task_count;
    execution->remaining_tasks.store(task_count, std::memory_order_relaxed);
    auto *base = reinterpret_cast<uint8_t *>(execution);
    execution->task_storage = reinterpret_cast<ChipTaskStorage *>(base + layout.tasks_offset);
    execution->task_tensor_pool = reinterpret_cast<simpler::hbg::Tensor *>(base + layout.tensors_offset);
    execution->task_argument_pool = reinterpret_cast<uint64_t *>(base + layout.arguments_offset);
    execution->argument_storage = argument_storage;
    // The materializer copies the recorded fanin before publishing tasks to the scheduler.
    execution->fanin_offsets = reinterpret_cast<int32_t *>(base + layout.fanin_offsets_offset);
    execution->fanin_indices =
        edge_count == 0 ? nullptr : reinterpret_cast<uint16_t *>(base + layout.fanin_indices_offset);
    execution->edge_count = edge_count;
    execution->task_states = reinterpret_cast<std::atomic<ChipTaskState> *>(base + layout.states_offset);
    return execution;
}

void reset_graph_payload(TaskPayload &payload) {
    payload.fanin_count = 0;
    payload.predicate = DispatchPredicate{};
    payload.early_dispatch_state.store(EARLY_DISPATCH_NONE, std::memory_order_relaxed);
    for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; ++w) {
        payload.staged_core_mask[w].store(0, std::memory_order_relaxed);
    }
    payload.published_block_count.store(0, std::memory_order_relaxed);
    payload.early_dispatch_launch_state.store(EARLY_DISPATCH_LAUNCH_NONE, std::memory_order_relaxed);
    payload.running_slot_count.store(0, std::memory_order_relaxed);
    payload.early_sync_drain_state.store(EARLY_SYNC_DRAIN_NONE, std::memory_order_relaxed);
}

bool graph_tensor_heap_extent_valid(const simpler::hbg::TensorData &tensor, uint64_t heap_bytes) {
    if (tensor.owner_task_id.space() == TaskId::Space::PARAM) return tensor.buffer.addr == 0;
    return tensor.owner_task_id.space() == TaskId::Space::SUB_TASK && tensor.buffer.addr <= heap_bytes &&
           tensor.buffer.size <= heap_bytes - tensor.buffer.addr;
}

// Each reader has its own launch-argument view. The scheduler needs only the
// fanin rows and indices, retained in this execution after the view expires.
bool copy_graph_fanin(GraphExecution &execution, const GraphImageView &image, const GraphImageValue &object) {
    const Graph &graph = object.graph;
    if (graph.task_count != execution.task_count || graph.edge_count != execution.edge_count) return false;
    // Only the private layout reaches this function. Shared definitions are
    // initialized with topology_prepared already set.
    auto *rows = const_cast<int32_t *>(execution.fanin_offsets);
    if (!graph_image_copy_array(image, object, graph.off_fanin_offsets, graph.task_count + 1, rows)) return false;
    if (rows[0] != 0 || rows[graph.task_count] != graph.edge_count) return false;

    uint32_t indices_offset = 0;
    if (graph.edge_count != 0 &&
        !object.absolute(
            image, graph.off_fanin_indices, static_cast<uint32_t>(graph.edge_count) * sizeof(uint16_t), &indices_offset
        ))
        return false;
    int32_t edge = 0;
    for (int32_t task = 0; task < graph.task_count; ++task) {
        const int32_t end = rows[task + 1];
        if (end < edge || end > graph.edge_count) return false;
        for (; edge < end; ++edge) {
            uint16_t producer;
            // Launch arguments can be unaligned. Only earlier slots exist when S admits this task.
            std::memcpy(
                &producer, image.section + indices_offset + static_cast<size_t>(edge) * sizeof(producer),
                sizeof(producer)
            );
            if (producer >= task) return false;
            const_cast<uint16_t *>(execution.fanin_indices)[edge] = producer;
        }
    }
    return true;
}

// Rebuild one recorded tensor for this execution. A recorded tensor is a relocation
// record, not a tensor: the two fields replay has a base for are stored relative, and
// this is where the base is added. Which base follows the owner:
//
//   a parameter    buffer comes whole from this call's argument, and `start_offset` is
//                  the view's own offset inside that parameter, so the argument's origin
//                  is added to it
//   a body tensor  buffer address is an offset into the graph heap, whose base this
//                  execution was given; `start_offset` is already its own view origin
//
// Everything else travels absolute, because graph_require_boundary_match pins it equal
// before a Graph may be reused. owner_task_id and version are not touched either --
// nothing on the device reads them off a task's arguments, the scheduler hands the kernel a
// Tensor
// pointer and the body's dependencies come from the Graph's CSR.
//
// Adding the parameter's *own* origin, rather than a partition-wide shift, is what makes
// this hold even when a boundary slipped through the arrangement check: each tensor is
// rebuilt against the parameter it actually came from.
//
// The values themselves were checked where they were produced: the recorder resolved each
// tensor against the parameter or the producing block it actually came from, and refused
// the body otherwise. What is checked here is only what indexes an array of this
// execution.
bool graph_rebind_tensor(
    const GraphExecution &execution, const simpler::hbg::TensorData &tensor_template, simpler::hbg::Tensor *rebound_out
) {
    rebound_out->init_from(tensor_template);
    const TaskId owner = rebound_out->owner_task_id;
    if (owner.space() == TaskId::Space::PARAM) {
        const int32_t param_index = owner.local_id();
        if (param_index < 0 || param_index >= execution.boundary_tensor_count) return false;
        const simpler::hbg::Tensor &boundary = execution.boundary_tensors[param_index];
        rebound_out->buffer = boundary.buffer;
        rebound_out->start_offset += boundary.start_offset;
        rebound_out->address_space = boundary.address_space;
    } else {
        rebound_out->buffer.addr += execution.heap_base;
    }
    return true;
}

// Turn a Graph predicate plus its rebound operand tensor into the address
// the scheduler reads at the dispatch point. start_offset and elem_offset are
// element counts, so the byte offset is their sum scaled by the element width —
// the same arithmetic the ordinary submit path runs on simpler::hbg::Tensor.
// The Graph crossed the host boundary, so every field it contributes is
// range-checked here: pass() memcpys elem_size bytes into an int64_t, and the
// address must land inside the operand's own buffer.
bool graph_predicate_resolve(
    const simpler::hbg::Tensor &operand, const GraphPredicate &predicate, DispatchPredicate *resolved_out
) {
    // pass() treats an operator it does not recognize as "always dispatch", so an
    // unknown code from the image must not reach it. Enumerating the operators
    // without a default makes a newly added one a build warning here rather than
    // a silent pass.
    bool operator_known = false;
    switch (static_cast<PredicateOp>(predicate.op)) {
    case PredicateOp::EQ:
    case PredicateOp::NE:
    case PredicateOp::GT:
    case PredicateOp::LT:
    case PredicateOp::GE:
    case PredicateOp::LE:
        operator_known = true;
        break;
    case PredicateOp::NONE:
        break;
    }
    if (!operator_known) return false;
    const uint64_t element_size = get_element_size(operand.dtype);
    if (element_size != 1 && element_size != 2 && element_size != 4 && element_size != 8) return false;
    if (predicate.elem_size != element_size || predicate.elem_offset >= operand.extent_elem_cache) return false;
    // The recorder bounded elem_offset by the operand's own extent. That the extent itself
    // lies inside the operand's buffer is a property of the well-formed tensor the caller
    // passed, so the scaled sum stays inside the buffer this resolves against.
    const uint64_t byte_offset = (operand.start_offset + predicate.elem_offset) * element_size;

    resolved_out->addr = operand.buffer.addr + byte_offset;
    resolved_out->target = predicate.target;
    resolved_out->elem_size = predicate.elem_size;
    resolved_out->op = static_cast<PredicateOp>(predicate.op);
    return true;
}

GraphExecution *initialize_shell(
    ChipTaskSlotState &outer_slot, const GraphImageValue &object, const GraphExecutionStorageLayout &layout,
    GraphArgumentStorage argument_storage, const int32_t *shared_rows = nullptr,
    const uint16_t *shared_indices = nullptr
) {
    if (outer_slot.task_kind != TaskKind::GRAPH) return nullptr;
    const auto &task = outer_slot.to_descriptor();
    if (task.packed_buffer_base == nullptr || task.packed_buffer_end == nullptr) return nullptr;

    if (object.image_offset != task.graph_image_offset) return nullptr;
    const Graph &recorded_graph = object.graph;
    TaskPayload &payload = outer_slot.to_payload();
    if (recorded_graph.total_bytes == 0 || recorded_graph.task_count <= 0 ||
        recorded_graph.task_count > SUB_TASK_MAX_NUM || recorded_graph.boundary_scalar_count > GRAPH_MAX_SCALAR_ARGS ||
        payload.tensor_count != recorded_graph.boundary_tensor_count ||
        payload.scalar_count != recorded_graph.boundary_scalar_count ||
        (payload.tensor_count != 0 && payload.tensor_data() == nullptr) ||
        (payload.scalar_count != 0 && payload.scalar_data() == nullptr)) {
        return nullptr;
    }

    const uintptr_t outer_base = reinterpret_cast<uintptr_t>(task.packed_buffer_base);
    const uintptr_t outer_end = reinterpret_cast<uintptr_t>(task.packed_buffer_end);
    if (outer_end < outer_base || recorded_graph.required_heap > outer_end - outer_base) return nullptr;
    uintptr_t execution_address;
    if (argument_storage == GraphArgumentStorage::KERNEL_ARGUMENTS) {
        execution_address = task.graph_execution_address;
        const uint64_t capacity = task.graph_execution_bytes;
        if (execution_address == 0 || capacity > UINTPTR_MAX - execution_address || layout.total_bytes > capacity ||
            (outer_base != outer_end && execution_address < outer_end && outer_base < execution_address + capacity)) {
            return nullptr;
        }
    } else {
        execution_address = outer_base + recorded_graph.required_heap;
        if (recorded_graph.execution_storage_bytes > outer_end - execution_address) return nullptr;
    }
    GraphExecution *execution = acquire_execution_storage(
        execution_address, recorded_graph.task_count, recorded_graph.edge_count, layout, argument_storage
    );
    if (execution == nullptr) return nullptr;

    execution->graph_image_offset = object.image_offset;
    execution->outer_slot = &outer_slot;
    // Checked just above: required_heap fits between outer_base and outer_end, so every
    // offset a body tensor carries resolves inside the region this Graph was given.
    execution->heap_base = outer_base;
    execution->boundary_tensors = payload.tensor_data();
    execution->boundary_tensor_count = payload.tensor_count;
    execution->boundary_scalars = payload.scalar_data();
    execution->boundary_scalar_count = payload.scalar_count;
    if (shared_rows != nullptr) {
        execution->fanin_offsets = shared_rows;
        execution->fanin_indices = shared_indices;
        execution->topology_prepared = true;
    }
    outer_slot.graph_context.store(execution, std::memory_order_release);
    return execution;
}

}  // namespace

GraphExecution *graph_execution_initialize_shell(
    ChipTaskSlotState &outer_slot, const GraphImageView &image, GraphArgumentStorage argument_storage
) {
    if (outer_slot.task_kind != TaskKind::GRAPH) return nullptr;
    GraphImageValue object{};
    if (!graph_image_decode_framed(image, outer_slot.to_descriptor().graph_image_offset, &object)) return nullptr;
    const auto &graph = object.graph;
    GraphExecutionStorageLayout layout{};
    if (!graph_execution_storage_layout(
            graph.task_count, graph.tensor_arg_count, graph.scalar_arg_count, graph.edge_count, &layout
        ) ||
        layout.total_bytes > graph.execution_storage_bytes ||
        (argument_storage != GraphArgumentStorage::SCALARS &&
         !graph_execution_storage_layout(
             graph.task_count, graph.tensor_arg_count, graph.scalar_arg_count, graph.edge_count, &layout,
             argument_storage
         )))
        return nullptr;
    return initialize_shell(outer_slot, object, layout, argument_storage);
}

GraphExecution *graph_execution_localize_definition(
    ChipTaskSlotState &outer_slot, const GraphExecutionDefinition &definition, const int32_t *fanin_offsets,
    const uint16_t *fanin_indices
) {
    if (definition.kernel_layout.total_bytes == 0 || fanin_offsets == nullptr ||
        (definition.image.graph.edge_count != 0 && fanin_indices == nullptr))
        return nullptr;
    return initialize_shell(
        outer_slot, definition.image, definition.kernel_layout, GraphArgumentStorage::KERNEL_ARGUMENTS, fanin_offsets,
        fanin_indices
    );
}

bool graph_execution_prepare_topology(GraphExecution &execution, const GraphImageView &image) {
    if (execution.topology_prepared) return true;
    GraphImageValue object{};
    if (!graph_image_decode_framed(image, execution.graph_image_offset, &object) ||
        !copy_graph_fanin(execution, image, object)) {
        return false;
    }
    execution.topology_prepared = true;
    return true;
}

GraphExecution *graph_execution_localize(
    ChipTaskSlotState &outer_slot, const GraphImageView &image, GraphArgumentStorage argument_storage
) {
    GraphExecution *execution = graph_execution_initialize_shell(outer_slot, image, argument_storage);
    if (execution == nullptr) return nullptr;
    if (!graph_execution_prepare_topology(*execution, image)) {
        execution->retired_tasks.store(execution->task_count, std::memory_order_relaxed);
        graph_execution_mark_completed(*execution);
        outer_slot.graph_context = nullptr;
        return nullptr;
    }
    return execution;
}

namespace {

bool materialize_graph_tasks(
    ChipTaskSlotState &outer_slot, GraphExecution &execution, const GraphImageView &image,
    const GraphImageValue &object, int32_t first, int32_t last, int32_t &constructed, int32_t &tensor_args
) {
    const Graph &recorded_graph = object.graph;
    const uintptr_t outer_base = execution.heap_base;
    // Root staging requires either an eligible outer publish edge or an explicit
    // per-invocation hint. The ordinary external-ready route remains the launch gate.
    // The shell's verdict is written by the host before upload and never changes, so this is
    // loop-invariant for the whole execution.
    const bool shell_stages_roots = (outer_slot.ed_flags & (ED_FLAG_CANDIDATE | ED_FLAG_GRAPH_PRESTAGE)) != 0;
    const bool tracks_body_placement = (outer_slot.ed_flags & ED_FLAG_GRAPH_PRESTAGE_PRODUCER) != 0;
    for (int32_t i = first; i < last; ++i) {
        ChipTaskStorage *storage = &execution.task_at(i);
        if (i >= constructed) {
            storage = new (storage) ChipTaskStorage;
            constructed++;
        }
        TaskDescriptor &task = storage->task;
        TaskPayload &payload = storage->payload;
        ChipTaskSlotState &slot = storage->slot;

        task.task_id = TaskId::make_sub_task(outer_slot.to_descriptor().task_id.local_id(), i);
        GraphSubTask source{};
        uint64_t task_offset = 0;
        if (!graph_image_load_element<GraphSubTask>(
                image, object, recorded_graph.off_sub_tasks, recorded_graph.task_count, i, &source
            ) ||
            !graph_image_load_element<uint64_t>(
                image, object, recorded_graph.off_sub_task_offsets, recorded_graph.task_count, i, &task_offset
            )) {
            return false;
        }
        const int32_t begin = execution.fanin_offsets[i];
        const int32_t end = execution.fanin_offsets[i + 1];
        if (task_offset % CHIP_ALIGN_SIZE != 0 || task_offset > recorded_graph.required_heap ||
            source.total_output_size < 0 ||
            static_cast<uint64_t>(source.total_output_size) > recorded_graph.required_heap - task_offset ||
            !source.active_mask.is_valid() || source.logical_block_num <= 0 || source.total_required_subtasks < 0 ||
            ((source.ed_flags & ED_FLAG_CANDIDATE) != 0 &&
             (source.active_mask.is_empty() || source.predicate_slot != 0 || begin == end))) {
            return false;
        }
        const uint64_t output_bytes = static_cast<uint64_t>(source.total_output_size);
        for (int k = 0; k < SUBTASK_SLOT_COUNT; ++k) {
            if (source.active_mask.has(static_cast<SubtaskSlot>(k)) != (source.kernel_id[k] != INVALID_KERNEL_ID)) {
                return false;
            }
            task.kernel_id[k] = source.kernel_id[k];
        }
        task.packed_buffer_base = reinterpret_cast<void *>(outer_base + task_offset);
        task.packed_buffer_end = reinterpret_cast<void *>(outer_base + task_offset + output_bytes);

        slot.reset_for_reuse();
        // The readiness a consumer polls, cleared before this task becomes
        // visible to one: materialization publishes tasks incrementally, so a
        // peer may scan this index as soon as published_tasks passes it.
        execution.reset_task_state(i);
        slot.active_mask = source.active_mask;
        slot.task_attrs = TaskAttrs(source.task_attrs);
        slot.may_defer = source.may_defer != 0;
        slot.ed_flags = source.ed_flags;
        // A hinted successor needs the last block placement of every kernel in this invocation.
        // Otherwise a terminal frontier has no internal consumer for its placement.
        if (tracks_body_placement && !slot.active_mask.is_empty()) slot.ed_flags |= ED_FLAG_TRACKED;
        else if ((source.ed_flags & ED_FLAG_GRAPH_FRONTIER) != 0)
            slot.ed_flags &= static_cast<uint8_t>(~(ED_FLAG_GRAPH_FRONTIER | ED_FLAG_TRACKED));
        slot.total_required_subtasks = source.total_required_subtasks;
        slot.logical_block_num = source.logical_block_num;
        slot.sub_task_local_id = i;
        // A task in a Graph body is an ordinary leaf, classified by the same rule as
        // one submitted outside a Graph. Its membership is carried by graph_context.
        slot.task_kind = slot.active_mask.is_empty() ? TaskKind::DUMMY : TaskKind::KERNEL;
        // A root carries no recorded verdict — qualification needs a producer to
        // bet on and a root has none inside the body — but an early-released
        // shell stages roots on the body's behalf, and push_ready_routed reads
        // this flag to decide whether a task may hold a staging claim. The two
        // per-task terms are the ones the recorded conjunction applies to the
        // task itself, and both are load-bearing rather than defensive: a DUMMY
        // task has no dispatchable shape to index a per-shape queue with, and a
        // predicated task must reach the predicate test in push_ready_routed,
        // which an early release returns before. The shell term keeps the flag
        // off a root nothing can stage, which would otherwise pay a seq_cst CAS
        // on every route for a claim it can never hold.
        //
        // Deciding it here rather than at staging time is what makes it safe:
        // materialization owns this slot exclusively and runs strictly before
        // any path can route the root, so the flag is never written beside a
        // reader.
        const bool root_stageable = shell_stages_roots &&
                                    execution.fanin_offsets[i] == execution.fanin_offsets[i + 1] &&
                                    !slot.task_attrs.has_predicate() && slot.task_kind != TaskKind::DUMMY;
        if (root_stageable) slot.ed_flags |= ED_FLAG_CANDIDATE;
        slot.graph_context.store(&execution, std::memory_order_relaxed);
        payload.tensor_count = source.tensor_count;
        payload.scalar_count = source.scalar_count;
        payload.dump_metadata = source.dump_metadata;
        if (source.tensor_count < 0 || source.tensor_count > MAX_TENSOR_ARGS || source.scalar_count < 0 ||
            source.scalar_count > MAX_SCALAR_ARGS || source.tensor_offset < 0 || source.scalar_offset < 0 ||
            source.tensor_count > recorded_graph.tensor_arg_count ||
            source.scalar_count > recorded_graph.scalar_arg_count ||
            source.tensor_offset > recorded_graph.tensor_arg_count - source.tensor_count ||
            source.scalar_offset > recorded_graph.scalar_arg_count - source.scalar_count) {
            return false;
        }
        // Scalar-only layouts use the Graph's scalar span. Kernel-vector
        // layouts write Scalars directly after this task's Tensor pointers.
        // Dependencies belong to the Graph CSR, not a payload fanin region.
        uint64_t *kernel_arguments = execution.kernel_arguments(i);
        uint64_t *scalar_destination = kernel_arguments == nullptr ?
                                           execution.task_argument_pool + source.scalar_offset :
                                           kernel_arguments + source.tensor_count;
        payload.bind_regions(execution.task_tensor_pool + source.tensor_offset, scalar_destination, nullptr);
        simpler::hbg::Tensor *task_tensors = payload.tensor_data();
        for (int32_t j = 0; j < source.tensor_count; ++j) {
            const int32_t tensor_index = source.tensor_offset + j;
            simpler::hbg::TensorData record{};
            if (!graph_image_load_element<simpler::hbg::TensorData>(
                    image, object, recorded_graph.off_tensors, recorded_graph.tensor_arg_count, tensor_index, &record
                ) ||
                !graph_tensor_heap_extent_valid(record, recorded_graph.required_heap) ||
                !graph_rebind_tensor(execution, record, &task_tensors[j])) {
                return false;
            }
            tensor_args++;
            if (kernel_arguments != nullptr) kernel_arguments[j] = reinterpret_cast<uint64_t>(&task_tensors[j]);
        }
        uint64_t *task_scalars = payload.scalar_data();
        for (int32_t j = 0; j < source.scalar_count; ++j) {
            const int32_t scalar_index = source.scalar_offset + j;
            GraphScalarInheritance ref{};
            if (!graph_image_load_element<GraphScalarInheritance>(
                    image, object, recorded_graph.off_scalar_inheritance, recorded_graph.scalar_arg_count, scalar_index,
                    &ref
                )) {
                return false;
            }
            if (!ref.inherited()) {
                if (!graph_image_load_element<uint64_t>(
                        image, object, recorded_graph.off_scalars, recorded_graph.scalar_arg_count, scalar_index,
                        &task_scalars[j]
                    )) {
                    return false;
                }
            } else {
                if (ref.boundary_index() >= execution.boundary_scalar_count || execution.boundary_scalars == nullptr) {
                    return false;
                }
                task_scalars[j] = execution.boundary_scalars[ref.boundary_index()];
            }
        }
        reset_graph_payload(payload);
        // The attribute bit and the predicate slot are written together by the
        // recorder. A Graph where they disagree would either route the task
        // through a predicate the scheduler never reads, or leave a resolved
        // predicate that no dispatch consults.
        if (slot.task_attrs.has_predicate() != (source.predicate_slot != 0)) {
            return false;
        }
        // Resolved after the reset, which clears the predicate every task starts from.
        if (source.predicate_slot != 0) {
            const int32_t predicate_index = static_cast<int32_t>(source.predicate_slot) - 1;
            simpler::hbg::Tensor operand;
            // The consuming task's own output is a valid source for a tensor arg but never
            // for an operand: it would bind the predicate to the buffer this task has yet
            // to write, so the dispatch decision would read whatever the heap last held.
            // The recorder refuses it; so does the image reader, reading the same owner the
            // rebind resolves against.
            GraphPredicate predicate{};
            const bool predicate_loaded = predicate_index < recorded_graph.predicate_count &&
                                          graph_image_load_element<GraphPredicate>(
                                              image, object, recorded_graph.off_predicates,
                                              recorded_graph.predicate_count, predicate_index, &predicate
                                          );
            const TaskId operand_owner = predicate_loaded ? predicate.operand.owner_task_id : TaskId::invalid();
            if (!predicate_loaded || !graph_tensor_heap_extent_valid(predicate.operand, recorded_graph.required_heap) ||
                (operand_owner.space() == TaskId::Space::SUB_TASK && operand_owner.local_id() == i) ||
                !graph_rebind_tensor(execution, predicate.operand, &operand) ||
                !graph_predicate_resolve(operand, predicate, &payload.predicate)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

GraphMaterializeResult graph_execution_materialize_slice(
    ChipTaskSlotState &outer_slot, GraphExecution &execution, const GraphImageView &image, int32_t max_tasks,
    int32_t *tasks_materialized
) {
    if (tasks_materialized != nullptr) *tasks_materialized = 0;
    if (outer_slot.task_kind != TaskKind::GRAPH || outer_slot.to_descriptor().packed_buffer_base == nullptr ||
        max_tasks <= 0 || execution.graph_image_offset == 0 || execution.task_storage == nullptr ||
        !execution.topology_prepared) {
        return GraphMaterializeResult::INVALID;
    }
    // Decoded again here, from this thread's own view: a slice may run on a
    // thread that did not localize this Graph, and the framing is what makes the
    // offset shared state carries usable against a section this thread holds.
    GraphImageValue object{};
    if (!graph_image_decode_framed(image, execution.graph_image_offset, &object)) {
        return GraphMaterializeResult::INVALID;
    }

    const GraphExecutionPhase phase = graph_execution_phase(execution);
    if (phase >= GraphExecutionPhase::MATERIALIZED) return GraphMaterializeResult::MATERIALIZED;

    uint8_t expected_busy = 0;
    if (!execution.materialize_busy.compare_exchange_strong(
            expected_busy, 1, std::memory_order_acq_rel, std::memory_order_acquire
        )) {
        return GraphMaterializeResult::BUSY;
    }

    if (graph_execution_phase(execution) != GraphExecutionPhase::SUBMITTED) {
        execution.materialize_busy.store(0, std::memory_order_release);
        return GraphMaterializeResult::MATERIALIZED;
    }

    // Every section below is read one element at a time out of `image`, each read
    // bounded against its array, this Graph and the whole section, so no
    // array pointer into the package exists to outlive this call.
    const Graph &recorded_graph = object.graph;
    if (recorded_graph.task_count != execution.task_count) {
        execution.materialize_busy.store(0, std::memory_order_release);
        return GraphMaterializeResult::INVALID;
    }

    const int32_t first = execution.materialized_tasks;
    const int32_t last = std::min(execution.task_count, first + max_tasks);
    if (!materialize_graph_tasks(
            outer_slot, execution, image, object, first, last, execution.constructed_tasks,
            execution.consumed_tensor_args
        )) {
        execution.materialize_busy.store(0, std::memory_order_release);
        return GraphMaterializeResult::INVALID;
    }
    execution.materialized_tasks = last;
    if (tasks_materialized != nullptr) *tasks_materialized = last - first;

    if (last < execution.task_count) {
        execution.materialize_busy.store(0, std::memory_order_release);
        return GraphMaterializeResult::PENDING;
    }

    // Every task's [tensor_offset, tensor_offset + tensor_count) range is bounds-
    // checked on its own. This total additionally requires the ranges to account
    // for the whole tensor array, rejecting a Graph that under- or
    // over-consumes it.
    if (execution.consumed_tensor_args != recorded_graph.tensor_arg_count) {
        execution.materialize_busy.store(0, std::memory_order_release);
        return GraphMaterializeResult::INVALID;
    }

    graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    execution.materialize_busy.store(0, std::memory_order_release);
    return GraphMaterializeResult::MATERIALIZED;
}

bool graph_execution_validate_parallel_arguments(const GraphExecution &execution, const GraphImageView &image) {
    static_assert(GRAPH_KERNEL_ARGUMENT_WORDS * sizeof(uint64_t) % alignof(simpler::hbg::Tensor) == 0);
    GraphImageValue object{};
    if (execution.argument_storage != GraphArgumentStorage::KERNEL_ARGUMENTS || !execution.topology_prepared ||
        !graph_image_decode_framed(image, execution.graph_image_offset, &object) ||
        object.graph.task_count != execution.task_count)
        return false;
    const auto &recorded = object.graph;
    int32_t consumed = 0;
    for (int32_t i = 0; i < execution.task_count; ++i) {
        GraphSubTask task{};
        if (!graph_image_load_element(image, object, recorded.off_sub_tasks, recorded.task_count, i, &task) ||
            !graph_parallel_tensor_span_valid(task, recorded.tensor_arg_count, consumed))
            return false;
        consumed += task.tensor_count;
    }
    return consumed == recorded.tensor_arg_count;
}

bool graph_execution_materialize_range(
    ChipTaskSlotState &outer_slot, GraphExecution &execution, const GraphImageView &image, int32_t first, int32_t count,
    const GraphImageValue *definition
) {
    if (first < 0 || first >= execution.task_count || count <= 0 || count > execution.task_count - first ||
        execution.argument_storage != GraphArgumentStorage::KERNEL_ARGUMENTS || !execution.topology_prepared)
        return false;
    GraphImageValue decoded{};
    if (definition == nullptr) {
        if (!graph_image_decode_framed(image, execution.graph_image_offset, &decoded)) return false;
        definition = &decoded;
    }
    const GraphImageValue &object = *definition;
    if (object.image_offset != execution.graph_image_offset || object.graph.task_count != execution.task_count)
        return false;
    int32_t constructed = first;
    int32_t tensor_args = 0;
    if (!materialize_graph_tasks(outer_slot, execution, image, object, first, first + count, constructed, tensor_args))
        return false;
    if (__atomic_add_fetch(&execution.materialized_tasks, count, __ATOMIC_ACQ_REL) == execution.task_count) {
        execution.constructed_tasks = execution.task_count;
        execution.consumed_tensor_args = object.graph.tensor_arg_count;
        graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    }
    return true;
}
