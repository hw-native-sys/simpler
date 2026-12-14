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

#include <cstring>
#include "scheduler_graph.h"
#include "host_build_graph/device/graph_tensor_binding.h"
#include "tensor.h"

enum class SchedulerGraphBindingError : uint32_t {
    NONE = 0,
    NODE,
    GRAPH_IMAGE,
    INSTANCE,
    TENSOR,
    SCALAR,
    PREDICATE,
};

template <typename T>
inline __aicore__ __gm__ const T *
scheduler_graph_image_element(uint64_t base, uint64_t bytes, uint32_t offset, int32_t count, int32_t index) {
    if (count <= 0 || index < 0 || index >= count || offset < sizeof(Graph) ||
        !scheduler_native_region_valid(bytes, offset, static_cast<uint64_t>(count), sizeof(T), alignof(T)))
        return nullptr;
    return reinterpret_cast<__gm__ const T *>(base + offset) + index;
}

inline __aicore__ bool
scheduler_graph_relocate_tensor(Tensor &tensor, const SchedulerNativeNode &node, simpler::hbg::TensorSpan &span) {
    const auto &instance = *node.instance;
    const auto base = instance.boundary_tensors_address;
    if ((tensor.buffer.addr & GRAPH_PARAMETER_TAG) &&
        (!base || base % alignof(Tensor) != 0 || instance.boundary_tensor_count > (UINT64_MAX - base) / sizeof(Tensor)))
        return false;
    return graph_bind_kernel_tensor(
        tensor, reinterpret_cast<__gm__ const Tensor *>(base), instance.boundary_tensor_count, instance.heap_base,
        node.graph_template->required_heap, span
    );
}

inline __aicore__ SchedulerGraphBindingError
scheduler_bind_graph_arguments(const SchedulerGraphAccess &graph, int64_t ref) {
    if (graph.native_header_offset == 0) return SchedulerGraphBindingError::NONE;
    SchedulerNativeNode node{};
    if (!scheduler_native_node_checked(graph, ref, &node)) return SchedulerGraphBindingError::NODE;
    if (node.binding->kind == SchedulerNodeKind::TOP_KERNEL) return SchedulerGraphBindingError::NONE;
    if (node.binding->kind != SchedulerNodeKind::CHILD_KERNEL) return SchedulerGraphBindingError::NODE;
    auto *child = scheduler_native_child_plan_checked(graph, node);
    if (child == nullptr) return SchedulerGraphBindingError::GRAPH_IMAGE;
    const auto &instance = *node.instance;
    const uint64_t graph_image_base = graph.scheduler_state_address + node.graph_template->graph_image_offset;
    auto *recorded_graph = reinterpret_cast<__gm__ const Graph *>(graph_image_base);
    if (instance.boundary_tensor_count != static_cast<uint32_t>(recorded_graph->boundary_tensor_count) ||
        instance.boundary_scalar_count != static_cast<uint32_t>(recorded_graph->boundary_scalar_count) ||
        node.graph_template->required_heap > UINT64_MAX - instance.heap_base ||
        instance.args_base != instance.heap_base + node.graph_template->required_heap ||
        (node.graph_template->args_bytes != 0 && (instance.args_base == 0 || instance.args_base % 64 != 0)) ||
        node.graph_template->args_bytes > UINT64_MAX - instance.args_base)
        return SchedulerGraphBindingError::INSTANCE;
    auto *task = scheduler_graph_image_element<GraphSubTask>(
        graph_image_base, node.graph_template->graph_image_bytes, recorded_graph->off_sub_tasks,
        recorded_graph->task_count, node.binding->source_index
    );
    if (task == nullptr || task->tensor_count != static_cast<int32_t>(child->tensor_count) ||
        task->scalar_count != static_cast<int32_t>(child->scalar_count) || task->tensor_offset < 0 ||
        task->tensor_offset > recorded_graph->tensor_arg_count ||
        task->tensor_count > recorded_graph->tensor_arg_count - task->tensor_offset || task->scalar_offset < 0 ||
        task->scalar_offset > recorded_graph->scalar_arg_count ||
        task->scalar_count > recorded_graph->scalar_arg_count - task->scalar_offset ||
        (task->predicate_slot == 0) != (child->predicate_offset == SCHEDULER_NATIVE_NO_PREDICATE))
        return SchedulerGraphBindingError::GRAPH_IMAGE;
    if (child->tensor_count != 0) {
        // Graph sections have fundamental alignment. Bind in the aligned execution pool.
        if (recorded_graph->off_tensors < sizeof(Graph) ||
            !scheduler_native_region_valid(
                node.graph_template->graph_image_bytes, recorded_graph->off_tensors, recorded_graph->tensor_arg_count,
                sizeof(Tensor), alignof(uint64_t)
            ))
            return SchedulerGraphBindingError::TENSOR;
        const auto source = graph_image_base + recorded_graph->off_tensors + task->tensor_offset * sizeof(Tensor);
        auto *tensors = reinterpret_cast<__gm__ Tensor *>(instance.args_base + child->tensors_offset);
        std::memcpy(tensors, reinterpret_cast<__gm__ const void *>(source), child->tensor_count * sizeof(Tensor));
        for (uint32_t i = 0; i < child->tensor_count; ++i) {
            simpler::hbg::TensorSpan span;
            if (!scheduler_graph_relocate_tensor(tensors[i], node, span)) return SchedulerGraphBindingError::TENSOR;
        }
    }
    for (uint32_t i = 0; i < child->scalar_count; ++i) {
        auto *inheritance = scheduler_graph_image_element<GraphScalarInheritance>(
            graph_image_base, node.graph_template->graph_image_bytes, recorded_graph->off_scalar_inheritance,
            recorded_graph->scalar_arg_count, task->scalar_offset + i
        );
        auto *value = scheduler_graph_image_element<uint64_t>(
            graph_image_base, node.graph_template->graph_image_bytes, recorded_graph->off_scalars,
            recorded_graph->scalar_arg_count, task->scalar_offset + i
        );
        if (inheritance == nullptr || value == nullptr) return SchedulerGraphBindingError::SCALAR;
        GraphScalarInheritance local{};
        auto *src = reinterpret_cast<__gm__ const uint8_t *>(inheritance);
        auto *dst = reinterpret_cast<uint8_t *>(&local);
        for (uint32_t j = 0; j < sizeof(local); ++j)
            dst[j] = src[j];
        if (!local.valid()) return SchedulerGraphBindingError::SCALAR;
        if (local.inherited()) {
            if (local.boundary_index() >= instance.boundary_scalar_count || instance.boundary_scalars_address == 0 ||
                instance.boundary_scalars_address % alignof(uint64_t) != 0 ||
                instance.boundary_scalar_count > (UINT64_MAX - instance.boundary_scalars_address) / sizeof(uint64_t))
                return SchedulerGraphBindingError::SCALAR;
            value =
                reinterpret_cast<__gm__ const uint64_t *>(instance.boundary_scalars_address) + local.boundary_index();
        }
        reinterpret_cast<__gm__ uint64_t *>(instance.args_base + child->scalars_offset)[i] = *value;
    }
    if (task->predicate_slot != 0) {
        auto *predicate = scheduler_graph_image_element<GraphPredicate>(
            graph_image_base, node.graph_template->graph_image_bytes, recorded_graph->off_predicates,
            recorded_graph->predicate_count, task->predicate_slot - 1
        );
        if (predicate == nullptr || predicate->producer_plus_one > node.binding->source_index)
            return SchedulerGraphBindingError::PREDICATE;
        Tensor operand{};
        std::memcpy(&operand, &predicate->operand, sizeof(operand));
        simpler::hbg::TensorSpan span;
        if (!scheduler_graph_relocate_tensor(operand, node, span) || !span.bytes)
            return SchedulerGraphBindingError::PREDICATE;
        const uint64_t width = get_element_size(operand.dtype);
        if (width != predicate->elem_size || predicate->op < 1 || predicate->op > 6 ||
            predicate->elem_offset >= span.bytes / width)
            return SchedulerGraphBindingError::PREDICATE;
        const uint64_t element = operand.start_offset + predicate->elem_offset;
        auto *dst = reinterpret_cast<__gm__ SchedulerDispatchPredicate *>(instance.args_base + child->predicate_offset);
        dst->addr = operand.buffer.addr + element * width;
        dst->target = predicate->target;
        dst->elem_size = predicate->elem_size;
        dst->op = predicate->op;
    }
    return SchedulerGraphBindingError::NONE;
}
