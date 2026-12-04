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

#include "native_graph_plan.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "host_build_graph/graph_execution.h"
#include "host_build_graph/types.h"
#include "scheduler/scheduler_graph.h"
#include "task_interface/callable_limits.h"

namespace {
bool fail(std::string *error, const char *message) {
    if (error != nullptr) *error = message;
    return false;
}

struct Region {
    uint32_t begin;
    uint64_t end;
};

template <typename T>
bool section(const Graph &graph, uint32_t offset, int32_t count, std::vector<Region> &regions) {
    if (count < 0) return false;
    if (count == 0) return offset == 0;
    if (offset < sizeof(Graph) || offset % alignof(T) != 0 || offset > graph.total_bytes ||
        static_cast<uint64_t>(count) > (graph.total_bytes - offset) / sizeof(T))
        return false;
    regions.push_back({offset, offset + static_cast<uint64_t>(count) * sizeof(T)});
    return true;
}

template <typename T>
T element(const std::vector<std::byte> &image, uint32_t offset, uint32_t index) {
    T value;
    std::memcpy(&value, image.data() + offset + static_cast<size_t>(index) * sizeof(T), sizeof(T));
    return value;
}

bool tensor_record_valid(const simpler::hbg::TensorData &tensor, const Graph &graph, int32_t consumer) {
    const TaskId owner = tensor.owner_task_id;
    if (tensor.ndims == 0 || tensor.ndims > MAX_TENSOR_DIMS ||
        (tensor.address_space != AddressSpace::HOST && tensor.address_space != AddressSpace::DEVICE))
        return false;
    if (owner.space() == TaskId::Space::PARAM) {
        return owner.local_id() >= 0 && owner.local_id() < graph.boundary_tensor_count &&
               owner == TaskId::make_param(owner.local_id()) && tensor.buffer.addr == 0;
    }
    return owner.space() == TaskId::Space::SUB_TASK && owner.local_id() >= 0 && owner.local_id() <= consumer &&
           tensor.buffer.addr <= graph.required_heap && tensor.buffer.size <= graph.required_heap - tensor.buffer.addr;
}
}  // namespace

bool native_graph_plan_template(
    const void *image, size_t bytes, uint64_t graph_key, NativeGraphPlan *out, std::string *error
) {
    if (out == nullptr || image == nullptr || bytes < sizeof(Graph) || bytes > UINT32_MAX)
        return fail(error, "invalid Graph extent");
    NativeGraphPlan next;
    std::memcpy(&next.graph, image, sizeof(Graph));
    const auto &graph = next.graph;
    if (graph.total_bytes != bytes || graph.graph_key != graph_key || graph.task_count <= 0 ||
        graph.task_count > SUB_TASK_MAX_NUM || graph.edge_count < 0 ||
        graph.edge_count > graph.task_count * (graph.task_count - 1) / 2 || graph.root_count <= 0 ||
        graph.root_count > graph.task_count || graph.boundary_tensor_count < 0 ||
        graph.boundary_tensor_count > GRAPH_MAX_TENSOR_ARGS || graph.boundary_scalar_count < 0 ||
        graph.boundary_scalar_count > GRAPH_MAX_SCALAR_ARGS || graph.tensor_arg_count < 0 ||
        graph.tensor_arg_count > graph.task_count * MAX_TENSOR_ARGS || graph.scalar_arg_count < 0 ||
        graph.scalar_arg_count > graph.task_count * MAX_SCALAR_ARGS || graph.predicate_count < 0 ||
        graph.predicate_count > graph.task_count || graph.required_heap % CHIP_ALIGN_SIZE != 0)
        return fail(error, "invalid Graph header counts");
    GraphExecutionStorageLayout legacy{};
    if (!graph_execution_storage_layout(
            graph.task_count, graph.tensor_arg_count, graph.scalar_arg_count, graph.edge_count, &legacy
        ) ||
        legacy.total_bytes != graph.execution_storage_bytes)
        return fail(error, "invalid reserved execution storage");
    std::vector<Region> regions;
    if (!section<int32_t>(graph, graph.off_fanout_offsets, graph.task_count + 1, regions) ||
        !section<uint16_t>(graph, graph.off_fanout_indices, graph.edge_count, regions) ||
        !section<int32_t>(graph, graph.off_fanin_offsets, graph.task_count + 1, regions) ||
        !section<uint16_t>(graph, graph.off_fanin_indices, graph.edge_count, regions) ||
        !section<uint16_t>(graph, graph.off_root_indices, graph.root_count, regions) ||
        !section<uint64_t>(graph, graph.off_sub_task_offsets, graph.task_count, regions) ||
        !section<GraphSubTask>(graph, graph.off_sub_tasks, graph.task_count, regions) ||
        !section<simpler::hbg::TensorData>(graph, graph.off_tensors, graph.tensor_arg_count, regions) ||
        !section<uint64_t>(graph, graph.off_scalars, graph.scalar_arg_count, regions) ||
        !section<GraphScalarInheritance>(graph, graph.off_scalar_inheritance, graph.scalar_arg_count, regions) ||
        !section<GraphPredicate>(graph, graph.off_predicates, graph.predicate_count, regions))
        return fail(error, "invalid Graph section extent or alignment");
    std::sort(regions.begin(), regions.end(), [](const auto &a, const auto &b) {
        return a.begin < b.begin;
    });
    for (size_t i = 1; i < regions.size(); ++i)
        if (regions[i].begin < regions[i - 1].end) return fail(error, "overlapping Graph sections");
    next.image.resize(bytes);
    std::memcpy(next.image.data(), image, bytes);
    const auto in = [&](int32_t i) {
        return element<int32_t>(next.image, graph.off_fanin_offsets, i);
    };
    const auto out_row = [&](int32_t i) {
        return element<int32_t>(next.image, graph.off_fanout_offsets, i);
    };
    if (in(0) != 0 || out_row(0) != 0 || in(graph.task_count) != graph.edge_count ||
        out_row(graph.task_count) != graph.edge_count)
        return fail(error, "invalid CSR endpoints");
    // A transpose built from fanin is compared with each fanout row using stamps.
    // This detects duplicates and asymmetric edge sets in O(nodes + edges).
    std::vector<std::vector<uint16_t>> transpose(static_cast<size_t>(graph.task_count));
    std::vector<int32_t> seen(static_cast<size_t>(graph.task_count), -1);
    std::vector<uint16_t> roots;
    for (int32_t consumer = 0; consumer < graph.task_count; ++consumer) {
        const auto begin = in(consumer), end = in(consumer + 1);
        if (begin < 0 || begin > end || end > graph.edge_count) return fail(error, "invalid fanin CSR row");
        if (begin == end) roots.push_back(static_cast<uint16_t>(consumer));
        for (int32_t j = begin; j < end; ++j) {
            const auto producer = element<uint16_t>(next.image, graph.off_fanin_indices, j);
            if (producer >= consumer || seen[producer] == consumer)
                return fail(error, "duplicate or nonpreceding fanin");
            seen[producer] = consumer;
            transpose[producer].push_back(static_cast<uint16_t>(consumer));
        }
    }
    if (roots.size() != static_cast<size_t>(graph.root_count)) return fail(error, "incomplete root set");
    std::fill(seen.begin(), seen.end(), -1);
    for (int32_t i = 0; i < graph.root_count; ++i) {
        const auto root = element<uint16_t>(next.image, graph.off_root_indices, i);
        if (root >= graph.task_count || in(root) != in(root + 1) || seen[root] != -1)
            return fail(error, "invalid or duplicate root");
        seen[root] = 0;
    }
    std::fill(seen.begin(), seen.end(), -1);
    for (int32_t producer = 0; producer < graph.task_count; ++producer) {
        const auto begin = out_row(producer), end = out_row(producer + 1);
        if (begin < 0 || begin > end || end > graph.edge_count ||
            static_cast<size_t>(end - begin) != transpose[producer].size())
            return fail(error, "inconsistent fanout CSR row");
        if (begin == end) next.sinks.push_back(static_cast<uint16_t>(producer));
        for (auto consumer : transpose[producer])
            seen[consumer] = producer;
        for (int32_t j = begin; j < end; ++j) {
            const auto consumer = element<uint16_t>(next.image, graph.off_fanout_indices, j);
            if (consumer <= producer || consumer >= graph.task_count || seen[consumer] != producer)
                return fail(error, "duplicate or asymmetric fanout");
            seen[consumer] = -1;
        }
    }

    next.children.resize(static_cast<size_t>(graph.task_count));
    for (int32_t i = 0; i < graph.task_count; ++i) {
        const auto task = element<GraphSubTask>(next.image, graph.off_sub_tasks, i);
        const TaskAttrs attrs(task.task_attrs);
        const auto mask = task.active_mask;
        const auto active = static_cast<uint32_t>(mask.count());
        if (!mask.is_valid() || (task.heap_flags & ~GRAPH_SUBTASK_OBSERVE_CACHE) != 0 ||
            (task.ed_flags & ~simpler::hbg::recorded_dispatch::known_flags) != 0 || task.logical_block_num <= 0 ||
            task.tensor_count < 0 || task.tensor_count > MAX_TENSOR_ARGS || task.scalar_count < 0 ||
            task.scalar_count > MAX_SCALAR_ARGS || task.tensor_offset < 0 ||
            task.tensor_offset > graph.tensor_arg_count ||
            task.tensor_count > graph.tensor_arg_count - task.tensor_offset || task.scalar_offset < 0 ||
            task.scalar_offset > graph.scalar_arg_count ||
            task.scalar_count > graph.scalar_arg_count - task.scalar_offset || task.total_output_size < 0 ||
            task.total_required_subtasks != task.logical_block_num * active ||
            attrs.has_predicate() != (task.predicate_slot != 0) || task.predicate_slot > graph.predicate_count ||
            (attrs.has_predicate() && (active != 1 || task.logical_block_num != 1)) ||
            (attrs.requires_sync_start() && task.logical_block_num == 1) ||
            (active == 0 && (task.logical_block_num != 1 || attrs.has_predicate() || attrs.requires_sync_start())) ||
            ((task.ed_flags & ED_FLAG_CANDIDATE) != 0 && (in(i) == in(i + 1) || attrs.has_predicate() || active == 0)))
            return fail(error, "invalid child shape or argument span");
        if ((task.ed_flags & ED_FLAG_GRAPH_FRONTIER) != 0 &&
            ((task.ed_flags & ED_FLAG_CANDIDATE) == 0 || out_row(i) != out_row(i + 1)))
            return fail(error, "invalid Graph publication frontier");
        const auto offset = element<uint64_t>(next.image, graph.off_sub_task_offsets, i);
        const uint64_t output_bytes = static_cast<uint64_t>(task.total_output_size);
        if (offset % CHIP_ALIGN_SIZE != 0 || offset > graph.required_heap ||
            output_bytes > graph.required_heap - offset)
            return fail(error, "invalid child heap extent");
        auto &child = next.children[i];
        child.predicate_offset = SCHEDULER_NATIVE_NO_PREDICATE;
        child.execution_prefix = next.execution_count;
        child.metadata.active_mask = mask;
        child.metadata.flags =
            active == 0 ?
                SCHEDULER_TASK_HAS_FANIN :
                scheduler_task_metadata_flags_from_submit_state(mask, attrs, task.logical_block_num, true, false);
        child.metadata.logical_block_num = static_cast<uint16_t>(task.logical_block_num);
        child.metadata.timing_slot = static_cast<int16_t>(attrs.timing_slot());
        for (int32_t slot = 0; slot < SUBTASK_SLOT_COUNT; ++slot) {
            const bool enabled = mask.has(static_cast<SubtaskSlot>(slot));
            if ((!enabled && task.kernel_id[slot] != INVALID_KERNEL_ID) ||
                (enabled && (task.kernel_id[slot] < 0 || task.kernel_id[slot] >= CHIP_MAX_FUNC_ID)))
                return fail(error, "invalid child callable");
            child.metadata.kernel_ids[slot] = enabled ? static_cast<uint16_t>(task.kernel_id[slot]) : UINT16_MAX;
        }
        if (active != 0) next.execution_count += static_cast<uint64_t>(task.total_required_subtasks);
        child.tensor_count = static_cast<uint32_t>(task.tensor_count);
        child.scalar_count = static_cast<uint32_t>(task.scalar_count);
        uint64_t scalar_bytes = 0;
        if (!scheduler_layout_checked_align(sizeof(uint64_t) * child.scalar_count, 64, &scalar_bytes) ||
            !scheduler_layout_reserve(
                &next.args_bytes, sizeof(simpler::hbg::Tensor) * child.tensor_count, 64, &child.tensors_offset
            ) ||
            !scheduler_layout_reserve(&next.args_bytes, scalar_bytes, 64, &child.scalars_offset) ||
            (attrs.has_predicate() && !scheduler_layout_reserve(&next.args_bytes, 64, 64, &child.predicate_offset)))
            return fail(error, "native argument layout overflow");
        for (int32_t j = 0; j < task.tensor_count; ++j) {
            const auto tensor =
                element<simpler::hbg::TensorData>(next.image, graph.off_tensors, task.tensor_offset + j);
            if (!tensor_record_valid(tensor, graph, i)) return fail(error, "invalid tensor relocation");
        }
        for (int32_t j = 0; j < task.scalar_count; ++j) {
            const auto ref =
                element<GraphScalarInheritance>(next.image, graph.off_scalar_inheritance, task.scalar_offset + j);
            if (!ref.valid() || (ref.inherited() && ref.boundary_index() >= graph.boundary_scalar_count))
                return fail(error, "invalid inherited scalar index");
        }
        if (attrs.has_predicate()) {
            const auto predicate = element<GraphPredicate>(next.image, graph.off_predicates, task.predicate_slot - 1);
            const auto owner = predicate.operand.owner_task_id;
            const auto width = get_element_size(predicate.operand.dtype);
            if (!tensor_record_valid(predicate.operand, graph, i) ||
                (owner.space() == TaskId::Space::SUB_TASK && owner.local_id() == i) || predicate.op < 1 ||
                predicate.op > 6 || predicate.elem_size != width ||
                (width != 1 && width != 2 && width != 4 && width != 8) ||
                predicate.elem_offset >= predicate.operand.extent_elem_cache ||
                std::any_of(std::begin(predicate.reserved), std::end(predicate.reserved), [](uint8_t v) {
                    return v != 0;
                }))
                return fail(error, "invalid child predicate");
        }
    }
    if (next.args_bytes > graph.execution_storage_bytes) next.resident_supported = false;
    if (error != nullptr) error->clear();
    *out = std::move(next);
    return true;
}

bool native_graph_plan_nodes(
    const std::vector<uint32_t> &template_indices, NativeGraphHostPlan *plan, std::string *error
) {
    if (plan == nullptr || template_indices.size() > static_cast<size_t>(TaskId::GLOBAL_TASK_MAX_NUM))
        return fail(error, "invalid top-level task count");
    uint64_t nodes = template_indices.size();
    for (auto index : template_indices) {
        if (index == SCHEDULER_NATIVE_NO_INSTANCE) continue;
        if (index >= plan->templates.size()) return fail(error, "unknown Graph template index");
        const auto count = plan->templates[index].graph.task_count;
        if (count <= 0 || count > SUB_TASK_MAX_NUM ||
            plan->templates[index].children.size() != static_cast<size_t>(count) ||
            nodes > INT32_MAX - static_cast<uint64_t>(count) - 1)
            return fail(error, "expanded node count overflow");
        nodes += count + 1;
    }
    std::vector<SchedulerNodeBinding> bindings;
    std::vector<int64_t> completion_refs;
    std::vector<SchedulerGraphInstance> instances;
    bindings.reserve(static_cast<size_t>(nodes));
    completion_refs.reserve(template_indices.size());
    for (uint32_t id = 0; id < template_indices.size(); ++id) {
        const auto index = template_indices[id];
        if (index == SCHEDULER_NATIVE_NO_INSTANCE) {
            completion_refs.push_back(static_cast<int64_t>(bindings.size()));
            bindings.push_back({id, SCHEDULER_NATIVE_NO_INSTANCE, SchedulerNodeKind::TOP_KERNEL, {}});
            continue;
        }
        const auto &graph_plan = plan->templates[index];
        SchedulerGraphInstance instance{};
        instance.template_index = index;
        instance.original_shell_id = id;
        instance.enter_ref = static_cast<uint32_t>(bindings.size());
        instance.child_begin = instance.enter_ref + 1;
        instance.child_count = static_cast<uint32_t>(graph_plan.graph.task_count);
        instance.exit_ref = instance.child_begin + instance.child_count;
        instance.boundary_tensor_count = static_cast<uint32_t>(graph_plan.graph.boundary_tensor_count);
        instance.boundary_scalar_count = static_cast<uint32_t>(graph_plan.graph.boundary_scalar_count);
        const auto invocation = static_cast<uint32_t>(instances.size());
        bindings.push_back({id, invocation, SchedulerNodeKind::GRAPH_ENTER, {}});
        for (uint32_t child = 0; child < instance.child_count; ++child) {
            const auto kind = graph_plan.children[child].metadata.active_mask.is_empty() ?
                                  SchedulerNodeKind::CONTROL_DUMMY :
                                  SchedulerNodeKind::CHILD_KERNEL;
            bindings.push_back({child, invocation, kind, {}});
        }
        bindings.push_back({id, invocation, SchedulerNodeKind::GRAPH_EXIT, {}});
        completion_refs.push_back(instance.exit_ref);
        instances.push_back(instance);
    }
    plan->bindings = std::move(bindings);
    plan->completion_refs = std::move(completion_refs);
    plan->instances = std::move(instances);
    if (error != nullptr) error->clear();
    return true;
}

bool native_graph_plan_readonly_image(
    const NativeGraphHostPlan &plan, NativeGraphReadonlyImage *out, std::string *error
) {
    if (out == nullptr || plan.templates.empty() || plan.instances.empty() || plan.bindings.empty() ||
        plan.bindings.size() > INT32_MAX || plan.completion_refs.size() > TaskId::GLOBAL_TASK_MAX_NUM)
        return fail(error, "invalid native image population");
    NativeGraphReadonlyImage next;
    SchedulerNativeGraphHeader header{};
    header.magic = SCHEDULER_NATIVE_GRAPH_MAGIC;
    header.header_bytes = sizeof(header);
    header.node_count = plan.bindings.size();
    header.original_task_count = plan.completion_refs.size();
    header.template_count = plan.templates.size();
    header.instance_count = plan.instances.size();
    uint64_t cursor = SCHEDULER_STATE_ALIGNMENT;
    auto reserve = [&](uint64_t count, uint64_t stride, uint64_t alignment, uint64_t *offset) {
        uint64_t bytes = 0;
        return scheduler_layout_checked_mul(count, stride, &bytes) &&
               scheduler_layout_reserve(&cursor, bytes, alignment, offset);
    };
    if (!reserve(1, sizeof(header), alignof(SchedulerNativeGraphHeader), &next.header_offset) ||
        !reserve(
            header.node_count, sizeof(SchedulerNodeBinding), alignof(SchedulerNodeBinding), &header.bindings_offset
        ) ||
        !reserve(header.original_task_count, sizeof(int64_t), alignof(int64_t), &header.completion_refs_offset) ||
        !reserve(
            header.template_count, sizeof(SchedulerGraphTemplate), alignof(SchedulerGraphTemplate),
            &header.templates_offset
        ) ||
        !reserve(
            header.instance_count, sizeof(SchedulerGraphInstance), alignof(SchedulerGraphInstance),
            &header.instances_offset
        ))
        return fail(error, "native readonly image overflow");
    std::vector<SchedulerGraphTemplate> templates(plan.templates.size());
    for (size_t i = 0; i < plan.templates.size(); ++i) {
        const auto &source = plan.templates[i];
        const auto &graph = source.graph;
        if (graph.total_bytes != source.image.size() ||
            source.children.size() != static_cast<size_t>(graph.task_count) || source.sinks.empty())
            return fail(error, "incomplete Graph plan");
        auto &entry = templates[i];
        entry.graph_image_bytes = source.image.size();
        entry.task_count = graph.task_count;
        entry.edge_count = graph.edge_count;
        entry.sink_count = source.sinks.size();
        entry.args_bytes = source.args_bytes;
        entry.execution_count = source.execution_count;
        entry.required_heap = graph.required_heap;
        entry.legacy_execution_storage_bytes = graph.execution_storage_bytes;
        entry.graph_key = graph.graph_key;
        if (!reserve(entry.graph_image_bytes, 1, GRAPH_IMAGE_OBJECT_ALIGN, &entry.graph_image_offset) ||
            !reserve(
                entry.task_count, sizeof(SchedulerGraphChildPlan), alignof(SchedulerGraphChildPlan),
                &entry.child_plans_offset
            ) ||
            !reserve(entry.sink_count, sizeof(uint16_t), alignof(uint16_t), &entry.sinks_offset))
            return fail(error, "native Graph image overflow");
        entry.fanin_offsets_offset = entry.graph_image_offset + graph.off_fanin_offsets;
        entry.fanin_indices_offset = graph.edge_count == 0 ? 0 : entry.graph_image_offset + graph.off_fanin_indices;
    }
    if (!scheduler_layout_checked_align(cursor, SCHEDULER_STATE_ALIGNMENT, &header.readonly_end_offset) ||
        header.readonly_end_offset > std::numeric_limits<size_t>::max())
        return fail(error, "native readonly alignment overflow");
    next.size = static_cast<size_t>(header.readonly_end_offset);
    void *storage = nullptr;
    if (posix_memalign(&storage, SCHEDULER_STATE_ALIGNMENT, next.size) != 0)
        return fail(error, "unable to allocate native Graph image");
    next.bytes.reset(static_cast<std::byte *>(storage));
    std::memset(next.bytes.get(), 0, next.size);
    const auto copy = [&](uint64_t offset, const auto &values) {
        if (!values.empty()) std::memcpy(next.bytes.get() + offset, values.data(), values.size() * sizeof(values[0]));
    };
    std::memcpy(next.bytes.get() + next.header_offset, &header, sizeof(header));
    copy(header.bindings_offset, plan.bindings);
    copy(header.completion_refs_offset, plan.completion_refs);
    copy(header.templates_offset, templates);
    copy(header.instances_offset, plan.instances);
    for (size_t i = 0; i < templates.size(); ++i) {
        copy(templates[i].graph_image_offset, plan.templates[i].image);
        copy(templates[i].child_plans_offset, plan.templates[i].children);
        copy(templates[i].sinks_offset, plan.templates[i].sinks);
    }
    if (error != nullptr) error->clear();
    *out = std::move(next);
    return true;
}
