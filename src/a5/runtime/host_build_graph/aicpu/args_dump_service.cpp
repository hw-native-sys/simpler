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

#include "args_dump_service.h"

#include <cstring>

#include "aicpu/cache_maintenance.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "common/memory_barrier.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/kernel_argument_layout.h"
#include "host_build_graph/tensor.h"

namespace {
template <typename T>
T *image_array(SchedulerArgsDumpHeader *image, uint64_t offset) {
    return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(image) + offset);
}

bool same_phase(const SchedulerArgsDumpRequest &a, const SchedulerArgsDumpRequest &b) {
    return a.recording_key == b.recording_key && a.task_id == b.task_id && a.stage == b.stage &&
           a.publisher == b.publisher && a.arg_index == b.arg_index;
}

struct DumpDescriptorView {
    TaskId task_id{};
    int32_t kernel_id[SUBTASK_SLOT_COUNT]{};
};

struct DumpPayloadView {
    int32_t tensor_count{0};
    int32_t scalar_count{0};
    const simpler::hbg::Tensor *tensors{nullptr};
    const uint64_t *scalars{nullptr};
    const simpler::hbg::Tensor *tensor_data() const { return tensors; }
    const uint64_t *scalar_data() const { return scalars; }
};

bool observe_graph_arguments(
    const SchedulerArgsDumpTask &task, DumpDescriptorView *descriptor, DumpPayloadView *payload
) {
    if (!simpler::hbg::kernel_args_fit(task.tensor_count, task.scalar_count)) return false;
    const auto valid_region = [](uint64_t base, uint64_t size, uint64_t address, uint64_t bytes, uint64_t alignment) {
        return base != 0 && size <= UINT64_MAX - base && address % alignment == 0 && address >= base &&
               address - base <= size && bytes <= size - (address - base);
    };
    const uint64_t tensor_bytes = task.tensor_count * sizeof(simpler::hbg::Tensor);
    const uint64_t scalar_bytes = task.scalar_count * sizeof(uint64_t);
    const uint64_t scalar_base = task.scalar_region_base ? task.scalar_region_base : task.argument_region_base;
    const uint64_t scalar_size = task.scalar_region_base ? task.scalar_region_bytes : task.argument_region_bytes;
    if ((tensor_bytes && !valid_region(
                             task.argument_region_base, task.argument_region_bytes, task.tensors_address, tensor_bytes,
                             alignof(simpler::hbg::Tensor)
                         )) ||
        (scalar_bytes &&
         !valid_region(scalar_base, scalar_size, task.scalars_address, scalar_bytes, alignof(uint64_t))))
        return false;
    payload->tensor_count = task.tensor_count;
    payload->scalar_count = task.scalar_count;
    payload->tensors = reinterpret_cast<const simpler::hbg::Tensor *>(task.tensors_address);
    payload->scalars = reinterpret_cast<const uint64_t *>(task.scalars_address);
    TaskId::assign(descriptor->task_id, task.task_id);
    for (uint32_t slot = 0; slot < SUBTASK_SLOT_COUNT; ++slot)
        descriptor->kernel_id[slot] = task.kernel_id[slot];
    // The materializer publishes child arguments before a request.
    // Both complete source regions are bounded before either cache observation.
    if (tensor_bytes != 0) cache_invalidate_range(payload->tensors, tensor_bytes);
    if (scalar_bytes != 0) cache_invalidate_range(payload->scalars, scalar_bytes);
    rmb();
    return true;
}

bool dump_extension(SchedulerArgsDumpHeader *image, const SchedulerArgsDumpTask &task, uint64_t *&words) {
    const auto layout = args_dump_extension_layout(task.tensor_count, task.scalar_count);
    words = nullptr;
    if (!layout.words) return true;
    const uint64_t offset = task.dump_metadata.extension_offset;
    if (offset < image->extensions_offset || offset % sizeof(uint64_t) != 0 || offset > image->total_size ||
        layout.words > (image->total_size - offset) / sizeof(uint64_t))
        return false;
    words = image_array<uint64_t>(image, offset);
    return true;
}

uint64_t callable_object(uint64_t objects, uint64_t count, int32_t function_id) {
    if (objects == 0 || function_id < 0 || static_cast<uint64_t>(function_id) >= count) return 0;
    const auto *table = reinterpret_cast<const uint64_t *>(objects);
    return table[function_id];
}
}  // namespace

bool initialize_resident_args_dump_outputs(void *base, uint64_t objects, uint64_t count) {
    if (base == nullptr) return true;
    auto *image = static_cast<SchedulerArgsDumpHeader *>(base);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    cache_invalidate_range(image, image->total_size);
    rmb();
    const uint64_t recording_key = simpler::dfx::device_execution::recording_key();
    if (image->initialized_count != image->selected_count || recording_key == 0) return false;
    auto *tasks = image_array<SchedulerArgsDumpTask>(image, image->tasks_offset);
    for (uint64_t index = 0; index < image->selected_count; ++index) {
        auto &task = tasks[index];
        uint64_t *extension = nullptr;
        if (task.task_ref >= image->task_count ||
            !simpler::hbg::kernel_args_fit(task.tensor_count, task.scalar_count) ||
            !dump_extension(image, task, extension))
            return false;
        const CoreCallable *signature = nullptr;
        for (uint32_t slot = 0; slot < SUBTASK_SLOT_COUNT; ++slot) {
            if ((task.active_mask & (UINT64_C(1) << slot)) == 0) continue;
            const uint64_t address = callable_object(objects, count, task.kernel_id[slot]);
            if (address == 0) return false;
            cache_invalidate_range(reinterpret_cast<void *>(address), sizeof(CoreCallable));
            rmb();
            const auto *candidate = reinterpret_cast<const CoreCallable *>(address);
            if (candidate->sig_count() < 0 || candidate->sig_count() > CORE_SIGNATURE_LIMIT) return false;
            if (signature == nullptr || candidate->sig_count() > signature->sig_count()) signature = candidate;
        }
        if (signature == nullptr) return false;
        if (signature->sig_count()) cache_invalidate_range(signature->signature_data(), signature->sig_count());
        rmb();
        const auto layout = args_dump_extension_layout(task.tensor_count, task.scalar_count);
        task.output_tensor_mask = 0;
        if (layout.outputs != 0) std::memset(extension, 0, layout.outputs * sizeof(uint64_t));
        const auto *selected = extension ? extension + layout.outputs : &task.dump_metadata.dump_arg_mask;
        for (int32_t arg = 0; arg < signature->sig_count() && arg < task.tensor_count; ++arg) {
            ArgsDumpRole role;
            if (get_dump_arg_role_from_direction(signature->sig(arg), &role) &&
                should_dump_arg_at_stage(role, ArgsDumpStage::AFTER_COMPLETION) &&
                should_dump_arg(selected[arg / 64], arg % 64) &&
                (image->dump_level != static_cast<uint64_t>(DumpArgsLevel::HYBRID) ||
                 has_dump_arg_flag(selected[arg / 64], arg % 64))) {
                const auto bit = UINT64_C(1) << (arg % 64);
                task.output_tensor_mask |= bit;
                if (layout.outputs != 0) extension[arg / 64] |= bit;
            }
        }
        if (layout.outputs != 0) cache_flush_range(extension, layout.outputs * sizeof(uint64_t));
        // Child tensor values are not needed to determine the output mask.
        // The mask lies outside the mutable GM-atomic state cache line.
        cache_flush_range(&task.task_id, sizeof(task) - offsetof(SchedulerArgsDumpTask, task_id));
    }
    // The leader publishes the device binding before releasing the AICore START gate.
    image->recording_key = recording_key;
    cache_flush_range(&image->recording_key, sizeof(image->recording_key));
    wmb();
    return true;
}

bool bind_calendar_args_dump_child(
    void *base, uint64_t task_ref, const ChipTaskStorage &child, const void *argument_region, uint64_t bytes,
    const uint64_t *kernel_args, const void *pool_base, uint64_t pool_bytes
) {
    if (base == nullptr) return true;
    auto *image = static_cast<SchedulerArgsDumpHeader *>(base);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    if (task_ref >= image->task_count) return false;
    auto *index = image_array<uint32_t>(image, image->task_indices_offset) + task_ref;
    cache_invalidate_range(index, sizeof(*index));
    rmb();
    if (*index == UINT32_MAX) return true;
    if (*index >= image->selected_count) return false;
    auto *task = image_array<SchedulerArgsDumpTask>(image, image->tasks_offset) + *index;
    cache_invalidate_range(task, sizeof(*task));
    rmb();
    const auto &payload = child.payload;
    if (task->task_ref != task_ref || task->task_id != child.task.task_id ||
        task->tensor_count != payload.tensor_count || task->scalar_count != payload.scalar_count)
        return false;
    task->tensors_address = payload.tensor_count == 0 ? 0 : reinterpret_cast<uint64_t>(payload.tensor_data());
    if (kernel_args != nullptr) {
        const uint64_t first = reinterpret_cast<uint64_t>(kernel_args);
        const uint64_t pool = reinterpret_cast<uint64_t>(pool_base);
        const uint64_t used = static_cast<uint64_t>(task->tensor_count + task->scalar_count) * sizeof(uint64_t);
        if (pool == 0 || pool_bytes > UINT64_MAX - pool || first < pool || first % alignof(uint64_t) != 0 ||
            first - pool > pool_bytes || used > pool_bytes - (first - pool))
            return false;
        task->scalar_region_base = pool;
        task->scalar_region_bytes = pool_bytes;
        task->scalars_address = payload.scalar_count == 0 ? 0 : first + task->tensor_count * sizeof(uint64_t);
    } else {
        task->scalar_region_base = 0;
        task->scalar_region_bytes = 0;
        task->scalars_address = payload.scalar_count == 0 ? 0 : reinterpret_cast<uint64_t>(payload.scalar_data());
    }
    task->argument_region_base = reinterpret_cast<uint64_t>(argument_region);
    task->argument_region_bytes = bytes;
    cache_flush_range(&task->task_id, sizeof(*task) - offsetof(SchedulerArgsDumpTask, task_id));
    return true;
}

bool ResidentArgsDumpService::initialize(
    void *base, uint64_t objects, uint64_t count, int32_t thread, int32_t threads
) {
    if (image_ != nullptr || reservation_.open()) return false;
    if (base == nullptr) return true;
    if (thread < 0 || threads <= 0 || thread >= threads || threads > PLATFORM_MAX_AICPU_THREADS) return false;
    auto *image = static_cast<SchedulerArgsDumpHeader *>(base);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    if (image->worker_count == 0 || image->worker_count > SCHEDULER_WORKER_CAPACITY || objects == 0 || count == 0)
        return false;
    cache_invalidate_range(image, image->total_size);
    rmb();
    image_ = image;
    callable_objects_ = objects;
    callable_count_ = count;
    thread_ = thread;
    lo_ = static_cast<uint32_t>(thread * image->worker_count / threads);
    hi_ = static_cast<uint32_t>((thread + 1) * image->worker_count / threads);
    head_ = 0;
    pending_ = 0;
    owner_ = UINT32_MAX;
    return true;
}

uint64_t ResidentArgsDumpService::callable(int32_t id) const {
    return callable_object(callable_objects_, callable_count_, id);
}

void ResidentArgsDumpService::acknowledge(
    uint32_t worker, const SchedulerArgsDumpRequest &request, SchedulerArgsDumpStatus status, uint64_t cursor,
    uint64_t bytes
) {
    auto *ack = &image_array<SchedulerArgsDumpAck>(image_, image_->acknowledgements_offset)[worker];
    __atomic_store_n(&ack->status, UINT64_C(0), __ATOMIC_RELEASE);
    cache_flush_range(ack, sizeof(*ack));
    wmb();
    __atomic_store_n(&ack->recording_key, request.recording_key, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->task_id, request.task_id, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->stage, request.stage, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->publisher, request.publisher, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->arg_index, cursor, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->byte_cursor, bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&ack->tick, request.tick, __ATOMIC_RELEASE);
    cache_flush_range(ack, sizeof(*ack));
    wmb();
    __atomic_store_n(
        &ack->status, scheduler_args_dump_ack_commit(request.task_id, request.stage, status), __ATOMIC_RELEASE
    );
    cache_flush_range(ack, sizeof(*ack));
    wmb();
}

bool ResidentArgsDumpService::service(uint32_t worker, const SchedulerArgsDumpRequest &request) {
    auto *task = scheduler_args_dump_task(image_, request.task_id);
    const auto stage = static_cast<ArgsDumpStage>(request.stage);
    bool valid = task != nullptr && request.recording_key == image_->recording_key &&
                 request.stage <= static_cast<uint64_t>(ArgsDumpStage::AFTER_COMPLETION) &&
                 request.publisher == scheduler_args_dump_publisher(worker) &&
                 request.arg_index <= simpler::hbg::KERNEL_ARGUMENT_LIMIT;
    if (task != nullptr) {
        // Observation only: AICPU never writes a cache line containing the
        // concurrently updated GM arrival/departure/abort words.
        cache_invalidate_range(task, sizeof(*task));
        rmb();
        if (valid) {
            const uint64_t publisher =
                stage == ArgsDumpStage::BEFORE_DISPATCH ? task->publisher_before : task->publisher_after;
            valid = publisher == request.publisher &&
                    (stage == ArgsDumpStage::BEFORE_DISPATCH ?
                         task->before_state == 1 :
                         task->returned_participants == task->expected_participants) &&
                    task->aborted == 0;
            if (stage == ArgsDumpStage::AFTER_COMPLETION) valid = valid && scheduler_args_dump_can_execute(task);
        }
    }
    if (!valid) {
        if (owner_ == worker && reservation_.open()) (void)dump_arg_abandon(&reservation_);
        if (owner_ == worker) owner_ = UINT32_MAX;
        acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, request.byte_cursor);
        return false;
    }
    if (reservation_.open() && owner_ != worker) {
        acknowledge(worker, request, SchedulerArgsDumpStatus::WouldBlock, request.arg_index, request.byte_cursor);
        return false;
    }
    if (reservation_.open()) {
        if (!same_phase(request, owner_request_) || request.byte_cursor != reservation_.copied_bytes()) {
            (void)dump_arg_abandon(&reservation_);
            owner_ = UINT32_MAX;
            acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, request.byte_cursor);
            return false;
        }
    } else {
        if (request.byte_cursor != 0) {
            acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, request.byte_cursor);
            return false;
        }
        DumpDescriptorView descriptor{};
        DumpPayloadView payload{};
        uint64_t *extension = nullptr;
        if (!observe_graph_arguments(*task, &descriptor, &payload) || !dump_extension(image_, *task, extension)) {
            acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, 0);
            return false;
        }
        LaneMask lanes;
        for (uint32_t slot = 0; slot < SUBTASK_SLOT_COUNT; ++slot)
            if ((task->active_mask & (UINT64_C(1) << slot)) != 0) lanes.activate(static_cast<SubtaskSlot>(slot));
        uint32_t cursor = static_cast<uint32_t>(request.arg_index);
        ArgsDumpInfo info{};
        if (!next_dump_arg_for_task<SUBTASK_SLOT_COUNT>(
                thread_, descriptor, payload, lanes, stage,
                [this](int32_t id) {
                    return callable(id);
                },
                &cursor, &info, &task->dump_metadata, extension
            )) {
            const auto flushed = dump_args_try_flush(thread_);
            acknowledge(
                worker, request,
                flushed == DumpArgFlushResult::Complete   ? SchedulerArgsDumpStatus::Sealed :
                flushed == DumpArgFlushResult::WouldBlock ? SchedulerArgsDumpStatus::WouldBlock :
                                                            SchedulerArgsDumpStatus::Aborted,
                request.arg_index, 0
            );
            return flushed == DumpArgFlushResult::Complete;
        }
        const auto begun = dump_arg_try_begin(thread_, info, &reservation_);
        if (begun != DumpArgBeginResult::Ready) {
            acknowledge(
                worker, request,
                begun == DumpArgBeginResult::WouldBlock ? SchedulerArgsDumpStatus::WouldBlock :
                                                          SchedulerArgsDumpStatus::Aborted,
                request.arg_index, 0
            );
            return false;
        }
        owner_ = worker;
    }
    owner_request_ = request;
    const uint64_t before = reservation_.copied_bytes();
    constexpr uint64_t kCopyBytesPerStep = 64 * 1024;
    const auto copied = dump_arg_copy_chunk(&reservation_, kCopyBytesPerStep);
    const uint64_t after = reservation_.copied_bytes();
    if (copied == DumpArgCopyResult::Complete && dump_arg_commit(&reservation_)) {
        owner_ = UINT32_MAX;
        acknowledge(worker, request, SchedulerArgsDumpStatus::InProgress, request.arg_index + 1, 0);
        return true;
    }
    if (copied == DumpArgCopyResult::Invalid || copied == DumpArgCopyResult::Complete) {
        (void)dump_arg_abandon(&reservation_);
        owner_ = UINT32_MAX;
        acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, after);
        return false;
    }
    acknowledge(worker, request, SchedulerArgsDumpStatus::InProgress, request.arg_index, after);
    return after != before;
}

bool ResidentArgsDumpService::step() {
    if (image_ == nullptr || lo_ == hi_) return false;
    auto *requests = image_array<SchedulerArgsDumpRequest>(image_, image_->requests_offset);
    auto *observed = image_array<uint64_t>(image_, image_->observed_ticks_offset);
    auto *fifo = image_array<uint32_t>(image_, image_->pending_workers_offset) + lo_;
    const uint32_t capacity = hi_ - lo_;
    for (uint32_t worker = lo_; worker < hi_; ++worker) {
        cache_invalidate_range(&requests[worker], sizeof(requests[worker]));
        rmb();
        if (requests[worker].tick == 0 || requests[worker].tick == observed[worker]) continue;
        // One outstanding request per worker: it cannot republish until its
        // matching ack, which is emitted only after removing it from this FIFO.
        if (pending_ == capacity) break;
        observed[worker] = requests[worker].tick;
        fifo[(head_ + pending_) % capacity] = worker;
        ++pending_;
    }
    if (pending_ == 0) return false;
    const uint32_t worker = fifo[head_];
    head_ = (head_ + 1) % capacity;
    --pending_;
    const SchedulerArgsDumpRequest request = requests[worker];
    return service(worker, request);
}

void ResidentArgsDumpService::stop() {
    if (image_ == nullptr) return;
    if (reservation_.open()) (void)dump_arg_abandon(&reservation_);
    auto *requests = image_array<SchedulerArgsDumpRequest>(image_, image_->requests_offset);
    for (uint32_t worker = lo_; worker < hi_; ++worker) {
        cache_invalidate_range(&requests[worker], sizeof(requests[worker]));
        rmb();
        const auto request = requests[worker];
        if (request.tick == 0) continue;
        auto *task = scheduler_args_dump_task(image_, request.task_id);
        if (task == nullptr) continue;
        cache_invalidate_range(task, sizeof(*task));
        rmb();
        if (!scheduler_args_dump_can_complete(task))
            acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, request.byte_cursor);
    }
    owner_ = UINT32_MAX;
    if (!reservation_.open()) image_ = nullptr;
}
