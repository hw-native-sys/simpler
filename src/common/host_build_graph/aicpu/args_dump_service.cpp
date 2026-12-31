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

#include "aicpu/cache_maintenance.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "common/memory_barrier.h"
#include "host_build_graph/runtime_types.h"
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

struct DumpPayloadView {
    int32_t tensor_count{0};
    int32_t scalar_count{0};
    const simpler::hbg::Tensor *tensors{nullptr};
    const uint64_t *scalars{nullptr};
    const simpler::hbg::Tensor &observe_tensor(uint32_t slot) const {
        cache_invalidate_range(tensors + slot, sizeof(*tensors));
        rmb();
        return tensors[slot];
    }
    uint64_t observe_scalar(uint32_t index) const {
        cache_invalidate_range(scalars + index, sizeof(*scalars));
        rmb();
        return scalars[index];
    }
};

bool bind_dump_arguments(
    const SchedulerArgsDumpHeader *image, const SchedulerArgsDumpTask &task, DumpPayloadView *payload,
    ArgsDumpBoundTask *bound
) {
    const auto *outputs = scheduler_args_dump_outputs(image, &task);
    if (!outputs || !task.active_mask || (task.active_mask & ~UINT64_C(7)) || task.argument_region_base == 0 ||
        task.argument_region_bytes > UINT64_MAX - task.argument_region_base)
        return false;
    const auto valid_region = [&](uint64_t address, uint64_t bytes, uint64_t alignment) {
        return address % alignment == 0 && address >= task.argument_region_base &&
               address - task.argument_region_base <= task.argument_region_bytes &&
               bytes <= task.argument_region_bytes - (address - task.argument_region_base);
    };
    const uint64_t tensor_bytes = task.tensor_count * sizeof(simpler::hbg::Tensor);
    const uint64_t scalar_bytes = task.scalar_count * sizeof(uint64_t);
    if ((tensor_bytes != 0 && !valid_region(task.tensors_address, tensor_bytes, alignof(simpler::hbg::Tensor))) ||
        (scalar_bytes != 0 && !valid_region(task.scalars_address, scalar_bytes, alignof(uint64_t))))
        return false;
    payload->tensor_count = task.tensor_count;
    payload->scalar_count = task.scalar_count;
    payload->tensors = reinterpret_cast<const simpler::hbg::Tensor *>(task.tensors_address);
    payload->scalars = reinterpret_cast<const uint64_t *>(task.scalars_address);
    // The materializer publishes child arguments before a request. Both regions
    // are bounded before observing any selected descriptor or scalar.
    const auto masks = static_cast<uint32_t>(args_dump_mask_words(task.tensor_count + task.scalar_count));
    bound->count = task.signature.count;
    if (task.metadata_offset) {
        bound->directions = outputs + args_dump_mask_words(task.tensor_count);
        const auto *selection = bound->directions + args_dump_signature_words(bound->count);
        const auto *flags = selection + masks;
        bound->source = {selection, flags, reinterpret_cast<const uint8_t *>(flags + masks), masks, task.scalar_count};
    } else {
        bound->directions = task.signature.directions;
        bound->source = {
            &task.dump_metadata.dump_arg_mask, &task.dump_metadata.dump_arg_flags, task.dump_metadata.scalar_dtypes,
            masks, task.scalar_count
        };
    }
    return true;
}

}  // namespace

bool bind_args_dump_recording(void *base) {
    if (base == nullptr) return true;
    auto *image = static_cast<SchedulerArgsDumpHeader *>(base);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    const uint64_t recording_key = simpler::dfx::device_execution::recording_key();
    if (image->initialized_count != image->selected_count || recording_key == 0) return false;
    // The leader publishes the device binding before releasing the AICore START gate.
    image->recording_key = recording_key;
    cache_flush_range(&image->recording_key, sizeof(image->recording_key));
    wmb();
    return true;
}

bool bind_calendar_args_dump_child(
    void *base, uint64_t task_ref, const ChipTaskStorage &child, const void *argument_region, uint64_t bytes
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
    if (task->task_ref != task_ref || task->task_id != child.task.task_id || payload.tensor_count < 0 ||
        payload.scalar_count < 0 || task->tensor_count != static_cast<uint32_t>(payload.tensor_count) ||
        task->scalar_count != static_cast<uint32_t>(payload.scalar_count))
        return false;
    task->tensors_address = payload.tensor_count == 0 ? 0 : reinterpret_cast<uint64_t>(payload.tensor_data());
    task->scalars_address = payload.scalar_count == 0 ? 0 : reinterpret_cast<uint64_t>(payload.scalar_data());
    task->argument_region_base = reinterpret_cast<uint64_t>(argument_region);
    task->argument_region_bytes = bytes;
    cache_flush_range(&task->task_id, sizeof(*task) - offsetof(SchedulerArgsDumpTask, task_id));
    return true;
}

bool ResidentArgsDumpService::initialize(void *base, int32_t thread, int32_t threads) {
    if (image_ != nullptr || reservation_.open()) return false;
    if (base == nullptr) return true;
    if (thread < 0 || threads <= 0 || thread >= threads || threads > PLATFORM_MAX_AICPU_THREADS) return false;
    auto *image = static_cast<SchedulerArgsDumpHeader *>(base);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    if (image->worker_count == 0 || image->worker_count > SCHEDULER_WORKER_CAPACITY) return false;
    cache_invalidate_range(image, image->total_size);
    rmb();
    image_ = image;
    thread_ = thread;
    lo_ = static_cast<uint32_t>(thread * image->worker_count / threads);
    hi_ = static_cast<uint32_t>((thread + 1) * image->worker_count / threads);
    head_ = 0;
    pending_ = 0;
    owner_ = UINT32_MAX;
    return true;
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
                 request.publisher == scheduler_args_dump_publisher(worker);
    if (task != nullptr) {
        // Observation only: AICPU never writes a cache line containing the
        // concurrently updated GM arrival/departure/abort words.
        cache_invalidate_range(task, sizeof(*task));
        rmb();
        if (valid) {
            const uint64_t publisher =
                stage == ArgsDumpStage::BEFORE_DISPATCH ? task->publisher_before : task->publisher_after;
            valid = publisher == request.publisher &&
                    request.arg_index <= static_cast<uint64_t>(task->tensor_count) + task->scalar_count &&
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
        DumpPayloadView payload{};
        ArgsDumpBoundTask bound{};
        if (!bind_dump_arguments(image_, *task, &payload, &bound)) {
            acknowledge(worker, request, SchedulerArgsDumpStatus::Aborted, request.arg_index, 0);
            return false;
        }
        LaneMask lanes;
        for (uint32_t slot = 0; slot < SUBTASK_SLOT_COUNT; ++slot)
            if ((task->active_mask & (UINT64_C(1) << slot)) != 0) lanes.activate(static_cast<SubtaskSlot>(slot));
        uint32_t cursor = static_cast<uint32_t>(request.arg_index);
        ArgsDumpInfo info{};
        if (!next_dump_arg_for_task<SUBTASK_SLOT_COUNT>(thread_, *task, payload, lanes, stage, bound, &cursor, &info)) {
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
    const uint64_t next = static_cast<uint64_t>(reservation_.info.arg_index) + 1;
    if (copied == DumpArgCopyResult::Complete && dump_arg_commit(&reservation_)) {
        owner_ = UINT32_MAX;
        acknowledge(worker, request, SchedulerArgsDumpStatus::InProgress, next, 0);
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
