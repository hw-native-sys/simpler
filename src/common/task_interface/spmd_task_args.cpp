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
#include "spmd_task_args.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <stdexcept>
#include <utility>

void SpmdTaskArgs::TensorSlot::append(TaskArgs &args, size_t rank, size_t count) const {
    if (per_rank && sources.size() != count) {
        throw std::invalid_argument(
            "sequence length " + std::to_string(sources.size()) + " does not match worker count " +
            std::to_string(count)
        );
    }
    Tensor view = sources.at(per_rank ? rank : 0);
    const auto &first = sources.front();
    if (view.dtype != first.dtype || view.ndims != first.ndims ||
        !std::equal(view.shapes, view.shapes + view.ndims, first.shapes)) {
        throw std::invalid_argument("sequence members must have the same local shape and dtype");
    }

    // Combining a uint64 base with a signed stride in uint64 would wrap a
    // negative start into an unrelated backing offset. All three terms fit
    // in signed 128 bits for a vector of int32 worker IDs.
    const __int128 start =
        static_cast<__int128>(view.byte_offset) + offset_bytes + static_cast<__int128>(rank) * rank_stride_bytes;
    if (start < 0 || start > UINT64_MAX) throw std::invalid_argument("view byte offset is outside uint64 range");
    view.byte_offset = static_cast<uint64_t>(start);
    validate_tensor(view);
    const auto backend = static_cast<BackendKind>(view.buffer.backend_kind);
    if (backend == BackendKind::VMM_SHAREABLE ||
        (backend == BackendKind::REMOTE_SIDECAR &&
         view.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST))) {
        throw std::invalid_argument("expected a local CHIP tensor descriptor");
    }
    if (!access_permits(view.buffer.access, tag)) {
        throw std::invalid_argument("TensorArgType requires access not granted by the buffer");
    }
    const auto request =
        transfer.value_or(legacy_tensor_transfer(static_cast<AddressSpace>(view.buffer.address_space)));
    if (request == TensorTransfer::H2D) {
        uint64_t expected = 1;
        for (uint32_t i = view.ndims; i-- > 0;) {
            if (!tensor_stride_is_contiguous(view.shapes[i], view.strides[i], expected)) {
                throw std::invalid_argument("HOST/H2D requires a contiguous view");
            }
            expected *= view.shapes[i];
        }
    }
    args.add_tensor(view, tag, request);
}

TaskArgs SpmdTaskArgs::resolve(size_t rank, const std::vector<int32_t> &workers, const Contexts &contexts) const {
    TaskArgs args = dependencies;
    args.reserve(tensors.size(), scalars.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto &slot = tensors[i];
        try {
            slot.append(args, rank, workers.size());
        } catch (const std::invalid_argument &error) {
            const auto label = slot.name.empty() ? "" : " (" + slot.name + ")";
            throw std::invalid_argument(
                "SpmdTaskArgs rank " + std::to_string(rank) + ", worker " + std::to_string(workers[rank]) + ", arg " +
                std::to_string(i) + label + ": " + error.what()
            );
        }
    }
    for (size_t i = 0; i < scalars.size(); ++i) {
        const auto &slot = scalars[i];
        if (const auto *value = std::get_if<uint64_t>(&slot)) {
            args.add_scalar(*value);
        } else if (const auto *values = std::get_if<std::vector<uint64_t>>(&slot)) {
            if (values->size() != workers.size()) {
                throw std::invalid_argument(
                    "SpmdTaskArgs scalar " + std::to_string(i) + ": sequence length " + std::to_string(values->size()) +
                    " does not match worker count " + std::to_string(workers.size())
                );
            }
            args.add_scalar(values->at(rank));
        } else {
            args.add_scalar(contexts.at(std::get<DomainIndex>(slot).value).at(rank));
        }
    }
    return args;
}

struct SpmdExpander::Group {
    const SpmdTaskArgs &plan;
    const std::vector<int32_t> &workers;
    const SpmdTaskArgs::Contexts &contexts;
    std::vector<TaskArgs> members;
    std::vector<std::exception_ptr> errors;
    std::atomic<size_t> next{0};

    void resolve() noexcept {
        for (size_t rank; (rank = next.fetch_add(1, std::memory_order_relaxed)) < workers.size();) {
            try {
                // Each builder grows on its thread's stack. Only the finished vectors are published.
                members[rank] = plan.resolve(rank, workers, contexts);
            } catch (...) {
                errors[rank] = std::current_exception();
            }
        }
    }
};

std::vector<TaskArgs> SpmdExpander::expand(
    const SpmdTaskArgs &plan, const std::vector<int32_t> &workers, const SpmdTaskArgs::Contexts &contexts
) {
    if (workers.empty()) throw std::invalid_argument("SpmdTaskArgs requires at least one worker");
    // Small groups stay on the submitting thread without waking the helper pool.
    if (workers.size() <= 2) {
        std::vector<TaskArgs> members;
        members.reserve(workers.size());
        for (size_t rank = 0; rank < workers.size(); ++rank) {
            members.push_back(plan.resolve(rank, workers, contexts));
        }
        return members;
    }

    Group group{
        plan, workers, contexts, std::vector<TaskArgs>(workers.size()), std::vector<std::exception_ptr>(workers.size())
    };
    // The submitting thread counts towards the eight-way expansion limit.
    std::lock_guard<std::mutex> submit(submission_);
    std::unique_lock<std::mutex> lock(mutex_);
    while (helpers_.size() < std::min<size_t>(7, workers.size() - 1)) {
        helpers_.emplace_back(&SpmdExpander::run, this, generation_);
    }
    group_ = &group;
    pending_ = helpers_.size();
    ++generation_;
    lock.unlock();
    ready_.notify_all();
    group.resolve();
    lock.lock();
    done_.wait(lock, [&] {
        return pending_ == 0;
    });
    group_ = nullptr;
    // Report the first invalid logical rank deterministically, regardless of scheduling.
    for (const auto &error : group.errors) {
        if (error) std::rethrow_exception(error);
    }
    return std::move(group.members);
}

void SpmdExpander::run(uint64_t generation) {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        ready_.wait(lock, [&] {
            return stopping_ || generation_ != generation;
        });
        if (stopping_) return;
        generation = generation_;
        auto *group = group_;
        lock.unlock();
        group->resolve();
        lock.lock();
        if (--pending_ == 0) done_.notify_one();
    }
}

SpmdExpander::~SpmdExpander() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    ready_.notify_all();
    for (auto &thread : helpers_)
        thread.join();
}
