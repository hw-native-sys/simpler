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
#include "group_task_args.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

void check_scalar_count(size_t index, size_t size, size_t count) {
    if (size != count) {
        throw std::invalid_argument(
            "GroupTaskArgs scalar " + std::to_string(index) + ": sequence length " + std::to_string(size) +
            " does not match worker count " + std::to_string(count)
        );
    }
}

TensorTransfer apply_view(
    Tensor &view, size_t rank, int64_t offset_bytes, int64_t rank_stride_bytes, std::optional<TensorTransfer> transfer
) {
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
    const auto request =
        transfer.value_or(legacy_tensor_transfer(static_cast<AddressSpace>(view.buffer.address_space)));
    if (const char *error = tensor_transfer_error(static_cast<AddressSpace>(view.buffer.address_space), request)) {
        throw std::invalid_argument(error);
    }
    if (request == TensorTransfer::H2D) {
        uint64_t expected = 1;
        for (uint32_t i = view.ndims; i-- > 0;) {
            if (!tensor_stride_is_contiguous(view.shapes[i], view.strides[i], expected)) {
                throw std::invalid_argument("HOST/H2D requires a contiguous view");
            }
            expected *= view.shapes[i];
        }
    }
    return request;
}

// A tensor column is its header followed by one or count Tensor values.
// Scalar columns use only a uint32_t width followed by that many uint64_t values.
constexpr uint32_t kGroupTemplateMagic = 0x53504D44;
constexpr uint8_t kDefaultTransfer = UINT8_MAX;

struct GroupTemplateHeader {
    uint32_t magic;
    uint32_t members;
    uint32_t tensors;
    uint32_t scalars;
    uint64_t generation;
};
static_assert(std::is_trivially_copyable_v<GroupTemplateHeader> && std::is_standard_layout_v<GroupTemplateHeader>);

struct TensorColumn {
    int64_t offset_bytes;
    int64_t rank_stride_bytes;
    uint32_t width;
    uint8_t transfer;
    TensorArgType tag;
    uint16_t reserved;
};
static_assert(std::is_trivially_copyable_v<TensorColumn> && std::is_standard_layout_v<TensorColumn>);
static_assert(sizeof(TensorColumn) == 24);

template <typename T>
T consume(const uint8_t *&src, size_t &remaining, size_t width = 1, size_t index = 0) {
    if (index >= width || width > remaining / sizeof(T)) throw std::invalid_argument("invalid Group column extent");
    T value;
    std::memcpy(&value, src + index * sizeof(T), sizeof(T));
    src += width * sizeof(T);
    remaining -= width * sizeof(T);
    return value;
}

}  // namespace

GroupTaskArgsEditor::Storage::Storage(const Storage &other) :
    plan{{}, other.plan.scalars, other.plan.dependencies} {
    // PMR containers select the default resource on an allocator-less copy.
    plan.tensors.reserve(other.plan.tensors.size());
    for (const auto &column : other.plan.tensors) {
        plan.tensors.push_back(
            {std::pmr::vector<Tensor>(column.sources, &arena), column.per_rank, column.tag, column.transfer,
             column.offset_bytes, column.rank_stride_bytes, std::pmr::string(column.name, &arena), column.no_dep}
        );
    }
}

Tensor GroupTaskArgs::TensorSlot::view(size_t rank, size_t count, TensorTransfer *request) const {
    if (rank >= count || sources.size() != (per_rank ? count : 1)) {
        throw std::invalid_argument(
            "sequence length " + std::to_string(sources.size()) + " does not match worker count " +
            std::to_string(count)
        );
    }
    Tensor result = sources[per_rank ? rank : 0];
    const auto resolved = apply_view(result, rank, offset_bytes, rank_stride_bytes, transfer);
    if (!access_permits(result.buffer, tag))
        throw std::invalid_argument("TensorArgType requires access not granted by the buffer");
    const auto &first = sources.front();
    if (result.dtype != first.dtype || result.ndims != first.ndims ||
        !std::equal(result.shapes, result.shapes + result.ndims, first.shapes)) {
        throw std::invalid_argument("sequence members must have the same local shape and dtype");
    }
    if (request) *request = resolved;
    return result;
}

Tensor
GroupTaskArgs::checked_tensor(size_t index, size_t rank, int32_t worker, size_t count, TensorTransfer *request) const {
    const auto &slot = tensors.at(index);
    try {
        return slot.view(rank, count, request);
    } catch (const std::invalid_argument &error) {
        const auto label = slot.name.empty() ? "" : " (" + std::string(slot.name) + ")";
        throw std::invalid_argument(
            "GroupTaskArgs rank " + std::to_string(rank) + ", worker " + std::to_string(worker) + ", arg " +
            std::to_string(index) + label + ": " + error.what()
        );
    }
}

TaskArgs GroupTaskArgs::resolve(size_t rank, const std::vector<int32_t> &workers, const Contexts &contexts) const {
    TaskArgs args = dependencies;
    args.reserve(tensors.size(), scalars.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        TensorTransfer request;
        const Tensor tensor = checked_tensor(i, rank, workers.at(rank), workers.size(), &request);
        args.add_tensor(tensor, tensors[i].tag, request, tensors[i].no_dep);
    }
    for (size_t i = 0; i < scalars.size(); ++i) {
        const auto &slot = scalars[i];
        if (const auto *value = std::get_if<uint64_t>(&slot)) {
            args.add_scalar(*value);
        } else if (const auto *values = std::get_if<std::vector<uint64_t>>(&slot)) {
            check_scalar_count(i, values->size(), workers.size());
            args.add_scalar(values->at(rank));
        } else {
            args.add_scalar(contexts.at(std::get<DomainIndex>(slot).value).at(rank));
        }
    }
    return args;
}

struct GroupArgsExpander::Group {
    const GroupTaskArgs &plan;
    const std::vector<int32_t> &workers;
    const GroupTaskArgs::Contexts &contexts;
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

std::vector<TaskArgs> GroupArgsExpander::expand(
    const GroupTaskArgs &plan, const std::vector<int32_t> &workers, const GroupTaskArgs::Contexts &contexts
) {
    if (workers.empty()) throw std::invalid_argument("GroupTaskArgs requires at least one worker");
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
        helpers_.emplace_back(&GroupArgsExpander::run, this, generation_);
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

void GroupArgsExpander::run(uint64_t generation) {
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

GroupArgsExpander::~GroupArgsExpander() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    ready_.notify_all();
    for (auto &thread : helpers_)
        thread.join();
}

size_t
group_wire_size(const GroupTaskArgs &plan, size_t count, size_t *descriptors, const GroupWireBindings *bindings) {
    if (!count || count > INT32_MAX || plan.tensors.size() > INT32_MAX || plan.scalars.size() > INT32_MAX) {
        throw std::invalid_argument("invalid Group member or argument count");
    }
    size_t bytes = sizeof(GroupTemplateHeader);
    size_t tensors = 0;
    auto add = [&](size_t header, size_t width, size_t element) {
        if (header > SIZE_MAX - bytes || width > (SIZE_MAX - bytes - header) / element) {
            throw std::invalid_argument("Group template exceeds addressable size");
        }
        bytes += header + width * element;
    };
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto &slot = plan.tensors[i];
        if (slot.sources.size() != (slot.per_rank ? count : 1)) {
            throw std::invalid_argument("GroupTaskArgs tensor slot has the wrong number of sources");
        }
        const auto width =
            bindings && !bindings->columns.at(i).empty() ? bindings->columns[i].size() : slot.sources.size();
        add(sizeof(TensorColumn), width, sizeof(Tensor));
        tensors += width;
    }
    for (size_t i = 0; i < plan.scalars.size(); ++i) {
        const auto &slot = plan.scalars[i];
        if (const auto *values = std::get_if<std::vector<uint64_t>>(&slot)) {
            check_scalar_count(i, values->size(), count);
        }
        add(sizeof(uint32_t), std::holds_alternative<uint64_t>(slot) ? 1 : count, sizeof(uint64_t));
    }
    if (descriptors) *descriptors = tensors;
    return bytes;
}

void write_group_wire(
    uint8_t *dst, size_t capacity, const GroupTaskArgs &plan, size_t count, const GroupTaskArgs::Contexts &contexts,
    uint64_t generation, const GroupWireBindings *bindings
) {
    if (!dst || !count || count > INT32_MAX || plan.tensors.size() > INT32_MAX || plan.scalars.size() > INT32_MAX)
        throw std::invalid_argument("invalid Group template or member count");
    auto put = [&dst, &capacity](const auto *data, size_t n = 1) {
        if (n > capacity / sizeof(*data)) throw std::invalid_argument("Group template does not fit");
        capacity -= n * sizeof(*data);
        std::memcpy(dst, data, n * sizeof(*data));
        dst += n * sizeof(*data);
    };
    const auto members = static_cast<uint32_t>(count);
    const GroupTemplateHeader header{
        kGroupTemplateMagic, members, static_cast<uint32_t>(plan.tensors.size()),
        static_cast<uint32_t>(plan.scalars.size()), generation
    };
    put(&header);
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto &slot = plan.tensors[i];
        if (slot.sources.size() != (slot.per_rank ? count : 1))
            throw std::invalid_argument("GroupTaskArgs tensor slot has the wrong number of sources");
        validate_tensor_tag(slot.tag);
        const auto *addresses = bindings && !bindings->columns.at(i).empty() ? &bindings->columns[i] : nullptr;
        const size_t width = addresses ? addresses->size() : slot.sources.size();
        if (width != count && (slot.per_rank || width != 1)) throw std::invalid_argument("invalid Group binding width");
        const TensorColumn column{
            addresses ? 0 : slot.offset_bytes,
            addresses ? 0 : slot.rank_stride_bytes,
            static_cast<uint32_t>(width),
            slot.transfer ? static_cast<uint8_t>(*slot.transfer) : kDefaultTransfer,
            slot.tag,
            0
        };
        put(&column);
        if (!addresses) {
            put(slot.sources.data(), width);
            continue;
        }
        // Offsets in rebound columns are absolute. Apply the original slice
        // exactly once to any rank whose input still has a pending producer.
        for (size_t rank = 0; rank < width; ++rank) {
            Tensor value = slot.sources[slot.per_rank ? rank : 0];
            if (const auto &address = (*addresses)[rank]) {
                value.buffer = address->buffer;
                value.byte_offset = address->byte_offset;
            } else if (slot.offset_bytes || slot.rank_stride_bytes) {
                value = slot.view(rank, count);
            }
            put(&value);
        }
    }
    for (const auto &slot : plan.scalars) {
        if (const auto *value = std::get_if<uint64_t>(&slot)) {
            const uint32_t width = 1;
            put(&width);
            put(value);
        } else {
            const auto *domain = std::get_if<GroupTaskArgs::DomainIndex>(&slot);
            const auto &values = domain ? contexts.at(domain->value) : std::get<std::vector<uint64_t>>(slot);
            if (values.size() != count) {
                throw std::invalid_argument("GroupTaskArgs scalar column length does not match worker count");
            }
            put(&members);
            put(values.data(), count);
        }
    }
}

TaskArgs read_group_member(const uint8_t *src, size_t size, size_t rank, size_t count, uint64_t generation) {
    if (!src || rank >= count) throw std::invalid_argument("invalid Group rank or template");
    const auto header = consume<GroupTemplateHeader>(src, size);
    if (header.generation != generation) throw std::invalid_argument("stale Group template generation");
    if (header.magic != kGroupTemplateMagic || header.members != count || header.tensors > INT32_MAX ||
        header.scalars > INT32_MAX || header.tensors > size / (sizeof(TensorColumn) + sizeof(Tensor)) ||
        header.scalars > size / (sizeof(uint32_t) + sizeof(uint64_t))) {
        throw std::invalid_argument("invalid Group template header");
    }
    auto index = [=](uint32_t width) -> size_t {
        if (width != 1 && width != count) throw std::invalid_argument("invalid Group column width");
        return width == 1 ? 0 : rank;
    };
    TaskArgs args;
    args.reserve(header.tensors, header.scalars);
    for (uint32_t i = 0; i < header.tensors; ++i) {
        const auto col = consume<TensorColumn>(src, size);
        if (col.reserved) {
            throw std::invalid_argument("invalid Group tensor column");
        }
        Tensor tensor = consume<Tensor>(src, size, col.width, index(col.width));
        std::optional<TensorTransfer> transfer;
        if (col.transfer != kDefaultTransfer) transfer = static_cast<TensorTransfer>(col.transfer);
        const auto request = apply_view(tensor, rank, col.offset_bytes, col.rank_stride_bytes, transfer);
        if (!access_permits(tensor.buffer, col.tag))
            throw std::invalid_argument("Group tensor access not granted by the buffer");
        args.add_tensor(tensor, col.tag, request);
    }
    for (uint32_t i = 0; i < header.scalars; ++i) {
        const auto width = consume<uint32_t>(src, size);
        args.add_scalar(consume<uint64_t>(src, size, width, index(width)));
    }
    if (size) throw std::invalid_argument("trailing data in Group template");
    return args;
}
