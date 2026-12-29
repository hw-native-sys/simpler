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

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "task_args_wire.h"

// The submission template owns its sources. The shared representation contains only values.
struct GroupTaskArgs {
    struct TensorSlot {
        std::pmr::vector<Tensor> sources;
        // A one-element sequence is still rank-indexed and requires a group of one.
        bool per_rank;
        TensorArgType tag;
        std::optional<TensorTransfer> transfer;
        int64_t offset_bytes;
        int64_t rank_stride_bytes;
        std::pmr::string name;
        bool no_dep{false};

        Tensor view(size_t rank, size_t count, TensorTransfer *request = nullptr) const;
    };

    struct DomainIndex {
        size_t value;
    };
    // A single wire slot per member: broadcast bits, bits in worker order, or a live context.
    using ScalarSlot = std::variant<uint64_t, std::vector<uint64_t>, DomainIndex>;
    using Contexts = std::vector<std::vector<uint64_t>>;  // [domain][logical rank]

    std::vector<TensorSlot> tensors;
    std::vector<ScalarSlot> scalars;
    TaskArgs dependencies;

    Tensor checked_tensor(size_t index, size_t rank, int32_t worker, size_t count, TensorTransfer *request) const;
    TaskArgs resolve(size_t rank, const std::vector<int32_t> &workers, const Contexts &contexts) const;
};

// Writers serialize edits. A live snapshot keeps its plan and arena across later edits.
struct GroupTaskArgsEditor {
    // The arena outlives all columns, including those held by native snapshots.
    struct Storage {
        Storage() = default;
        Storage(const Storage &other);
        std::pmr::monotonic_buffer_resource arena;
        GroupTaskArgs plan;
    };
    std::shared_ptr<Storage> storage = std::make_shared<Storage>();

    const GroupTaskArgs &plan() const { return storage->plan; }
    std::shared_ptr<const GroupTaskArgs> snapshot() const { return {storage, &storage->plan}; }

    GroupTaskArgs &edit() {
        if (!storage.unique()) storage = std::make_shared<Storage>(*storage);
        return storage->plan;
    }

    template <class Fill>
    void add_tensor(
        bool per_rank, TensorArgType tag, std::optional<TensorTransfer> transfer, int64_t offset_bytes,
        int64_t rank_stride_bytes, std::string_view name, bool no_dep, Fill fill
    ) {
        if (!plan().scalars.empty()) throw std::logic_error("GroupTaskArgs: cannot add tensor after scalar");
        auto &args = edit();
        auto *arena = &storage->arena;
        GroupTaskArgs::TensorSlot slot{
            std::pmr::vector<Tensor>(arena), per_rank, tag, transfer, offset_bytes, rank_stride_bytes,
            std::pmr::string(name, arena),   no_dep
        };
        fill(slot.sources);
        args.tensors.push_back(std::move(slot));
    }
};

// Submission-local addresses for snapshotted Host inputs. Empty columns use
// the original template directly. A missing rank still reads its producer's view.
struct GroupWireBindings {
    struct Address {
        BufferDescriptor buffer;
        uint64_t byte_offset;
    };
    using Column = std::vector<std::optional<Address>>;
    std::vector<Column> columns;
};

// All workers share one column image. The reader takes the exact image size and
// the logical rank in submission order, independently of the physical worker ID.
size_t group_wire_size(
    const GroupTaskArgs &plan, size_t count, size_t *descriptors = nullptr, const GroupWireBindings *bindings = nullptr
);
void write_group_wire(
    uint8_t *dst, size_t capacity, const GroupTaskArgs &plan, size_t count, const GroupTaskArgs::Contexts &contexts,
    uint64_t generation, const GroupWireBindings *bindings = nullptr
);
TaskArgs read_group_member(const uint8_t *src, size_t size, size_t rank, size_t count, uint64_t generation);

// One lazy pool per L3 parent orchestrator. Helpers only read native snapshots.
// All helpers finish the current generation before the caller can release its storage.
class GroupArgsExpander {
public:
    ~GroupArgsExpander();

    std::vector<TaskArgs>
    expand(const GroupTaskArgs &plan, const std::vector<int32_t> &workers, const GroupTaskArgs::Contexts &contexts);

private:
    struct Group;
    void run(uint64_t generation);

    std::mutex submission_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::vector<std::thread> helpers_;
    uint64_t generation_{0};
    size_t pending_{0};
    Group *group_{nullptr};
    bool stopping_{false};
};
