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

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#include "../task_interface/buffer.h"

// Local membership tables compare complete identities, including the generation.
// Process the owner nonce as a single word and ignore identity padding.
struct BufferIdentityHash {
    size_t operator()(const CanonicalIdentity &id) const noexcept {
        uint64_t owner;
        static_assert(sizeof(owner) == OWNER_INSTANCE_ID_BYTES);
        std::memcpy(&owner, id.owner_instance_id, sizeof(owner));
        const uint64_t mixed =
            owner ^ (id.buffer_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t{id.generation} * 0xc6a4a7935bd1e995ULL);
        return mixed ^ (mixed >> 32);
    }
};

// Group and Run ledgers only grow until they are cleared together. Keep the
// full identities contiguous, with one-based indices so zero means unoccupied.
// A hash match never authorizes a different generation or owner.
template <typename Value>
class BufferIndex {
public:
    bool empty() const { return entries_.empty(); }
    size_t size() const { return entries_.size(); }
    auto begin() const { return entries_.begin(); }
    auto end() const { return entries_.end(); }

    void clear() {
        entries_.clear();
        std::fill(slots_.begin(), slots_.end(), 0);
    }

    void reserve(size_t count) {
        if (count <= slots_.size() / 2) return;
        entries_.reserve(count);
        size_t capacity = 8;
        while (capacity / 2 < count)
            capacity *= 2;
        slots_.assign(capacity, 0);
        for (size_t i = 0; i < entries_.size(); ++i)
            slots_[position(entries_[i].first)] = i + 1;
    }

    const Value *find(const CanonicalIdentity &id) const {
        if (entries_.empty()) return nullptr;
        const size_t index = slots_[position(id)];
        return index ? &entries_[index - 1].second : nullptr;
    }

    std::pair<Value *, bool> insert(const CanonicalIdentity &id, const Value &value = {}) {
        if (entries_.size() >= slots_.size() / 2) reserve(entries_.size() + 1);
        size_t &index = slots_[position(id)];
        if (index) return {&entries_[index - 1].second, false};
        entries_.emplace_back(id, value);
        index = entries_.size();
        return {&entries_.back().second, true};
    }

private:
    size_t position(const CanonicalIdentity &id) const {
        const size_t mask = slots_.size() - 1;
        size_t pos = BufferIdentityHash{}(id)&mask;
        while (slots_[pos] && entries_[slots_[pos] - 1].first != id)
            pos = (pos + 1) & mask;
        return pos;
    }

    std::vector<std::pair<CanonicalIdentity, Value>> entries_;
    std::vector<size_t> slots_;
};
