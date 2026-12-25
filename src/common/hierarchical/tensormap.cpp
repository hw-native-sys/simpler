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

#include "tensormap.h"

#include <new>

void TensorMap::lookup_overlapping(
    RunId run_id, TensorKey key, const TensorFootprint &view, std::vector<TaskSlot> &out
) const {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    lookup_locked(run_id, key, view, out);
}

void TensorMap::lookup_locked(
    RunId run_id, const TensorKey &key, const TensorFootprint &view, std::vector<TaskSlot> &out
) const {
    auto run = writers_.find(run_id);
    if (run == writers_.end()) return;
    auto it = run->second.find(key);
    if (it == run->second.end()) return;
    for (const Entry &entry : it->second) {
        if (!entry.no_dep && tensor_overlap(view, entry.view) != TensorOverlap::NONE) out.push_back(entry.producer);
    }
}

void TensorMap::lookup_host_writes(
    RunId run_id, const CanonicalIdentity &id, TensorByteRange bytes, std::vector<TaskSlot> &out
) const {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    auto run = writers_.find(run_id);
    if (run == writers_.end()) return;
    auto it = run->second.find(TensorKey::local_host(id));
    if (it == run->second.end()) return;
    for (const Entry &entry : it->second) {
        if (bytes.overlaps(entry.view.range())) out.push_back(entry.producer);
    }
}

void TensorMap::insert(RunId run_id, TensorKey key, const TensorFootprint &view, TaskSlot producer) {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    insert_locked(run_id, key, view, producer, false);
}

void TensorMap::insert_locked(
    RunId run_id, const TensorKey &key, const TensorFootprint &view, TaskSlot producer, bool no_dep
) {
    std::vector<Entry> &entries = writers_[run_id][key];
    // A manually ordered write neither replaces nor is replaced by a DAG producer.
    if (no_dep) {
        entries.push_back(Entry{view, producer, true});
        return;
    }
    // A write leaves an earlier producer standing only for the bytes it does not reach, so an
    // entry it covers whole is dead and one it only reaches into is not. Dropping the latter too
    // would lose the dependency a consumer of those outside bytes must still take.
    size_t kept = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].no_dep && tensor_overlap(view, entries[i].view) == TensorOverlap::COVERED) continue;
        entries[kept++] = entries[i];
    }
    entries.resize(kept);
    entries.push_back(Entry{view, producer});
}

void TensorMap::retire_outputs(RunId run_id, TaskSlot owner, std::vector<TensorKey> &&keys) {
    if (keys.empty()) return;
    try {
        std::lock_guard<std::mutex> lk(inbox_mu_);
        auto &entry = inbox_.emplace_back();
        entry.run_id = run_id;
        entry.owner = owner;
        entry.keys.swap(keys);
        if (inbox_.size() == 1) pending_.store(true, std::memory_order_release);
    } catch (const std::bad_alloc &) {
        // The journal is intact if inbox growth fails. Erasing in place allocates
        // nothing and never holds the inbox lock while waiting for the builder.
        std::lock_guard<std::mutex> lk(mu_);
        erase_owned(run_id, owner, keys);
    }
}

void TensorMap::drain_retirements() const {
    if (!pending_.load(std::memory_order_acquire)) return;
    {
        std::lock_guard<std::mutex> lk(inbox_mu_);
        batch_.swap(inbox_);
        pending_.store(false, std::memory_order_release);
    }
    for (const auto &entry : batch_)
        erase_owned(entry.run_id, entry.owner, entry.keys);
    batch_.clear();
}

void TensorMap::erase_owned(RunId run_id, TaskSlot owner, const std::vector<TensorKey> &keys) const {
    auto run = writers_.find(run_id);
    if (run == writers_.end()) return;
    auto &writers = run->second;
    for (const auto &key : keys) {
        auto it = writers.find(key);
        if (it == writers.end()) continue;
        std::vector<Entry> &entries = it->second;
        size_t kept = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].producer == owner) continue;
            entries[kept++] = entries[i];
        }
        entries.resize(kept);
        if (entries.empty()) writers.erase(it);
    }
    if (writers.empty()) writers_.erase(run);
}

bool TensorMap::empty() const {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    return writers_.empty();
}

bool TensorMap::empty(RunId run_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    return writers_.find(run_id) == writers_.end();
}

int32_t TensorMap::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    drain_retirements();
    size_t total = 0;
    for (const auto &run : writers_) {
        for (const auto &bucket : run.second)
            total += bucket.second.size();
    }
    return static_cast<int32_t>(total);
}
