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

/**
 * TensorMap — (RunId, TensorKey) → the live producers of a backing's byte ranges.
 *
 * A TensorKey names a whole backing: the canonical identity of a local buffer, scoped by the
 * owning NEXT_LEVEL worker id for device memory (identical device addresses recur across
 * children), or the exported (owner, buffer_id, generation, offset) of a remote one. Two views
 * of one backing therefore land on one key by construction, and the key alone cannot tell a
 * pair that conflicts from a pair that does not.
 *
 * `TensorFootprint` is what tells them apart. Each key holds every producer whose written view is
 * still the last word on some byte of the backing, so `x[0]` and `x[1]` coexist under one key and
 * neither resolves as the other's producer. This mirrors the L2 ChipTensorMap, which hashes by
 * base address only and walks the chain running the same overlap cascade — a bounding-range
 * reject, then a per-dimension hyper-rectangle test that separates two column blocks whose
 * bounding boxes interleave.
 *
 * Conservative in one direction only: a pair the cascade cannot model exactly counts as
 * overlapping, and a producer a later write only partly covers stays live. So an extra edge is
 * possible where the truth is subtler, and a real dependency is never dropped.
 *
 * Host writes with no_dep stay visible only to snapshot readiness checks until retirement.
 * They never supply an automatic dependency or supersede another producer.
 *
 * Unlike the L2 ChipTensorMap, this implementation:
 *   - Uses std::unordered_map (no ring buffer entry pool)
 *   - The builder applies retirements before reading or publishing producers.
 *     A later write to the same backing keeps its own entries.
 */

#pragma once

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "types.h"

class TensorMap {
public:
    // Append every live producer under `key` whose written view overlaps `view`. Views that do
    // not intersect are the disjoint slices of one backing, and are not dependencies.
    // `out` is appended to, not cleared: one task accumulates producers across all its args.
    void lookup_overlapping(RunId run_id, TensorKey key, const TensorFootprint &view, std::vector<TaskSlot> &out) const;

    // A snapshot reads every byte in its copy range. Manually ordered writers
    // also delay that read, even though they never create an automatic edge.
    void lookup_host_writes(
        RunId run_id, const CanonicalIdentity &id, TensorByteRange bytes, std::vector<TaskSlot> &out
    ) const;

    // Register `producer` as the writer of `view` under `key`. Entries this write covers whole
    // are superseded and dropped; one that reaches outside it stays, because it is still the
    // last writer of the bytes this write does not reach.
    void insert(RunId run_id, TensorKey key, const TensorFootprint &view, TaskSlot producer);

    struct Access {
        TensorKey key;
        TensorFootprint view;
        bool no_dep{false};
    };
    struct Accesses {
        std::vector<Access> reads;
        std::vector<Access> writes;

        void
        add(const TensorKey &key, const TensorFootprint &view, TensorArgType tag, bool read = true,
            bool no_dep = false) {
            if (no_dep) {
                if (key.address_kind == TensorAddressKind::LOCAL_HOST && tag_writes(tag))
                    writes.push_back({key, view, true});
                return;
            }
            if (read && (tag == TensorArgType::INPUT || tag == TensorArgType::INOUT)) reads.push_back({key, view});
            if (tag_writes(tag)) writes.push_back({key, view});
        }
    };

    // All members read the previous writers before any member publishes an output.
    // Journal each key before its potentially throwing insertion. A retirement arriving
    // during these callbacks applies to the next task's snapshot.
    template <typename RecordProducer, typename JournalOutput>
    void resolve_task(RunId run_id, TaskSlot slot, const Accesses &args, RecordProducer record, JournalOutput journal) {
        if (args.reads.empty() && args.writes.empty() && !pending_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        drain_retirements();
        std::vector<TaskSlot> overlapping;
        if (writers_.find(run_id) != writers_.end()) {
            for (const auto &read : args.reads) {
                overlapping.clear();
                lookup_locked(run_id, read.key, read.view, overlapping);
                for (TaskSlot producer : overlapping)
                    record(producer, read.key.address_kind);
            }
        }
        for (const auto &[key, view, no_dep] : args.writes) {
            journal(key);
            insert_locked(run_id, key, view, slot, no_dep);
        }
    }

    // Failed writers stay visible to new submissions even after consumption.
    void retire_outputs(RunId run_id, TaskSlot owner, std::vector<TensorKey> &&keys);

    // Number of (key, view) producer entries currently tracked. A key holding two disjoint
    // live writers counts twice.
    int32_t size() const;
    bool empty() const;
    bool empty(RunId run_id) const;

private:
    void
    lookup_locked(RunId run_id, const TensorKey &key, const TensorFootprint &view, std::vector<TaskSlot> &out) const;
    void insert_locked(RunId run_id, const TensorKey &key, const TensorFootprint &view, TaskSlot producer, bool no_dep);
    void drain_retirements() const;
    void erase_owned(RunId run_id, TaskSlot owner, const std::vector<TensorKey> &keys) const;

    struct Entry {
        TensorFootprint view{};
        TaskSlot producer{INVALID_SLOT};
        bool no_dep{false};
    };

    struct Retirement {
        RunId run_id;
        TaskSlot owner;
        std::vector<TensorKey> keys;
    };

    // Only transferring the journal takes the inbox lock. Both vectors retain capacity
    // across batches. The builder also serializes with the allocation-failure fallback.
    mutable std::mutex inbox_mu_;
    mutable std::atomic<bool> pending_{false};
    mutable std::vector<Retirement> inbox_;
    mutable std::mutex mu_;
    mutable std::vector<Retirement> batch_;
    using Writers = std::unordered_map<TensorKey, std::vector<Entry>, TensorKeyHash>;
    mutable std::unordered_map<RunId, Writers> writers_;
};
