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

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/host/graph_recording.h"

struct ChipTaskSlotState;

inline constexpr size_t MAX_RECORDED_GRAPHS_PER_RUN = 16;

// The host block a run builds its Graph objects into. An object is
// [prefix][image]: the upload owner declares how much room it fills ahead of
// every image and the alignment every object base carries, so a recorder writes
// only the image and never needs to know what the prefix holds. Objects are
// packed from the base by a bump cursor and padded to `object_align`. The
// platform retains the block across binds, so a run whose Graphs fit
// `capacity` acquires no host memory for them at all.
struct GraphImageArena {
    std::byte *base{nullptr};
    size_t capacity{0};
    size_t object_prefix_bytes{0};
    size_t object_align{1};
};

// A Graph the arena had no room for. It carries its own image and the
// upload copies it into the object it assigns, which is what makes a bind
// correct — never merely slower — when it outgrows the retained capacity.
inline constexpr size_t GRAPH_NO_OBJECT_OFFSET = static_cast<size_t>(-1);

struct GraphHostUpload {
    ChipTaskSlotState *outer_slot;
    uint64_t graph_key;
    std::optional<simpler::hbg::GraphCalendarHint> calendar_hint;
};

// The run's distinct Graph images (already deduplicated by the host-side
// Graph cache), for upload as shared device objects ahead of submissions.
// `object_offset` locates the object in the arena rather than naming its address,
// so the arena may be reallocated — preserving its content — between publication
// and upload. It is GRAPH_NO_OBJECT_OFFSET exactly when `spill` is set, which is
// then the image the upload must copy into an object of its own choosing.
struct GraphHostImage {
    uint64_t graph_key;
    size_t object_offset;
    const std::byte *spill;
    size_t bytes;
};

struct GraphPendingUpload {
    ChipTaskSlotState *outer_slot{nullptr};
    uint64_t graph_key{0};
    bool deferred_heap{false};
    std::optional<simpler::hbg::GraphCalendarHint> calendar_hint;
};

enum class GraphRecordingStatus : uint8_t { RECORDING = 0, READY = 1, FAILED = 2 };

// One Graph being recorded. Entries are keyed by Graph key and held by
// unique_ptr, so a rehash of the owning map never moves one: the recording
// thread is handed this address at graph_begin and dereferences it without
// taking recording_mutex.
//
// Pool workers own their recording scratch. A caller without worker scratch
// borrows from the graph's cache; this entry owns that scratch until retirement
// returns it to the cache. The boundary, submit identity and status live here.
struct GraphInflightRecording {
    std::unique_ptr<GraphRecording> fallback_scratch;
    uint64_t graph_key{0};
    GraphBoundary boundary;
    // Atomic because graph_prepare reads it on the recording thread without
    // taking recording_mutex, by design: acquiring the mutex there lets a
    // main-thread burst of same-key submissions starve the thread before it can
    // bind its private recording state. Every other access holds the mutex.
    std::atomic<GraphRecordingStatus> recording_status{GraphRecordingStatus::RECORDING};
    // The first outer Graph shell's submit position, fixed before the recorder starts.
    uint32_t submit_idx{0};

    GraphRecordingStatus status() const { return recording_status.load(std::memory_order_acquire); }
    void set_status(GraphRecordingStatus next) { recording_status.store(next, std::memory_order_release); }
};

// One published Graph image. It lives in the run's arena at `object_offset`
// — an offset, not an address, so the arena can be reallocated between
// publication and upload — unless the arena had no room, in which case `spill`
// holds the image and `object_offset` is GRAPH_NO_OBJECT_OFFSET.
struct GraphCacheRecord {
    simpler::hbg::CalendarContract calendar;
    uint64_t invocation_storage_bytes{0};
    size_t object_offset{GRAPH_NO_OBJECT_OFFSET};
    size_t bytes{0};
    std::vector<std::byte> spill;
    // The boundary this Graph was recorded against, reduced to what a later
    // invocation is checked against. Never reaches the device: materialize takes the
    // boundary from the outer task's own payload, which carries that invocation's
    // arguments.
    //
    // Each half holds one entry per parameter of its kind, sized to the boundary rather
    // than to the cap. The match path walks the whole of it on every same-key submission,
    // so its size is a per-submission cost: a boundary of N tensor parameters is N
    // contiguous cache lines.
    GraphBoundaryMatchInfo boundary_match_info;
};

struct GraphHostState {
    bool separate_execution_storage{false};
    // Whether recorded Graph internal heap compaction preserves early-dispatch overlap margins.
    bool heap_respect_early_dispatch{true};
    bool (*execution_storage_bytes)(const Graph &, uint64_t *) = [](const Graph &recorded_graph, uint64_t *bytes) {
        *bytes = recorded_graph.execution_storage_bytes;
        return *bytes != 0;
    };

    // Synchronous callers lease independent scratch; retired entries return it here.
    std::array<std::unique_ptr<GraphRecording>, MAX_RECORDED_GRAPHS_PER_RUN> fallback_scratch_cache;
    explicit GraphHostState(const GraphImageArena &arena) :
        arena(arena) {}

    // Graphs are keyed by graph_key in this run's cache. Separate runs own
    // independent caches, so orchestration callable identity is not part of the key.
    std::unordered_map<uint64_t, GraphCacheRecord> graphs;
    // Recordings in flight, at most one per Graph key. Several record at once,
    // each on its own thread; graph_commit drains and finalizes all of them.
    std::unordered_map<uint64_t, std::unique_ptr<GraphInflightRecording>> inflight;
    std::vector<GraphPendingUpload> pending_uploads;
    std::mutex recording_mutex;
    std::condition_variable recording_cv;
    // Mirrors inflight.size() so orchestration completion answers the common
    // "nothing is recording" case without taking recording_mutex.
    std::atomic<size_t> inflight_count{0};
    // Fixed for the run: recorder threads hold addresses inside it, so it must
    // not move while any of them is filling an image.
    GraphImageArena arena;
    std::atomic<size_t> arena_cursor{0};

    // Claim room for one object of `image_bytes`, padded so the next object
    // starts aligned too. Returns the object offset, or nullopt when the run has
    // outgrown the retained arena — the caller then builds into its own buffer.
    // Several recording threads reserve at once and a losing exchange retries
    // rather than advancing the cursor past the capacity, so an object that does
    // not fit costs the run its own slot and no one else's.
    std::optional<size_t> reserve_object(size_t image_bytes) {
        if (arena.base == nullptr || arena.object_align == 0) return std::nullopt;
        if (image_bytes > SIZE_MAX - arena.object_prefix_bytes) return std::nullopt;
        const size_t object_bytes = arena.object_prefix_bytes + image_bytes;
        if (object_bytes > SIZE_MAX - (arena.object_align - 1)) return std::nullopt;
        const size_t claimed = (object_bytes + arena.object_align - 1) & ~(arena.object_align - 1);
        size_t offset = arena_cursor.load(std::memory_order_relaxed);
        while (true) {
            if (claimed > arena.capacity - offset) return std::nullopt;
            if (arena_cursor.compare_exchange_weak(
                    offset, offset + claimed, std::memory_order_acq_rel, std::memory_order_relaxed
                )) {
                return offset;
            }
        }
    }

    // Where an object's image starts, for a record the arena holds.
    std::byte *image_at(size_t object_offset) const { return arena.base + object_offset + arena.object_prefix_bytes; }

    // Distinct admitted keys, including unpublished recordings. Published
    // entries remain in inflight until graph_commit drains their owners.
    size_t claimed_graph_count() const {
        size_t claimed = graphs.size();
        for (const auto &entry : inflight) {
            if (graphs.find(entry.first) == graphs.end()) ++claimed;
        }
        return claimed;
    }
    bool any_recording() const {
        for (const auto &entry : inflight) {
            if (entry.second->status() == GraphRecordingStatus::RECORDING) return true;
        }
        return false;
    }
};

struct GraphHostStateDeleter {
    void operator()(GraphHostState *state) const noexcept;
};

using GraphHostStatePtr = std::unique_ptr<GraphHostState, GraphHostStateDeleter>;

GraphHostStatePtr make_graph_host_state(const GraphImageArena &arena);

// Where a published record's image is: in the arena at its object offset, or in
// the buffer it spilled to.
const Graph *graph_from_cache_record(const GraphHostState &state, const GraphCacheRecord &record);

size_t graph_host_upload_count(const GraphHostState &state);
// Arena bytes this run has claimed: the prefix its objects occupy, and so the
// length of the region an upload must ship for the objects built in place.
size_t graph_host_arena_used(const GraphHostState &state);
std::optional<GraphHostUpload> graph_host_upload(GraphHostState &state, size_t index);
std::vector<GraphHostImage> graph_host_images(GraphHostState &state);
