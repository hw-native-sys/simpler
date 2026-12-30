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

#include "ring.h"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include <chrono>
#include <stdexcept>

Ring::~Ring() { release_heaps(); }

void Ring::release_heaps() {
    for (HeapRing &r : rings_) {
        if (r.mapped && r.base) {
            munmap(r.base, r.size);
            r.base = nullptr;
            r.mapped = false;
        }
        if (r.fd >= 0) {
            close(r.fd);
            r.fd = -1;
        }
    }
}

void Ring::init(uint64_t heap_bytes, uint32_t timeout_ms) { init_shared(heap_bytes, {}, timeout_ms); }

void Ring::init_shared(uint64_t heap_bytes, const std::vector<int> &fds, uint32_t timeout_ms) {
    if (!fds.empty() && fds.size() != MAX_RING_DEPTH) {
        throw std::invalid_argument("Ring: one backing fd is required per heap ring");
    }
    size_t fd_index = 0;
    for (const HeapRing &r : rings_) {
        if (r.mapped) {
            throw std::logic_error("Ring::init called twice");
        }
    }

    timeout_ms_ = timeout_ms == 0 ? ALLOC_TIMEOUT_MS : timeout_ms;

    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        next_task_id_ = 0;
        live_slot_only_ = 0;
        slot_states_.clear();
    }
    shutdown_.store(false, std::memory_order_relaxed);

    for (HeapRing &r : rings_) {
        r.top = 0;
        r.tail = 0;
        r.last_alive = 0;
        r.positions.clear();

        if (heap_bytes > 0) {
            void *base = MAP_FAILED;
            if (fds.empty()) {
                base = mmap(nullptr, heap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
            } else {
                r.fd = fcntl(fds[fd_index], F_DUPFD_CLOEXEC, 3);
                struct stat info{};
                if (r.fd < 0 || fstat(r.fd, &info) != 0 || info.st_size < 0 ||
                    static_cast<uint64_t>(info.st_size) < heap_bytes) {
                    release_heaps();
                    throw std::invalid_argument("Ring: shared backing does not cover the heap");
                }
                base = mmap(nullptr, heap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.fd, 0);
            }
            if (base == MAP_FAILED) {
                release_heaps();
                throw std::runtime_error("Ring: per-ring heap mmap failed");
            }
            r.base = base;
            r.size = heap_bytes;
            r.mapped = true;
        } else {
            r.base = nullptr;
            r.size = 0;
        }
        ++fd_index;
    }
}

std::vector<int> Ring::shared_fds() const {
    std::vector<int> result;
    for (const auto &ring : rings_) {
        if (ring.fd >= 0) result.push_back(ring.fd);
    }
    return result;
}

bool Ring::owns_heap(const BufferDescriptor &descriptor) const {
    if (descriptor.backend_kind != static_cast<uint8_t>(BackendKind::FORK_SHM))
        return find_local_heap(descriptor) != nullptr;
    uint64_t address;
    if (descriptor.body_len != sizeof(address)) return false;
    std::memcpy(&address, descriptor.body, sizeof(address));
    for (const auto &ring : rings_) {
        const uint64_t base = reinterpret_cast<uint64_t>(ring.base);
        if (!ring.mapped || address < base) continue;
        const auto offset = address - base;
        if (offset <= ring.size && descriptor.nbytes <= ring.size - offset) return true;
    }
    return false;
}

uint8_t *Ring::resolve_local_heap(const BufferDescriptor &descriptor) const {
    if (auto *address = find_local_heap(descriptor)) return address;
    throw std::invalid_argument("MPI Host staging requires a live parent-owned heap");
}

uint8_t *Ring::find_local_heap(const BufferDescriptor &descriptor) const {
    uint32_t pid = 0;
    uint32_t fd = 0;
    uint64_t offset = 0;
    if (descriptor.backend_kind != static_cast<uint8_t>(BackendKind::SHARED_FD_SLICE) ||
        descriptor.body_len != sizeof(pid) + sizeof(fd) + sizeof(offset)) {
        return nullptr;
    }
    std::memcpy(&pid, descriptor.body, sizeof(pid));
    std::memcpy(&fd, descriptor.body + sizeof(pid), sizeof(fd));
    std::memcpy(&offset, descriptor.body + sizeof(pid) + sizeof(fd), sizeof(offset));
    for (const auto &ring : rings_) {
        if (pid == static_cast<uint32_t>(getpid()) && ring.mapped && ring.fd >= 0 &&
            static_cast<uint32_t>(ring.fd) == fd && offset <= ring.size && descriptor.nbytes <= ring.size - offset) {
            return reinterpret_cast<uint8_t *>(ring.base) + offset;
        }
    }
    return nullptr;
}

BufferDescriptor Ring::shared_descriptor(uint64_t address, uint64_t nbytes, const CanonicalIdentity &identity) const {
    for (const auto &ring : rings_) {
        const uint64_t base = reinterpret_cast<uint64_t>(ring.base);
        if (!ring.mapped || address < base) continue;
        const uint64_t offset = address - base;
        if (offset > ring.size || nbytes > ring.size - offset) continue;
        BufferDescriptor descriptor{};
        descriptor.magic = BUFFER_DESCRIPTOR_MAGIC;
        descriptor.address_space = static_cast<uint8_t>(AddressSpace::HOST);
        descriptor.access = static_cast<uint8_t>(AccessMode::READWRITE);
        descriptor.identity = identity;
        descriptor.nbytes = nbytes;
        if (ring.fd < 0) {
            descriptor.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM);
            descriptor.body_len = sizeof(address);
            std::memcpy(descriptor.body, &address, sizeof(address));
            validate_buffer_descriptor(descriptor);
            return descriptor;
        }
        descriptor.backend_kind = static_cast<uint8_t>(BackendKind::SHARED_FD_SLICE);
        descriptor.body_len = 16;
        const uint32_t pid = static_cast<uint32_t>(getpid());
        const uint32_t fd = static_cast<uint32_t>(ring.fd);
        std::memcpy(descriptor.body, &pid, sizeof(pid));
        std::memcpy(descriptor.body + 4, &fd, sizeof(fd));
        std::memcpy(descriptor.body + 8, &offset, sizeof(offset));
        validate_buffer_descriptor(descriptor);
        return descriptor;
    }
    throw std::invalid_argument("Ring: buffer is outside the owned heaps");
}

// ---------------------------------------------------------------------------
// alloc — picks a ring by scope depth, reserves slot + heap slab
// ---------------------------------------------------------------------------

AllocResult Ring::alloc(uint64_t bytes, int32_t scope_depth) {
    int32_t ring_idx = ring_idx_for_scope(scope_depth);
    HeapRing &ring = rings_[static_cast<size_t>(ring_idx)];

    if (bytes > 0 && ring.size == 0) {
        throw std::runtime_error("Ring: heap disabled (heap_bytes=0) but alloc(bytes>0) requested");
    }
    if (bytes > UINT64_MAX - (HEAP_ALIGN - 1)) {
        throw std::runtime_error("Ring: requested allocation exceeds per-ring heap size");
    }
    uint64_t aligned = bytes > 0 ? align_up(bytes, HEAP_ALIGN) : 0;
    if (aligned < bytes || aligned > ring.size) {
        throw std::runtime_error("Ring: requested allocation exceeds per-ring heap size");
    }

    // --- Phase 1: wait for heap space + reserve in-ring bookkeeping ---
    // Holds only the target ring's mu. Back-pressure on ring A cannot block
    // alloc calls targeting a different ring, and it cannot block readers of
    // `slots_mu_` (`slot_state`, `next_task_id`, or `release` on a slot that
    // already exists in another ring).
    void *heap_ptr = nullptr;
    uint64_t heap_end = 0;
    int32_t ring_slot_idx = kSlotOnly;
    {
        std::unique_lock<std::mutex> rlk(ring.mu);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);

        while (true) {
            if (shutdown_.load(std::memory_order_acquire)) {
                return AllocResult{INVALID_SLOT, nullptr, 0, ring_idx};
            }
            if (aligned == 0) {
                heap_ptr = nullptr;
                heap_end = ring.top;
                break;
            }
            // With no outstanding positions, a previous end offset must not
            // fragment the slab or prevent the next full-size reservation.
            if (ring.positions.empty()) ring.top = ring.tail = 0;
            if (find_ring_space_locked(ring, aligned, heap_ptr, heap_end)) {
                break;
            }
            // Heap full on THIS ring. Wait for a release on this ring (other
            // rings stay usable) or a shutdown.
            if (ring.cv.wait_until(rlk, deadline) == std::cv_status::timeout) {
                if (shutdown_.load(std::memory_order_acquire)) {
                    return AllocResult{INVALID_SLOT, nullptr, 0, ring_idx};
                }
                throw std::runtime_error(
                    "Ring: per-ring heap exhausted (timed out waiting). "
                    "Increase heap_ring_size on Worker."
                );
            }
        }

        // Capture the in-ring FIFO position BEFORE releasing ring.mu so
        // concurrent allocs on the same ring get strictly ordered positions.
        if (aligned != 0) {
            ring_slot_idx = ring.last_alive + static_cast<int32_t>(ring.positions.size());
            // Publish the bump only once the FIFO owns the reservation.
            ring.positions.push_back({heap_end, false});
            ring.top = heap_end;
        }
    }

    // --- Phase 2: assign a global task id and park the slot state ---
    // Holds only `slots_mu_`. Deliberately separate from Phase 1 so we never
    // nest `ring.mu` inside `slots_mu_` or vice versa (see `reset_to_empty`,
    // which nests them the other way).
    int32_t task_id;
    try {
        std::lock_guard<std::mutex> slk(slots_mu_);
        task_id = next_task_id_;
        auto *s = &slot_states_.try_emplace(task_id).first->second;
        ++next_task_id_;
        s->ring_idx = ring_idx;
        s->ring_slot_idx = ring_slot_idx;
        if (ring_slot_idx == kSlotOnly) ++live_slot_only_;
    } catch (...) {
        // A concurrent reservation can already follow this one.
        if (ring_slot_idx != kSlotOnly) release_position(ring, ring_slot_idx);
        throw;
    }
    return AllocResult{task_id, heap_ptr, heap_end, ring_idx};
}

// ---------------------------------------------------------------------------
// release — mark consumed in the slot's own ring and FIFO-advance that ring
// ---------------------------------------------------------------------------

void Ring::release(TaskSlot slot) {
    int32_t ring_idx = 0;
    int32_t ring_slot_idx = 0;
    {
        std::lock_guard<std::mutex> slk(slots_mu_);
        auto it = slot_states_.find(slot);
        if (it == slot_states_.end()) return;
        ring_idx = it->second.ring_idx;
        ring_slot_idx = it->second.ring_slot_idx;
        if (ring_slot_idx == kReleasedSlotOnly) return;
        if (ring_slot_idx == kSlotOnly) {
            it->second.ring_slot_idx = kReleasedSlotOnly;
            --live_slot_only_;
            return;
        }
    }

    release_position(rings_[static_cast<size_t>(ring_idx)], ring_slot_idx);
}

void Ring::release_position(HeapRing &ring, int32_t ring_slot_idx) {
    {
        std::lock_guard<std::mutex> rlk(ring.mu);
        const auto offset = static_cast<size_t>(ring_slot_idx - ring.last_alive);
        if (offset >= ring.positions.size() || ring.positions[offset].released) return;
        ring.positions[offset].released = true;
        advance_last_alive_locked(ring);
    }
    ring.cv.notify_all();
}

// ---------------------------------------------------------------------------
// Slot table access
// ---------------------------------------------------------------------------

TaskSlotState *Ring::slot_state(TaskSlot slot) {
    std::lock_guard<std::mutex> slk(slots_mu_);
    auto it = slot_states_.find(slot);
    return it == slot_states_.end() ? nullptr : &it->second;
}

RunId Ring::slot_run_id(TaskSlot slot) const {
    std::lock_guard<std::mutex> slk(slots_mu_);
    auto it = slot_states_.find(slot);
    return it == slot_states_.end() ? INVALID_RUN_ID : it->second.run_id;
}

RunId Ring::end_task_member(TaskSlot slot, int32_t group_index) {
    std::lock_guard<std::mutex> slk(slots_mu_);
    auto it = slot_states_.find(slot);
    if (it == slot_states_.end() || !it->second.pending_ends) return INVALID_RUN_ID;
    auto &task = it->second;
    if (group_index < 0) {
        // Consumption covers skipped members that will never report END.
        task.pending_ends = 0;
    } else if (task.ended_members.empty()) {
        if (group_index != 0) return INVALID_RUN_ID;
        task.pending_ends = 0;
    } else {
        const auto index = static_cast<size_t>(group_index);
        if (index >= task.ended_members.size() || task.ended_members[index]) return INVALID_RUN_ID;
        task.ended_members[index] = 1;
        if (--task.pending_ends) return INVALID_RUN_ID;
    }
    return task.run_id;
}

void Ring::retire_consumed(TaskSlot slot) {
    std::lock_guard<std::mutex> slk(slots_mu_);
    slot_states_.erase(slot);
}

void Ring::retire_consumed(const RunState &run) {
    std::lock_guard<std::mutex> slk(slots_mu_);
    for (TaskSlot slot : run.task_slots) {
        // A quiescent reset can recycle the ID before a queued retirement.
        // The builder initializes run_id before the slot reaches CONSUMED.
        auto it = slot_states_.find(slot);
        if (it != slot_states_.end() && it->second.state.load(std::memory_order_acquire) == TaskState::CONSUMED &&
            it->second.run_id == run.id) {
            slot_states_.erase(it);
        }
    }
}

// ---------------------------------------------------------------------------
// reset_to_empty — rewind every ring and drop all slot state
// ---------------------------------------------------------------------------

void Ring::reset_to_empty() {
    std::lock_guard<std::mutex> slk(slots_mu_);

    if (live_slot_only_ != 0) {
        throw std::logic_error("Ring::reset_to_empty: slot-only tasks still live");
    }
    // Validate: every ring must be fully drained. Checking each ring under
    // its own mu_ is the cheapest way to stay race-free with in-flight
    // releases — we take the locks one at a time (no nesting between rings).
    for (HeapRing &r : rings_) {
        std::lock_guard<std::mutex> rlk(r.mu);
        if (!r.positions.empty()) {
            throw std::logic_error(
                "Ring::reset_to_empty: tasks still live on at least one ring. "
                "Did every registered run complete?"
            );
        }
    }

    next_task_id_ = 0;
    slot_states_.clear();

    // Re-take each ring's mu and rewind. Safe to do one at a time — no
    // in-flight caller should be touching the rings at this point
    // (active_count() == 0 was the drain precondition).
    for (HeapRing &r : rings_) {
        std::lock_guard<std::mutex> rlk(r.mu);
        r.top = 0;
        r.tail = 0;
        r.last_alive = 0;
        r.positions.clear();
    }
}

// ---------------------------------------------------------------------------
// Queries & shutdown
// ---------------------------------------------------------------------------

int32_t Ring::active_count() const {
    // Slot-only tasks are counted individually. Each outstanding slab
    // keeps its heap position until all earlier slabs have been released.
    int32_t count;
    {
        std::lock_guard<std::mutex> slk(slots_mu_);
        count = live_slot_only_;
    }
    for (const HeapRing &r : rings_) {
        std::lock_guard<std::mutex> rlk(r.mu);
        count += static_cast<int32_t>(r.positions.size());
    }
    return count;
}

int32_t Ring::next_task_id() const {
    std::lock_guard<std::mutex> slk(slots_mu_);
    return next_task_id_;
}

const Ring::HeapRing &Ring::ring_at(int32_t ring_idx) const {
    if (ring_idx < 0 || ring_idx >= MAX_RING_DEPTH) {
        throw std::out_of_range("Ring: ring_idx out of range");
    }
    return rings_[static_cast<size_t>(ring_idx)];
}

void *Ring::heap_base(int32_t ring_idx) const { return ring_at(ring_idx).base; }

uint64_t Ring::heap_size(int32_t ring_idx) const { return ring_at(ring_idx).size; }

uint64_t Ring::heap_top(int32_t ring_idx) const {
    const HeapRing &r = ring_at(ring_idx);
    std::lock_guard<std::mutex> rlk(r.mu);
    return r.top;
}

uint64_t Ring::heap_tail(int32_t ring_idx) const {
    const HeapRing &r = ring_at(ring_idx);
    std::lock_guard<std::mutex> rlk(r.mu);
    return r.tail;
}

void Ring::shutdown() {
    shutdown_.store(true, std::memory_order_release);
    for (HeapRing &r : rings_) {
        {
            std::lock_guard<std::mutex> rlk(r.mu);
        }
        r.cv.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Internal helpers — all called under the respective ring's mu
// ---------------------------------------------------------------------------

bool Ring::find_ring_space_locked(const HeapRing &r, uint64_t aligned, void *&out_ptr, uint64_t &out_end) {
    uint64_t top = r.top;
    uint64_t tail = r.tail;

    // Empty heap ring: rebase both cursors to 0 so the full contiguous
    // [0, r.size) span is available. Only non-zero slabs enter r.positions,
    // so an empty deque guarantees no older release can overwrite r.tail.
    if (r.positions.empty()) {
        if (aligned <= r.size) {
            r.tail = 0;
            out_ptr = r.base;
            r.top = aligned;
            out_end = r.top;
            return true;
        }
        return false;
    }

    // Case 1: heap fully live forward (top > tail). Space either after top
    // to the end of the region, or (after wrap) from 0 to tail-1.
    if (top >= tail) {
        uint64_t at_end = r.size - top;
        if (at_end >= aligned) {
            out_ptr = static_cast<char *>(r.base) + top;
            out_end = top + aligned;
            return true;
        }
        // Wrap only when there is real space at the start. Must be strictly >,
        // not ==: leaving a single byte gap prevents top==tail being ambiguous
        // between "full" and "empty".
        if (tail > aligned) {
            out_ptr = r.base;
            out_end = aligned;
            return true;
        }
        return false;
    }

    // Case 2: wrapped (top < tail). Allocate in the gap only.
    if (tail - top > aligned) {
        out_ptr = static_cast<char *>(r.base) + top;
        out_end = top + aligned;
        return true;
    }
    return false;
}

void Ring::advance_last_alive_locked(HeapRing &r) {
    while (!r.positions.empty() && r.positions.front().released) {
        r.tail = r.positions.front().heap_end;
        r.positions.pop_front();
        ++r.last_alive;
    }
}
