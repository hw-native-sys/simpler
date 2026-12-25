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

#include "dma_engine.h"
#include <algorithm>
#include "wse/dma_counter.h"
#include "wse/host/notification_state.h"
#include "wse/pe_identity.h"
#include <ctime>
#include <pthread.h>
#include <string>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wse {
namespace {
void check_run() {
    if (const auto *ctx = invocation(); ctx && ctx->run_failed && *ctx->run_failed) throw RunAborted{};
}

uint64_t monotonic_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000ull + now.tv_nsec;
}

}  // namespace

DmaEngine::DmaEngine(
    uint32_t core, const std::vector<SramAllocation> &windows, MemoryWindow home_gm, uint32_t device_id
) :
    core_(core),
    windows_(windows),
    device_id_(device_id),
    home_gm_(home_gm) {
    if (core >= windows_.size()) throw std::invalid_argument("WSE DMA Core has no application SRAM");
    worker_ = std::thread(&DmaEngine::run, this);
}

DmaEngine::~DmaEngine() {
    {
        std::lock_guard lock(mutex_);
        accepting_ = false;
        stopping_ = true;
    }
    changed_.notify_all();
    worker_.join();
}

DmaPort DmaEngine::port() {
    return {
        this,
        [](void *self, uint32_t pe, const DmaTransfer &t) {
            return static_cast<DmaEngine *>(self)->submit(pe, t);
        },
        [](void *self, DmaEvent event) {
            auto &engine = *static_cast<DmaEngine *>(self);
            std::lock_guard lock(engine.mutex_);
            return engine.completed(event);
        },
        [](void *self, DmaEvent event) {
            static_cast<DmaEngine *>(self)->wait_source(event);
        },
        [](void *self, uint32_t pe) {
            auto &engine = *static_cast<DmaEngine *>(self);
            check_dma_pe(engine.core_, pe);
            std::lock_guard lock(engine.mutex_);
            if (!engine.accepting_) throw std::logic_error("WSE DMA port is unavailable");
            // Completion alone does not return a slot. Only wait_source clears the ticket ID.
            for (uint32_t i = 0; i < DmaSlotsPerPe; ++i)
                if (engine.slots_[pe * DmaSlotsPerPe + i].id) return true;
            return false;
        },
        [](void *self) {
            auto &engine = *static_cast<DmaEngine *>(self);
            // Pair with wait_source's predicate so cancellation cannot miss a waiter.
            std::lock_guard lock(engine.mutex_);
            engine.changed_.notify_all();
        }
    };
}

void DmaEngine::bind(
    DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer, NotificationState *sa
) {
    std::lock_guard lock(mutex_);
    if (slots_ || !slots || !words || reinterpret_cast<uintptr_t>(slots) % alignof(DmaDescriptor) ||
        reinterpret_cast<uintptr_t>(words) % alignof(DmaCompletionWord))
        throw std::invalid_argument("invalid WSE DMA SRAM binding");
    // Sender completion slots are private to the engine and must not alias kernel sync words.
    const auto completion = reinterpret_cast<uintptr_t>(words);
    if (app_sync.bytes &&
        (completion >= app_sync.base ? completion - app_sync.base < app_sync.bytes :
                                       app_sync.base - completion < DmaSlotsPerCore * sizeof(DmaCompletionWord)))
        throw std::invalid_argument("WSE DMA completion slots overlap application sync SRAM");
    std::fill_n(slots, DmaSlotsPerCore, DmaDescriptor{});
    std::fill_n(words, DmaSlotsPerCore, DmaCompletionWord{});
    slots_ = slots;
    words_ = words;
    observer_ = std::move(observer);
    app_sync_ = app_sync;
    sa_ = sa;
    accepting_ = true;
}

void DmaEngine::unbind() noexcept {
    std::unique_lock lock(mutex_);
    accepting_ = false;
    changed_.wait(lock, [&] {
        return pending_ == 0;
    });
    runtime_.clear();
    next_slot_ = 0;
    slots_ = nullptr;
    words_ = nullptr;
    observer_ = {};
    sa_ = nullptr;
}

// The kernel sync window stays fixed until all accepted requests have drained.
// Classify the key without expanding each SRAM descriptor.
bool DmaEngine::is_sa_key(uint64_t address) const {
    return sa_ && address && fits_dma_window(app_sync_, address, 1, sizeof(uint64_t), 0);
}

DmaEvent DmaEngine::submit(uint32_t pe, const DmaTransfer &t) {
    check_dma_pe(core_, pe);
    check_sram_reads();
    std::lock_guard lock(mutex_);
    check_run();
    if (!accepting_) throw std::logic_error("WSE DMA port is unavailable");
    if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes) throw std::invalid_argument("WSE DMA destination rows overlap");
    // Only the issuing Core may read its SRAM. A peer's data must be pushed by its producer.
    const auto &local = windows_[core_];
    const bool prefetch = fits_dma_window(home_gm_, t.src, t.rows, t.row_bytes, t.src_stride_bytes);
    if (!prefetch && !fits_dma_window({local.base, local.bytes}, t.src, t.rows, t.row_bytes, t.src_stride_bytes))
        throw std::out_of_range("WSE DMA source must fit in home GM or the issuing Core's application SRAM");

    const auto destination = [&](const SramAllocation &window) {
        return fits_dma_window({window.base, window.bytes}, t.dst, t.rows, t.row_bytes, t.dst_stride_bytes);
    };
    int32_t dst_window = static_cast<int32_t>(core_);
    if (prefetch) {
        if (!destination(local)) throw std::out_of_range("WSE GM prefetch requires a local SRAM destination");
    } else {
        const auto it = std::find_if(windows_.begin(), windows_.end(), destination);
        if (it == windows_.end() || &*it == &local)
            throw std::out_of_range("WSE DMA push requires a peer SRAM destination");
        dst_window = static_cast<int32_t>(it - windows_.begin());
    }
    const bool sa_notify = is_sa_key(t.notify_address);
    if (t.notify_address && t.rows > std::numeric_limits<uint32_t>::max() / t.row_bytes)
        throw std::overflow_error("WSE DMA byte count exceeds counter capacity");
    if (t.notify_address && !sa_notify) {
        const auto &dst = windows_[dst_window];
        if (t.notify_address % alignof(uint32_t) ||
            !fits_dma_window({dst.base, dst.bytes}, t.notify_address, 1, sizeof(uint32_t), 0))
            throw std::out_of_range("WSE DMA counter requires aligned destination application SRAM");
        // Only the last row starting at or before the counter's final byte can overlap it.
        const auto last = t.notify_address + sizeof(uint32_t) - 1;
        if (last >= t.dst) {
            const auto row = t.rows == 1 ? 0 : std::min(t.rows - 1, (last - t.dst) / t.dst_stride_bytes);
            const auto start = t.dst + row * t.dst_stride_bytes;
            if (t.notify_address < start || t.notify_address - start < t.row_bytes)
                throw std::invalid_argument("WSE DMA counter overlaps destination data");
        }
    }

    const uint32_t end = (pe + 1) * DmaSlotsPerPe;
    uint32_t slot = pe * DmaSlotsPerPe;
    while (slot < end && slots_[slot].id)
        ++slot;
    if (slot == end) throw std::runtime_error("WSE DMA PE has no free submission slots");
    return enqueue(slot, t, prefetch, dst_window, sa_notify);
}

DmaEvent DmaEngine::submit_urma(uint32_t slot, const DmaTransfer &t, std::function<void()> wake) {
    std::lock_guard lock(mutex_);
    if (!accepting_) throw std::logic_error("WSE DMA port is unavailable");
    if (runtime_.empty()) runtime_.resize(RuntimeSlots);
    runtime_[slot].wake = std::move(wake);
    return enqueue(DmaSlotsPerCore + slot, t, false, GLOBAL_MEMORY, false);
}

DmaEvent DmaEngine::enqueue(uint32_t slot, const DmaTransfer &t, bool prefetch, int32_t dst_window, bool sa_notify) {
    if (last_id_ == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("WSE DMA event ID exhausted");
    if (sa_notify) sa_->reserve_dma(windows_[dst_window].owner, t.notify_address, t.row_bytes * t.rows);
    const DmaEvent event{slot, ++last_id_, reinterpret_cast<uintptr_t>(this)};
    descriptor(slot) = {t, event.id, 0, 0, prefetch, dst_window};
    __atomic_store_n(word(slot), DmaCompletionWord{}, __ATOMIC_RELAXED);
    if (slot < DmaSlotsPerCore && observer_) observer_(record(DmaPhase::Submit, slot));
    ++pending_;
    changed_.notify_all();
    return event;
}

bool DmaEngine::try_reap(DmaEvent event) {
    std::lock_guard lock(mutex_);
    if (!completed(event, true)) return false;
    runtime_[event.slot - DmaSlotsPerCore] = {};
    return true;
}

void DmaEngine::drain_runtime() noexcept {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
        return std::all_of(runtime_.begin(), runtime_.end(), [](const auto &slot) {
            return slot.word == slot.descriptor.id;
        });
    });
}

bool DmaEngine::completed(DmaEvent event, bool runtime) {
    if (!runtime) check_run();
    const bool in_range = runtime ? event.slot >= DmaSlotsPerCore && event.slot < DmaSlotsPerCore + runtime_.size() :
                                    event.slot < DmaSlotsPerCore;
    if (!slots_ || event.engine != reinterpret_cast<uintptr_t>(this) || !in_range || !event.id ||
        descriptor(event.slot).id != event.id)
        throw std::invalid_argument("invalid or released WSE DMA event");
    return __atomic_load_n(word(event.slot), __ATOMIC_ACQUIRE) == event.id;
}

void DmaEngine::wait_source(DmaEvent event) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
        return completed(event);
    });
    // Ticket consumption and slot reclamation are one operation under mutex_.
    slots_[event.slot].id = 0;
}

DmaTraceEntry DmaEngine::record(DmaPhase phase, uint32_t slot) const {
    const auto &d = slots_[slot];
    return {
        phase,
        core_,
        slot / DmaSlotsPerPe,
        d.prefetch ? GLOBAL_MEMORY : static_cast<int32_t>(core_),
        device_id_,
        windows_[d.dst_window].owner,
        device_id_,
        {slot, d.id, reinterpret_cast<uintptr_t>(this)},
        d.transfer,
        d.transfer.src - (d.prefetch ? home_gm_.base : windows_[core_].base),
        d.transfer.dst - windows_[d.dst_window].base,
        reinterpret_cast<uintptr_t>(words_ + slot),
        monotonic_ns(),
        0,
        is_sa_key(d.transfer.notify_address)
    };
}

void DmaEngine::run() {
#if defined(__linux__) || defined(__APPLE__)
    const auto name = "wse-dma-" + std::to_string(core_);
#if defined(__APPLE__)
    pthread_setname_np(name.c_str());
#else
    pthread_setname_np(pthread_self(), name.c_str());
#endif
#endif
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [&] {
            return stopping_ || pending_;
        });
        if (!pending_) return;
        const auto count = DmaSlotsPerCore + runtime_.size();
        uint32_t slot = next_slot_;
        while (!descriptor(slot).id || __atomic_load_n(word(slot), __ATOMIC_RELAXED) == descriptor(slot).id)
            slot = (slot + 1) % count;
        next_slot_ = (slot + 1) % count;
        auto &d = descriptor(slot);
        const auto &t = d.transfer;
        auto *runtime = slot < DmaSlotsPerCore ? nullptr : &runtime_[slot - DmaSlotsPerCore];
        const bool capture = !runtime && observer_;
        // Rotate between runnable slots after a partial row too. The quantum controls
        // functional progress only and has no hardware bandwidth/timing significance.
        constexpr uint64_t quantum = 4096;
        const auto bytes = std::min(quantum, t.row_bytes - d.byte_in_row);
        const auto src = t.src + d.row * t.src_stride_bytes + d.byte_in_row;
        const auto dst = t.dst + d.row * t.dst_stride_bytes + d.byte_in_row;
        const bool first = !d.row && !d.byte_in_row;
        lock.unlock();
        if (first && capture) observer_(record(DmaPhase::Begin, slot));
        std::memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes);
        // Publish only the payload just written, including a short final copy and excluding stride gaps.
        // A receiver can observe the counter before the source ticket completes.
        const bool last = d.row + 1 == t.rows && d.byte_in_row + bytes == t.row_bytes;
        const auto last_write_ns = capture && t.notify_address && last ? monotonic_ns() : 0;
        if (is_sa_key(t.notify_address)) sa_->arrive_dma(t.notify_address, static_cast<uint32_t>(bytes));
        else if (t.notify_address)
            detail::add_counter_bytes(reinterpret_cast<uint32_t *>(t.notify_address), static_cast<uint32_t>(bytes));
        lock.lock();
        d.byte_in_row += bytes;
        if (d.byte_in_row == t.row_bytes) {
            ++d.row;
            d.byte_in_row = 0;
        }
        if (d.row == t.rows) {
            DmaTraceEntry entry{};
            if (capture) {
                entry = record(DmaPhase::Complete, slot);
                entry.last_write_ns = last_write_ns;
            }
            __atomic_store_n(word(slot), d.id, __ATOMIC_RELEASE);
            if (runtime && runtime->wake) runtime->wake();
            changed_.notify_all();
            if (capture) {
                lock.unlock();
                observer_(entry);
                lock.lock();
            }
            --pending_;
            if (!pending_) changed_.notify_all();
        }
    }
}

}  // namespace wse
