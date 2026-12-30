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
#include <ctime>
#include <pthread.h>
#include <string>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wse {
namespace {
uint64_t monotonic_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000ull + now.tv_nsec;
}

bool fits(MemoryWindow window, uint64_t address, uint64_t rows, uint64_t row_bytes, uint64_t stride) {
    if (!window.base || !rows || !row_bytes || address < window.base) return false;
    const uint64_t offset = address - window.base;
    if (offset >= window.bytes || row_bytes > window.bytes - offset) return false;
    return rows == 1 || stride <= (window.bytes - offset - row_bytes) / (rows - 1);
}

}  // namespace

// Only the last row starting at or before the range end can be the last overlap.
bool overlaps_dma_rows(uint64_t base, uint64_t rows, uint64_t width, uint64_t stride, MemoryWindow range) {
    const auto last = range.base + (range.bytes - 1);
    if (last < base) return false;
    const auto row = stride ? std::min(rows - 1, (last - base) / stride) : 0;
    const auto start = base + row * stride;
    return range.base < start || range.base - start < width;
}

DmaEngine::DmaEngine(
    uint32_t core, const std::vector<SramAllocation> &windows, MemoryWindow home_gm, uint32_t domain_width
) :
    core_(core),
    windows_(windows),
    cores_(
        std::count_if(
            windows.begin(), windows.end(),
            [&](const auto &source) {
                return source.device_id == windows.front().device_id;
            }
        )
    ),
    domain_width_(domain_width),
    home_gm_(home_gm) {
    if (!domain_width) throw std::invalid_argument("WSE DMA requires a positive physical domain width");
    if (core >= cores_) throw std::invalid_argument("WSE DMA Core has no application SRAM");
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
            return static_cast<DmaEngine *>(self)->submit(pe, t).value();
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
            std::lock_guard lock(engine.mutex_);
            if (!engine.accepting_ || pe >= PE_PER_CORE) throw std::logic_error("WSE DMA port is unavailable");
            // Completion alone does not return a slot. Only wait_source clears the ticket ID.
            for (uint32_t i = 0; i < DmaSlotsPerPe; ++i)
                if (engine.slots_[pe * DmaSlotsPerPe + i].id) return true;
            return false;
        }
    };
}

void DmaEngine::bind(DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer) {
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
}

std::optional<DmaEvent>
DmaEngine::submit(std::optional<uint32_t> pe, const DmaTransfer &t, MemoryWindow batcher, std::function<void()> wake) {
    std::lock_guard lock(mutex_);
    if (!accepting_ || (pe && *pe >= PE_PER_CORE)) throw std::logic_error("WSE DMA port is unavailable");
    if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes) throw std::invalid_argument("WSE DMA destination rows overlap");
    const auto local = static_cast<int32_t>(core_);
    const auto window = [&](uint64_t address, uint64_t stride, bool source) -> int32_t {
        if (!pe && fits(batcher, address, t.rows, t.row_bytes, stride)) return BATCHER_MEMORY;
        if ((source || !pe) && fits(home_gm_, address, t.rows, t.row_bytes, stride)) return GLOBAL_MEMORY;
        const auto matches = [&](const SramAllocation &w) {
            return w.device_id / domain_width_ == windows_[core_].device_id / domain_width_ &&
                   fits({w.base, w.bytes}, address, t.rows, t.row_bytes, stride);
        };
        if (matches(windows_[core_])) return local;
        if (pe) {
            const auto it = std::find_if(windows_.begin(), windows_.end(), matches);
            if (it != windows_.end()) return static_cast<int32_t>(it - windows_.begin());
        }
        if (!pe) throw std::out_of_range("WSE DMA transfer outside Batcher grant or local memory");
        throw std::out_of_range(
            source ? "WSE DMA source must fit in home GM or same-domain application SRAM" :
                     "WSE DMA destination must fit in same-domain application SRAM"
        );
    };
    const auto dst_window = window(t.dst, t.dst_stride_bytes, false);
    const auto src_window = window(t.src, t.src_stride_bytes, true);
    // A PE owns one SRAM endpoint. URMA owns one Batcher grant on the destination Device.
    const auto owned = pe ? local : BATCHER_MEMORY;
    if ((src_window == owned) == (dst_window == owned))
        throw std::invalid_argument(
            pe ? "WSE DMA requires exactly one endpoint in the issuing Core's SRAM" :
                 "WSE DMA requires exactly one Batcher endpoint"
        );
    if (t.notify_address) {
        if (dst_window == BATCHER_MEMORY) throw std::invalid_argument("WSE DMA cannot notify on Batcher staging");
        const auto &dst = windows_[dst_window == GLOBAL_MEMORY ? local : dst_window];
        if (t.rows > std::numeric_limits<uint32_t>::max() / t.row_bytes)
            throw std::overflow_error("WSE DMA byte count exceeds counter capacity");
        if (t.notify_address % alignof(uint32_t) ||
            !fits({dst.base, dst.bytes}, t.notify_address, 1, sizeof(uint32_t), 0))
            throw std::out_of_range("WSE DMA counter requires aligned destination application SRAM");
        if (overlaps_dma_notify(t)) throw std::invalid_argument("WSE DMA counter overlaps destination data");
    }

    if (!pe && runtime_.empty()) runtime_.resize(RuntimeSlots);
    uint32_t slot = pe ? *pe * DmaSlotsPerPe : DmaSlotsPerCore;
    const uint32_t end = slot + (pe ? DmaSlotsPerPe : RuntimeSlots);
    while (slot < end && descriptor(slot).id)
        ++slot;
    if (slot == end) {
        if (!pe) return std::nullopt;
        throw std::runtime_error("WSE DMA PE has no free submission slots");
    }
    if (!pe) runtime_[slot - DmaSlotsPerCore].wake = std::move(wake);
    if (last_id_ == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("WSE DMA event ID exhausted");
    const DmaEvent event{slot, ++last_id_, reinterpret_cast<uintptr_t>(this)};
    descriptor(slot) = {t, event.id, 0, 0, src_window, dst_window};
    __atomic_store_n(word(slot), DmaCompletionWord{}, __ATOMIC_RELAXED);
    if (pe && observer_) observer_(record(DmaPhase::Submit, slot));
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
        d.src_window == GLOBAL_MEMORY ? GLOBAL_MEMORY : static_cast<int32_t>(windows_[d.src_window].owner % cores_),
        d.src_window == GLOBAL_MEMORY ? windows_.front().device_id : windows_[d.src_window].device_id,
        static_cast<uint32_t>(windows_[d.dst_window].owner % cores_),
        windows_[d.dst_window].device_id,
        {slot, d.id, reinterpret_cast<uintptr_t>(this)},
        d.transfer,
        d.transfer.src - (d.src_window == GLOBAL_MEMORY ?
                              home_gm_ :
                              MemoryWindow{windows_[d.src_window].base, windows_[d.src_window].bytes})
                             .base,
        d.transfer.dst - windows_[d.dst_window].base,
        reinterpret_cast<uintptr_t>(words_ + slot),
        monotonic_ns()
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
        if (t.notify_address)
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
