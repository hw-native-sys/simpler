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
#include <ctime>
#include <pthread.h>
#include <string>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wse {
namespace {
bool fits(MemoryWindow window, uint64_t address, uint64_t rows, uint64_t row_bytes, uint64_t stride) {
    if (!window.base || !rows || !row_bytes || address < window.base) return false;
    const uint64_t offset = address - window.base;
    if (offset >= window.bytes || row_bytes > window.bytes - offset) return false;
    return rows == 1 || stride <= (window.bytes - offset - row_bytes) / (rows - 1);
}
}  // namespace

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
    if (!domain_width_) throw std::invalid_argument("WSE DMA requires a positive physical domain width");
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
            return static_cast<DmaEngine *>(self)->submit(pe, t);
        },
        [](void *self, DmaEvent event) {
            auto &engine = *static_cast<DmaEngine *>(self);
            std::lock_guard lock(engine.mutex_);
            return engine.completed(event);
        },
        [](void *self, DmaEvent event) {
            static_cast<DmaEngine *>(self)->wait(event);
        },
        [](void *self, DmaEvent event) {
            static_cast<DmaEngine *>(self)->release(event);
        },
        [](void *self, uint32_t device, uint32_t core) {
            return static_cast<DmaEngine *>(self)->sram_window(device, core);
        },
        [](void *self, uint32_t pe, const DmaPush &request, const DmaRoutes &routes) {
            return static_cast<DmaEngine *>(self)->push(pe, request, routes);
        }
    };
}

MemoryWindow DmaEngine::sram_window(uint32_t device, uint32_t core) const {
    if (device / domain_width_ == windows_[core_].device_id / domain_width_)
        for (const auto &w : windows_)
            if (w.device_id == device && w.owner % cores_ == core) return {w.base, w.bytes};
    throw std::out_of_range("unmapped WSE collective endpoint");
}

DmaEvent DmaEngine::push(uint32_t pe, const DmaPush &q, const DmaRoutes &routes) {
    const DmaReceiver *match = nullptr;
    for (size_t i = 0; i < routes.count; ++i) {
        const auto &candidate = routes.entries[i];
        if (candidate.group_id == q.group_id && candidate.device == q.device && candidate.core == q.core) {
            match = &candidate;
            break;
        }
    }
    if (!match) throw std::invalid_argument("unmapped WSE DMA group receiver");
    const auto &target = *match;
    const uint64_t origin = target.origin ? *target.origin : 0;
    const auto index = target.lookup(q.tag_id);
    const auto local = windows_[core_];
    const auto remote = sram_window(q.device, q.core);
    const auto offset = q.inbox ? target.scratch.offset : target.tags[index].dst_offset;
    const auto size = q.inbox ? target.scratch.bytes : target.capacities[index];
    if (origin > remote.bytes || offset > remote.bytes - origin || !q.bytes)
        throw std::out_of_range("invalid WSE DMA receiver window");
    const auto base = origin + offset;
    if (base > remote.bytes || size > remote.bytes - base || q.displacement > size || q.bytes > size - q.displacement ||
        !fits({local.base, local.bytes}, q.src, 1, q.bytes, 0))
        throw std::out_of_range("WSE DMA push exceeds source or tagged destination");
    const auto dst = remote.base + base + q.displacement;
    if (remote.base == local.base) {
        std::memmove(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(q.src), q.bytes);
        return {};
    }
    return submit(pe, {dst, q.src, 1, q.bytes, q.bytes, q.bytes, 0, 0, q.tag_id});
}

void DmaEngine::bind(DmaDescriptor *slots, DmaCompletionWord *words, MemoryWindow app_sync, DmaObserver observer) {
    std::lock_guard lock(mutex_);
    if (slots_ || !slots || !words || reinterpret_cast<uintptr_t>(slots) % alignof(DmaDescriptor) ||
        reinterpret_cast<uintptr_t>(words) % alignof(DmaCompletionWord))
        throw std::invalid_argument("invalid WSE DMA SRAM binding");
    std::fill_n(slots, DmaSlotsPerCore, DmaDescriptor{});
    std::fill_n(words, DmaSlotsPerCore, DmaCompletionWord{});
    slots_ = slots;
    words_ = words;
    sync_ = app_sync;
    observer_ = std::move(observer);
    accepting_ = true;
}

void DmaEngine::unbind() noexcept {
    std::unique_lock lock(mutex_);
    accepting_ = false;
    changed_.wait(lock, [&] {
        return pending_ == 0;
    });
    slots_ = nullptr;
    words_ = nullptr;
    observer_ = {};
}

DmaEvent DmaEngine::submit(uint32_t pe, const DmaTransfer &t) {
    std::lock_guard lock(mutex_);
    if (!accepting_ || pe >= PE_PER_CORE) throw std::logic_error("WSE DMA port is unavailable");
    if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes) throw std::invalid_argument("WSE DMA destination rows overlap");
    const auto sram_window = [&](uint64_t address, uint64_t stride, const char *error) -> int32_t {
        const auto matches = [&](const SramAllocation &window) {
            return window.device_id / domain_width_ == windows_[core_].device_id / domain_width_ &&
                   fits({window.base, window.bytes}, address, t.rows, t.row_bytes, stride);
        };
        if (matches(windows_[core_])) return static_cast<int32_t>(core_);
        const auto it = std::find_if(windows_.begin(), windows_.end(), matches);
        if (it == windows_.end()) throw std::out_of_range(error);
        return static_cast<int32_t>(it - windows_.begin());
    };
    const auto dst_window = sram_window(t.dst, t.dst_stride_bytes, "WSE DMA destination exceeds application SRAM");
    const int32_t src_window =
        fits(home_gm_, t.src, t.rows, t.row_bytes, t.src_stride_bytes) ?
            GLOBAL_MEMORY :
            sram_window(t.src, t.src_stride_bytes, "WSE DMA source must fit in home GM or application SRAM");
    // The issuer owns exactly one endpoint. Home GM can only be pulled.
    const auto local = static_cast<int32_t>(core_);
    if ((src_window == local) == (dst_window == local))
        throw std::invalid_argument("WSE DMA requires exactly one endpoint in the issuing Core's SRAM");
    if (t.notify_address &&
        (t.notify_address % alignof(uint32_t) || !fits(sync_, t.notify_address, 1, sizeof(uint32_t), 0)))
        throw std::out_of_range("WSE DMA notification exceeds its application sync SRAM or alignment");

    const uint32_t end = (pe + 1) * DmaSlotsPerPe;
    uint32_t slot = pe * DmaSlotsPerPe;
    while (slot < end && slots_[slot].id)
        ++slot;
    if (slot == end) throw std::runtime_error("WSE DMA PE has no free submission slots");
    if (last_id_ == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("WSE DMA event ID exhausted");
    const DmaEvent event{slot, ++last_id_, reinterpret_cast<uintptr_t>(this)};
    slots_[slot] = {t, event.id, 0, 0, src_window, dst_window};
    __atomic_store_n(words_ + slot, DmaCompletionWord{}, __ATOMIC_RELAXED);
    if (observer_) observer_(record(DmaPhase::Submit, slot));
    ++pending_;
    changed_.notify_all();
    return event;
}

bool DmaEngine::completed(DmaEvent event) const {
    if (!slots_ || event.engine != reinterpret_cast<uintptr_t>(this) || event.slot >= DmaSlotsPerCore || !event.id ||
        slots_[event.slot].id != event.id)
        throw std::invalid_argument("invalid or released WSE DMA event");
    return __atomic_load_n(words_ + event.slot, __ATOMIC_ACQUIRE) == event.id;
}

void DmaEngine::wait(DmaEvent event) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
        return completed(event);
    });
}

void DmaEngine::release(DmaEvent event) {
    std::lock_guard lock(mutex_);
    if (!completed(event)) throw std::logic_error("WSE DMA event released before completion");
    slots_[event.slot].id = 0;
}

DmaTraceEntry DmaEngine::record(DmaPhase phase, uint32_t slot) const {
    const auto &d = slots_[slot];
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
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
        static_cast<uint64_t>(now.tv_sec) * 1000000000ull + now.tv_nsec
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
        uint32_t slot = next_slot_;
        while (!slots_[slot].id || __atomic_load_n(words_ + slot, __ATOMIC_RELAXED) == slots_[slot].id)
            slot = (slot + 1) % DmaSlotsPerCore;
        next_slot_ = (slot + 1) % DmaSlotsPerCore;
        auto &d = slots_[slot];
        const auto &t = d.transfer;
        // Rotate between runnable slots after a partial row too. The quantum controls
        // functional progress only and has no hardware bandwidth/timing significance.
        constexpr uint64_t quantum = 4096;
        const uint64_t bytes = std::min(quantum, t.row_bytes - d.byte_in_row);
        const auto src = t.src + d.row * t.src_stride_bytes + d.byte_in_row;
        const auto dst = t.dst + d.row * t.dst_stride_bytes + d.byte_in_row;
        const bool first = !d.row && !d.byte_in_row;
        lock.unlock();
        if (first && observer_) observer_(record(DmaPhase::Begin, slot));
        std::memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes);
        lock.lock();
        d.byte_in_row += bytes;
        if (d.byte_in_row == t.row_bytes) {
            ++d.row;
            d.byte_in_row = 0;
        }
        if (d.row == t.rows) {
            DmaTraceEntry entry{};
            if (observer_) entry = record(DmaPhase::Complete, slot);
            __atomic_store_n(words_ + slot, d.id, __ATOMIC_RELEASE);
            if (t.notify_address)
                __atomic_store_n(reinterpret_cast<uint32_t *>(t.notify_address), t.notify_value, __ATOMIC_RELEASE);
            changed_.notify_all();
            if (observer_) {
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
