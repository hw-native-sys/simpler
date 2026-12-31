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

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "utils/device_reset_error.h"

/**
 * Single-shot bump arena over one backing allocation.
 *
 * Workflow:
 *   1. reserve(size, align)  — declare every sub-region up-front, returning
 *      its offset (also serving as region id);
 *   2. commit(base_align)    — perform exactly one underlying allocation,
 *      sized to fit all reservations plus forward-alignment padding;
 *   3. region_ptr(offset)    — read back the device pointer of any region.
 *
 * Backing alloc/free are injected as function pointers + ctx, so this header
 * is usable from both host code (forwarding to MemoryAllocator) and AICPU
 * code (forwarding to libc). The class deliberately avoids STL containers
 * (std::vector / std::function) since it is compiled into the AICPU binary.
 *
 * RAII: the destructor calls release(). Copy is disallowed.
 */
class DeviceArena {
public:
    using AllocFn = void *(*)(void *ctx, size_t size);
    using FreeFn = void (*)(void *ctx, void *ptr);
    using StatusFreeFn = int (*)(void *ctx, void *ptr);

    // Upper bound on the number of distinct sub-regions a single arena can
    // hold. Current AICPU init reserves ~30 regions; 128 leaves comfortable
    // headroom for per-thread / per-ring expansions.
    static constexpr size_t kMaxRegions = 128;

    // Default base alignment for the underlying allocation. 1024 bytes is a
    // hardware requirement (HBM DMA granularity / PACKED_OUTPUT_ALIGN),
    // not a software-side optimization — do NOT lower it to the 64-byte cache
    // line that satisfies every sub-region alignment requirement. The cost is
    // a one-time forward-alignment pad of up to 1023 bytes per arena, which is
    // negligible compared to typical region payloads (GM heap MBs, runtime KBs).
    static constexpr size_t kDefaultBaseAlign = 1024;

    // Default libc backend used when the caller does not supply alloc/free.
    static void *default_alloc(void * /*ctx*/, size_t size) noexcept { return std::malloc(size); }
    static void default_free(void * /*ctx*/, void *ptr) noexcept { std::free(ptr); }

    // Default ctor: libc-backed (most AICPU / UT use sites). For callers that
    // need a custom backend (e.g. host-side MemoryAllocator), use the 3-arg ctor.
    DeviceArena() noexcept :
        alloc_(&default_alloc),
        free_(&default_free),
        ctx_(nullptr) {}

    DeviceArena(AllocFn alloc, FreeFn free_fn, void *ctx) noexcept :
        alloc_(alloc),
        free_(free_fn),
        ctx_(ctx) {}

    DeviceArena(AllocFn alloc, StatusFreeFn free_fn, void *ctx) noexcept :
        alloc_(alloc),
        free_(nullptr),
        status_free_(free_fn),
        ctx_(ctx) {}

    ~DeviceArena() noexcept { release(); }

    // Non-copyable, and implicitly non-movable: user-declared copy operations
    // suppress the implicit move ctor/assignment. The arena owns a heap-allocated
    // buffer, so moves would need to transfer raw_base_ + region table — keep it
    // pinned in place.
    DeviceArena(const DeviceArena &) = delete;
    DeviceArena &operator=(const DeviceArena &) = delete;

    // Phase 1: declare a sub-region. Returns its offset from base() (also
    // serves as region id). Asserts if called after commit() or if the region
    // count would exceed kMaxRegions.
    size_t reserve(size_t size, size_t align) noexcept;

    // Phase 2: perform the backing allocation, forward-align the base, and
    // mark the arena committed. Idempotent: repeated calls return the same
    // base without re-allocating. Returns nullptr if the backing alloc fails.
    //
    // NOT noexcept: the injected alloc_ function pointer may run code that
    // throws (e.g. host-side MemoryAllocator goes through std::mutex /
    // std::unordered_set which can throw on OOM or lock failure). Letting
    // exceptions propagate lets the extern "C" boundary's catch-all turn
    // them into status codes; a noexcept here would std::terminate before
    // that boundary gets a chance. (release() stays noexcept because it
    // runs from ~DeviceArena(), where throwing would terminate anyway —
    // the trampoline's free path must therefore be nothrow.)
    void *commit(size_t base_align = kDefaultBaseAlign);

    // Attach to an externally owned, already aligned allocation. The caller
    // supplies valid offsets and sufficient storage. No region table is built.
    // Reattaching lets a device executor construct another instance in place.
    // The caller retains ownership across release and destruction.
    void attach(void *external_base, size_t base_align = kDefaultBaseAlign) noexcept;

    // Phase 3: pointer to the sub-region at `offset`. Asserts if called
    // before commit().
    void *region_ptr(size_t offset) const noexcept;

    // Size of the sub-region whose offset matches `offset`. Linear scan;
    // intended for debug / assertions, not hot path. Returns 0 for an
    // attached arena (attach() does not repopulate the region table) —
    // callers attaching an external region keep sizes alongside their offsets
    // instead.
    size_t region_size(size_t offset) const noexcept;

    // Staged single-region replacement, for a caller that must not lose the
    // current backing when the replacement allocation fails.
    //
    // The staged backing is a second allocation held alongside the committed
    // one: base(), region_ptr(), is_committed(), total_size() and the region
    // table all keep answering from the current backing until
    // publish_replacement() installs the staged one. Returns the staged
    // region's base, or nullptr when the size cannot be aligned within a
    // size_t or the backing allocation failed — in which case nothing at all
    // has changed. An arena holds at most one staged replacement, and
    // release() / ~DeviceArena() free it, so a staged block never outlives its
    // arena.
    //
    // The published layout is exactly one region of `size` bytes at offset 0,
    // which is what reserve(size, align) + commit(base_align) produces on a
    // fresh arena.
    //
    // NOT noexcept, for the same reason commit() is not: the injected alloc_
    // may throw.
    void *stage_replacement(size_t size, size_t base_align = kDefaultBaseAlign);

    // Install the staged backing. Allocates nothing, frees nothing and cannot
    // throw, so a caller that has staged every region it needs can publish all
    // of them with no failure path in between. The superseded raw block is
    // returned rather than freed — the caller frees it through
    // free_superseded() once every region has published, which is what keeps
    // one region's publication from depending on another region's free
    // succeeding. Returns nullptr when nothing was staged, or when the arena
    // had no previous backing of its own.
    void *publish_replacement() noexcept;

    // Free the staged backing. The current backing, its base and its region
    // table are untouched.
    int abort_replacement() noexcept;

    // Forget any staged replacement without invoking the free callback and
    // without touching the committed backing.
    void abandon_staged_replacement() noexcept;

    // Reset to the pre-commit state and hand the current backing back instead
    // of freeing it, so a deferred release joins the same post-publication
    // free step a replacement's superseded block uses.
    void *detach_backing() noexcept;

    // Free a block handed back by publish_replacement() or detach_backing(),
    // through this arena's own backend. Nothrow: the backend's free path
    // already has to be, because release() runs from the destructor.
    int free_superseded(void *raw) noexcept;

    bool has_staged_replacement() const noexcept { return staged_raw_ != nullptr; }

    // Free the backing buffer (if any) and reset to the pre-commit state so
    // a fresh reserve+commit cycle can run.
    int release() noexcept;

    // Forget the backing buffer without invoking the injected free callback.
    // Use only after device reset, or when a fatal device state makes any
    // further per-allocation runtime call unsafe.
    void abandon_after_device_failure() noexcept;

    bool is_committed() const noexcept { return committed_; }
    void *base() const noexcept { return base_; }

    // The block the backend returned for the current backing, and the one
    // staged but not yet published (null when nothing is staged).
    //
    // `base()` is the forward-aligned address inside the first of these, which
    // is what a consumer reads and writes. A caller that owns its allocations
    // keys them by what its own callback handed over, which is these — so an
    // owner asking "is the block I am about to give up the one this arena is
    // still committed at?" has to compare these, not `base()`.
    void *raw_backing() const noexcept { return raw_base_; }
    void *staged_raw_backing() const noexcept { return staged_raw_; }

    // Total bytes reserved across all regions (excludes base_align padding).
    size_t total_size() const noexcept { return cursor_; }

    bool contains(const void *ptr, size_t bytes) const noexcept {
        const auto start = reinterpret_cast<uintptr_t>(base_);
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        return committed_ && ptr && addr >= start && bytes != 0 && bytes <= cursor_ && addr - start <= cursor_ - bytes;
    }

    // Diagnostics for UT — counts of underlying alloc/free invocations.
    size_t alloc_count() const noexcept { return alloc_count_; }
    size_t free_count() const noexcept { return free_count_; }

private:
    struct Region {
        size_t offset;
        size_t size;
    };

    int invoke_free(void *ptr) noexcept {
        if (ptr == nullptr) return 0;
        if (status_free_ != nullptr) return status_free_(ctx_, ptr);
        if (free_ != nullptr) free_(ctx_, ptr);
        return 0;
    }

    AllocFn alloc_;
    FreeFn free_;
    StatusFreeFn status_free_{nullptr};
    void *ctx_;

    Region regions_[kMaxRegions]{};
    size_t region_count_{0};

    size_t cursor_{0};
    void *raw_base_{nullptr};
    size_t raw_size_{0};
    void *base_{nullptr};
    bool committed_{false};
    // True when committed via attach(): the backing buffer is externally
    // owned, so release() must not call free_().
    bool attached_{false};

    // A replacement backing held while the current one is still visible.
    // Non-null only between stage_replacement() and whichever of
    // publish_replacement() / abort_replacement() / release() ends it.
    void *staged_raw_{nullptr};
    size_t staged_raw_size_{0};
    void *staged_base_{nullptr};
    size_t staged_size_{0};

    size_t alloc_count_{0};
    size_t free_count_{0};
};

// A committed arena's base is sufficient for a consumer with precomputed offsets.
// The owner keeps the allocation and reservation table alive independently.
class DeviceArenaView {
public:
    explicit DeviceArenaView(void *base) noexcept :
        base_(static_cast<char *>(base)) {}
    DeviceArenaView(DeviceArena &arena) noexcept :
        DeviceArenaView(arena.region_ptr(0)) {}

    void *region_ptr(size_t offset) const noexcept { return base_ + offset; }

private:
    char *base_;
};

inline size_t DeviceArena::reserve(size_t size, size_t align) noexcept {
    assert(!committed_ && "DeviceArena::reserve() called after commit()");
    assert(region_count_ < kMaxRegions && "DeviceArena: exceeded kMaxRegions");
    assert(align > 0 && (align & (align - 1)) == 0 && "DeviceArena: align must be a power of two");
    cursor_ = (cursor_ + align - 1) & ~(align - 1);
    const size_t off = cursor_;
    regions_[region_count_++] = Region{off, size};
    cursor_ += size;
    return off;
}

inline void *DeviceArena::commit(size_t base_align) {
    if (committed_) return base_;
    assert(base_align > 0 && (base_align & (base_align - 1)) == 0 && "DeviceArena: base_align must be a power of two");
    // Allocate enough to fit the layout starting from any pointer returned by
    // the backend, then forward-align the visible base. Refuse sizes whose
    // forward-alignment padding would wrap size_t.
    if (cursor_ > SIZE_MAX - (base_align - 1)) return nullptr;
    raw_size_ = cursor_ + base_align - 1;
    raw_base_ = alloc_(ctx_, raw_size_);
    if (raw_base_ == nullptr) return nullptr;
    ++alloc_count_;
    const auto raw = reinterpret_cast<uintptr_t>(raw_base_);
    base_ = reinterpret_cast<void *>((raw + base_align - 1) & ~(static_cast<uintptr_t>(base_align) - 1));
    committed_ = true;
    return base_;
}

inline void DeviceArena::attach(void *external_base, size_t base_align) noexcept {
    // Re-attach (e.g. AICPU boot path attaches each run) is fine: only an
    // attached state can be "re-attached" — release() it first to keep
    // semantics tight. A real commit() (alloc-backed) must not be silently
    // dropped, so still trap on that.
    if (committed_) {
        assert(attached_ && "DeviceArena::attach() called after commit (only re-attach is allowed)");
        release();
    }
    // The external buffer must already be base_align-aligned by the caller —
    // forward-align in-place would shift the visible base off the address the
    // caller advertised (and that the prebuilt image was constructed for).
    // The checks below are promoted to unconditional aborts (rather than
    // plain assert()) because a misaligned attach silently produces a buffer
    // whose visible base disagrees with every offset the prebuilt image was
    // laid out against — release builds, which strip assert(), would still
    // run on a corrupted arena. Aborting at the breakage point is far cheaper
    // to triage than the downstream wild-pointer accesses.
    const auto raw = reinterpret_cast<uintptr_t>(external_base);
    const bool ok = (external_base != nullptr) && (base_align > 0) && ((base_align & (base_align - 1)) == 0) &&
                    ((raw & (static_cast<uintptr_t>(base_align) - 1)) == 0);
    if (!ok) {
        assert(false && "DeviceArena::attach(): null base, non-power-of-two align, or pre-alignment violated");
        std::abort();
    }
    base_ = external_base;
    raw_base_ = nullptr;
    raw_size_ = 0;
    committed_ = true;
    attached_ = true;
}

inline void *DeviceArena::region_ptr(size_t offset) const noexcept {
    assert(committed_ && "DeviceArena::region_ptr() called before commit()");
    return reinterpret_cast<char *>(base_) + offset;
}

inline size_t DeviceArena::region_size(size_t offset) const noexcept {
    for (size_t i = 0; i < region_count_; ++i) {
        if (regions_[i].offset == offset) return regions_[i].size;
    }
    return 0;
}

inline void *DeviceArena::stage_replacement(size_t size, size_t base_align) {
    assert(!attached_ && "DeviceArena::stage_replacement() on an attached arena");
    assert(staged_raw_ == nullptr && "DeviceArena: a staged replacement is already held");
    assert(base_align > 0 && (base_align & (base_align - 1)) == 0 && "DeviceArena: base_align must be a power of two");
    // Same sizing as commit(): enough to fit the layout from any pointer the
    // backend returns, then forward-align the visible base.
    //
    // A size whose forward-alignment padding would not fit in a size_t is
    // refused before the backend sees it: a wrapped raw_size asks for a small
    // block that the allocator can satisfy, and publication would then
    // advertise the unwrapped capacity against it.
    if (size > SIZE_MAX - (base_align - 1)) return nullptr;
    const size_t raw_size = size + base_align - 1;
    void *raw = alloc_(ctx_, raw_size);
    if (raw == nullptr) return nullptr;
    ++alloc_count_;
    staged_raw_ = raw;
    staged_raw_size_ = raw_size;
    staged_size_ = size;
    const auto addr = reinterpret_cast<uintptr_t>(raw);
    staged_base_ = reinterpret_cast<void *>((addr + base_align - 1) & ~(static_cast<uintptr_t>(base_align) - 1));
    return staged_base_;
}

inline void *DeviceArena::publish_replacement() noexcept {
    if (staged_raw_ == nullptr) return nullptr;
    void *superseded = raw_base_;
    raw_base_ = staged_raw_;
    raw_size_ = staged_raw_size_;
    base_ = staged_base_;
    regions_[0] = Region{0, staged_size_};
    region_count_ = 1;
    cursor_ = staged_size_;
    committed_ = true;
    attached_ = false;
    staged_raw_ = nullptr;
    staged_raw_size_ = 0;
    staged_base_ = nullptr;
    staged_size_ = 0;
    return superseded;
}

inline int DeviceArena::abort_replacement() noexcept {
    if (staged_raw_ == nullptr) return 0;
    const int rc = invoke_free(staged_raw_);
    ++free_count_;
    staged_raw_ = nullptr;
    staged_raw_size_ = 0;
    staged_base_ = nullptr;
    staged_size_ = 0;
    return rc;
}

inline void DeviceArena::abandon_staged_replacement() noexcept {
    staged_raw_ = nullptr;
    staged_raw_size_ = 0;
    staged_base_ = nullptr;
    staged_size_ = 0;
}

inline void *DeviceArena::detach_backing() noexcept {
    void *raw = attached_ ? nullptr : raw_base_;
    raw_base_ = nullptr;
    base_ = nullptr;
    raw_size_ = 0;
    cursor_ = 0;
    region_count_ = 0;
    committed_ = false;
    attached_ = false;
    return raw;
}

inline int DeviceArena::free_superseded(void *raw) noexcept {
    if (raw == nullptr) return 0;
    const int rc = invoke_free(raw);
    ++free_count_;
    return rc;
}

inline int DeviceArena::release() noexcept {
    const int staged_rc = abort_replacement();
    const bool staged_reset = simpler_error_requires_device_reset(staged_rc);
    int base_rc = 0;
    // attached arenas wrap externally-owned memory — never free.
    // After a reset-requiring staged release fault, abandon the base handle
    // without issuing a second backend free on the faulted device.
    if (raw_base_ != nullptr && !attached_ && !staged_reset) {
        base_rc = invoke_free(raw_base_);
        ++free_count_;
    }
    raw_base_ = nullptr;
    base_ = nullptr;
    raw_size_ = 0;
    cursor_ = 0;
    region_count_ = 0;
    committed_ = false;
    attached_ = false;
    if (staged_reset) return staged_rc;
    if (simpler_error_requires_device_reset(base_rc)) return base_rc;
    return staged_rc != 0 ? staged_rc : base_rc;
}

inline void DeviceArena::abandon_after_device_failure() noexcept {
    raw_base_ = nullptr;
    base_ = nullptr;
    raw_size_ = 0;
    cursor_ = 0;
    region_count_ = 0;
    committed_ = false;
    attached_ = false;
    staged_raw_ = nullptr;
    staged_raw_size_ = 0;
    staged_base_ = nullptr;
    staged_size_ = 0;
}
