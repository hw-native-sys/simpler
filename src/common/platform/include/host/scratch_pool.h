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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "host/acl_error_names.h"
#include "host/raii_scope_guard.h"
#include "runtime_c_api.h"
#include "utils/device_arena.h"

// Generation-safe monotonic high-water scratch pool for an ordered execution
// context. Requests covered by the current generation reuse its backing with
// zero allocation. Larger requests stage a replacement generation while
// keeping superseded generations pinned until every lease on them retires;
// reclamation runs only on explicit device-attached paths, never from
// `release()`.
class ScratchPool {
public:
    using AllocFn = DeviceArena::AllocFn;
    using FreeFn = DeviceArena::FreeFn;
    using StatusFreeFn = DeviceArena::StatusFreeFn;
    using RetireFn = std::function<void(void *raw)>;
    // Invoked after a fresh backing allocation succeeds and before the new
    // generation becomes current. Returning non-zero aborts publication while
    // keeping the existing generation untouched.
    using PublishFn = std::function<int(void *raw, std::shared_ptr<const void> *backing_out)>;

    struct Lease {
        void *base{nullptr};
        size_t capacity{0};
        void *raw{nullptr};
        uint64_t generation_id{0};
        bool provisional{false};
        bool valid() const noexcept { return base != nullptr; }
    };

    ScratchPool(AllocFn alloc, FreeFn free_fn, void *ctx, RetireFn retire = {}) :
        alloc_(alloc),
        free_(free_fn),
        ctx_(ctx),
        retire_(std::move(retire)) {}
    ScratchPool(AllocFn alloc, StatusFreeFn free_fn, void *ctx, RetireFn retire = {}) :
        alloc_(alloc),
        free_(nullptr),
        status_free_(free_fn),
        ctx_(ctx),
        retire_(std::move(retire)) {}
    ~ScratchPool() { reset(); }
    ScratchPool(const ScratchPool &) = delete;
    ScratchPool &operator=(const ScratchPool &) = delete;

    // Fast-path reuse: atomically verify coverage and take a lease on `current_`
    // under `mutex_` without entering the growth admission path. When
    // `provisional` is true and `current_` is still an uncommitted growth,
    // joins as a provisional consumer so predecessor protection holds until at
    // least one consumer commits or the final provisional consumer rolls back.
    bool try_acquire_existing(size_t required_bytes, Lease *out, bool provisional = false) {
        if (out == nullptr || required_bytes == 0) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (!current_ || current_->capacity < required_bytes) return false;
        ++current_->live_leases;
        bool lease_provisional = false;
        if (current_->provisional) {
            if (provisional) {
                ++current_->provisional_leases;
                lease_provisional = true;
            } else {
                current_->provisional = false;
                (void)unpin_superseded_locked(current_->generation_id);
            }
        }
        *out = {current_->base, current_->capacity, current_->raw, current_->generation_id, lease_provisional};
        return true;
    }

    // Acquire a lease covering at least `required_bytes`.
    // When `alloc_bytes > required_bytes` and growth is required, tries
    // `alloc_bytes` first and falls back to exact `required_bytes` if the
    // quantized allocation fails. When `defer_reclaim` is true, pins the
    // immediate superseded predecessor until `commit_growth` or
    // `rollback_unused_growth` settles the enclosing transaction.
    int acquire(
        size_t required_bytes, Lease *out, size_t alloc_bytes = 0, const PublishFn &on_new_generation = {},
        bool *grew_out = nullptr, bool defer_reclaim = false, const std::function<bool()> &allow_required_fallback = {},
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
    ) {
        if (grew_out != nullptr) *grew_out = false;
        simpler::DeviceReleaseOutcome local_release;
        auto publish_release_outcome = RAIIScopeGuard([&]() {
            if (release_outcome_out != nullptr) (void)release_outcome_out->merge(local_release);
        });
        constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;
        if (out == nullptr || required_bytes == 0 || required_bytes > SIZE_MAX - kAlignPad) {
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        const size_t target_bytes =
            (alloc_bytes > required_bytes && alloc_bytes <= SIZE_MAX - kAlignPad) ? alloc_bytes : required_bytes;

        std::lock_guard<std::mutex> lock(mutex_);
        if (current_ && current_->capacity >= required_bytes) {
            ++current_->live_leases;
            bool lease_provisional = false;
            if (current_->provisional) {
                if (defer_reclaim) {
                    ++current_->provisional_leases;
                    lease_provisional = true;
                } else {
                    current_->provisional = false;
                    (void)unpin_superseded_locked(current_->generation_id);
                }
            }
            *out = {current_->base, current_->capacity, current_->raw, current_->generation_id, lease_provisional};
            return 0;
        }

        try {
            // Drop any drained superseded generations before requesting new
            // backing so their backing leases or device memory can be reclaimed
            // before growth allocation runs. Stop before allocating if a reset
            // fault occurred during retirement.
            reclaim_retired_locked(&local_release);
            if (local_release.has_reset()) return local_release.reset_error;
            // Reserve the retired slot before allocating device storage so
            // superseding `current_` after commit cannot throw.
            if (current_) retired_.reserve(retired_.size() + 1);
            auto next = status_free_ != nullptr ?
                            std::make_unique<Generation>(alloc_, status_free_, ctx_, next_generation_id_) :
                            std::make_unique<Generation>(alloc_, free_, ctx_, next_generation_id_);
            auto abort_next = RAIIScopeGuard([&]() {
                if (!next) return;
                if (local_release.has_reset()) abandon_generation_locked(*next);
                else (void)local_release.record(release_generation_locked(*next));
            });

            auto try_commit = [&](size_t bytes) -> void * {
                if (bytes > SIZE_MAX - kAlignPad) return nullptr;
                (void)local_release.record(next->arena.release());
                if (local_release.has_reset()) return nullptr;
                next->arena.reserve(bytes, DeviceArena::kDefaultBaseAlign);
                return next->arena.commit(DeviceArena::kDefaultBaseAlign);
            };

            size_t committed_bytes = target_bytes;
            void *base = nullptr;
            if (target_bytes > required_bytes) {
                try {
                    base = try_commit(target_bytes);
                } catch (...) {
                    (void)local_release.record(next->arena.release());
                    base = nullptr;
                }
                if (base == nullptr && local_release.first_error == 0 && !local_release.has_reset() &&
                    (!allow_required_fallback || allow_required_fallback())) {
                    committed_bytes = required_bytes;
                    base = try_commit(required_bytes);
                }
            } else {
                base = try_commit(required_bytes);
            }
            if (base == nullptr) {
                return local_release.has_reset() ? local_release.reset_error : PTO_RUNTIME_ERR_INTERNAL;
            }
            next->base = base;
            next->capacity = committed_bytes;
            next->raw = next->arena.raw_backing();

            if (on_new_generation) {
                const int publish_rc = on_new_generation(next->raw, &next->backing_lease);
                if (publish_rc != 0) {
                    if (acl_error_requires_device_reset(publish_rc)) (void)local_release.record(publish_rc);
                    abort_next.dismiss();
                    if (local_release.has_reset()) abandon_generation_locked(*next);
                    else (void)local_release.record(release_generation_locked(*next));
                    return local_release.has_reset() ? local_release.reset_error : publish_rc;
                }
            }

            abort_next.dismiss();
            ++next_generation_id_;
            ++allocations_;
            next->live_leases = 1;
            next->provisional = defer_reclaim;
            next->provisional_leases = defer_reclaim ? 1u : 0u;
            if (current_) {
                if (defer_reclaim) {
                    next->superseded_generation_id = current_->generation_id;
                    ++current_->rollback_pins;
                }
                retired_.push_back(std::move(current_));
            }
            current_ = std::move(next);
            if (!defer_reclaim) reclaim_retired_locked(&local_release);
            *out = {current_->base, current_->capacity, current_->raw, current_->generation_id, defer_reclaim};
            if (grew_out != nullptr) *grew_out = true;
            return 0;
        } catch (...) {
            return local_release.has_reset() ? local_release.reset_error : PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    // Finalize a deferred-reclaim growth after peer regions commit, marking the
    // generation committed, unpinning its superseded predecessor, and reclaiming
    // any drained generations.
    size_t commit_growth(
        const Lease &lease, simpler::DeviceReleaseOutcome *release_outcome_out = nullptr,
        bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        if (!lease.valid() || lease.generation_id == 0) return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        if (Generation *gen = find_generation_locked(lease.generation_id); gen != nullptr) {
            if (lease.provisional && gen->provisional_leases != 0) --gen->provisional_leases;
            gen->provisional = false;
        }
        (void)unpin_superseded_locked(lease.generation_id);
        return reclaim_retired_locked(release_outcome_out, should_stop, stop_ctx);
    }

    // Undo a deferred-reclaim growth when an enclosing transaction fails before
    // peer regions commit. Restores the immediate predecessor when `current_` is
    // still provisional (no consumer has committed it) and this lease is its
    // final live owner; if another provisional consumer still holds `current_`,
    // keeps the predecessor pinned until either a consumer commits or the final
    // provisional consumer rolls back. When `abandon_device_storage` is true
    // (poisoned device), detaches the candidate arena without issuing backend
    // frees and leaves retired generations alone. Templated on `RestoreFn` so
    // destructor-driven rollback never allocates a `std::function` wrapper.
    template <typename RestoreFn>
    bool rollback_unused_growth(
        const Lease &lease, RestoreFn &&on_restore, bool abandon_device_storage = false,
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
    ) {
        if (!lease.valid() || lease.generation_id == 0) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        simpler::DeviceReleaseOutcome local_release;
        if (release_outcome_out != nullptr) (void)local_release.merge(*release_outcome_out);
        bool restored = false;
        if (current_ && current_->generation_id == lease.generation_id && current_->provisional &&
            current_->live_leases == 1) {
            uint64_t prev_id = unpin_one_locked(lease.generation_id);
            if (abandon_device_storage || local_release.has_reset()) abandon_generation_locked(*current_);
            else (void)local_release.record(release_generation_locked(*current_));
            current_.reset();
            // Unwind past any retired ancestors that were themselves provisional
            // and never committed (live_leases == 0 and no remaining rollback pins)
            // so chained concurrent growth failures restore the last committed or
            // still-live generation rather than promoting a failed candidate.
            while (prev_id != 0) {
                auto it = retired_.begin();
                for (; it != retired_.end(); ++it) {
                    if ((*it)->generation_id == prev_id) break;
                }
                if (it == retired_.end()) break;
                if ((*it)->provisional && (*it)->live_leases == 0 && (*it)->rollback_pins == 0) {
                    const uint64_t next_prev = unpin_one_locked(prev_id);
                    std::unique_ptr<Generation> dead = std::move(*it);
                    retired_.erase(it);
                    if (abandon_device_storage || local_release.has_reset()) abandon_generation_locked(*dead);
                    else (void)local_release.record(release_generation_locked(*dead));
                    prev_id = next_prev;
                    continue;
                }
                current_ = std::move(*it);
                retired_.erase(it);
                if (current_->raw != nullptr) {
                    try {
                        on_restore(current_->raw);
                    } catch (...) {}
                }
                break;
            }
            restored = true;
        } else if (current_ && current_->generation_id == lease.generation_id) {
            if (lease.provisional && current_->provisional_leases != 0) --current_->provisional_leases;
            if (current_->live_leases != 0) --current_->live_leases;
            // Only unpin the predecessor once a committed consumer exists or no
            // provisional consumers remain on `current_`.
            if (!current_->provisional || current_->provisional_leases == 0) {
                (void)unpin_superseded_locked(lease.generation_id);
            }
        } else {
            for (auto &gen : retired_) {
                if (gen->generation_id == lease.generation_id) {
                    if (lease.provisional && gen->provisional_leases != 0) --gen->provisional_leases;
                    if (gen->live_leases != 0) --gen->live_leases;
                    // Never clear `gen->provisional` on rollback: a newer provisional
                    // successor still holding a rollback pin on `gen` must know `gen`
                    // never committed so its own rollback unwinds past `gen` to the
                    // committed ancestor. Only unpin `gen`'s predecessor once `gen`
                    // has neither live leases nor successor rollback pins.
                    if (gen->live_leases == 0 && gen->rollback_pins == 0) {
                        (void)unpin_superseded_locked(lease.generation_id);
                    }
                    break;
                }
            }
        }
        if (!abandon_device_storage && !local_release.has_reset()) {
            reclaim_retired_locked(&local_release);
        }
        if (release_outcome_out != nullptr) (void)release_outcome_out->merge(local_release);
        return restored;
    }

    bool rollback_unused_growth(
        const Lease &lease, std::nullptr_t, bool abandon_device_storage = false,
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
    ) {
        return rollback_unused_growth(lease, [](void *) noexcept {}, abandon_device_storage, release_outcome_out);
    }

    bool rollback_unused_growth(
        const Lease &lease, bool abandon_device_storage = false,
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
    ) {
        return rollback_unused_growth(lease, [](void *) noexcept {}, abandon_device_storage, release_outcome_out);
    }

    // Decrement the lease's generation count without performing device frees.
    // Safe to invoke from off-device-thread destructors.
    void release(const Lease &lease) {
        if (!lease.valid() || lease.generation_id == 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (Generation *gen = find_generation_locked(lease.generation_id); gen != nullptr) {
            if (lease.provisional && gen->provisional_leases != 0) --gen->provisional_leases;
            if (gen->live_leases != 0) --gen->live_leases;
            if (gen->live_leases == 0) {
                const bool is_retired = !current_ || current_->generation_id != gen->generation_id;
                if (!is_retired || gen->rollback_pins == 0) {
                    if (!is_retired) gen->provisional = false;
                    if (gen->superseded_generation_id != 0) (void)unpin_superseded_locked(lease.generation_id);
                }
            }
        }
    }

    // Release every superseded generation whose live lease count has reached 0.
    // Must be called from a device-attached reclaim or preparation path.
    size_t reclaim_retired(
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        return reclaim_retired_locked(release_outcome_out, should_stop, stop_ctx);
    }

    bool covers(size_t bytes) const {
        if (bytes == 0) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        return current_ && current_->capacity >= bytes;
    }
    size_t capacity() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_ ? current_->capacity : 0;
    }
    void *current_base() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_ ? current_->base : nullptr;
    }
    void *current_raw() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_ ? current_->raw : nullptr;
    }
    size_t live_leases() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t total = current_ ? current_->live_leases : 0;
        for (const auto &gen : retired_)
            total += gen->live_leases;
        return total;
    }
    size_t allocation_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return allocations_;
    }
    size_t retired_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return retired_.size();
    }

    // Context teardown releases every generation, after all device users finish.
    void reset(
        simpler::DeviceReleaseOutcome *release_outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        simpler::DeviceReleaseOutcome local_release;
        if (release_outcome_out != nullptr) (void)local_release.merge(*release_outcome_out);
        auto stopped = [&]() {
            return local_release.has_reset() || (should_stop != nullptr && should_stop(stop_ctx));
        };
        for (auto &gen : retired_) {
            if (stopped()) abandon_generation_locked(*gen);
            else (void)local_release.record(release_generation_locked(*gen));
        }
        retired_.clear();
        if (current_) {
            if (stopped()) abandon_generation_locked(*current_);
            else (void)local_release.record(release_generation_locked(*current_));
            current_.reset();
        }
        if (release_outcome_out != nullptr) (void)release_outcome_out->merge(local_release);
    }
    void abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto &gen : retired_) {
            gen->backing_lease.reset();
            gen->arena.abandon_after_device_failure();
        }
        retired_.clear();
        if (current_) {
            current_->backing_lease.reset();
            current_->arena.abandon_after_device_failure();
            current_.reset();
        }
    }

private:
    struct Generation {
        Generation(AllocFn alloc, FreeFn free_fn, void *ctx, uint64_t id) noexcept :
            arena(alloc, free_fn, ctx),
            generation_id(id) {}
        Generation(AllocFn alloc, StatusFreeFn free_fn, void *ctx, uint64_t id) noexcept :
            arena(alloc, free_fn, ctx),
            generation_id(id) {}
        DeviceArena arena;
        void *base{nullptr};
        size_t capacity{0};
        void *raw{nullptr};
        uint64_t generation_id{0};
        size_t live_leases{0};
        bool provisional{false};
        size_t provisional_leases{0};
        uint64_t superseded_generation_id{0};
        uint32_t rollback_pins{0};
        std::shared_ptr<const void> backing_lease;
    };

    Generation *find_generation_locked(uint64_t generation_id) noexcept {
        if (current_ && current_->generation_id == generation_id) return current_.get();
        for (auto &gen : retired_) {
            if (gen->generation_id == generation_id) return gen.get();
        }
        return nullptr;
    }

    uint64_t unpin_one_locked(uint64_t generation_id) noexcept {
        Generation *owner = find_generation_locked(generation_id);
        if (owner == nullptr || owner->superseded_generation_id == 0) return 0;
        const uint64_t prev_id = std::exchange(owner->superseded_generation_id, 0);
        for (auto &gen : retired_) {
            if (gen->generation_id == prev_id) {
                if (gen->rollback_pins != 0) --gen->rollback_pins;
                break;
            }
        }
        return prev_id;
    }

    uint64_t unpin_superseded_locked(uint64_t generation_id) noexcept {
        const uint64_t prev_id = unpin_one_locked(generation_id);
        uint64_t cursor = prev_id;
        while (cursor != 0) {
            Generation *prev = find_generation_locked(cursor);
            if (prev == nullptr) break;
            const bool retired_dead_provisional = (!current_ || current_->generation_id != prev->generation_id) &&
                                                  prev->provisional && prev->live_leases == 0 &&
                                                  prev->rollback_pins == 0;
            if (!retired_dead_provisional || prev->superseded_generation_id == 0) break;
            cursor = unpin_one_locked(prev->generation_id);
        }
        return prev_id;
    }

    void abandon_generation_locked(Generation &gen) noexcept {
        void *const raw = gen.raw;
        gen.arena.abandon_after_device_failure();
        if (raw != nullptr && retire_) {
            try {
                retire_(raw);
            } catch (...) {}
        }
        gen.backing_lease.reset();
        gen.base = nullptr;
        gen.raw = nullptr;
        gen.capacity = 0;
        gen.live_leases = 0;
        gen.provisional = false;
        gen.provisional_leases = 0;
        gen.superseded_generation_id = 0;
        gen.rollback_pins = 0;
    }

    int release_generation_locked(Generation &gen) noexcept {
        void *const raw = gen.raw;
        // Release the arena handle BEFORE unpublishing or dropping the backing
        // lease: for a WorkspaceManager-managed pool, `free_` checks
        // `workspace_.owns(raw)` to skip freeing managed blocks, so `raw` must
        // stay non-reclaimable in the ledger until `gen.arena.release()` returns.
        const int rc = gen.arena.release();
        if (raw != nullptr && retire_) {
            try {
                retire_(raw);
            } catch (...) {}
        }
        gen.backing_lease.reset();
        gen.base = nullptr;
        gen.raw = nullptr;
        gen.capacity = 0;
        gen.live_leases = 0;
        gen.provisional = false;
        gen.provisional_leases = 0;
        gen.superseded_generation_id = 0;
        gen.rollback_pins = 0;
        return rc;
    }

    size_t reclaim_retired_locked(
        simpler::DeviceReleaseOutcome *outcome = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) noexcept {
        simpler::DeviceReleaseOutcome local;
        simpler::DeviceReleaseOutcome *const effective = outcome != nullptr ? outcome : &local;
        auto stopped = [&]() {
            return effective->has_reset() || (should_stop != nullptr && should_stop(stop_ctx));
        };
        size_t reclaimed = 0;
        bool made_progress = true;
        while (made_progress && !stopped()) {
            made_progress = false;
            for (auto it = retired_.begin(); it != retired_.end();) {
                if (stopped()) break;
                if ((*it)->live_leases != 0 || (*it)->rollback_pins != 0) {
                    ++it;
                    continue;
                }
                if ((*it)->superseded_generation_id != 0) {
                    (void)unpin_superseded_locked((*it)->generation_id);
                }
                const int rc = release_generation_locked(**it);
                it = retired_.erase(it);
                ++reclaimed;
                made_progress = true;
                if (!effective->record(rc)) break;
            }
        }
        return reclaimed;
    }

    AllocFn alloc_;
    FreeFn free_;
    StatusFreeFn status_free_{nullptr};
    void *ctx_;
    RetireFn retire_;
    mutable std::mutex mutex_;
    std::unique_ptr<Generation> current_;
    std::vector<std::unique_ptr<Generation>> retired_;
    uint64_t next_generation_id_{1};
    size_t allocations_{0};
};
