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

#include "host/acl_error_names.h"
#include "host/raii_scope_guard.h"
#include "runtime_c_api.h"
#include "utils/device_arena.h"

/**
 * The replacement transaction one `setup_static_arena` call performs over the
 * pooled arena regions of a single bank.
 *
 * A region is backed by exactly one allocation, so growing it means allocating
 * a replacement. The transaction stages every replacement it needs before
 * publishing any of them, which is what makes a failed allocation leave the
 * caller's addresses and capacities exactly as they were: an arena's base,
 * region table and committed flag answer from the current backing until
 * publication, and no cached size is written before it.
 *
 * The cost of that ordering is occupancy. A region being replaced holds its
 * old and new backing at the same time, from the first staging until
 * publication frees the superseded block — so a layout that a free-first
 * sequence could have fitted into the remaining device memory can be refused
 * here. The window spans the whole transaction, not one region's replacement,
 * and a superseded block whose free fails stays charged to the allocator until
 * the existing finalize/abandon path retires it.
 *
 * `requested_size == 0` means the region holds nothing. Its release is
 * deferred to publication for the same reason a replacement is: a peer's
 * allocation failure must not have cleared it.
 */

/** Upper bound on the regions one transaction covers; a bank has three. */
inline constexpr size_t kMaxArenaTransactionRegions = 4;

/**
 * A block a region stops being published at, and which of the two boundaries
 * ended the claim.
 *
 * Only a caller that owns its allocations beyond the arena needs these. The
 * third way a region's backing changes — a replacement that published — is not
 * reported here: the arena then holds the new block, so the owner settles the
 * generation it replaced against that new base rather than against an event.
 */
enum class ArenaRegionDisposition {
    // Staged for this region and then dropped, because a peer region's staging
    // failed. It never became the generation the region publishes, and no
    // consumer of this transaction's plan ever saw it.
    StageAborted,
    // The region was asked to hold nothing and detached this block. The region
    // is published at no address at all until it republishes.
    Detached,
};

struct ArenaRegionRequest {
    DeviceArena *arena;
    // The capacity the caller publishes for this region. Written only on
    // publication.
    size_t *cached_size;
    size_t requested_size;
    const char *name;
    // Announced immediately before this region's backing is staged, for a
    // caller whose allocation callback needs to know which region is asking —
    // the callback's own arguments carry only a byte count. Null when the
    // caller has no such need, which is every caller that owns one pool.
    void (*announce)(void *ctx, size_t region_index){nullptr};
    void *announce_ctx{nullptr};
    // Reported when this region gives up a block, before the free callback that
    // would release it. The free callback alone cannot carry this: a caller that
    // owns the allocation refuses every free it makes, and the same callback
    // serves a stage abort, a superseded backing and a teardown — which mean
    // different things to an owner. Null when the caller's allocations are the
    // arena's to free, which is every caller that keeps no ledger of its own.
    void (*disposition)(void *ctx, size_t region_index, ArenaRegionDisposition what, void *base){nullptr};
    void *disposition_ctx{nullptr};
};

enum class ArenaRegionAction {
    // The committed backing already covers the request, or nothing is
    // committed and nothing is asked for. No allocation, no free.
    Keep,
    // Needs a replacement backing.
    Replace,
    // Committed, and asked to hold nothing.
    Release,
};

/**
 * What `request` needs, decided from state the transaction has not mutated.
 *
 * Reading this for every region before staging anything is what lets the
 * transaction know its whole plan while every arena is still untouched.
 */
inline ArenaRegionAction arena_region_action(const ArenaRegionRequest &request) {
    const DeviceArena &arena = *request.arena;
    if (request.requested_size == 0) {
        return (arena.is_committed() && *request.cached_size != 0) ? ArenaRegionAction::Release :
                                                                     ArenaRegionAction::Keep;
    }
    if (arena.is_committed() && request.requested_size <= *request.cached_size) return ArenaRegionAction::Keep;
    return ArenaRegionAction::Replace;
}

struct ArenaTransactionResult {
    // Whether the plan took effect. False means every arena still holds the
    // base, region table and cached size it had on entry.
    bool published{false};
    // Which region's staging allocation failed, or -1 when none did.
    int failed_region{-1};
    // How many regions changed base or were released. A cache keyed on a
    // region base stays valid while this is zero.
    size_t changed_regions{0};
    // Explicit release status from any aborted staged or superseded blocks.
    simpler::DeviceReleaseOutcome release_outcome{};
};

/**
 * Stage every replacement, publish them together, then free what they
 * superseded.
 *
 * On a staging failure only this call's staged blocks are freed; `requests`
 * and their arenas are left as they were found, including a region whose
 * request was zero. Publication allocates nothing and cannot throw, so no
 * region can be left half-installed. Any release status from aborted staged or
 * superseded blocks is recorded in `ArenaTransactionResult::release_outcome`
 * (and merged into `release_outcome_out` when supplied, including across
 * throwing allocations); a failed superseded free keeps the block charged to
 * the allocator and does not roll back publication.
 */
inline ArenaTransactionResult run_arena_replacement_transaction(
    ArenaRegionRequest *requests, size_t count, size_t base_align = DeviceArena::kDefaultBaseAlign,
    simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
) {
    ArenaTransactionResult result;
    if (release_outcome_out != nullptr) (void)result.release_outcome.merge(*release_outcome_out);
    // Nothing was staged, so no region failed: `failed_region` stays -1 and the
    // caller's log does not name a region for what is an argument error.
    if (requests == nullptr || count == 0 || count > kMaxArenaTransactionRegions) return result;

    ArenaRegionAction actions[kMaxArenaTransactionRegions] = {};
    for (size_t i = 0; i < count; ++i)
        actions[i] = arena_region_action(requests[i]);

    // Roll back staged candidates explicitly before returning (never relying on
    // NRVO so `result.release_outcome` is complete even under
    // `-fno-elide-constructors`), and keep a scope guard for throwing allocs.
    auto abort_staged = [&]() {
        for (size_t i = 0; i < count; ++i) {
            void *staged = requests[i].arena->staged_raw_backing();
            // A staged block that is the block this region is already committed
            // at is no new generation to give up: the caller's allocator handed
            // the same allocation back because it already covered the request,
            // and abandoning that claim would abandon the region's own backing.
            if (staged != nullptr && staged != requests[i].arena->raw_backing() && requests[i].disposition != nullptr) {
                requests[i].disposition(requests[i].disposition_ctx, i, ArenaRegionDisposition::StageAborted, staged);
            }
            if (result.release_outcome.has_reset()) {
                requests[i].arena->abandon_staged_replacement();
            } else {
                (void)result.release_outcome.record(requests[i].arena->abort_replacement());
            }
        }
        if (release_outcome_out != nullptr) (void)release_outcome_out->merge(result.release_outcome);
    };
    auto staged_guard = RAIIScopeGuard([&]() {
        abort_staged();
    });

    for (size_t i = 0; i < count; ++i) {
        if (actions[i] != ArenaRegionAction::Replace) continue;
        if (requests[i].announce != nullptr) requests[i].announce(requests[i].announce_ctx, i);
        if (requests[i].arena->stage_replacement(requests[i].requested_size, base_align) != nullptr) continue;
        result.failed_region = static_cast<int>(i);
        staged_guard.dismiss();
        abort_staged();
        return result;
    }
    staged_guard.dismiss();

    void *superseded[kMaxArenaTransactionRegions] = {};
    for (size_t i = 0; i < count; ++i) {
        if (actions[i] == ArenaRegionAction::Replace) {
            superseded[i] = requests[i].arena->publish_replacement();
            *requests[i].cached_size = requests[i].requested_size;
            ++result.changed_regions;
        } else if (actions[i] == ArenaRegionAction::Release) {
            superseded[i] = requests[i].arena->detach_backing();
            *requests[i].cached_size = 0;
            ++result.changed_regions;
        }
    }
    result.published = true;

    for (size_t i = 0; i < count; ++i) {
        // Before the free, so an owner that refuses the free has already
        // recorded that this region no longer publishes the block.
        if (superseded[i] != nullptr && actions[i] == ArenaRegionAction::Release &&
            requests[i].disposition != nullptr) {
            requests[i].disposition(requests[i].disposition_ctx, i, ArenaRegionDisposition::Detached, superseded[i]);
        }
        if (superseded[i] != nullptr && !result.release_outcome.has_reset()) {
            (void)result.release_outcome.record(requests[i].arena->free_superseded(superseded[i]));
        }
    }
    if (release_outcome_out != nullptr) (void)release_outcome_out->merge(result.release_outcome);
    return result;
}

struct BankArenaSetupOutcome {
    // What the caller returns. A staging failure is an error rather than a
    // success at the capacity the bank already had.
    int rc{PTO_RUNTIME_ERR_INTERNAL};
    ArenaTransactionResult transaction{};
};

inline BankArenaSetupOutcome run_bank_arena_setup(
    ArenaRegionRequest *requests, size_t count, size_t base_align = DeviceArena::kDefaultBaseAlign,
    simpler::DeviceReleaseOutcome *release_outcome_out = nullptr
) {
    BankArenaSetupOutcome outcome;
    outcome.transaction = run_arena_replacement_transaction(requests, count, base_align, release_outcome_out);
    if (outcome.transaction.published) outcome.rc = 0;
    return outcome;
}
