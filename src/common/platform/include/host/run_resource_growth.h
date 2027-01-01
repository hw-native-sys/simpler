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
#include <type_traits>

#include "host/acl_error_names.h"
#include "host/auto_admission.h"
#include "host/workspace_manager.h"

/** What one growth attempt produced. */
enum class GrowthAttempt : uint8_t {
    /** The request was served. */
    Served,
    /** Refused, and returning storage could change the answer. */
    Refused,
    /** The refused attempt released its idle retained backing; a retry can use the returned bytes. */
    SpaceReturned,
    /**
     * Refused by a ledger that will publish nothing further. Neither a retry
     * nor a wait can differ, so this is the caller's own failure to report.
     */
    Degraded,
    /** Invalid request or ownership failure; returning bytes cannot repair it. */
    Failed,
};

inline GrowthAttempt classify_growth_refusal(WorkspaceManager::AcquireRefusal why, int platform_rc = 0) {
    using Refusal = WorkspaceManager::AcquireRefusal;
    if (why == Refusal::OverQuota) return GrowthAttempt::Refused;
    if (why == Refusal::BackendFailed) {
        return acl_error_is_retryable_capacity_failure(platform_rc) ? GrowthAttempt::Refused : GrowthAttempt::Failed;
    }
    if (why == Refusal::Degraded) return GrowthAttempt::Degraded;
    return GrowthAttempt::Failed;
}

/** The ledger tracks consumers. Admission owns the growth token and parked plans. */
class RunResourceGrowth {
public:
    RunResourceGrowth(WorkspaceManager &ledger, AutoAdmissionState &admission) :
        ledger_(ledger),
        admission_(admission) {}

    /**
     * Open or re-enter this slot's plan and take the endpoint's growth
     * permission, or report that it must wait.
     *
     * @return 0 when this plan may grow now, else a typed resource-wait code
     */
    int claim_permission(uint32_t slot, const WorkspaceManager::Run &run, AutoAdmissionState::Phase phase);

    /** Whether a waiting plan may not yet try again. */
    bool still_blocked(uint32_t slot, AutoAdmissionState::Phase phase);

    /** Give back every reference this thread's abandoned transaction took. */
    void rollback_claims();

    // A refused transaction returns its staged claims before automatic
    // admission reclaims idle staging and obsolete workspace generations.
    template <typename Attempt, typename Reclaim>
    GrowthAttempt attempt_with_one_retry(
        bool rollback_before_retry, Attempt attempt, Reclaim reclaim, int *reclaim_rc_out = nullptr
    ) {
        if (reclaim_rc_out != nullptr) *reclaim_rc_out = 0;
        const GrowthAttempt outcome = attempt();
        if (outcome != GrowthAttempt::Refused && outcome != GrowthAttempt::SpaceReturned) return outcome;
        if (admission_.enabled()) {
            if (rollback_before_retry) rollback_claims();
            if constexpr (std::is_same_v<decltype(reclaim()), int>) {
                const int rc = reclaim();
                if (reclaim_rc_out != nullptr) *reclaim_rc_out = rc;
                if (rc != 0) return GrowthAttempt::Degraded;
            } else {
                reclaim();
            }
        } else {
            // Fixed grants may relinquish unused split staging.
            std::size_t freed_bytes = 0;
            const int rc = ledger_.reclaim_unused_staging(freed_bytes);
            if (reclaim_rc_out != nullptr) *reclaim_rc_out = rc;
            if (rc != 0) return GrowthAttempt::Degraded;
            if (freed_bytes == 0 && outcome != GrowthAttempt::SpaceReturned) return outcome;
            if (rollback_before_retry) rollback_claims();
        }
        return attempt();
    }

    /**
     * Turn a refused growth into a bounded wait on named consumers, into a
     * failure when there is nothing left to wait for, or into nothing when the
     * caller must report its own failure.
     *
     * A degraded ledger is the last case and is decided here rather than at
     * each growth point: it will publish nothing further, so no holder's
     * retirement can change its answer and parking on one would be a wait that
     * never ends. An endpoint that does not measure itself is the same case for
     * a different reason — it has no plan to park.
     *
     * @return a typed resource-wait or resource-unavailable code, or 0 when the
     *         caller owns reporting the failure
     */
    int report_refusal(uint32_t slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome);

    /**
     * Resolve a refused growth into its final status code across both automatic
     * admission and fixed-grant modes.
     *
     * Explicit device-reset faults (`acl_error_requires_device_reset`) and
     * degraded ledgers bypass automatic admission waits and resource-unavailable
     * mapping, returning `fallback_rc`. Otherwise, automatic mode delegates to
     * `report_refusal`, and fixed-grant mode classifies quota exhaustion and
     * explicit backend OOM (`acl_error_is_oom`) as RESOURCE_UNAVAILABLE while
     * keeping generic backend errors as `fallback_rc`.
     */
    int resolve_refusal(
        uint32_t slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome,
        WorkspaceManager::AcquireRefusal refusal_reason, int platform_rc = 0, int fallback_rc = PTO_RUNTIME_ERR_INTERNAL
    );

private:
    WorkspaceManager &ledger_;
    AutoAdmissionState &admission_;
};
