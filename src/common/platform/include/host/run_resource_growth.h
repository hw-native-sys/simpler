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

inline GrowthAttempt classify_growth_refusal(WorkspaceManager::AcquireRefusal why) {
    using Refusal = WorkspaceManager::AcquireRefusal;
    if (why == Refusal::OverQuota || why == Refusal::BackendFailed) return GrowthAttempt::Refused;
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
    GrowthAttempt attempt_with_one_retry(bool rollback_before_retry, Attempt attempt, Reclaim reclaim) {
        const GrowthAttempt outcome = attempt();
        if (outcome != GrowthAttempt::Refused && outcome != GrowthAttempt::SpaceReturned) return outcome;
        if (admission_.enabled()) {
            if (rollback_before_retry) rollback_claims();
            reclaim();
        } else {
            // Fixed grants may relinquish unused split staging.
            std::size_t freed_bytes = 0;
            if (ledger_.reclaim_unused_staging(freed_bytes) != 0) return GrowthAttempt::Degraded;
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

private:
    WorkspaceManager &ledger_;
    AutoAdmissionState &admission_;
};
