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

#include "host/run_resource_growth.h"

#include "common/unified_log.h"
#include "runtime_c_api.h"

int RunResourceGrowth::claim_permission(
    uint32_t slot, const WorkspaceManager::Run &run, AutoAdmissionState::Phase phase
) {
    if (!admission_.enabled()) return 0;
    admission_.begin_plan(slot, run, phase);
    if (still_blocked(slot, phase)) return SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    if (admission_.acquire_growth_token(slot) == AutoAdmissionState::Growth::WaitForToken) {
        // One grower per endpoint: two plans replacing regions at once would
        // each hold their old blocks beside their new ones, so neither would be
        // asking the allocator the question it answers, and a refusal could not
        // be attributed to either shortfall.
        admission_.note_parked(slot, AutoAdmissionState::Park::Token);
        return SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    }
    return 0;
}

bool RunResourceGrowth::still_blocked(uint32_t slot, AutoAdmissionState::Phase phase) {
    const AutoAdmissionState::Park parked = admission_.parked(slot);
    if (parked == AutoAdmissionState::Park::None) return false;
    if (parked == AutoAdmissionState::Park::Token) {
        if (admission_.token_held_by_other(slot)) return true;
        admission_.note_parked(slot, AutoAdmissionState::Park::None);
        return false;
    }
    // Waiting on bytes: only the finish of an identity this plan captured when
    // it first could not proceed releases it, and each identity is spent once.
    // An unrelated run finishing changes nothing here, and a run that starts
    // afterwards is not added — so the waits are bounded by the set's own size.
    return !admission_.consume_finished_holder(slot, phase, [this](const WorkspaceManager::Run &holder) {
        return ledger_.holds_references(holder);
    });
}

void RunResourceGrowth::rollback_claims() {
    if (!AutoAdmissionState::has_claim_scope()) return;
    // Only the failed transaction's claims go back. The run may still need
    // its input staging to resume a parked plan, and previously published
    // arena regions keep their ownership across the failed attempt.
    auto &claims = AutoAdmissionState::claims();
    for (auto it = claims.rbegin(); it != claims.rend(); ++it) {
        if (!ledger_.release_ref(it->base, it->run, !it->was_region_backing)) {
            LOG_ERROR("workspace rollback: the ledger no longer holds %p, which this transaction claimed", it->base);
        }
    }
    claims.clear();
}

int RunResourceGrowth::report_refusal(
    uint32_t slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome
) {
    rollback_claims();
    if (!admission_.enabled() || outcome != GrowthAttempt::Refused || ledger_.degraded()) return 0;
    // Every holder on this endpoint, not only the holders of the regions this
    // plan is short of: the blocks are charged against one device allocator, so
    // a predecessor occupying another set holds bytes this request can receive.
    // Its region keys are that set's and never the candidate's, and a set being
    // offered for the first time has no prior holder of its own keys at all.
    if (admission_.capture_wait_set(slot, phase, ledger_.eligible_holders())) {
        const auto pending = admission_.pending_wait_set(slot, phase);
        LOG_INFO(
            "run resources: slot %u needs %zu more bytes than this endpoint can take now; waiting for %zu launched "
            "consumer(s) on this endpoint to finish",
            slot, shortfall, pending.size()
        );
        admission_.note_parked(slot, AutoAdmissionState::Park::Bytes);
        return SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    }
    LOG_ERROR(
        "run resources: slot %u cannot take %zu bytes, and no launched consumer remains on this endpoint whose "
        "finish could supply them",
        slot, shortfall
    );
    return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
}

int RunResourceGrowth::resolve_refusal(
    uint32_t slot, AutoAdmissionState::Phase phase, std::size_t shortfall, GrowthAttempt outcome,
    WorkspaceManager::AcquireRefusal refusal_reason, int platform_rc, int fallback_rc
) {
    const GrowthAttempt effective_outcome = ledger_.degraded() ? GrowthAttempt::Degraded :
                                            (refusal_reason == WorkspaceManager::AcquireRefusal::BackendFailed &&
                                             !acl_error_is_retryable_capacity_failure(platform_rc)) ?
                                                                 GrowthAttempt::Failed :
                                            acl_error_requires_device_reset(platform_rc) ? GrowthAttempt::Failed :
                                                                                           outcome;
    const int refusal = report_refusal(slot, phase, shortfall, effective_outcome);
    if (refusal != 0) return refusal;
    if (!admission_.enabled() && effective_outcome == GrowthAttempt::Refused &&
        (refusal_reason == WorkspaceManager::AcquireRefusal::OverQuota ||
         (refusal_reason == WorkspaceManager::AcquireRefusal::BackendFailed && acl_error_is_oom(platform_rc)))) {
        return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    }
    return fallback_rc;
}
