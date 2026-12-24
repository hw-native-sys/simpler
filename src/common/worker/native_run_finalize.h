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

#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <tuple>

#include "common/endpoint_failure_identity.h"
#include "runtime_module.h"

/**
 * What one finalization established, in a form that costs no allocation to produce.
 *
 * `captured` is the original exception when one came out of the runtime or the bookkeeping;
 * everything else is a reason and a code. A message is built only by a caller that raises,
 * which is what lets the finalization itself be `noexcept` with nothing to construct —
 * teardown, which has no caller to report to, builds nothing at all.
 */
struct NativeRunFinalizeOutcome {
    /** Why a finalization has something to report; the message belongs to whoever raises it. */
    enum class Fault : uint8_t {
        None,
        /** The handle is empty, foreign or already finalized. */
        Stale,
        /** Another caller owns this run's finalization. */
        Reserved,
        /** The teardown returned success with the carrier still canonical. */
        NonDestroying,
        /** The carrier's tag is neither destroyed nor canonical, or teardown progress is unknown. */
        UnknownDestruction,
        /** A nonzero code, carried in `result.code`. */
        Failed,
    };

    Fault fault{Fault::None};
    char detail[96]{};
    SimplerFinalizeResult result{};
    bool no_submission_released{false};
    bool context_destroyed{false};
    std::exception_ptr captured;
    // Trusted identity published with this failure, or magic 0 when there is none.
    // The exception text does not read it.
    EndpointFailureIdentity endpoint_failure{};

    SimplerFinalizeResult invoke(
        const RuntimeModule *module, decltype(&simpler_finalize_run_with_origin) origin,
        decltype(&simpler_finalize_run_with_detail) fallback, DeviceContextHandle ctx, RuntimeHandle storage
    ) {
        const auto finalize = module == nullptr ? nullptr : module->finalize_with_endpoint();
        if (finalize != nullptr) return finalize(ctx, storage, detail, sizeof(detail), &endpoint_failure);
        if (origin != nullptr) return origin(ctx, storage, detail, sizeof(detail));
        return {fallback(ctx, storage, detail, sizeof(detail)), 0, 0};
    }

    // A successful cancel of an enqueued but unlaunched run completes teardown.
    // An earlier wait error still wins over a successful finalize.
    void settle(bool held, SimplerFinalizeResult report, int persisted_rc) noexcept {
        if (captured || fault != Fault::None) return;
        if (held && context_destroyed && !report.device_failure && report.code == SIMPLER_NATIVE_RUN_CANCELLED)
            report = {};
        if (report.code == 0) report = {persisted_rc, 0, 0};
        if (report.code != 0) {
            fault = Fault::Failed;
            result = report;
        }
    }
};

// Only mailbox calls carry a run id and have a consumer for this diagnostic.
// A repeated take, a direct run or a lost diagnostic returns an empty identity.
class RunEndpointFailures {
public:
    using Key = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>;

    void record(const Key &key, const EndpointFailureIdentity &identity) noexcept {
        if (std::get<0>(key) == 0 || !endpoint_failure_identity_trusted(identity)) return;
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            notes_.insert_or_assign(key, identity);
        } catch (...) {
            // Do not replace the original run exception with a diagnostic allocation failure.
        }
    }

    EndpointFailureIdentity take(const Key &key) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto note = notes_.extract(key);
            return note.empty() ? EndpointFailureIdentity{} : note.mapped();
        } catch (...) {
            return {};
        }
    }

private:
    std::mutex mutex_;
    std::map<Key, EndpointFailureIdentity> notes_;
};
