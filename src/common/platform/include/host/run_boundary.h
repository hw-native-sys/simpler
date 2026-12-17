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
#include <string>
#include <utility>

#include "host/chip_swimlane_collector.h"

namespace simpler::dfx::runs {

/**
 * Name a boundary failure in the log, best effort.
 *
 * Every step of this allocates, and these paths run where an allocation may
 * have just failed. The caller has already set the state this describes, so a
 * report that cannot be built costs a log line and nothing else.
 */
inline void log_boundary_failure(const char *what_failed, const std::exception_ptr &failure) noexcept {
    try {
        std::string text("unknown exception");
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception &e) {
                text = e.what();
            } catch (...) {}
        }
        LOG_ERROR("ChipSwimlane: %s: %s", what_failed, text.c_str());
    } catch (...) {}
}

/**
 * Close one retained run's boundary: publish what this run produced on the
 * host, then snapshot its recording.
 *
 * `run_close` copies the collector's host-phase records — and, where a
 * runtime has one, its extension sections — into the recording's own metadata. The
 * collector holds exactly one copy of that state, so the publication has to
 * reach it first; a snapshot taken ahead of the publication carries whatever
 * the previous run left behind.
 *
 * A publication that throws, at any point, marks this recording incomplete before
 * the close reads it. That is what keeps an absent or half-written host state
 * from being sealed as a complete one: the artifact carries whatever did land
 * and settles at a partial verdict. The mark is set before anything is
 * formatted, and the close is attempted whether or not either succeeds — a
 * failure the log cannot describe still costs neither the verdict nor the
 * slot.
 *
 * What survives which failure:
 *
 * - **publication fails, close succeeds** — the recording is sealed
 *   `metadata_complete: false` with a partial verdict, so the artifact itself
 *   carries the evidence, and the publication's exception is re-raised.
 * - **close fails** — the recording may never be sealed at all, so *no* file need
 *   carry a verdict for it, and the slot it holds is not returned. The
 *   evidence is then the collector's sticky fatal, which a flush and `close()`
 *   both read, plus the log lines above; the close's own exception propagates,
 *   and when the publication had failed too, that one is logged rather than
 *   raised, because only one can be.
 *
 * Both runner bases go through here, which is what keeps the two orders the
 * same. `device_producers_stopped` travels with `device_execution_complete`
 * for the same reason: the two facts the close settles the terminal bank on are
 * the caller's to establish, and only a runner that joined its producers can
 * supply the second.
 */
template <typename PublishHostState>
void close_run_boundary(
    ChipSwimlaneCollector &collector, uint64_t recording_key, bool device_execution_complete,
    bool device_producers_stopped, PublishHostState &&publish_host_state
) {
    std::exception_ptr publication_failure;
    try {
        std::forward<PublishHostState>(publish_host_state)();
    } catch (...) {
        publication_failure = std::current_exception();
    }
    if (publication_failure) {
        // State first, and it allocates nothing. Describing the failure comes
        // after, where throwing costs only the description.
        collector.note_host_state_incomplete(recording_key);
        log_boundary_failure("a run's host state did not fully publish", publication_failure);
    }
    try {
        collector.run_close(recording_key, device_execution_complete, device_producers_stopped);
    } catch (...) {
        std::exception_ptr close_failure;
        try {
            close_failure = std::current_exception();
        } catch (...) {}
        collector.note_boundary_close_failed();
        log_boundary_failure("a run boundary could not close its recording", close_failure);
        if (publication_failure) {
            log_boundary_failure("the boundary that could not close had also failed to publish", publication_failure);
        }
        throw;
    }
    if (publication_failure) std::rethrow_exception(publication_failure);
}

/**
 * Settle one failed run's terminal bank, for an owner whose close does not take
 * the producer-stop proof itself.
 *
 * The two facts are independent and are kept that way here. A run that did not
 * complete has published no accounting worth reading, and its owner's close has
 * already decided that; what is left is whether anything can still be writing
 * into the bank. With every producer proved stopped the entries are discarded
 * unread and the storage goes back, and without that proof the owner keeps it,
 * because a producer that is still running would otherwise share a bank with
 * the next run.
 *
 * Does nothing on the completion path: there the close consumed the snapshot
 * and released the bank with it, and a second settlement would return a bank
 * this run no longer holds. The swimlane makes the same decision inside its own
 * `run_close`, which receives both facts directly.
 */
template <typename Collector>
void settle_failed_run_terminal_bank(
    Collector &collector, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped
) {
    if (device_execution_complete || !device_producers_stopped) return;
    collector.discard_run_terminal_bank(recording_key);
}

}  // namespace simpler::dfx::runs
