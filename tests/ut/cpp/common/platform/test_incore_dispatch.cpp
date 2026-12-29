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

#include <gtest/gtest.h>

#ifdef TEST_CALENDAR_DISPATCH
#include <cstdlib>

#include "inner_kernel.h"
#include "runtime_types.h"

#include "lane_loop.h"

// The test dispatches with PMU disabled and performs no register-window access.
volatile uint8_t *sim_get_reg_base() { std::abort(); }
#else
#include "aicore_executor.cpp"  // NOLINT(bugprone-suspicious-include): exercise the runtime's dispatch wrapper
#endif

namespace {
enum class EntryState { Dirty, Cube, Vector };
EntryState current_state;

void observe_and_dirty(int64_t *args) {
    args[0] = static_cast<int64_t>(current_state);
    current_state = EntryState::Dirty;
}
}  // namespace

void init_incore_state(bool is_vector_core) { current_state = is_vector_core ? EntryState::Vector : EntryState::Cube; }

TEST(IncoreDispatch, InitializesEachCallableForItsPhysicalCore) {
    for (int lane : {0, 1, 2}) {
        current_state = EntryState::Dirty;
#ifdef TEST_CALENDAR_DISPATCH
        using namespace simpler::percounter;
        alignas(64) int64_t observed_state{};
        LaneConfig cfg{};
        cfg.cluster_lane = lane;
        PercounterSsbufRegion cluster{};
        cfg.bind_ssbuf(&cluster);
        struct Program {
            CalendarHeader header;
            CalendarExecutionRow row;
            CalendarDispatch dispatch;
            CalendarExecutionExtra extra;
        } program{};
        program.row.block_count = 1;
        program.row.dispatch_and_barriers = offsetof(Program, dispatch);
        program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(observe_and_dirty);
        program.dispatch.args_address = reinterpret_cast<uint64_t>(&observed_state);
        program.dispatch.extra_offset = offsetof(Program, extra);
        CalendarLane calendar{};
        calendar.rows_offset = offsetof(Program, row);
        calendar.row_count = 1;
        calendar.business_end = 1;
        calendar.flags = CALENDAR_LANE_PLAIN_CALLS;
#else
        DispatchPayload payload{};
        payload.function_bin_addr = reinterpret_cast<uint64_t>(observe_and_dirty);
        auto &observed_state = payload.args[0];
#endif
        for (int dispatch = 0; dispatch < 2; ++dispatch) {
            observed_state = -1;
#ifdef TEST_CALENDAR_DISPATCH
            CalendarSyncState boundaries{};
            ASSERT_TRUE((percounter_calendar_execute_lane<false, false, true>(
                cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), calendar, boundaries
            )));
#else
            execute_task(&payload, lane == 0 ? CoreType::AIC : CoreType::AIV);
#endif
            EXPECT_EQ(observed_state, static_cast<int64_t>(lane == 0 ? EntryState::Cube : EntryState::Vector));
            EXPECT_EQ(current_state, EntryState::Dirty);
        }
    }
}
