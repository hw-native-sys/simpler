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

#if defined(SIMPLER_HBG_CALENDAR_TEST_STATS)
#include "common/module_thread_value.h"
#endif

namespace simpler::percounter {

struct CalendarPlanningStats {
    uint64_t fold{}, partition{}, placement{}, search{}, offline_seed{}, score{}, emit{}, barriers{}, waits{},
        polling{}, ancestor{}, resource_progress{};

    uint64_t total() const {
        return fold + partition + placement + search + offline_seed + score + emit + barriers + waits + polling +
               ancestor + resource_progress;
    }
};

// Observations belong to a single caller. Feedback can run on a different thread.
struct CalendarPlanningObserver {
    CalendarPlanningStats outer, graph, feedback;
    uint64_t outer_input_builds{}, graph_dependency_reads{};
#if defined(SIMPLER_HBG_CALENDAR_TEST_STATS)
    CalendarPlanningObserver() :
        previous_(current.get()) {
        current.set(this);
    }
    ~CalendarPlanningObserver() { current.restore(previous_); }
    CalendarPlanningObserver(const CalendarPlanningObserver &) = delete;
    CalendarPlanningObserver &operator=(const CalendarPlanningObserver &) = delete;

    static void record_outer_input_build() {
        if (auto *observer = current.get()) ++observer->outer_input_builds;
    }

    static void record_graph_dependency_read() {
        if (auto *observer = current.get()) ++observer->graph_dependency_reads;
    }

    static void record(uint64_t CalendarPlanningStats::*field) {
        if (auto *observer = current.get()) ++(observer->active_->*field);
    }

private:
    friend class CalendarPlanningScope;
    static inline simpler::ModuleThreadValue<CalendarPlanningObserver *> current;
    CalendarPlanningObserver *previous_;
    CalendarPlanningStats *active_{&outer};
#else
    static constexpr void record_outer_input_build() {}
    static constexpr void record_graph_dependency_read() {}
    static constexpr void record(uint64_t CalendarPlanningStats::*) {}
#endif
};

class CalendarPlanningScope {
public:
#if defined(SIMPLER_HBG_CALENDAR_TEST_STATS)
    explicit CalendarPlanningScope(CalendarPlanningStats CalendarPlanningObserver::*scope) :
        observer_(CalendarPlanningObserver::current.get()) {
        if (observer_) {
            previous_ = observer_->active_;
            observer_->active_ = &(observer_->*scope);
        }
    }
    ~CalendarPlanningScope() {
        if (observer_) observer_->active_ = previous_;
    }

private:
    CalendarPlanningObserver *observer_;
    CalendarPlanningStats *previous_{};
#else
    explicit constexpr CalendarPlanningScope(CalendarPlanningStats CalendarPlanningObserver::*) {}
#endif
};

}  // namespace simpler::percounter
