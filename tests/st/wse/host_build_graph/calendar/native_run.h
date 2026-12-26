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

#include "host_build_graph/host/calendar_sync_layout.h"
#include "launch.h"
#include "sram_layout.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace native {

inline constexpr uint32_t kSramBytes = 16384;
inline constexpr auto kHang = std::chrono::seconds(10);

inline uint32_t pe_streams(uint32_t cores) { return cores * WSE_PE_PER_CORE; }
inline uint32_t core_stream(uint32_t cores, uint32_t core) { return pe_streams(cores) + core; }
inline uint32_t stream_count(uint32_t cores) { return pe_streams(cores) + cores; }

struct EventLog {
    std::vector<WseEvent> events;
};

inline EventLog collect_events(const WseRun *run, uint32_t cores) {
    EventLog log;
    const auto append = [&](uint32_t stream) {
        uint64_t count = 0;
        const auto *events = wse_run_events(run, stream, &count);
        if (events && count) log.events.insert(log.events.end(), events, events + count);
    };
    for (uint32_t stream = 0; stream < stream_count(cores); ++stream)
        append(stream);
    append(UINT32_MAX);
    std::sort(log.events.begin(), log.events.end(), [](const WseEvent &a, const WseEvent &b) {
        return a.sequence < b.sequence;
    });
    return log;
}

inline size_t count_events(const EventLog &log, WseEventKind kind) {
    return std::count_if(log.events.begin(), log.events.end(), [kind](const auto &event) {
        return event.kind == kind;
    });
}

template <class Predicate>
inline bool wait_until(const std::chrono::steady_clock::time_point deadline, Predicate ready) {
    while (std::chrono::steady_clock::now() < deadline) {
        if (ready()) return true;
        std::this_thread::yield();
    }
    return ready();
}

struct Threads {
    std::vector<std::thread> workers;
    std::vector<int> results;

    void start(WseRun *run, uint32_t cores) {
        results.assign(stream_count(cores), 1);
        workers.reserve(results.size());
        for (uint32_t worker = 0; worker < pe_streams(cores); ++worker) {
            workers.emplace_back([run, worker, this] {
                results[worker] = wse_execute_pe(run, worker);
            });
        }
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t stream = core_stream(cores, core);
            workers.emplace_back([run, core, stream, this] {
                results[stream] = wse_execute_core(run, core);
            });
        }
    }

    void join() {
        for (auto &worker : workers)
            worker.join();
        workers.clear();
    }

    bool all(int expected) const {
        return std::all_of(results.begin(), results.end(), [expected](int rc) {
            return rc == expected;
        });
    }
};

struct Regions {
    explicit Regions(uint32_t cores) :
        sram(cores),
        regions(cores) {
        for (uint32_t core = 0; core < cores; ++core) {
            const auto base = reinterpret_cast<uintptr_t>(sram[core].data());
            regions[core] = {base, kSramBytes, kSramBytes / 2, base + kSramBytes / 2};
        }
    }

    std::vector<std::array<std::byte, kSramBytes>> sram;
    std::vector<wse::SramRegion> regions;
};

}  // namespace native
