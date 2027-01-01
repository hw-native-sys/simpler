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
#include <map>
#include <utility>
#include <vector>
#include "launch.h"
#include "common/entry_arg_limits.h"
#include "host_build_graph/host/orchestrator.h"
#include "../common/launch_spec.h"

struct WseLaunchRecords;

namespace wse {
struct SramView;
struct CalendarTask;
struct CoreCalendar;
// A logical root is identified by a bind-local key, never by its eventual SRAM slot.
class AutoSram {
public:
    AutoSram(
        const std::vector<SramAllocation> &windows, const ChipTaskArgs &boundary, const PlatformChipArgs &accepted,
        int32_t pool_count
    ) :
        windows_(windows),
        boundary_(boundary),
        accepted_(accepted),
        pool_count_(pool_count) {}
    void bind(int32_t external_tensors);
    bool active() const { return !pools_.empty(); }
    simpler::hbg::Tensor create(uint32_t core, const TensorCreateInfo &info, DepMode mode);
    void track_block(
        const CoreTaskArgs &args, int32_t task, uint32_t block_id, bool sync_start, std::vector<TaskId> &deps,
        WseLaunchRecords &records
    );
    void prepare(OrchestratorState &orch, WseLaunchRecords &records, int32_t count);

private:
    struct CoreCounters {
        uint32_t core, capacity;
        uint32_t count{};
        WseCounterRef allocate();
    };
    struct Pool {
        uint64_t base, bytes;
        CoreCounters counters;
    };
    struct Delivery {
        uint64_t begin, end;
        uint32_t notify_index;
        uint32_t last_consumer{UINT32_MAX}, last_block{UINT32_MAX};
    };
    struct Use {
        uint32_t task, block;
        bool write, read{};

        template <class Visit>
        void for_blocks(size_t count, Visit visit) const {
            if (block != WseTensorWait::ALL_BLOCKS) return visit(block);
            for (uint32_t b = 0; b < count; ++b)
                visit(b);
        }
    };
    struct Round {
        std::vector<uint32_t> writers;  // Notification indices in byte order.
        size_t users_end;
    };
    struct Root {
        uint32_t core;
        uint64_t bytes;
        DepMode mode;
        std::vector<Use> users;
        // Non-overlapping byte intervals in address order, independent of submission order.
        std::vector<Delivery> deliveries;
        uint64_t address{};
        uint64_t offset{};
        int32_t version{};
        bool landing{};
        int32_t first{}, last{};
        std::vector<Round> rounds{};
    };
    struct Access {
        uint64_t begin, end;
        int32_t task, version;
        bool write, manual;
        uint32_t block;
    };
    struct Reader {
        int32_t task;
        uint32_t block;
        bool manual;
        size_t previous;
    };
    struct Interval {
        int32_t writer{-1}, version{};
        uint32_t block{};
        bool manual{};
        size_t readers{SIZE_MAX};
    };
    struct History {
        uint64_t accessed_end{}, written_end{};
        std::vector<Access> pending;
        std::map<uint64_t, Interval> ranges;
        // Splits share immutable reader tails. Each chain stops at the latest overwrite.
        std::vector<Reader> readers;
    };
    struct OrderCheck {
        int32_t before, after;
        uint64_t begin, end;
    };
    const std::vector<SramAllocation> &windows_;
    const ChipTaskArgs &boundary_;
    const PlatformChipArgs &accepted_;
    int32_t pool_count_;
    std::map<uint32_t, Pool> pools_;
    std::map<uint64_t, Root> roots_;
    // Boundary slots whose byte ranges may alias share the same byte index.
    // Independent GM accesses use key zero. Graph roots use logical addresses.
    std::vector<uint32_t> boundary_keys_;
    std::vector<bool> writable_;
    std::map<uint64_t, History> history_;
    std::vector<OrderCheck> order_checks_;
    static void bind_rounds(Root &root, std::vector<uint64_t> &labels, uint64_t base, std::vector<uint32_t> &previous);
    void bind_counters(WseLaunchRecords &records);
    SramView resolve_pool(const simpler::hbg::Tensor &tensor) const;
    struct Origin {
        uint64_t key;
        bool initialized;
    };
    Origin external_input(uint64_t start, uint64_t bytes, bool write) const;
    void track_delivery(Root &root, const Access &op, uint32_t slot, WseLaunchRecords &records);
    void access(uint64_t key, Access op, bool read, bool initialized, std::vector<TaskId> &deps);

public:
    // Only owned logical storage survives orchestration and resource retries.
    struct Layout {
        std::map<uint64_t, Root> roots;
        bool place(
            SharedMemoryHeader &sm, WseLaunchRecords &records, const std::vector<CalendarTask> &tasks,
            const CoreCalendar &calendar
        );
    };
};
}  // namespace wse
