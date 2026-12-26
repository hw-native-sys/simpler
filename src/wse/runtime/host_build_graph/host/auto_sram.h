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
#include "host_build_graph/host/orchestrator.h"
#include "../common/launch_spec.h"

struct WseLaunchRecords;

namespace wse {
struct SramView;
// A logical root is identified by a bind-local key, never by its eventual SRAM slot.
class AutoSram {
public:
    AutoSram(
        const std::vector<SramAllocation> &windows, uint32_t device, const ChipTaskArgs &boundary,
        const ArgDirection *signature, int sig_count, int32_t pool_count
    ) :
        windows_(windows),
        device_(device),
        boundary_(boundary),
        signature_(signature),
        sig_count_(sig_count),
        pool_count_(pool_count) {}
    void bind(int32_t external_tensors);
    bool active() const { return !pools_.empty(); }
    simpler::hbg::Tensor create(uint32_t core, const TensorCreateInfo &info, DepMode mode);
    std::pair<uint32_t, WseCommPlan>
    communication(const CoreTaskArgs &args, const WseCommSpec &spec, const WseLaunchRecords &records);
    void track_block(
        const CoreTaskArgs &args, const WseCommPlan &comm, int32_t task, uint32_t block_id, bool shared_blocks,
        std::vector<TaskId> &deps, WseLaunchRecords &records
    );
    void finalize(OrchestratorState &orch, WseLaunchRecords &records, int32_t count);

private:
    struct CoreCounters {
        uint32_t core, capacity;
        // One slot per ID. Only explicit transfer rounds can reuse an ID.
        std::vector<uint32_t> generations;
        WseCounterRef allocate();
        uint32_t advance(WseCounterRef counter, uint32_t generation);
    };
    struct Pool {
        uint64_t base, bytes;
        CoreCounters counters;
    };
    struct Delivery {
        uint64_t begin, end;
        uint32_t notify_index;
        uint32_t last_consumer{UINT32_MAX};
    };
    struct Root {
        uint32_t core;
        uint64_t bytes;
        DepMode mode;
        std::vector<int32_t> users;
        // Non-overlapping byte intervals in address order, independent of submission order.
        std::vector<Delivery> deliveries;
        uint64_t address{};
        int32_t version{};
    };
    struct Access {
        uint64_t begin, end;
        int32_t task, version;
        bool write, manual;
        size_t block;
    };
    struct OrderCheck {
        int32_t before, after;
        uint64_t begin, end;
    };
    const std::vector<SramAllocation> &windows_;
    uint32_t device_;
    const ChipTaskArgs &boundary_;
    const ArgDirection *signature_;
    int sig_count_;
    int32_t pool_count_;
    std::map<uint32_t, Pool> pools_;
    std::map<uint64_t, Root> roots_;
    std::map<uint64_t, std::vector<Access>> history_;
    std::vector<OrderCheck> order_checks_;
    std::vector<Access> untracked_;
    SramView resolve(const simpler::hbg::Tensor &tensor) const;
    void require_outside_pools(uint64_t start, uint64_t bytes) const;
    bool external_input(uint64_t start, uint64_t bytes, bool write, bool read_at_entry = false) const;
    void track_delivery(Root &root, const Access &op, uint32_t slot, WseLaunchRecords &records);
    void access(uint64_t key, Access op, bool read, bool initialized, std::vector<TaskId> &deps);
};
}  // namespace wse
