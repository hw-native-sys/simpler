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

struct WseKernelLaunch;
struct WseLaunchRecords;

namespace wse {
struct SramView;
// A logical root is identified by a bind-local key, never by its eventual SRAM slot.
class AutoSram {
public:
    AutoSram(
        const std::vector<SramAllocation> &windows, uint32_t device, const ChipTaskArgs &boundary,
        const PlatformChipArgs &accepted, int32_t pool_count
    ) :
        windows_(windows),
        device_(device),
        boundary_(boundary),
        accepted_(accepted),
        pool_count_(pool_count) {}
    void bind(int32_t external_tensors);
    bool active() const { return !pools_.empty(); }
    simpler::hbg::Tensor create(uint32_t core, const TensorCreateInfo &info, DepMode mode);
    std::pair<uint32_t, WseCommPlan> communication(
        const CoreTaskArgs &args, const WseCommSpec &spec, const WseLaunchRecords &records,
        WseTensorNotify *output = nullptr
    );
    void collective(
        const WseCommTaskSpec &spec, WseKernelLaunch &launch, WseLaunchRecords &records, int32_t task,
        std::vector<TaskId> &deps
    );
    void track_block(
        const CoreTaskArgs &args, const WseCommPlan &comm, int32_t task, uint32_t block_id, bool sync_start,
        std::vector<TaskId> &deps, WseLaunchRecords &records
    );
    void finalize(OrchestratorState &orch, WseLaunchRecords &records, int32_t count);

private:
    struct CoreCounters {
        uint32_t core, capacity;
        // One slot per ID. Only explicit transfer rounds can reuse an ID.
        std::vector<uint32_t> generations;
        WseCounterRef allocate();
        void advance(WseCounterRef counter, uint32_t generation);
    };
    struct Pool {
        uint64_t base, bytes;
        CoreCounters counters;
    };
    struct Delivery {
        uint64_t begin, end;
        uint32_t notify_index;
    };
    struct Use {
        uint32_t task, block;
        bool write;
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
        uint32_t ring_slot{UINT32_MAX};
    };
    struct Access {
        uint64_t begin, end;
        int32_t task, version;
        bool write, manual;
        uint32_t block;
        bool dma_source{};
    };
    struct OrderCheck {
        int32_t before, after;
        uint64_t begin, end;
    };
    const std::vector<SramAllocation> &windows_;
    uint32_t device_;
    const ChipTaskArgs &boundary_;
    const PlatformChipArgs &accepted_;
    int32_t pool_count_;
    std::map<uint32_t, Pool> pools_;
    std::map<uint64_t, Root> roots_;
    // Alias forwarding can split one notification into several intervals.
    std::vector<std::pair<uint32_t, uint32_t>> last_readers_;
    std::map<uint64_t, std::vector<Access>> history_;
    // Disjoint DMA landing runs by logical root, or by absolute address for fixed views.
    std::map<uint64_t, std::map<uint64_t, uint64_t>> landing_runs_;
    std::vector<OrderCheck> order_checks_;
    std::vector<Access> untracked_;
    void bind_counters(WseLaunchRecords &records, uint32_t tasks);
    void
    plan_output_ring(const std::vector<uint64_t> &keys, WseLaunchRecords &records, uint64_t capacity, uint64_t &peak);
    SramView resolve(const simpler::hbg::Tensor &tensor) const;
    bool external_input(uint64_t start, uint64_t bytes, bool write) const;
    void track_delivery(Root &root, const Access &op, uint32_t slot, WseLaunchRecords &records);
    void access(uint64_t key, Access op, bool read, bool initialized, std::vector<TaskId> &deps);
};
}  // namespace wse
