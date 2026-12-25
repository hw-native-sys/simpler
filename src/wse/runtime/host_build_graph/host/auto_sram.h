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
#include <optional>
#include <utility>
#include <vector>
#include "launch.h"
#include "host_build_graph/host/orchestrator.h"
#include "../common/launch_spec.h"

struct WseLaunchRecords;
struct WseKernelLaunch;

namespace wse {
struct SramView;
class DeliveryOrder;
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
    simpler::hbg::Tensor create(uint32_t core, const TensorCreateInfo &info);
    std::pair<uint32_t, WseCommPlan> communication(
        const CoreTaskArgs &args, const WseCommSpec &spec, const WseLaunchRecords &records, bool collective = false
    );
    uint32_t owner(const simpler::hbg::Tensor &view) const;
    void collective(const WseCommTaskSpec &, WseKernelLaunch &, const WseLaunchRecords &, int32_t task);
    void allocate_counters(DeliveryOrder &, WseLaunchRecords &);
    void track_block(
        const CoreTaskArgs &args, const WseCommPlan &comm, int32_t task, size_t block_id, std::vector<TaskId> &deps,
        std::vector<WseWaitRef> &waits, uint32_t arrival = UINT32_MAX
    );
    void finalize(OrchestratorState &orch, WseLaunchRecords &records, int32_t count);

private:
    struct Pool {
        uint64_t base, bytes, counter_bytes;
    };
    struct Root {
        uint32_t core;
        uint64_t bytes;
        std::vector<int32_t> users;
        uint64_t address{};
        int32_t version{};
    };
    struct Access {
        uint64_t begin, end;
        int32_t task, version;
        bool write, manual;
        size_t block;
        uint32_t arrival{UINT32_MAX};
        bool alias{};
    };
    struct Interval {
        std::optional<Access> writer;
        // In-place publication does not overwrite bytes. Sibling senders
        // need the prior producer, even if the alias was declared first.
        std::optional<Access> alias_origin;
        std::vector<Access> readers;
    };
    struct OrderCheck {
        WseWaitRef before;
        uint32_t after, block;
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
    std::map<uint64_t, std::map<uint64_t, Interval>> history_;
    std::vector<Access> external_transfers_;
    std::vector<OrderCheck> order_checks_;
    std::vector<Access> untracked_;
    std::map<uint64_t, uint32_t> next_round_;
    SramView resolve(const simpler::hbg::Tensor &tensor) const;
    bool external_input(uint64_t start, uint64_t bytes, bool write) const;
    void access(
        uint64_t key, Access op, bool read, bool initialized, std::vector<TaskId> &deps, std::vector<WseWaitRef> &waits
    );
};
}  // namespace wse
