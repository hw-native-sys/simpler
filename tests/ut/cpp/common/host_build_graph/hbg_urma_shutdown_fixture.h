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

#include <array>
#include <cstddef>
#include <cstdint>

#include "comm/async/backends/urma/queue_drain.h"
#include "platform_comm/urma_run_binding.h"
#include "scheduler/wire_types.h"

struct HbgUrmaShutdownQueueFixture {
    struct Image {
        simpler::percounter::PercounterControl control{};
        UrmaRunBinding binding{};
    } image{};
    alignas(128) UrmaDrainReport report{};
    struct Workspace {
        simpler::comm::async::urma::DrainWorkspace info{};
        std::array<simpler::comm::async::urma::DrainSq, 2> sq{};
        std::array<simpler::comm::async::urma::DrainCq, 2> cq{};
    } workspace{};
    std::array<UrmaRowOwner, 2> owners{};
    alignas(64) uint64_t cqe[4][8]{};
    uint32_t sq_head{0};
    uint32_t sq_tail{0};
    uint32_t cq_tail{0};
    uint32_t cq_db{0};
    uint32_t sq_db{0};

    static uint64_t address(const void *ptr) { return reinterpret_cast<uint64_t>(ptr); }

    void init() {
        image.control.urma = {offsetof(Image, binding), 1, 0};
        image.control.image_bytes = sizeof(image);
        report = {};
        image.control.urma_report_address = address(&report);
        image.binding = {address(&workspace), sizeof(workspace), address(owners.data()), 0, 1, 2, 1};
        workspace.info.rows_per_peer = 1;
        workspace.info.rank_count = 2;
        workspace.info.sq = address(workspace.sq.data());
        workspace.info.scq = address(workspace.cq.data());
        workspace.info.jetty_count = 2;
        workspace.info.jetties_per_core = 1;
        auto &sq = workspace.sq[1];
        sq.head = address(&sq_head);
        sq.tail = address(&sq_tail);
        sq.unused_doorbell = address(&sq_db);
        sq.depth = 4;
        auto &cq = workspace.cq[1];
        cq.buffer = address(cqe);
        cq.tail = address(&cq_tail);
        cq.doorbell = address(&cq_db);
        cq.shift = 6;
        cq.depth = 4;
        cq.doorbell_mode = 1;
    }

    void post() {
        sq_head = 1;
        workspace.sq[1].submitted_cqes = 1;
        cqe[0][0] = 4;
    }
};
