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

#include "group_service.h"
#include "urma_transport.h"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace urma_test {
// Each endpoint maps the same submission. Delayed admission lets tests hold a peer back.
struct Group {
    wse::GroupService service;
    std::unique_ptr<wse::GroupRun> run;

    Group(
        const std::string &path, const std::vector<int32_t> &ranks, uint32_t device,
        const std::vector<int32_t> &topology = {}
    ) :
        service(path, topology.empty() ? ranks : topology, 1, device, 1) {
        std::filesystem::create_directories(path);
        const auto rank = std::find(ranks.begin(), ranks.end(), static_cast<int32_t>(device));
        assert(rank != ranks.end());
        NativeRunDescriptor native{};
        native.run_id = 1;
        native.provenance.owner_instance_id[0] = 1;
        native.provenance.task_slot = 1;
        native.provenance.group_index = static_cast<uint32_t>(rank - ranks.begin());
        native.provenance.group_size = static_cast<uint32_t>(ranks.size());
        run = service.begin_submission(native, false, wse::UrmaTransport::storage_bytes(ranks.size()));
        run->prepared();
    }
};
}  // namespace urma_test
