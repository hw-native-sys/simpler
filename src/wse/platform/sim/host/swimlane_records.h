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

#include "launch.h"
#include <filesystem>
#include <vector>

namespace wse {
class DmaTrace;
void write_transfer_fields(std::ostream &out, const WseCommPlan &first, const WseEvent &e);
bool write_swimlane_records(
    const std::filesystem::path &output_dir, const WseGraphDescriptor &descriptor, uint64_t pe_start_ns, int32_t level,
    const WseRun *run, const std::vector<const WseEvent *> &events, decltype(&wse_sync_records) sync_records,
    const DmaTrace *dma = nullptr, const char *barrier_file = nullptr
);
}  // namespace wse
