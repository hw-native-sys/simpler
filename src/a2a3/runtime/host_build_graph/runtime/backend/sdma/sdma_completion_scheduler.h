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

#include "aicpu/cache_maintenance.h"
#include "host_build_graph/completion_token.h"
#include "host_build_graph/constants.h"
#include "host_build_graph/runtime_status.h"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/io.h"

// PTO-ISA stores the latest completed post ID as a monotonic uint64_t in one
// cache-line-sized record per queue. The completion type keeps its historical
// name, but the scheduler must compare the record with the post ID carried in
// backend_cookie and must not clear or otherwise retire the shared record.
inline void retire_sdma_post_done_record(uint64_t /*record_addr*/, uint64_t /*expected_post_id*/) {}
