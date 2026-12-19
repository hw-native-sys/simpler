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

#include <memory>

#include "worker/runtime_c_api.h"

// The runtime defines the layout. The runner owns it for the lifetime of the
// initialized worker. Binds borrow the layout and acquire actual storage separately.
struct WorkerLayout;
using WorkerLayoutPtr = std::shared_ptr<const WorkerLayout>;

// The optional kernel contract describes the same layout. Neither result
// changes on failure. No device resources are acquired or retained.
int resolve_worker_layout_impl(const RuntimeEnv &env, WorkerLayoutPtr &layout, PipelineContract *kernel_contract);

// Standalone resource query, including on hosts that cannot execute Kernel mode.
extern "C" int build_kernel_pipeline_contract_impl(const RuntimeEnv *runtime_env, PipelineContract *out);
