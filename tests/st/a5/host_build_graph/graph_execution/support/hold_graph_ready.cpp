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

#include <dlfcn.h>

#include <cstdlib>

#include "host_build_graph/runtime.h"
#include "scheduler/wire_types.h"
#include "worker/runtime_c_api.h"

extern "C" int publish_run_image_impl(Runtime *runtime, const HostApi *api) {
    using namespace simpler::percounter;
    // The fault-test subprocess loads this interposer before the runtime. Arm
    // the hold in host staging before the AICPU can see the execution image.
    const uint64_t address = runtime->dev.scheduler_bootstrap.worker_context_base;
    bool armed = false;
    for (const auto &region : runtime->pending_publication().prerequisites) {
        const auto destination = reinterpret_cast<uint64_t>(region.device_target);
        if (address < destination || address - destination > region.bytes ||
            region.bytes - (address - destination) < sizeof(PercounterControl))
            continue;
        auto *image = const_cast<uint8_t *>(static_cast<const uint8_t *>(region.source)) + (address - destination);
        auto *control = reinterpret_cast<PercounterControl *>(image);
        if (control->graph_invocation_count == 0 || control->graph_prepare_offset == 0) break;
        control->test_hold_ready_step = 1;
        armed = true;
        break;
    }
    if (!armed) return PTO_RUNTIME_ERR_INTERNAL;

    void *library = dlopen("libhost_runtime.so", RTLD_NOW | RTLD_NOLOAD);
    if (library == nullptr) std::abort();
    auto publish = reinterpret_cast<decltype(&publish_run_image_impl)>(dlsym(library, "publish_run_image_impl"));
    if (publish == nullptr || publish == publish_run_image_impl) std::abort();
    const int rc = publish(runtime, api);
    dlclose(library);
    return rc;
}
