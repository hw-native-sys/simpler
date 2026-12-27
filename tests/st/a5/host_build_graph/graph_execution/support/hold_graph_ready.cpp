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
#include <cstring>

#include "host_build_graph/runtime.h"
#include "scheduler/wire_types.h"
#include "worker/runtime_c_api.h"

static const uint8_t *staged_graph_control(const Runtime &runtime) {
    using namespace simpler::percounter;
    const auto &pending = runtime.pending_publication();
    const auto &bootstrap = runtime.dev.scheduler_bootstrap;
    const uint64_t offset = bootstrap.packet_calendar_offset;
    if (offset) {
        if (!pending.source || offset > pending.bytes || pending.bytes - offset < sizeof(CalendarLaunch))
            return nullptr;
        const auto *packet = static_cast<const uint8_t *>(pending.source) + offset;
        CalendarLaunch launch{};
        std::memcpy(&launch, packet, sizeof(launch));
        if (launch.calendar_bytes > UINT32_MAX || launch.state_bytes < sizeof(PercounterControl)) return nullptr;
        const uint64_t state = CalendarLaunch::state_offset(launch.calendar_bytes);
        const uint64_t bytes = pending.bytes - offset;
        if (state > bytes || launch.state_bytes > bytes - state) return nullptr;
        return packet + state;
    }

    const uint64_t address = bootstrap.worker_context_base;
    for (const auto &region : pending.prerequisites) {
        const auto destination = reinterpret_cast<uint64_t>(region.device_target);
        if (address < destination || address - destination > region.bytes ||
            region.bytes - (address - destination) < sizeof(PercounterControl))
            continue;
        return static_cast<const uint8_t *>(region.source) + (address - destination);
    }
    return nullptr;
}

extern "C" int publish_run_image_impl(Runtime *runtime, const HostApi *api) {
    using namespace simpler::percounter;
    // Packet staging need not have the 128-byte alignment of the GM control.
    auto *image = const_cast<uint8_t *>(staged_graph_control(*runtime));
    if (!image) return PTO_RUNTIME_ERR_INTERNAL;
    PercounterControl control{};
    std::memcpy(&control, image, sizeof(control));
    if (!control.graph_invocation_count || !control.graph_prepare_offset) return PTO_RUNTIME_ERR_INTERNAL;
    control.test_hold_ready_step = 1;
    std::memcpy(image, &control, sizeof(control));

    void *library = dlopen("libhost_runtime.so", RTLD_NOW | RTLD_NOLOAD);
    if (library == nullptr) std::abort();
    auto publish = reinterpret_cast<decltype(&publish_run_image_impl)>(dlsym(library, "publish_run_image_impl"));
    if (publish == nullptr || publish == publish_run_image_impl) std::abort();
    const int rc = publish(runtime, api);
    dlclose(library);
    return rc;
}
