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
/**
 * simpler host-runtime C API for A6
 *
 * The shared c_api glue (simpler_init / simpler_register_callable / simpler_run /
 * device_*_ctx / etc.) lives in
 * `src/common/platform/onboard/host/c_api_shared.cpp` and is linked into
 * this same `libhost_runtime.so`. This file keeps only the entries that
 * need the concrete `DeviceRunner` subclass or the HCCL/comm
 * surface.
 */

#include "common/unified_log.h"
#include "device_runner.h"
#include "runtime_c_api.h"
#include "platform_comm/comm.h"

extern "C" {

DeviceContextHandle create_device_context(void) {
    try {
        return static_cast<DeviceContextHandle>(new DeviceRunner());
    } catch (...) {
        return NULL;
    }
}

int ensure_acl_ready_ctx(DeviceContextHandle ctx, int device_id) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunner *>(ctx)->ensure_acl_ready(device_id);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

// ChipWorker resolves this ABI when loading any device runtime, even for a
// single-device Worker. Leave optional providers absent and fail explicit calls.
void *create_comm_stream_ctx(DeviceContextHandle) {
    LOG_ERROR("A6 host_build_graph does not support communication streams");
    return nullptr;
}
int destroy_comm_stream_ctx(DeviceContextHandle, void *) { return PTO_RUNTIME_ERR_UNSUPPORTED; }

uint32_t dma_workspace_supported_mask() { return 0; }
int dma_workspace_channel_count(uint64_t, uint32_t *) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int dma_workspace_provision(uint32_t, uint64_t *, int, void **) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int dma_workspace_release(void *handle) { return handle ? PTO_RUNTIME_ERR_UNSUPPORTED : 0; }
void dma_workspace_abandon_after_reset(void *) {}

CommHandle comm_init(int, int, void *, const char *) {
    LOG_ERROR("A6 host_build_graph requires single-device execution");
    return nullptr;
}
int comm_alloc_windows(CommHandle, size_t, uint64_t *) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_get_local_window_base(CommHandle, uint64_t *) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_get_window_size(CommHandle, size_t *) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_derive_context(CommHandle, const uint32_t *, size_t, uint32_t, size_t, size_t, uint64_t *) {
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}
int comm_query_domain_allocation(CommHandle, uint64_t, CommAllocationSpan *, size_t, size_t *) {
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}
int comm_alloc_domain_windows(
    CommHandle, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t, uint64_t *, uint64_t *, size_t *,
    const CommWorkspaceConfig *
) {
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}
int comm_release_domain_windows(CommHandle, uint64_t, size_t, uint32_t) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_abort_domain_windows(CommHandle, uint64_t, size_t, uint32_t) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_global_domain_prepare(
    uint64_t, uint32_t, uint32_t, size_t, uint32_t, CommGlobalDomainDescriptor *, uint64_t *
) {
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}
int comm_global_domain_import(uint64_t, const CommGlobalDomainDescriptor *, size_t, uint64_t *) {
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}
int comm_global_domain_release(uint64_t) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_global_domain_unmap(uint64_t) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_barrier(CommHandle) { return PTO_RUNTIME_ERR_UNSUPPORTED; }
int comm_destroy(CommHandle) { return PTO_RUNTIME_ERR_UNSUPPORTED; }

}  // extern "C"
