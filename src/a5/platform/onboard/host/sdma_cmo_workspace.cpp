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

#include "sdma_cmo_workspace.h"

#include <aclnn/acl_meta.h>
#include <dlfcn.h>
#include <memory>
#include <new>
#include <type_traits>

#include "comm/sdma_cmo_workspace_types.h"
#include "common/platform_config.h"
#include "common/unified_log.h"

namespace {
// CANN ShmemSdmaStarsQuery encodes opaque ACL stream and context handles
// in StreamInfo. Request buffer addresses refer to device storage.
struct StreamInfo {
    uint64_t stream;
    uint64_t context;
    int32_t stream_id;
    uint32_t sq_id;
    uint32_t cq_id;
    uint32_t logic_cq_id;
    uint64_t cqe_addr;
    int32_t die_id;
    uint8_t reserved[20];
};
struct Request {
    uint64_t count;
    uint64_t streams;
    uint64_t workspace;
    uint8_t reserved[40];
    uint64_t input[8];
    uint64_t output[8];
};
static_assert(std::is_standard_layout_v<StreamInfo> && std::is_trivially_copyable_v<StreamInfo>);
static_assert(std::is_standard_layout_v<Request> && std::is_trivially_copyable_v<Request>);
static_assert(sizeof(StreamInfo) == 64 && offsetof(StreamInfo, die_id) == 40);
static_assert(offsetof(Request, input) == 64 && offsetof(Request, output) == 128);

using SqId = int32_t (*)(const void *, uint32_t *);
using CqId = int32_t (*)(const void *, uint32_t *, uint32_t *);
using DeviceInfo = int32_t (*)(uint32_t, int32_t, int32_t, int64_t *);
using QuerySize = int32_t (*)(const aclTensor *, aclTensor *, uint64_t *, aclOpExecutor **);
using Execute = int32_t (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);
using ExecutorFn = int32_t (*)(aclOpExecutor *);

auto tensor(void *data, int64_t n) {
    constexpr int64_t stride = 1;
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
        aclCreateTensor(&n, 1, ACL_UINT64, &stride, 0, ACL_FORMAT_ND, &n, 1, data), aclDestroyTensor
    );
}

bool publish(void *workspace, const std::vector<StreamInfo> &streams) {
    using namespace sdma_cmo;
    const auto count = static_cast<uint32_t>(streams.size());
    Header header{};
    std::vector<Channel> channels(count);
    auto *base = static_cast<uint8_t *>(workspace);
    const auto bytes = count * sizeof(Channel);
    if (aclrtMemcpy(&header, sizeof(header), base, sizeof(header), ACL_MEMCPY_DEVICE_TO_HOST) ||
        aclrtMemcpy(channels.data(), bytes, base + sizeof(header), bytes, ACL_MEMCPY_DEVICE_TO_HOST))
        return false;
    if (header.total_queue_num != count) {
        LOG_ERROR("STARS returned %u queues, expected %u", header.total_queue_num, count);
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const Channel &c = channels[i];
        // Producer cursors start at zero. Never adopt a live or shared SQ.
        if (!c.sq_base || !c.sq_reg_base || c.sq_depth < 6 || c.sq_head || c.sq_tail || c.sq_id != streams[i].sq_id) {
            LOG_ERROR(
                "STARS invalid channel %u id=%u expected=%u depth=%u head=%u tail=%u", i, c.sq_id, streams[i].sq_id,
                c.sq_depth, c.sq_head, c.sq_tail
            );
            return false;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (c.sq_id == channels[j].sq_id || c.sq_base == channels[j].sq_base ||
                c.sq_reg_base == channels[j].sq_reg_base)
                return false;
        }
    }
    header.magic = kMagic;
    header.version = kVersion;
    header.channel_count = count;
    header.state_offset = state_offset(count);
    header.state_stride = sizeof(State);
    header.payload_offset = payload_offset(count);
    header.payload_stride = kPayloadDepth * sizeof(uint64_t);
    constexpr size_t offset = offsetof(Header, magic);
    return aclrtMemcpy(
               base + offset, sizeof(header) - offset, &header.magic, sizeof(header) - offset, ACL_MEMCPY_HOST_TO_DEVICE
           ) == ACL_SUCCESS;
}

bool free_buffer(void *&p) {
    if (p && aclrtFree(p) != ACL_SUCCESS) return false;
    p = nullptr;
    return true;
}
}  // namespace

int SdmaCmoWorkspaceManager::init(int32_t stream_sync_timeout_ms) noexcept try {
    runtime_ = dlopen("libruntime.so", RTLD_NOW);
    opapi_ = dlopen("libopapi.so", RTLD_NOW);
    if (!runtime_ || !opapi_) return -1;
    auto sq = reinterpret_cast<SqId>(dlsym(runtime_, "rtStreamGetSqid"));
    auto cq = reinterpret_cast<CqId>(dlsym(runtime_, "rtStreamGetCqid"));
    auto info = reinterpret_cast<DeviceInfo>(dlsym(runtime_, "rtGetDeviceInfo"));
    auto size = reinterpret_cast<QuerySize>(dlsym(opapi_, "aclnnShmemSdmaStarsQueryGetWorkspaceSize"));
    auto execute = reinterpret_cast<Execute>(dlsym(opapi_, "aclnnShmemSdmaStarsQuery"));
    auto repeatable = reinterpret_cast<ExecutorFn>(dlsym(opapi_, "aclSetAclOpExecutorRepeatable"));
    auto destroy = reinterpret_cast<ExecutorFn>(dlsym(opapi_, "aclDestroyAclOpExecutor"));
    if (!sq || !cq || !info || !size || !execute || !repeatable || !destroy) return -1;

    // Use the default failure policy. The query must not change error handling on other streams.
    uint32_t count = 0;
    int32_t device = 0;
    int64_t die = 0;
    constexpr int32_t kPhyDieId = 19;
    aclrtContext context = nullptr;
    if (aclrtGetDevice(&device) || info(device, 0, kPhyDieId, &die) || aclrtGetCurrentContext(&context) ||
        aclrtCreateStreamWithConfig(&query_, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC) ||
        aclrtGetStreamResLimit(query_, ACL_RT_DEV_RES_VECTOR_CORE, &count) || count == 0 ||
        count > PLATFORM_MAX_AIV_PER_THREAD)
        return -1;

    streams_.resize(count);
    std::vector<StreamInfo> descriptors(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto &s = streams_[i];
        auto &d = descriptors[i];
        if (aclrtCreateStreamWithConfig(&s, 0, ACL_STREAM_DEVICE_USE_ONLY) || aclrtStreamGetId(s, &d.stream_id) ||
            sq(s, &d.sq_id) || cq(s, &d.cq_id, &d.logic_cq_id))
            return -1;
        d.stream = reinterpret_cast<uint64_t>(s);
        d.context = reinterpret_cast<uint64_t>(context);
        d.die_id = static_cast<int32_t>(die);
    }
    const size_t resident = sdma_cmo::workspace_bytes(count);
    const size_t bytes = sizeof(StreamInfo) * count;
    constexpr uintptr_t mask = alignof(sdma_cmo::State) - 1;
    if (aclrtMalloc(&storage_, resident + mask, ACL_MEM_MALLOC_HUGE_FIRST)) return -1;
    workspace_ = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(storage_) + mask) & ~mask);
    if (aclrtMemset(workspace_, resident, 0, resident) ||
        aclrtMalloc(&staging_, bytes + sizeof(Request), ACL_MEM_MALLOC_HUGE_FIRST))
        return -1;

    auto *dev = static_cast<uint8_t *>(staging_) + bytes;
    Request req{};
    req.count = count;
    req.streams = reinterpret_cast<uint64_t>(staging_);
    req.workspace = address();
    req.input[0] = reinterpret_cast<uint64_t>(dev);
    req.input[1] = address();
    if (aclrtMemcpy(staging_, bytes, descriptors.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) ||
        aclrtMemcpy(dev, sizeof(req), &req, sizeof(req), ACL_MEMCPY_HOST_TO_DEVICE))
        return -1;

    // Query once with real tensor backing. Only an unsubmitted executor needs explicit destruction.
    auto input = tensor(dev + offsetof(Request, input), 2);
    auto output = tensor(dev + offsetof(Request, output), 1);
    uint64_t scratch_bytes = 0;
    aclOpExecutor *executor = nullptr;
    if (!input || !output || size(input.get(), output.get(), &scratch_bytes, &executor)) return -1;
    if (scratch_bytes && aclrtMalloc(&scratch_, scratch_bytes, ACL_MEM_MALLOC_HUGE_FIRST)) {
        const int prepare_rc = repeatable(executor);
        const int destroy_rc = destroy(executor);
        if (prepare_rc || destroy_rc) {
            LOG_ERROR("STARS executor cleanup failed (repeatable=%d, destroy=%d)", prepare_rc, destroy_rc);
        }
        return -1;
    }
    // The query may own staging and workspace storage until synchronization.
    // Failed execution, synchronization or cleanup leaves the owner quarantined.
    reclamation_unconfirmed_ = true;
    const int rc = execute(scratch_, scratch_bytes, executor, query_);
    if (rc) {
        LOG_ERROR("STARS query submission failed on device %d (%u channels, rc=%d)", device, count, rc);
        return rc;
    }
    if (const int status = synchronize_query(stream_sync_timeout_ms); status != 0) return status;
    input.reset();
    output.reset();
    if (!release_query()) return -1;
    reclamation_unconfirmed_ = false;
    return publish(workspace_, descriptors) ? 0 : -1;
} catch (const std::bad_alloc &) {
    return -1;
}

int SdmaCmoWorkspaceManager::synchronize_query(int32_t timeout_ms) {
    const int rc = aclrtSynchronizeStreamWithTimeout(query_, timeout_ms);
    if (rc != 0) {
        LOG_ERROR(
            "STARS query synchronization failed (%zu channels, timeout=%d ms, rc=%d)", streams_.size(), timeout_ms, rc
        );
    }
    return rc;
}

bool SdmaCmoWorkspaceManager::release_query() {
    if (query_ && aclrtDestroyStream(query_)) return false;
    query_ = nullptr;
    return free_buffer(scratch_) && free_buffer(staging_);
}

bool SdmaCmoWorkspaceManager::finalize() {
    if (reclamation_unconfirmed_) return false;
    reclamation_unconfirmed_ = true;
    if (!release_query()) return false;
    for (auto &stream : streams_) {
        if (stream && aclrtDestroyStream(stream)) return false;
        stream = nullptr;
    }
    if (!free_buffer(storage_)) return false;
    streams_.clear();
    workspace_ = nullptr;
    reclamation_unconfirmed_ = false;
    return true;
}

// The destructor owns only Host resources. Device cleanup requires a healthy context.
SdmaCmoWorkspaceManager::~SdmaCmoWorkspaceManager() {
    if (opapi_) dlclose(opapi_);
    if (runtime_) dlclose(runtime_);
}
