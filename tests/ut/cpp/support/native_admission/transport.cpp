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
// CPU-only transport. Production runner, allocator, ledger, maker and C API own the policy.
#include "transport.h"
#include "rt_external_device.h"
#include "ascend_hal.h"
#include "runtime/rt.h"
#include "acl/acl.h"
#include "aicpu_loader/host/load_aicpu_op.h"
#include "platform_comm/comm.h"
#include "runtime_status/error_codes.h"
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace native_admission_transport {
Control &control() {
    static Control c;
    return c;
}
}  // namespace native_admission_transport
namespace {
std::unordered_map<void *, size_t> allocations;
std::unordered_set<void *> streams;
std::unordered_set<void *> events;
std::unordered_set<void *> notifies;
thread_local std::optional<void *> instance_stream;

std::mutex downloads_mutex;
std::mutex cnt_notify_mutex;

void release_event_counter(std::unordered_map<void *, size_t> &owners, void *owner) {
    const auto entry = owners.find(owner);
    if (entry == owners.end()) return;
    auto &c = native_admission_transport::control();
    const auto counter = c.event_cnt_notify_refs.find(entry->second);
    if (--counter->second == 0) {
        c.event_cnt_notify_refs.erase(counter);
        ++c.event_cnt_notify_destroyed;
    }
    owners.erase(entry);
}

// A download is visible at the first event behind it on its own stream.
// Waiting on the stream itself also consumes prior copies.
void complete_downloads(void *event, rtStream_t stream) {
    std::lock_guard<std::mutex> lock(downloads_mutex);
    for (auto &copy : native_admission_transport::control().async_downloads) {
        if (copy.complete || (event ? copy.event != event : copy.stream != stream)) continue;
        std::memcpy(copy.destination, copy.source, copy.bytes);
        copy.complete = true;
    }
}
}  // namespace
namespace native_admission_transport {
void release_provider_state() {
    for (auto &entry : allocations)
        std::free(entry.first);
    allocations.clear();
    for (void *stream : streams)
        std::free(stream);
    streams.clear();
    for (void *event : events)
        std::free(event);
    events.clear();
    for (void *notify : notifies)
        std::free(notify);
    notifies.clear();
    instance_stream.reset();
    control().registered_binaries.clear();
    control().cnt_notify_slots.clear();
    control().event_cnt_notify_streams.clear();
    control().event_cnt_notify_events.clear();
    control().event_cnt_notify_refs.clear();
    control().bytes = 0;
}
}  // namespace native_admission_transport
extern "C" {
int dma_workspace_channel_count(uint64_t, uint32_t *count) {
    const auto &state = native_admission_transport::control();
    *count = state.sdma_channels;
    return state.sdma_query_rc;
}
int rtMalloc(void **out, uint64_t bytes, uint32_t, uint16_t) {
    auto &c = native_admission_transport::control();
    ++c.allocations;
    *out = nullptr;
    const bool failed = c.allocations == c.fail_allocation ||
                        (c.failed_allocation_bytes != 0 && bytes == c.failed_allocation_bytes) || c.bytes > c.ceiling ||
                        bytes > c.ceiling - c.bytes;
    if (failed && !c.allocation_failure_with_storage) return c.allocation_failure_rc;
    // Match the device allocator's alignment for real callable images.
    bool reused = false;
    if (c.reuse_once.first && c.reuse_once.second == bytes && !allocations.count(c.reuse_once.first)) {
        *out = std::exchange(c.reuse_once.first, nullptr);
        reused = true;
    } else if (posix_memalign(out, 64, bytes == 0 ? 1 : bytes) != 0) {
        *out = nullptr;
    }
    if (*out != nullptr) std::memset(*out, 0, bytes);
    if (!*out) return -12;
    try {
        c.allocated_device_blocks.emplace_back(*out, bytes);
        try {
            allocations[*out] = bytes;
        } catch (...) {
            c.allocated_device_blocks.pop_back();
            throw;
        }
    } catch (...) {
        if (reused) c.reuse_once.first = *out;
        else std::free(*out);
        *out = nullptr;
        return -12;
    }
    ++c.successful_allocations;
    c.bytes += bytes;
    return failed ? c.allocation_failure_rc : 0;
}
int rtFree(void *ptr) {
    auto &c = native_admission_transport::control();
    if (c.selected_free != nullptr && ptr == c.selected_free) {
        ++c.selected_free_attempts;
        if (c.selected_free_rc != 0) return c.selected_free_rc;
    }
    if (const int rc = c.free_rc) return rc;
    if (c.free_hook) {
        const int rc = c.free_hook(ptr);
        if (rc != 0) return rc;
    }
    if (native_admission_transport::control().retired) {
        ++native_admission_transport::control().calls_after_retire;
        return -4244;
    }
    auto it = allocations.find(ptr);
    if (it == allocations.end()) return ptr == nullptr ? 0 : -1;
    native_admission_transport::control().bytes -= it->second;
    allocations.erase(it);
    if (ptr != c.reuse_once.first) std::free(ptr);
    return 0;
}
static int allocate_pinned_host(void **ptr, size_t bytes, bool acl) {
    auto &c = native_admission_transport::control();
    ++c.host_allocations;
    *ptr = nullptr;
    if (c.host_alloc_rc != 0 && (acl || !c.host_alloc_failure_with_storage)) return c.host_alloc_rc;
    if (bytes > c.pinned_available) {
        c.pinned_refusals.push_back(bytes);
        return ACL_ERROR_RT_MEMORY_ALLOCATION;
    }
    if (acl) {
        if (posix_memalign(ptr, 64, bytes) != 0) return -12;
    } else {
        *ptr = std::malloc(bytes);
        if (*ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (c.pinned_available != std::numeric_limits<size_t>::max()) {
        c.pinned_available -= bytes;
        c.budgeted_pinned.emplace(*ptr, bytes);
    }
    ++c.live_host_allocations;
    if (c.host_alloc_hook) {
        const int hook_rc = c.host_alloc_hook(*ptr, bytes);
        if (hook_rc != 0) return hook_rc;
    }
    return c.host_alloc_rc;
}
int rtMallocHost(void **ptr, uint64_t bytes, uint16_t) { return allocate_pinned_host(ptr, bytes, false); }
int rtFreeHost(void *ptr) {
    auto &c = native_admission_transport::control();
    if (ptr == c.selected_host_free && ptr != nullptr) {
        ++c.selected_host_free_attempts;
        if (c.selected_host_free_rc != 0) return c.selected_host_free_rc;
    }
    if (ptr != nullptr && c.host_free_rc != 0) return c.host_free_rc;
    if (ptr != nullptr && c.host_free_hook) {
        const int rc = c.host_free_hook(ptr);
        if (rc != 0) return rc;
    }
    if (auto block = c.budgeted_pinned.find(ptr); block != c.budgeted_pinned.end()) {
        c.pinned_available += block->second;
        c.budgeted_pinned.erase(block);
    }
    if (ptr != nullptr) --c.live_host_allocations;
    std::free(ptr);
    return 0;
}
int rtMemcpyAsync(
    void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t stream
) {
    auto &c = native_admission_transport::control();
    if (c.defer_downloads && kind == RT_MEMCPY_DEVICE_TO_HOST) {
        if (bytes > capacity || !dst || !src || !stream) return -2;
        if (src == c.failed_download_source) return c.async_copy_rc;
        std::lock_guard<std::mutex> lock(downloads_mutex);
        c.async_downloads.push_back({dst, src, static_cast<size_t>(bytes), stream});
        return 0;
    }
    if (c.defer_async_copies && (kind == RT_MEMCPY_HOST_TO_DEVICE || kind == RT_MEMCPY_DEVICE_TO_DEVICE)) {
        if (bytes > capacity || (bytes != 0 && (dst == nullptr || src == nullptr))) return -2;
        c.deferred_copies.push_back({dst, src, static_cast<size_t>(bytes), kind, stream});
        return dst == c.failed_async_destination ? c.async_copy_rc : 0;
    }
    return rtMemcpy(dst, capacity, src, bytes, kind);
}
int rtMemcpy(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind) {
    auto &control = native_admission_transport::control();
    {
        // The DFX reader and the caller can record transfers concurrently.
        static std::mutex log_mutex;
        std::lock_guard<std::mutex> lock(log_mutex);
        if (kind == RT_MEMCPY_DEVICE_TO_HOST) {
            ++control.d2h_calls;
            control.downloads.push_back(src);
            control.d2h_bytes += bytes;
        }
        if (kind == RT_MEMCPY_HOST_TO_DEVICE) control.uploads.emplace_back(dst, src);
    }
    if (control.copy_hook) {
        const int hook_rc = control.copy_hook(kind);
        if (hook_rc != 0) return hook_rc;
    }
    if (control.copy_rc != 0 && (control.copy_error_bytes == 0 || control.copy_error_bytes == bytes))
        return control.copy_rc;
    if (bytes > capacity || (bytes && (!dst || !src))) return -2;
    std::memcpy(dst, src, bytes);
    return 0;
}
int rtSetDevice(int32_t) {
    auto &c = native_admission_transport::control();
    ++c.attach_calls;
    if (c.next_attach_rc != 0) return std::exchange(c.next_attach_rc, 0);
    return c.attach_rc;
}
int rtDeviceReset(int32_t) {
    auto &c = native_admission_transport::control();
    c.retired = true;
    if (c.reset_error == 0) native_admission_transport::release_provider_state();
    return c.reset_error;
}
int rtStreamCreate(rtStream_t *out, int32_t) {
    auto &c = native_admission_transport::control();
    const size_t call_index = ++c.stream_create_calls;
    if (c.stream_create_hook) {
        const int hook_rc = c.stream_create_hook(call_index);
        if (hook_rc != 0) return hook_rc;
    }
    if (call_index == c.fail_stream_create) return -4242;
    *out = std::malloc(1);
    if (*out != nullptr) streams.insert(*out);
    return *out ? 0 : -12;
}
int rtStreamDestroy(rtStream_t p) {
    auto &c = native_admission_transport::control();
    ++c.stream_destroy_calls;
    if (c.stream_destroy_hook) {
        const int hook_rc = c.stream_destroy_hook(p);
        if (hook_rc != 0) return hook_rc;
    }
    if (c.stream_destroy_rc != 0) return c.stream_destroy_rc;
    if (native_admission_transport::control().retired) {
        ++native_admission_transport::control().calls_after_retire;
        return -4244;
    }
    streams.erase(p);
    {
        std::lock_guard<std::mutex> lock(cnt_notify_mutex);
        auto &c = native_admission_transport::control();
        release_event_counter(c.event_cnt_notify_streams, p);
    }
    std::free(p);
    return 0;
}
int rtStreamQuery(rtStream_t) { return 0; }
int rtStreamSynchronize(rtStream_t stream) {
    auto &control = native_admission_transport::control();
    // Observe the one-shot control command separately from run completion.
    if (instance_stream && *instance_stream == stream) {
        instance_stream.reset();
        control.instance_sync_streams.push_back(stream);
    } else {
        control.observed_streams.push_back(stream);
    }
    if (control.stream_sync_hook) control.stream_sync_hook();
    if (control.stream_sync_rc == 0) complete_downloads(nullptr, stream);
    return control.stream_sync_rc;
}
int rtRegisterAllKernel(const rtDevBinary_t *, void **out) {
    auto &c = native_admission_transport::control();
    ++c.binary_register_calls;
    *out = &c.registered_binaries.emplace_back();
    return 0;
}
int rtKernelLaunchWithHandleV2(void *, uint64_t, uint32_t, rtArgsEx_t *, void *, rtStream_t stream, rtTaskCfgInfo_t *) {
    auto &c = native_admission_transport::control();
    if (c.trace_stream_events)
        c.stream_events.push_back({native_admission_transport::StreamEvent::Op::AicoreLaunch, stream, nullptr});
    return c.aicore_launch ? c.aicore_launch(stream) : -1;
}
const char *aclGetRecentErrMsg() { return "native admission CPU transport"; }
int aclInit(const char *) { return 0; }
int aclFinalize() { return 0; }
int aclFinalizeReference(uint64_t *) { return 0; }
int aclrtSetDevice(int32_t device) { return rtSetDevice(device); }
int aclrtResetDevice(int32_t device) { return rtDeviceReset(device); }
int aclrtResetDeviceForce(int32_t device) { return rtDeviceReset(device); }
int aclrtSynchronizeDeviceWithTimeout(int32_t) { return 0; }
int aclrtStreamAbort(aclrtStream) { return 0; }
int aclrtGetStreamAttribute(aclrtStream, aclrtStreamAttr attr, aclrtStreamAttrValue *result) {
    if (attr != ACL_STREAM_ATTR_FAILURE_MODE) return -1;
    auto &c = native_admission_transport::control();
    result->failureMode = c.failure_mode;
    return c.failure_mode_rc;
}
int aclrtGetThreadLastTaskId(uint32_t *task) {
    *task = 1;
    return 0;
}
int rtCtxGetCurrent(rtContext_t *out) { return aclrtGetCurrentContext(out); }
int rtCtxSetCurrent(rtContext_t context) { return aclrtSetCurrentContext(context); }
static int default_context;
static thread_local aclrtContext current_context = &default_context;
int aclrtGetDevice(int32_t *out) {
    *out = 0;
    return ACL_SUCCESS;
}
int aclrtGetCurrentContext(aclrtContext *out) {
    auto &c = native_admission_transport::control();
    if (c.get_current_context_hook) {
        const int hook_rc = c.get_current_context_hook();
        if (hook_rc != 0) {
            *out = nullptr;
            return hook_rc;
        }
    }
    if (c.get_current_context_rc != 0) {
        *out = nullptr;
        return c.get_current_context_rc;
    }
    *out = current_context;
    return 0;
}
int aclrtSetCurrentContext(aclrtContext context) {
    ++native_admission_transport::control().set_current_context_calls;
    current_context = context;
    return 0;
}
int aclrtCreateStream(aclrtStream *out) { return rtStreamCreate(out, 0); }
int aclrtDestroyStream(aclrtStream stream) { return rtStreamDestroy(stream); }
int aclrtMalloc(void **out, size_t bytes, int) { return rtMalloc(out, bytes, 0, 0); }
int aclrtFree(void *pointer) { return rtFree(pointer); }
int aclrtMallocHost(void **out, size_t bytes) { return allocate_pinned_host(out, bytes, true); }
int aclrtFreeHost(void *pointer) { return rtFreeHost(pointer); }
int aclrtCreateNotify(aclrtNotify *out, uint64_t) {
    auto &c = native_admission_transport::control();
    *out = nullptr;
    if (++c.notify_create_calls == c.fail_notify_create) return -4230;
    *out = std::malloc(1);
    if (*out != nullptr) {
        notifies.insert(*out);
        ++c.live_notifies;
    }
    return *out != nullptr ? 0 : -12;
}
int aclrtDestroyNotify(aclrtNotify notify) {
    notifies.erase(notify);
    --native_admission_transport::control().live_notifies;
    std::free(notify);
    return 0;
}
int aclrtRecordNotify(aclrtNotify, aclrtStream) {
    auto &c = native_admission_transport::control();
    ++c.notify_record_calls;
    return c.notify_record_rc;
}
int aclrtWaitAndResetNotify(aclrtNotify, aclrtStream, uint32_t timeout) {
    native_admission_transport::control().notify_wait_timeouts.push_back(timeout);
    return 0;
}

int aclrtGetMemInfo(int, size_t *free, size_t *total) {
    *free = *total = 1ULL << 30;
    return 0;
}
int aclrtCreateEvent(aclrtEvent *out) {
    ++native_admission_transport::control().timing_event_creates;
    return aclrtCreateEventExWithFlag(out, 0);
}
int aclrtEventGetTimestamp(aclrtEvent, uint64_t *timestamp) {
    *timestamp = ++native_admission_transport::control().event_timestamp_reads;
    return 0;
}
int aclrtCreateEventExWithFlag(aclrtEvent *out, uint32_t) {
    auto &c = native_admission_transport::control();
    ++c.event_create_calls;
    *out = nullptr;
    if (c.event_create_calls == c.fail_event_create) return -4210;
    *out = std::malloc(1);
    if (*out != nullptr) {
        events.insert(*out);
        ++c.live_events;
    }
    return *out ? 0 : -12;
}
int aclrtDestroyEvent(aclrtEvent p) {
    auto &c = native_admission_transport::control();
    ++c.event_destroy_calls;
    if (c.event_destroy_hook) {
        const int rc = c.event_destroy_hook(p);
        if (rc != 0) return rc;
    }
    if (c.event_destroy_rc != 0) return c.event_destroy_rc;
    if (c.cnt_notify_shared_with_stream_events) {
        std::lock_guard<std::mutex> lock(cnt_notify_mutex);
        release_event_counter(c.event_cnt_notify_events, p);
    }
    events.erase(p);
    --c.live_events;
    std::free(p);
    return 0;
}
int aclrtRecordEvent(aclrtEvent event, aclrtStream stream) {
    auto &c = native_admission_transport::control();
    if (c.cnt_notify_shared_with_stream_events) {
        std::lock_guard<std::mutex> lock(cnt_notify_mutex);
        if (!c.event_cnt_notify_streams.count(stream)) {
            if (c.cnt_notify_slots.size() + c.event_cnt_notify_refs.size() >= c.cnt_notify_capacity)
                return ACL_ERROR_RT_RESOURCE_ALLOC_FAIL;
            const auto id = ++c.event_cnt_notify_created;
            c.event_cnt_notify_streams.emplace(stream, id);
            c.event_cnt_notify_refs.emplace(id, 1);
        }
        release_event_counter(c.event_cnt_notify_events, event);
        const auto id = c.event_cnt_notify_streams.at(stream);
        c.event_cnt_notify_events.emplace(event, id);
        ++c.event_cnt_notify_refs.at(id);
    }
    std::lock_guard<std::mutex> lock(downloads_mutex);
    for (auto &copy : c.async_downloads) {
        if (copy.stream == stream && !copy.event && !copy.complete) copy.event = event;
    }
    if (c.trace_stream_events)
        c.stream_events.push_back({native_admission_transport::StreamEvent::Op::Record, stream, event});
    return 0;
}
int aclrtResetEvent(aclrtEvent, aclrtStream) { return 0; }
int aclrtQueryEventStatus(aclrtEvent event, aclrtEventRecordedStatus *out) {
    if (native_admission_transport::control().events_complete) complete_downloads(event, nullptr);
    *out = native_admission_transport::control().events_complete ? ACL_EVENT_RECORDED_STATUS_COMPLETE :
                                                                   ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return 0;
}
int aclrtSynchronizeEventWithTimeout(aclrtEvent event, int32_t) {
    if (native_admission_transport::control().event_wait_rc == 0) complete_downloads(event, nullptr);
    return native_admission_transport::control().event_wait_rc;
}
int aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event) {
    auto &c = native_admission_transport::control();
    if (c.trace_stream_events)
        c.stream_events.push_back({native_admission_transport::StreamEvent::Op::Wait, stream, event});
    return 0;
}
int aclrtSynchronizeStream(aclrtStream stream) { return rtStreamSynchronize(stream); }
int aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t) { return rtStreamSynchronize(stream); }
int aclrtGetStreamResLimit(aclrtStream, int, uint32_t *out) {
    *out = 1;
    return 0;
}
int aclrtMemset(void *p, size_t capacity, int32_t value, size_t bytes) {
    if (bytes > capacity) return -2;
    std::memset(p, value, bytes);
    return 0;
}
int aclrtMemsetAsync(void *p, size_t capacity, int32_t value, size_t bytes, aclrtStream) {
    auto &c = native_admission_transport::control();
    if (++c.async_memset_calls == c.fail_async_memset) return -872;
    return aclrtMemset(p, capacity, value, bytes);
}
int aclrtMemcpyAsync(
    void *dst, size_t capacity, const void *src, size_t bytes, aclrtMemcpyKind kind, aclrtStream stream
) {
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST)
        return rtMemcpyAsync(dst, capacity, src, bytes, RT_MEMCPY_DEVICE_TO_HOST, stream);
    if (kind != ACL_MEMCPY_HOST_TO_DEVICE) return -2;
    auto &c = native_admission_transport::control();
    c.private_upload_streams.push_back(stream);
    if (c.trace_stream_events)
        c.stream_events.push_back({native_admission_transport::StreamEvent::Op::Upload, stream, dst});
    const int rc = rtMemcpyAsync(dst, capacity, src, bytes, RT_MEMCPY_HOST_TO_DEVICE, stream);
    return rc != 0 ? rc : c.private_upload_rc;
}
int aclrtSetOpExecuteTimeOutV2(uint64_t wanted, uint64_t *actual) {
    auto &c = native_admission_transport::control();
    ++c.op_timeout_calls;
    c.requested_op_timeout_us = wanted;
    if (c.op_timeout_rc != 0) return c.op_timeout_rc;
    *actual = c.replace_op_timeout ? c.actual_op_timeout_us : wanted;
    return 0;
}
int aclrtStreamGetId(aclrtStream, int32_t *out) {
    *out = 1;
    return 0;
}
int aclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode *mode) {
    auto &c = native_admission_transport::control();
    if (std::this_thread::get_id() == c.caller_thread) {
        if (++c.capture_mode_exchanges == c.fail_capture_mode_exchange) return -872;
    } else {
        ++c.reader_capture_mode_exchanges;
    }
    static thread_local auto current = ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
    std::swap(current, *mode);
    return 0;
}
int aclmdlRICaptureGetInfo(aclrtStream stream, aclmdlRICaptureStatus *status, aclmdlRI *model) {
    auto &c = native_admission_transport::control();
    ++c.capture_queries;
    if (c.capture_info_rc != 0) return c.capture_info_rc;
    if (c.recording_invalidated) {
        *status = ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED;
        *model = nullptr;
        return 0;
    }
    const bool recording = c.recording_active || (c.recording_stream && stream == c.recording_stream);
    *status = recording ? ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE : ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    *model = nullptr;
    return 0;
}
int dlog_setlevel(int, int, int) { return 0; }
}
namespace host {
LoadAicpuOp::~LoadAicpuOp() {
    auto &c = native_admission_transport::control();
    if (c.loader_has_live_state) {
        c.loader_has_live_state = false;
        ++c.loader_destructor_finalize_calls;
    }
}
int LoadAicpuOp::Finalize(rtStream_t) {
    auto &c = native_admission_transport::control();
    ++c.loader_finalize_calls;
    return c.loader_finalize_error;
}
void LoadAicpuOp::ForgetWithoutUnload() {
    auto &c = native_admission_transport::control();
    ++c.loader_forget_calls;
    c.loader_has_live_state = false;
}
int LoadAicpuOp::BootstrapDispatcher(const void *, size_t, const void *, size_t, rtStream_t, int) {
    return native_admission_transport::control().loader_start_rc;
}
int LoadAicpuOp::Init(const std::vector<std::string> &) {
    return native_admission_transport::control().loader_start_rc;
}
int LoadAicpuOp::LaunchBuiltInOp(
    rtStream_t stream, void *args, size_t bytes, int, const std::string &name,
    const std::vector<rtHostInputInfo_t> &relocations
) {
    auto &c = native_admission_transport::control();
    if (name == KernelNames::InitInstanceName) {
        if (args == nullptr || bytes == 0) return -1;
        if (c.instance_init_rc != 0) return c.instance_init_rc;
        instance_stream = stream;
        c.instance_init_streams.push_back(stream);
        return 0;
    }
    if (name == KernelNames::RunName) {
        if (args == nullptr) return -1;
        auto &copy = c.aicpu_argument_copies.emplace_back(bytes);
        for (const auto &rel : relocations) {
            if (bytes < sizeof(uint64_t) || rel.addrOffset > bytes - sizeof(uint64_t) || rel.dataOffset >= bytes)
                return -1;
            const uint64_t pointer = reinterpret_cast<uint64_t>(copy.data() + rel.dataOffset);
            std::memcpy(static_cast<unsigned char *>(args) + rel.addrOffset, &pointer, sizeof(pointer));
        }
        std::memcpy(copy.data(), args, bytes);
        args = copy.data();
    }
    if (c.trace_stream_events && name == KernelNames::RunName)
        c.stream_events.push_back({native_admission_transport::StreamEvent::Op::AicpuLaunch, stream, nullptr});
    if (c.aicpu_payload) return c.aicpu_payload(stream, args, bytes, name);
    if (name != KernelNames::RegisterCallableName) return c.loader_start_rc;
    if (!c.allow_registration || bytes != sizeof(RegisterCallableArgs)) return -1;
    c.registered_ids.push_back(static_cast<RegisterCallableArgs *>(args)->active_callable_id);
    c.registration_streams.push_back(stream);
    return c.registration_launch_rc;
}
}  // namespace host

// The native-admission binary exports these for the real PMU lease's dlsym.
extern "C" int prof_drv_start(unsigned int, unsigned int, void *) {
    auto &state = native_admission_transport::control();
    ++state.pmu_start_calls;
    return state.pmu_start_rc;
}
extern "C" int prof_stop(unsigned int, unsigned int) {
    ++native_admission_transport::control().pmu_stop_calls;
    return 0;
}
extern "C" int halProfDataFlush(unsigned int, unsigned int, unsigned int *bytes) {
    *bytes = 0;
    return 0;
}
extern "C" int prof_channel_read(unsigned int, unsigned int, char *, unsigned int) { return 0; }

extern "C" {
int rtGetC2cCtrlAddr(uint64_t *address, uint32_t *bytes) {
    auto &c = native_admission_transport::control();
    ++c.c2c_calls;
    if (c.c2c_rc != 0) return c.c2c_rc;
    *address = c.c2c_address;
    *bytes = 4096;
    return 0;
}
int halGetDeviceInfo(uint32_t, int32_t module, int32_t info, int64_t *out) {
    auto &c = native_admission_transport::control();
    ++c.topology_query_calls;
    if (c.topology_query_rc != 0) return c.topology_query_rc;
    *out = module == MODULE_TYPE_SYSTEM && info == INFO_TYPE_PHY_DIE_ID ? 0 : static_cast<int64_t>(c.topology_mask);
    return 0;
}
int halGetDeviceInfoByBuff(uint32_t, int32_t, int32_t, void *out, int32_t *bytes) {
    if (*bytes < static_cast<int32_t>(sizeof(uint64_t))) return -1;
    *static_cast<uint64_t *>(out) = 0xffffff;
    return 0;
}
int halMemCtl(int, void *, size_t, void *out, size_t *) {
    auto &c = native_admission_transport::control();
    ++c.ctrl_query_calls;
    if (c.ctrl_query_hook) c.ctrl_query_hook();
    if (c.ctrl_query_rc != 0) return c.ctrl_query_rc;
    auto *mapping = static_cast<AddrMapOutPara *>(out);
    mapping->ptr = 0x100000000;
    mapping->len = 0x100000000;
    return 0;
}
int halResMap(unsigned int, res_map_info *info, uint64_t *address, unsigned int *bytes) {
    auto &c = native_admission_transport::control();
    ++c.ctrl_query_calls;
    if (c.ctrl_query_hook) c.ctrl_query_hook();
    if (c.ctrl_query_rc != 0) return c.ctrl_query_rc;
    *address = 0x100000000UL + info->res_id * 0x300000UL;
    *bytes = 0x300000;
    return 0;
}
}

extern "C" drvError_t halResourceInfoQuery(uint32_t, uint32_t, drvResourceType_t type, struct halResourceInfo *info) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    ++c.cnt_notify_query_calls;
    if (c.cnt_notify_query_rc != 0) return c.cnt_notify_query_rc;
    if (type != DRV_RESOURCE_CNT_NOTIFY_ID) return -1;
    const auto snapshot = c.cnt_notify_resource_snapshot.value_or(
        std::make_pair(
            static_cast<uint32_t>(c.cnt_notify_capacity),
            static_cast<uint32_t>(c.cnt_notify_slots.size() + c.event_cnt_notify_refs.size())
        )
    );
    *info = {snapshot.first, snapshot.second, {}};
    return 0;
}

extern "C" int aclrtCntNotifyCreate(aclrtCntNotify *out, uint64_t) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    *out = nullptr;
    if (++c.cnt_notify_create_calls == c.fail_cnt_notify_create) return -9;
    const size_t event_counters = c.cnt_notify_shared_with_stream_events ? c.event_cnt_notify_refs.size() : 0;
    if (c.cnt_notify_slots.size() + event_counters >= c.cnt_notify_capacity) return ACL_ERROR_RT_NO_NOTIFY_RESOURCE;
    auto &slot = c.cnt_notify_slots[static_cast<uint32_t>(++c.cnt_notify_created)];
    *out = &slot;
    return 0;
}
extern "C" int aclrtCntNotifyDestroy(aclrtCntNotify handle) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    for (auto it = c.cnt_notify_slots.begin(); it != c.cnt_notify_slots.end(); ++it) {
        if (&it->second != handle) continue;
        if (it->second.mapped) return -1;
        c.cnt_notify_slots.erase(it);
        ++c.cnt_notify_destroyed;
        return 0;
    }
    return -1;
}
extern "C" int aclrtCntNotifyGetId(aclrtCntNotify handle, uint32_t *id) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    if (++c.cnt_notify_get_id_calls == c.fail_cnt_notify_get_id) return -9;
    for (auto &[slot_id, slot] : c.cnt_notify_slots) {
        if (&slot != handle) continue;
        *id = slot_id;
        return 0;
    }
    return -1;
}
extern "C" int rtGetDevResAddress(rtDevResInfo *mapping, rtDevResAddrInfo *out) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    if (++c.cnt_notify_map_calls == c.fail_cnt_notify_map) return -9;
    const auto it = c.cnt_notify_slots.find(mapping->resId);
    if (it == c.cnt_notify_slots.end() || it->second.mapped) return -1;
    it->second.mapped = true;
    *out->address = reinterpret_cast<uint64_t>(&it->second.value);
    *out->bytes = sizeof(uint32_t);
    return 0;
}
extern "C" int rtReleaseDevResAddress(rtDevResInfo *mapping) {
    std::lock_guard<std::mutex> lock(cnt_notify_mutex);
    auto &c = native_admission_transport::control();
    ++c.cnt_notify_release_calls;
    if (c.cnt_notify_release_hook) {
        const int hook_rc = c.cnt_notify_release_hook(mapping->resId);
        if (hook_rc != 0) return hook_rc;
    }
    if (c.cnt_notify_release_rc != 0) return c.cnt_notify_release_rc;
    const auto it = c.cnt_notify_slots.find(mapping->resId);
    if (it == c.cnt_notify_slots.end() || !it->second.mapped) return -1;
    it->second.mapped = false;
    return 0;
}

extern "C" int rtMemset(void *dst, uint64_t maximum, uint32_t value, uint64_t bytes) {
    return aclrtMemset(dst, maximum, value, bytes);
}

extern "C" int rtGetL2CacheOffset(uint32_t, uint64_t *offset) {
    *offset = 0;
    return 0;
}
