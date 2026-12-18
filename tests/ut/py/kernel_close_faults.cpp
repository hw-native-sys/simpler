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

#include <cstdint>
#include <array>
#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>

#include "common/host_log_state.h"

struct KernelArgsHelper;
class LaunchProgressSink;

namespace {
int failure_kind = 0;
int attempts = 0;
bool pending = false;
int failures_to_skip = 0;
void *failed_destroy_handle = nullptr;
int failed_destroy_attempts = 0;
int failed_destroy_successes = 0;
void *runtime_owner_base = nullptr;
SimplerHostLogState test_log_state{};
bool guard_acl = false;
std::array<int, 8> forbidden_calls{};
int forced_current_device = -2;
int (*real_acl_init)(const char *) = nullptr;
int (*real_acl_set_device)(int) = nullptr;
int (*real_rt_reset_device)(int) = nullptr;
int (*real_acl_reset_device)(int) = nullptr;
int (*real_get_device)(int *) = nullptr;
int (*real_set_device)(int) = nullptr;
int (*real_set_op_timeout)(uint64_t, uint64_t *) = nullptr;
int (*real_capture_info)(void *, void *, void **) = nullptr;
void *capture_fault_stream = nullptr;
int capture_queries_until_fault = 0;
int capture_query_faults = 0;
int (*real_memcpy)(void *, uint64_t, const void *, uint64_t, int) = nullptr;
int (*real_record_event)(void *, void *) = nullptr;
using CoreLaunch = int (*)(void *, uint64_t, uint32_t, void *, void *, void *, void *);
CoreLaunch real_core_launch = nullptr;
void *entry_fault_stream = nullptr;
void *watched_event = nullptr;
bool reject_entry_record = false;
bool entry_rejected = false;
int entry_failures = 0, watched_event_destroys = 0, core_launch_calls = 0, entry_guard_hits = 0;
int copies = 0;
using PublishForLaunch = int (*)(KernelArgsHelper &, void *, LaunchProgressSink &);
PublishForLaunch real_publish_for_launch = nullptr;
bool fail_launch_publication = false;
int launch_publication_failures = 0;
bool fake_device_drain = false;
int device_drain_calls = 0;
// Targeting an allocation by identity rather than by a call index: a
// device-free failure has to land on a named resource for the test to claim
// anything about that resource's owner. The window is opened immediately
// before the call that allocates it.
bool watch_next_alloc = false;
void *watched_alloc_ptr = nullptr;
int watched_free_hits = 0;
int unload_failures_left = 0;
int unload_calls = 0;
int func_lookup_failures_left = 0;
// Independent of `guard_acl`, which refuses all six ACL/rt symbols at once and
// exists to assert that kernel mode calls none of them. This one fails a
// bounded number of resets and then lets the real call through, so a second
// lifecycle can still come up. It covers the two soft resets only —
// `aclrtResetDeviceForce` belongs to the fatal branch and stays uninjectable.
int reset_failures_left = 0;
int reset_calls = 0;

int forbidden(size_t index) {
    ++forbidden_calls[index];
    return -4322;
}

// Count one owner request even if the SDK re-enters an interposed release.
thread_local unsigned destroy_depth = 0;
int destroy(const char *symbol, void *handle, int kind) {
    const bool outermost = destroy_depth++ == 0;
    const bool retrying_handle =
        outermost && kind == failure_kind && failed_destroy_handle != nullptr && handle == failed_destroy_handle;
    if (retrying_handle) ++failed_destroy_attempts;
    if (outermost && failure_kind == kind) {
        ++attempts;
        if (pending && attempts > failures_to_skip) {
            pending = false;
            failed_destroy_handle = handle;
            failed_destroy_attempts = 1;
            failed_destroy_successes = 0;
            --destroy_depth;
            return -4321;
        }
    }
    auto real_destroy = reinterpret_cast<int (*)(void *)>(dlsym(RTLD_NEXT, symbol));
    const int rc = real_destroy(handle);
    --destroy_depth;
    if (retrying_handle && rc == 0) ++failed_destroy_successes;
    return rc;
}
}  // namespace

extern "C" void arm_destroy_failure(int kind) {
    failure_kind = kind;
    failed_destroy_handle = nullptr;
    failed_destroy_attempts = failed_destroy_successes = 0;
    attempts = 0;
    pending = true;
    failures_to_skip = 0;
}

extern "C" void arm_destroy_failure_after(int kind, int skip) {
    failure_kind = kind;
    failed_destroy_handle = nullptr;
    failed_destroy_attempts = failed_destroy_successes = 0;
    attempts = 0;
    pending = true;
    failures_to_skip = skip;
}

extern "C" int destroy_attempts() { return attempts; }
extern "C" int failed_destroy_retry_attempts() { return failed_destroy_attempts; }
extern "C" int failed_destroy_retry_successes() { return failed_destroy_successes; }

extern "C" void arm_acl_guard() {
    forbidden_calls.fill(0);
    guard_acl = true;
}
extern "C" void disarm_acl_guard() { guard_acl = false; }
extern "C" int acl_call_count(int index) { return forbidden_calls.at(index); }
extern "C" void arm_fatal_drain() {
    fake_device_drain = true;
    device_drain_calls = 0;
}
extern "C" int fatal_drain_count() { return device_drain_calls; }

extern "C" int aclInit(const char *config) {
    if (guard_acl) return forbidden(0);
    return real_acl_init != nullptr ? real_acl_init(config) : -4323;
}
extern "C" int aclrtSetDevice(int device) {
    if (guard_acl) return forbidden(1);
    return real_acl_set_device != nullptr ? real_acl_set_device(device) : -4323;
}
extern "C" int rtSetDevice(int device) {
    if (guard_acl) return forbidden(6);
    return real_set_device != nullptr ? real_set_device(device) : -4323;
}
extern "C" int aclrtSetOpExecuteTimeOutV2(uint64_t timeout, uint64_t *actual) {
    if (guard_acl) return forbidden(7);
    return real_set_op_timeout != nullptr ? real_set_op_timeout(timeout, actual) : -4323;
}
extern "C" void force_current_device(int device) { forced_current_device = device; }
extern "C" int aclrtGetDevice(int *device) {
    if (forced_current_device != -2) {
        *device = forced_current_device;
        return 0;
    }
    return real_get_device != nullptr ? real_get_device(device) : -4323;
}
extern "C" void arm_capture_query_failure(void *stream, int query) {
    capture_fault_stream = stream;
    capture_queries_until_fault = query;
    capture_query_faults = 0;
}
extern "C" int capture_query_failure_hits() { return capture_query_faults; }
extern "C" int aclmdlRICaptureGetInfo(void *stream, void *status, void **model) {
    if (stream == capture_fault_stream && capture_queries_until_fault > 0 && --capture_queries_until_fault == 0) {
        ++capture_query_faults;
        return -4321;
    }
    auto query = real_capture_info != nullptr ?
                     real_capture_info :
                     reinterpret_cast<decltype(real_capture_info)>(dlsym(RTLD_NEXT, "aclmdlRICaptureGetInfo"));
    return query != nullptr ? query(stream, status, model) : -4323;
}

extern "C" int copy_call_count() { return copies; }
extern "C" int rtMemcpy(void *dst, uint64_t dst_bytes, const void *src, uint64_t src_bytes, int kind) {
    ++copies;
    return real_memcpy != nullptr ? real_memcpy(dst, dst_bytes, src, src_bytes, kind) : -4323;
}

extern "C" void arm_launch_publication_failure() {
    fail_launch_publication = true;
    launch_publication_failures = 0;
}
extern "C" int launch_publication_failure_hits() { return launch_publication_failures; }

// A host-side refusal before publication marks any device submission. This
// boundary is shared by all onboard RTS argument packets.
int publish_for_launch(KernelArgsHelper &args, void *stream, LaunchProgressSink &sink) {
    if (fail_launch_publication) {
        fail_launch_publication = false;
        ++launch_publication_failures;
        return -4321;
    }
    return real_publish_for_launch == nullptr ? -4323 : real_publish_for_launch(args, stream, sink);
}
extern "C" void arm_entry_record_failure(void *stream) {
    entry_fault_stream = stream;
    watched_event = nullptr;
    reject_entry_record = true;
    entry_rejected = false;
    entry_failures = watched_event_destroys = entry_guard_hits = 0;
}
extern "C" int entry_record_failures() { return entry_failures; }
extern "C" int entry_event_destroys() { return watched_event_destroys; }
extern "C" int entry_kernel_guard_hits() { return entry_guard_hits; }
extern "C" int core_launch_call_count() { return core_launch_calls; }
extern "C" int aclrtRecordEvent(void *event, void *stream) {
    if (reject_entry_record && stream == entry_fault_stream) {
        reject_entry_record = false;
        entry_rejected = true;
        watched_event = event;
        ++entry_failures;
        return -4321;
    }
    return real_record_event == nullptr ? -4323 : real_record_event(event, stream);
}
extern "C" int rtKernelLaunchWithHandleV2(
    void *handle, uint64_t entry, uint32_t blocks, void *args, void *sm, void *stream, void *config
) {
    ++core_launch_calls;
    // Ignoring the rejected caller edge must not execute unordered user work.
    if (reject_entry_record || entry_rejected) {
        ++entry_guard_hits;
        return -4326;
    }
    return real_core_launch == nullptr ? -4323 : real_core_launch(handle, entry, blocks, args, sm, stream, config);
}
extern "C" void arm_reset_failures(int count) {
    reset_failures_left = count;
    reset_calls = 0;
}
extern "C" int reset_call_count() { return reset_calls; }

namespace {
bool reset_should_fail() {
    ++reset_calls;
    if (reset_failures_left <= 0) return false;
    --reset_failures_left;
    return true;
}
// Count the owner's request once even when ACL delegates to the RT entry.
thread_local unsigned reset_depth = 0;
int reset_device(const char *symbol, int device, int (*bound_reset)(int)) {
    const bool outermost = reset_depth++ == 0;
    if (outermost && reset_should_fail()) {
        --reset_depth;
        return -4321;
    }
    auto reset = bound_reset != nullptr ? bound_reset : reinterpret_cast<int (*)(int)>(dlsym(RTLD_NEXT, symbol));
    const int rc = reset != nullptr ? reset(device) : -4323;
    --reset_depth;
    return rc;
}
}  // namespace

extern "C" int aclrtResetDevice(int device) {
    if (guard_acl) return forbidden(2);
    return reset_device("aclrtResetDevice", device, real_acl_reset_device);
}
extern "C" int aclrtResetDeviceForce(int device) {
    if (guard_acl) return forbidden(3);
    return reinterpret_cast<int (*)(int)>(dlsym(RTLD_NEXT, "aclrtResetDeviceForce"))(device);
}
extern "C" int aclFinalize() {
    if (guard_acl) return forbidden(4);
    return reinterpret_cast<int (*)()>(dlsym(RTLD_NEXT, "aclFinalize"))();
}
extern "C" int rtDeviceReset(int device) {
    if (guard_acl) return forbidden(5);
    return reset_device("rtDeviceReset", device, real_rt_reset_device);
}
extern "C" int aclrtSynchronizeDeviceWithTimeout(int32_t timeout) {
    if (fake_device_drain) {
        ++device_drain_calls;
        return 0;
    }
    return reinterpret_cast<int (*)(int32_t)>(dlsym(RTLD_NEXT, "aclrtSynchronizeDeviceWithTimeout"))(timeout);
}

// The ctypes loader has no ChipWorker to bind a process-owned logger sink.
extern "C" int bind_test_owner(void *symbol) {
    Dl_info owner{};
    if (symbol == nullptr || dladdr(symbol, &owner) == 0) return -1;
    runtime_owner_base = owner.dli_fbase;
    return 0;
}

extern "C" int bind_test_acl(void *runtime) {
    real_acl_init = reinterpret_cast<decltype(real_acl_init)>(dlsym(runtime, "aclInit"));
    real_acl_set_device = reinterpret_cast<decltype(real_acl_set_device)>(dlsym(runtime, "aclrtSetDevice"));
    real_rt_reset_device = reinterpret_cast<decltype(real_rt_reset_device)>(dlsym(runtime, "rtDeviceReset"));
    real_acl_reset_device = reinterpret_cast<decltype(real_acl_reset_device)>(dlsym(runtime, "aclrtResetDevice"));
    return real_acl_init && real_acl_set_device && real_acl_reset_device && real_rt_reset_device ? 0 : -1;
}

extern "C" int bind_test_rts(void *runtime) {
    if (bind_test_owner(dlsym(runtime, "create_device_context")) != 0) return -1;
    // ACL is a dependency of the RTLD_LOCAL component and need not be in the
    // preload shim's RTLD_NEXT lookup scope.
    if (bind_test_acl(runtime) != 0) return -1;
    real_get_device = reinterpret_cast<int (*)(int *)>(dlsym(runtime, "aclrtGetDevice"));
    real_capture_info = reinterpret_cast<decltype(real_capture_info)>(dlsym(runtime, "aclmdlRICaptureGetInfo"));
    real_set_device = reinterpret_cast<int (*)(int)>(dlsym(runtime, "rtSetDevice"));
    real_set_op_timeout = reinterpret_cast<int (*)(uint64_t, uint64_t *)>(dlsym(runtime, "aclrtSetOpExecuteTimeOutV2"));
    real_memcpy = reinterpret_cast<int (*)(void *, uint64_t, const void *, uint64_t, int)>(dlsym(runtime, "rtMemcpy"));
    real_record_event = reinterpret_cast<decltype(real_record_event)>(dlsym(runtime, "aclrtRecordEvent"));
    real_core_launch = reinterpret_cast<CoreLaunch>(dlsym(runtime, "rtKernelLaunchWithHandleV2"));
    real_publish_for_launch = reinterpret_cast<PublishForLaunch>(
        dlsym(runtime, "_Z18publish_for_launchR16KernelArgsHelperPvR18LaunchProgressSink")
    );
    if (!real_get_device || !real_set_device || !real_set_op_timeout || !real_memcpy || !real_record_event ||
        !real_core_launch || !real_publish_for_launch)
        return -1;
    return 0;
}

extern "C" int bind_test_log(void *runtime) {
    if (bind_test_rts(runtime) != 0) return -1;
    test_log_state.threshold = 40;
    test_log_state.sink_owner_pid = getpid();
    test_log_state.sink_process_pid = getpid();
    test_log_state.sink_context = &test_log_state;
    test_log_state.sink_enqueue = [](void *, SimplerHostLogState *, const char *record, uint32_t size) {
        return std::fwrite(record, 1, size, stderr) == size ? 1 : 0;
    };
    auto bind = reinterpret_cast<SimplerHostLogBindStateFn>(dlsym(runtime, "simpler_host_log_bind_state"));
    return bind == nullptr ? -1 : bind(&test_log_state);
}

extern "C" int rtStreamDestroy(void *stream) { return destroy("rtStreamDestroy", stream, 1); }
extern "C" int aclrtDestroyEvent(void *event) {
    if (event == watched_event) ++watched_event_destroys;
    return destroy("aclrtDestroyEvent", event, 2);
}

// Fail the device free of the next allocation to be made, once. `rtMalloc`
// below is what learns the address.
extern "C" void arm_free_failure_for_next_alloc() {
    watch_next_alloc = true;
    watched_alloc_ptr = nullptr;
    watched_free_hits = 0;
}
extern "C" int free_failure_hits() { return watched_free_hits; }
extern "C" int watched_alloc_found() { return watched_alloc_ptr != nullptr ? 1 : 0; }

// Signatures mirror CANN's exactly (rtMemType_t is uint32_t, moduleId is
// uint16_t, rtBinHandle and rtFuncHandle are void *), so interposing forwards
// the caller's arguments unchanged.
extern "C" int rtMalloc(void **ptr, uint64_t size, uint32_t type, uint16_t module_id) {
    auto real = reinterpret_cast<int (*)(void **, uint64_t, uint32_t, uint16_t)>(dlsym(RTLD_NEXT, "rtMalloc"));
    int rc = real(ptr, size, type, module_id);
    if (rc == 0 && watch_next_alloc) {
        watch_next_alloc = false;
        watched_alloc_ptr = *ptr;
    }
    return rc;
}

extern "C" int rtFree(void *ptr) {
    // SDK teardown may free a recycled address after the runtime released its
    // owner. Only calls from the bound runtime belong to this fault contract.
    Dl_info caller{};
    void *return_address = __builtin_extract_return_addr(__builtin_return_address(0));
    const bool runtime_call = runtime_owner_base == nullptr ||
                              (dladdr(return_address, &caller) != 0 && caller.dli_fbase == runtime_owner_base);
    if (!runtime_call) return reinterpret_cast<int (*)(void *)>(dlsym(RTLD_NEXT, "rtFree"))(ptr);
    if (failed_destroy_handle != nullptr && ptr == failed_destroy_handle)
        std::fprintf(
            stderr, "close fault: owned rtFree(%p), caller=%s, attempts=%d, successes=%d\n", ptr,
            caller.dli_sname == nullptr ? "unknown" : caller.dli_sname, failed_destroy_attempts,
            failed_destroy_successes
        );
    if (watched_alloc_ptr != nullptr && ptr == watched_alloc_ptr) {
        watched_alloc_ptr = nullptr;
        ++watched_free_hits;
        return -4321;
    }
    return destroy("rtFree", ptr, 4);
}

// `rtsBinaryUnload` and `rtsFuncGetByName` are the two calls that decide
// whether the AICPU loader keeps its handle: the first is the release, the
// second is what makes `Init` roll back after the binary is already loaded.
extern "C" void arm_unload_failures(int count) {
    unload_failures_left = count;
    unload_calls = 0;
}
extern "C" int unload_call_count() { return unload_calls; }

extern "C" int rtsBinaryUnload(const void *handle) {
    ++unload_calls;
    if (unload_failures_left > 0) {
        --unload_failures_left;
        return -4321;
    }
    return reinterpret_cast<int (*)(const void *)>(dlsym(RTLD_NEXT, "rtsBinaryUnload"))(handle);
}

extern "C" void arm_func_lookup_failure(int count) { func_lookup_failures_left = count; }

extern "C" int rtsFuncGetByName(const void *handle, const char *name, void **func) {
    if (func_lookup_failures_left > 0) {
        --func_lookup_failures_left;
        return -4321;
    }
    return reinterpret_cast<int (*)(const void *, const char *, void **)>(dlsym(RTLD_NEXT, "rtsFuncGetByName"))(
        handle, name, func
    );
}

extern "C" int aclrtCreateEventExWithFlag(void **event, uint32_t flag) {
    if (failure_kind == 3 && pending) {
        pending = false;
        return -4321;
    }
    auto create = reinterpret_cast<int (*)(void **, uint32_t)>(dlsym(RTLD_NEXT, "aclrtCreateEventExWithFlag"));
    return create(event, flag);
}
