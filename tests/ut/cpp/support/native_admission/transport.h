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
// Allocation and transport faults; all admission decisions stay in production code.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <string>
#include <vector>
namespace native_admission_transport {
struct AsyncCopy {
    void *destination;
    const void *source;
    size_t bytes;
};
struct Control {
    size_t ceiling{std::numeric_limits<size_t>::max()};
    size_t bytes{0};
    size_t allocations{0};
    size_t successful_allocations{0};
    size_t fail_allocation{0};
    int allocation_failure_rc{-12};
    size_t failed_allocation_bytes{0};
    bool allocation_failure_with_storage{false};
    std::vector<std::pair<void *, size_t>> allocated_device_blocks;
    int host_alloc_rc{0};
    size_t host_allocations{0};
    size_t live_host_allocations{0};
    void *selected_host_free{nullptr};
    int selected_host_free_rc{0};
    size_t selected_host_free_attempts{0};
    int loader_finalize_error{0};
    size_t loader_finalize_calls{0};
    int reset_error{0};
    bool retired{false};
    size_t calls_after_retire{0};
    int attach_rc{0};
    std::function<void()> attach_hook;
    std::function<int(void *)> set_context_hook;
    int pmu_start_rc{0};
    size_t pmu_start_calls{0};
    size_t pmu_stop_calls{0};
    int op_timeout_rc{0};
    bool replace_op_timeout{false};
    uint64_t actual_op_timeout_us{0};
    uint64_t requested_op_timeout_us{0};
    size_t op_timeout_calls{0};
    int copy_rc{0};
    uint64_t copy_error_bytes{0};
    bool defer_async_copies{false};
    void *failed_async_destination{nullptr};
    int async_copy_rc{0};
    std::vector<AsyncCopy> deferred_copies;
    int free_rc{0};
    void *selected_free{nullptr};
    int selected_free_rc{0};
    size_t selected_free_attempts{0};
    int loader_start_rc{-1};
    std::function<void()> ctrl_query_hook;
    int ctrl_query_rc{0};
    size_t ctrl_query_calls{0};
    size_t topology_query_calls{0};
    int topology_query_rc{0};
    uint64_t topology_mask{0xf};
    int c2c_rc{0};
    uint64_t c2c_address{0x12340000};
    size_t c2c_calls{0};
    std::function<int(void *, void *, size_t, const std::string &)> aicpu_payload;
    std::vector<std::vector<unsigned char>> aicpu_argument_copies;
    size_t binary_register_calls{0};
    size_t event_create_calls{0};
    size_t event_destroy_calls{0};
    size_t live_events{0};
    size_t fail_event_create{0};
    int event_destroy_rc{0};
    int capture_info_rc{0};
    bool recording_invalidated{false};
    size_t stream_create_calls{0};
    size_t fail_stream_create{0};
    size_t d2h_calls{0};
    size_t d2h_bytes{0};
    std::vector<const void *> downloads;
    std::function<int(const void *, uint64_t)> d2h_hook;
    // Opt-in registration leaf; the real maker/registry/control-stream wait remain above it.
    bool allow_registration{false};
    int registration_launch_rc{0};
    std::vector<int> registered_ids;
    std::vector<void *> registration_streams;
    size_t async_memset_calls{0};
    size_t fail_async_memset{0};
    int stream_sync_rc{0};
    std::function<void()> stream_sync_hook;
    std::vector<int32_t> stream_sync_timeouts;
    int stream_query_rc{0};
    std::function<int(void *)> stream_query_hook;
    size_t device_sync_calls{0};
    int device_sync_rc{0};
    int reset_device_force_calls{0};
    std::vector<void *> observed_streams;
    bool events_complete{true};
    bool recording_active{false};
    size_t capture_mode_exchanges{0};
    size_t fail_capture_mode_exchange{0};
    int event_wait_rc{0};
    std::vector<std::pair<void *, const void *>> uploads;
};
Control &control();
void set_d2h_hook(std::function<int(const void *, uint64_t)> hook);
void release_provider_state();
}  // namespace native_admission_transport
