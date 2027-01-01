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
#include <list>
#include <map>
#include <optional>
#include <utility>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "runtime/rt.h"
namespace native_admission_transport {
struct AsyncCopy {
    void *destination;
    const void *source;
    size_t bytes;
    rtMemcpyKind_t kind;
    rtStream_t stream;
};
struct Download {
    void *destination;
    const void *source;
    size_t bytes;
    rtStream_t stream;
    void *event{nullptr};
    bool complete{false};
};
struct StreamEvent {
    enum class Op { Record, Wait, Upload, AicoreLaunch, AicpuLaunch };
    Op op;
    void *stream;
    void *event;
};
struct alignas(32) CntNotifySlot {
    uint32_t value{0};
    bool mapped{false};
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
    bool host_alloc_failure_with_storage{false};
    std::function<int(void *, size_t)> host_alloc_hook;
    int host_free_rc{0};
    std::function<int(void *)> host_free_hook;
    size_t host_allocations{0};
    size_t live_host_allocations{0};
    size_t pinned_available{std::numeric_limits<size_t>::max()};
    std::unordered_map<void *, size_t> budgeted_pinned;
    std::vector<size_t> pinned_refusals;
    void *selected_host_free{nullptr};
    int selected_host_free_rc{0};
    size_t selected_host_free_attempts{0};
    int loader_finalize_error{0};
    size_t loader_finalize_calls{0};
    size_t loader_forget_calls{0};
    bool loader_has_live_state{false};
    size_t loader_destructor_finalize_calls{0};
    int reset_error{0};
    bool retired{false};
    size_t calls_after_retire{0};
    int attach_rc{0};
    int next_attach_rc{0};
    size_t attach_calls{0};
    int pmu_start_rc{0};
    size_t pmu_start_calls{0};
    size_t pmu_stop_calls{0};
    int op_timeout_rc{0};
    bool replace_op_timeout{false};
    uint64_t actual_op_timeout_us{0};
    uint64_t requested_op_timeout_us{0};
    size_t op_timeout_calls{0};
    int copy_rc{0};
    std::function<int(rtMemcpyKind_t)> copy_hook;
    uint64_t copy_error_bytes{0};
    bool defer_async_copies{false};
    void *failed_async_destination{nullptr};
    int async_copy_rc{0};
    std::vector<AsyncCopy> deferred_copies;
    bool defer_downloads{false};
    const void *failed_download_source{nullptr};
    std::vector<Download> async_downloads;
    std::vector<void *> private_upload_streams;
    int private_upload_rc{0};
    int free_rc{0};
    std::function<int(void *)> free_hook;
    void *selected_free{nullptr};
    std::pair<void *, size_t> reuse_once{};
    int selected_free_rc{0};
    size_t selected_free_attempts{0};
    std::vector<void *> instance_init_streams;
    std::vector<void *> instance_sync_streams;
    int instance_init_rc{0};
    int loader_start_rc{-1};
    std::function<void()> ctrl_query_hook;
    int ctrl_query_rc{0};
    size_t ctrl_query_calls{0};
    size_t cnt_notify_capacity{0};
    int cnt_notify_query_rc{0};
    size_t cnt_notify_query_calls{0};
    std::optional<std::pair<uint32_t, uint32_t>> cnt_notify_resource_snapshot;
    bool cnt_notify_shared_with_stream_events{false};
    // A stream and the events last recorded on it share one SDK counter.
    std::unordered_map<void *, size_t> event_cnt_notify_streams;
    std::unordered_map<void *, size_t> event_cnt_notify_events;
    std::unordered_map<size_t, size_t> event_cnt_notify_refs;
    size_t event_cnt_notify_created{0};
    size_t event_cnt_notify_destroyed{0};
    size_t cnt_notify_create_calls{0};
    size_t cnt_notify_created{0};
    size_t cnt_notify_map_calls{0};
    size_t cnt_notify_get_id_calls{0};
    size_t cnt_notify_destroyed{0};
    size_t cnt_notify_release_calls{0};
    size_t fail_cnt_notify_create{0};
    size_t fail_cnt_notify_get_id{0};
    size_t fail_cnt_notify_map{0};
    int cnt_notify_release_rc{0};
    std::function<int(uint32_t)> cnt_notify_release_hook;
    std::map<uint32_t, CntNotifySlot> cnt_notify_slots;
    size_t topology_query_calls{0};
    int topology_query_rc{0};
    uint64_t topology_mask{0xf};
    int c2c_rc{0};
    uint64_t c2c_address{0x12340000};
    size_t c2c_calls{0};
    std::function<int(void *, void *, size_t, const std::string &)> aicpu_payload;
    std::function<int(void *)> aicore_launch;
    std::vector<std::vector<unsigned char>> aicpu_argument_copies;
    size_t binary_register_calls{0};
    // The provider owns these opaque tokens through context teardown.
    std::list<uint8_t> registered_binaries;
    size_t notify_create_calls{0};
    size_t fail_notify_create{0};
    size_t live_notifies{0};
    size_t notify_record_calls{0};
    std::vector<uint32_t> notify_wait_timeouts;
    int notify_record_rc{0};
    size_t timing_event_creates{0};
    size_t event_timestamp_reads{0};
    size_t event_create_calls{0};
    bool trace_stream_events{false};
    std::vector<StreamEvent> stream_events;
    size_t event_destroy_calls{0};
    size_t live_events{0};
    size_t fail_event_create{0};
    int event_destroy_rc{0};
    std::function<int(void *)> event_destroy_hook;
    int capture_info_rc{0};
    uint64_t failure_mode{1};
    int failure_mode_rc{0};
    size_t capture_queries{0};
    void *recording_stream{nullptr};
    bool recording_invalidated{false};
    size_t stream_create_calls{0};
    size_t stream_destroy_calls{0};
    int stream_destroy_rc{0};
    std::function<int(void *)> stream_destroy_hook;
    size_t fail_stream_create{0};
    std::function<int(size_t)> stream_create_hook;
    int get_current_context_rc{0};
    std::function<int()> get_current_context_hook;
    size_t set_current_context_calls{0};
    size_t d2h_calls{0};
    size_t d2h_bytes{0};
    std::vector<const void *> downloads;
    // Opt-in registration leaf; the real maker/registry/control-stream wait remain above it.
    bool allow_registration{false};
    int registration_launch_rc{0};
    std::vector<int> registered_ids;
    std::vector<void *> registration_streams;
    size_t async_memset_calls{0};
    size_t fail_async_memset{0};
    uint32_t sdma_channels{2};
    int sdma_query_rc{0};
    int stream_sync_rc{0};
    std::function<void()> stream_sync_hook;
    std::vector<void *> observed_streams;
    bool events_complete{true};
    bool recording_active{false};
    // CANN capture modes belong to the thread that exchanges them.
    std::thread::id caller_thread{std::this_thread::get_id()};
    size_t capture_mode_exchanges{0};
    size_t reader_capture_mode_exchanges{0};
    size_t fail_capture_mode_exchange{0};
    int event_wait_rc{0};
    std::vector<std::pair<void *, const void *>> uploads;
};
Control &control();
void release_provider_state();
}  // namespace native_admission_transport
