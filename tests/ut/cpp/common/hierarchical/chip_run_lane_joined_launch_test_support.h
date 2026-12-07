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

/**
 * The lane launching a *ready prefix* rather than only its front.
 *
 * The front is the oldest launched run, not the only one: everything behind it
 * that is activated, natively prepared and in scope follows it onto the device
 * while it is still executing. These tests pin the scope the lane enforces —
 * host-space tensors, exclusive diagnostics, no live communication or exported
 * device resource — the silent fallback when a backend declines, and that a
 * second launched run does not let a successor be reported finished ahead of
 * the run it was ordered behind.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <map>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../support/scheduler_notification_cache_fixture.h"
#include "call_config.h"
#include "host/caller_device_buffers.h"
#include "host/file_marker_handshake.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include "tensor.h"
#include "types.h"

#define private public
#include "chip_worker.h"
#undef private
#include "chip_run_lane.h"

#include <gtest/gtest.h>

struct ChipRunLaneTestPeer {
    static void set_unlocked_worker_wait_hook(ChipRunLane &lane, std::function<void()> hook) {
        lane.set_unlocked_worker_wait_hook_for_test(std::move(hook));
    }
};

namespace {

std::unordered_map<void *, uint32_t> g_slots;
std::array<bool, 2> g_complete{};
int g_wait_rc{0};
int g_completion_rc{0};
std::array<int, 2> g_launch_rc{};
std::array<int, 2> g_prepare_rc{};
std::array<uint64_t, 2> g_prepare_epochs{};
std::array<bool, 2> g_joinable_boundary_requested{};
int g_joined_rc{0};
bool g_joined_throws{false};
bool g_supports_joined{true};
// The backend's diagnostic answer, and what it was asked about. Recorded so a
// case can tell "the lane never asked" apart from "the backend said no".
bool g_supports_joined_diagnostic{true};
int g_diagnostic_queries{0};
std::vector<std::pair<uint32_t, uint32_t>> g_diagnostic_pairs;
std::vector<std::string> g_events;

uint32_t slot_of(void *runtime) { return g_slots.at(runtime); }

int prepare_run(
    void *, void *runtime, int32_t, const void *, const CallConfig *, const NativeRunDescriptor *descriptor
) {
    g_slots[runtime] = descriptor->pipeline_slot;
    g_complete[descriptor->pipeline_slot] = false;
    g_prepare_epochs[descriptor->pipeline_slot] = descriptor->run_epoch;
    g_joinable_boundary_requested[descriptor->pipeline_slot] = descriptor->joinable_boundary != 0;
    g_events.push_back("prepare" + std::to_string(descriptor->pipeline_slot));
    const int rc = g_prepare_rc[descriptor->pipeline_slot];
    if (rc == 0) {
        const uint64_t tag = kNativeRunContextMagic;
        std::memcpy(runtime, &tag, sizeof(tag));
    }
    return rc;
}

int launch_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("launch" + std::to_string(slot));
    return g_launch_rc[slot];
}

int launch_run_joined(void *, void *runtime, void *predecessor) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("joined" + std::to_string(slot) + "behind" + std::to_string(slot_of(predecessor)));
    if (g_joined_throws) throw std::runtime_error("joined launch threw");
    return g_joined_rc;
}

int poll_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    return g_complete[slot] ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
}

int wait_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("wait" + std::to_string(slot));
    if (g_wait_rc != 0) return g_wait_rc;
    g_complete[slot] = true;
    return 0;
}

int g_finalize_rc{0};

int wait_run_completion(void *, void *runtime) {
    if (g_completion_rc != 0) return g_completion_rc;
    g_complete[slot_of(runtime)] = true;
    return 0;
}

int finalize_run(void *, void *runtime, int) {
    g_events.push_back("finalize" + std::to_string(slot_of(runtime)));
    const uint64_t tag = g_finalize_rc == 0 ? 0 : kNativeRunContextMagic;
    std::memcpy(runtime, &tag, sizeof(tag));
    return g_finalize_rc;
}

int supports_successor(void *) { return 1; }
int supports_joined(void *) { return g_supports_joined ? 1 : 0; }
int supports_joined_diagnostic(void *, void *successor, void *predecessor) {
    g_diagnostic_queries++;
    g_diagnostic_pairs.emplace_back(slot_of(successor), slot_of(predecessor));
    return g_supports_joined_diagnostic ? 1 : 0;
}

void prime_worker(ChipWorker &worker, unsigned launch_depth = 2) {
    g_slots.clear();
    g_complete = {};
    g_wait_rc = 0;
    g_completion_rc = 0;
    g_launch_rc = {};
    g_prepare_rc = {};
    g_prepare_epochs = {};
    g_joinable_boundary_requested = {};
    g_joined_rc = 0;
    g_joined_throws = false;
    g_supports_joined = true;
    g_supports_joined_diagnostic = true;
    g_diagnostic_queries = 0;
    g_diagnostic_pairs.clear();
    g_finalize_rc = 0;
    g_events.clear();
    worker.launch_depth_ = launch_depth;
    worker.initialized_ = true;
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 2, {}};
    // One generation per granted set, as `init` sizes it: an unsized filter has no entry for
    // slot 0, and `is_admissible` refuses a lease outside it, so every preparation would be
    // refused as stale before reaching the stubs below.
    worker.pipeline_generations_.resize(2);
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    worker.prepare_run_fn_ = prepare_run;
    worker.launch_run_fn_ = launch_run;
    worker.launch_run_joined_fn_ = launch_run_joined;
    worker.poll_run_fn_ = poll_run;
    worker.wait_run_fn_ = wait_run;
    worker.wait_run_completion_fn_ = wait_run_completion;
    worker.finalize_run_fn_ = finalize_run;
    worker.supports_concurrent_native_prepare_fn_ = supports_successor;
    worker.supports_joined_native_launch_fn_ = supports_joined;
    worker.supports_joined_diagnostic_launch_fn_ = supports_joined_diagnostic;
}

/** One host-space tensor, which is what keeps a run inside the joined scope. */
ChipStorageTaskArgs host_args() {
    ChipStorageTaskArgs args{};
    ChipTensor t{};
    const uint32_t shape = 1;
    t.init_external(reinterpret_cast<void *>(0x1000), 1, &shape, 1, DataType::UINT8, AddressSpace::HOST);
    args.add_tensor(t);
    return args;
}

/** The same, in the caller's own device address space. */
ChipStorageTaskArgs device_args(uintptr_t address = 0x2000) {
    ChipStorageTaskArgs args{};
    ChipTensor t{};
    const uint32_t shape = 1;
    t.init_external(reinterpret_cast<void *>(address), 1, &shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    args.add_tensor(t);
    return args;
}

ChipRun submit(
    ChipRunLane &lane, uint64_t run_id, uint32_t slot, bool activate, const ChipStorageTaskArgs &args,
    const CallConfig &config = CallConfig{}
) {
    return lane.submit(1, args, config, PipelineSlotLease{slot, 0, run_id}, run_id, run_id, nullptr, 0, activate);
}

// The caller-device-buffer hooks, for the runs whose arguments name one. A lane only borrows when
// the runtime publishes them, which is why every case above leaves them unset and keeps its
// device-tensor runs off the joined path.
int g_borrow_rc{0};
bool g_borrow_throws{false};
std::vector<uint64_t> g_borrowed;
std::vector<std::pair<uint64_t, int>> g_released;

int borrow_caller_buffers(void *, const CallerBufferSpan *, uint32_t count, uint64_t borrow_id) {
    if (g_borrow_throws) throw std::bad_alloc();
    if (g_borrow_rc != 0) return g_borrow_rc;
    (void)count;
    g_borrowed.push_back(borrow_id);
    return 0;
}

void release_caller_buffers(void *, uint64_t borrow_id, int keep) { g_released.emplace_back(borrow_id, keep); }

void prime_caller_buffers(ChipWorker &worker) {
    g_borrow_rc = 0;
    g_borrow_throws = false;
    g_borrowed.clear();
    g_released.clear();
    worker.device_borrow_caller_buffers_ctx_fn_ = borrow_caller_buffers;
    worker.device_release_caller_buffers_ctx_fn_ = release_caller_buffers;
}

int g_caller_validation_rc{0};
std::vector<void *> g_caller_streams;

int validate_caller_stream(void *, void *) { return g_caller_validation_rc; }
int launch_on_stream(void *ctx, void *runtime, void *stream, void *predecessor) {
    g_caller_streams.push_back(stream);
    return predecessor == nullptr ? launch_run(ctx, runtime) : launch_run_joined(ctx, runtime, predecessor);
}

void prime_caller_streams(ChipWorker &worker) {
    g_caller_validation_rc = 0;
    g_caller_streams.clear();
    worker.validate_caller_stream_fn_ = validate_caller_stream;
    worker.launch_run_on_stream_fn_ = launch_on_stream;
}

using Events = std::vector<std::string>;

}  // namespace
