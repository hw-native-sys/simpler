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

#include <acl/acl.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <future>
#include <map>
#include <tuple>
#include <utility>
#include <vector>
#include <unordered_map>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#include "native_run_context.h"
#include "native_run_storage_tag.h"
#include "host/kernel_pipeline_contract.h"
#include "task_args.h"
#include "callable.h"
#include "host/pmu_collector.h"
#include "common/support/native_run_execution_peer.h"
#include "support/calendar_notification_lease.h"
#include "device_runner.h"
#include "aicpu/runtime_launch_view.h"
#include "shared_memory.h"
#include "common/host_span.h"
#include "common/device_phase.h"
#include "common/host_log_state.h"
#include "common/log_level.h"
#include "host_log.h"

// Model a real external metadata copy in transport/fault tests; the control
// descriptor itself is delivered by RTS and never DMA'd.
static int
prepare_test_packet(KernelArgsHelper &helper, Runtime &runtime, MemoryAllocator &allocator, SlotPersistentArgs &slot) {
    static uint64_t metadata_target;
    const uint64_t value = 17;
    if (slot.staged_launch_metadata.size() == 0 && !slot.staged_launch_metadata.has_execution_image()) {
        const HostMetadataRegion region{&metadata_target, &value, sizeof(value)};
        const int rc = slot.staged_launch_metadata.prepare(&region, 1);
        if (rc != 0) return rc;
    }
    if (runtime.get_active_callable_id() < 0) runtime.set_active_callable_id(0);
    const int rc = helper.prepare_runtime_args(runtime, allocator, slot);
    if (rc != 0) return rc;
    const auto plan = runtime_launch_entry_args_plan(runtime);
    return plan.supported ?
               helper.prepare_entry_args({runtime.get_active_callable_id(), 1, plan.tensor_count, plan.scalar_count}) :
               0;
}

static bool fail_bindings_release;
static int copyback_calls;
extern "C" int release_run_bindings_impl(Runtime *runtime, const HostApi *api) {
    if (fail_bindings_release) {
        fail_bindings_release = false;
        return -784;
    }
    using Fn = int (*)(Runtime *, const HostApi *);
    static auto original = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "release_run_bindings_impl"));
    assert(original != nullptr);
    return original(runtime, api);
}
extern "C" int copy_back_run_outputs_impl(Runtime *runtime, const HostApi *api, int rc, int launched) {
    ++copyback_calls;
    using Fn = int (*)(Runtime *, const HostApi *, int, int);
    static auto original = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "copy_back_run_outputs_impl"));
    assert(original != nullptr);
    return original(runtime, api, rc, launched);
}

static int tokens[64], next_stream, next_event;
static int fail_at, submits, syncs, copies;
static int allocation_attempts, fail_allocation;
static int resource_release_calls;
static int bind_thread_error;
static int context_token;
static thread_local rtContext_t current_rts_context;
static thread_local bool borrowed_collector_thread;
static int destroy_stream_error;
static std::unordered_map<void *, size_t> live_allocations;
static bool capture;
static int metadata_extensions, sync_error, device_drains;
static int aicore_sync_error;
static int event_query_error, event_queries;
static void *event_query_error_event;
static void *sync_error_stream;
static bool observation_probe;
static uint32_t observation_mode;
static uint32_t last_task_id;
static const void *calendar_record;
static std::promise<void> calendar_read;
extern "C" void simpler_bind_device_fault_monitor(void *);
extern "C" int simpler_execution_environment_releasable_ctx(DeviceContextHandle);
static void *observation_record, *observation_output_host, *observation_core_stream;
static int private_copy_error, output_copy_error, private_reads, output_reads;
static int private_enqueues, clear_enqueues;
static int output_enqueues;
static size_t output_position;
static void *output_stream;
static std::vector<std::pair<void *, size_t>> observation_outputs;
static std::vector<std::string> observation_steps;
static std::vector<std::string> runtime_diagnostics;
static SimplerHostLogState runtime_log_state{};

static int capture_runtime_record(void *, SimplerHostLogState *state, const char *record, uint32_t size) {
    runtime_diagnostics.emplace_back(record, size);
    if (state->log_directory_bound == 1) {
        std::ofstream file(
            std::filesystem::path(state->log_directory) / ("host." + std::to_string(getpid()) + ".log"), std::ios::app
        );
        file.write(record, size);
        file.close();
        assert(file);
    }
    // The synchronous sink completes the producer claim without queueing work.
    __atomic_fetch_sub(&state->sink_producer_state, UINT64_C(1), __ATOMIC_RELEASE);
    return 1;
}

static void bind_runtime_log(const std::string &directory = {}) {
    pthread_key_t trace_key;
    assert(pthread_key_create(&trace_key, std::free) == 0);
    runtime_log_state.threshold = static_cast<int>(simpler::log::LogLevel::TIMING);
    runtime_log_state.sink_owner_pid = getpid();
    runtime_log_state.sink_process_pid = getpid();
    runtime_log_state.sink_context = &runtime_diagnostics;
    runtime_log_state.sink_enqueue = capture_runtime_record;
    runtime_log_state.trace_key_plus_one = static_cast<uint64_t>(trace_key) + 1;
    if (!directory.empty()) {
        assert(directory.size() < sizeof(runtime_log_state.log_directory));
        std::memcpy(runtime_log_state.log_directory, directory.c_str(), directory.size() + 1);
        runtime_log_state.log_directory_bound = 1;
    }
    assert(HostLogger::get_instance().bind_state(&runtime_log_state) == 0);
    void *runtime_dso = dlopen("libhost_runtime.so", RTLD_NOW | RTLD_NOLOAD);
    assert(runtime_dso != nullptr);
    void *runtime_api = dlsym(runtime_dso, "get_runtime_size");
    void *runtime_bind = dlsym(runtime_dso, "simpler_host_log_bind_state");
    Dl_info api_owner{}, bind_owner{};
    assert(runtime_api && runtime_bind && dladdr(runtime_api, &api_owner) && dladdr(runtime_bind, &bind_owner));
    assert(api_owner.dli_fbase == bind_owner.dli_fbase);
    using BindState = int (*)(SimplerHostLogState *);
    assert(reinterpret_cast<BindState>(runtime_bind)(&runtime_log_state) == 0);
    assert(dlclose(runtime_dso) == 0);
}

static void check_claim_release(uint64_t invocation, uint64_t callable_hash, bool print_record = false) {
    size_t count = 0;
    std::ostringstream expected_hash;
    expected_hash << "hid=" << std::hex << callable_hash << ' ';
    for (const auto &record : runtime_diagnostics) {
        if (record.find("name=chip.run.claim_release ") == std::string::npos) continue;
        ++count;
        assert(record.find("inv=" + std::to_string(invocation) + " ") != std::string::npos);
        assert(record.find(expected_hash.str()) != std::string::npos);
        assert(record.find("depth=1 ") != std::string::npos);
        if (print_record) std::fwrite(record.data(), 1, record.size(), stderr);
    }
    assert(count == 1);
    assert(runtime_log_state.sink_producer_state == 0 && runtime_log_state.pending_record_count == 0);
    assert(runtime_log_state.dropped_record_count == 0);
}

using ProofFields = std::map<std::string, std::string>;

static ProofFields proof_fields(const std::string &line) {
    const auto start = line.find("[STRACE] ");
    if (start == std::string::npos) return {};
    std::istringstream input(line.substr(start + 9));
    ProofFields fields;
    std::string word;
    while (input >> word) {
        const auto equal = word.find('=');
        if (equal != std::string::npos && !fields.emplace(word.substr(0, equal), word.substr(equal + 1)).second)
            return {};
    }
    return fields;
}

static bool complete_proof(
    const std::vector<std::string> &records, const NativeRunIdentity &identity, uint64_t invocation, uint64_t hash,
    void *aicore, void *aicpu
) {
    if (runtime_log_state.dropped_record_count != 0 || runtime_log_state.pending_record_count != 0) return false;
    std::map<std::string, ProofFields> bindings;
    std::map<std::string, ProofFields> raw_by_thread;
    unsigned completed = 0;
    std::ostringstream expected_hash;
    expected_hash << std::hex << hash;
    const auto same_identity = [&](const ProofFields &row) {
        return row.at("gen") == std::to_string(identity.generation) &&
               row.at("disp") == std::to_string(identity.dispatch_id) &&
               row.at("slot") == std::to_string(identity.pipeline_slot);
    };
    try {
        for (const auto &line : records) {
            auto row = proof_fields(line);
            const auto name = row.find("name");
            if (name == row.end() || name->second.find("chip.run.proof.") != 0) continue;
            if (name->second == "chip.run.proof.invalid" || std::stoul(row.at("depth")) == 0) return false;
            const std::string thread = row.at("pid") + ":" + row.at("tid");
            if (name->second == "chip.run.proof.record") {
                std::ostringstream stream;
                stream << (row.at("role") == "0" ? aicore : aicpu);
                if (same_identity(row) && (row.at("inv") != std::to_string(invocation) ||
                                           row.at("hid") != expected_hash.str() || row.at("s") != stream.str()))
                    return false;
                if (same_identity(row) && bindings.count(row.at("e"))) completed &= ~(row.at("role") == "0" ? 1U : 2U);
                bindings[row.at("e")] = row;
                raw_by_thread.erase(thread);
            } else if (name->second == "chip.run.proof.event_query" || name->second == "chip.run.proof.event_wait") {
                if (raw_by_thread.count(thread) && raw_by_thread.at(thread).at("e") == row.at("e")) return false;
                raw_by_thread[thread] = row;
            } else if (name->second == "chip.run.proof.consume") {
                const auto raw = raw_by_thread.find(thread);
                const auto binding = bindings.find(row.at("e"));
                if (raw == raw_by_thread.end() || binding == bindings.end()) return false;
                const auto &sdk = raw->second;
                const auto &bound = binding->second;
                if (sdk.at("e") != row.at("e") || sdk.at("rc") != row.at("rc") || sdk.at("fresh") != "1" ||
                    row.at("gen") != bound.at("gen") || row.at("disp") != bound.at("disp") ||
                    row.at("slot") != bound.at("slot") || row.at("role") != bound.at("role") ||
                    row.at("f") != bound.at("f") || row.at("pid") != bound.at("pid"))
                    return false;
                const bool query = row.at("op") == "query";
                if (!query && row.at("op") != "wait") return false;
                if (sdk.at("name") != (query ? "chip.run.proof.event_query" : "chip.run.proof.event_wait"))
                    return false;
                if (same_identity(row) && row.at("rc") == "0" && row.at("c") == "1" && row.at("owner") == "1") {
                    if (query && (sdk.at("status_valid") != "1" ||
                                  sdk.at("status") != std::to_string(ACL_EVENT_RECORDED_STATUS_COMPLETE)))
                        return false;
                    if (!query && sdk.at("status_valid") != "0") return false;
                    const unsigned bit = row.at("role") == "0" ? 1 : row.at("role") == "1" ? 2 : 0;
                    const unsigned cache = std::stoul(row.at("cache"));
                    if (cache > 3 || (cache & bit) || (cache & ~completed)) return false;
                    if (bit == 0 || (completed & bit)) return false;
                    completed |= bit;
                } else if (row.at("rc") != "0" && sdk.at("status_valid") != "0") return false;
                raw_by_thread.erase(raw);
            }
        }
    } catch (const std::exception &) {
        return false;
    }
    return completed == 3;
}

static void check_completion_proof_records(
    const NativeRunIdentity &identity, uint64_t invocation, uint64_t hash, void *aicore, void *aicpu, bool waited
) {
    const bool complete = complete_proof(runtime_diagnostics, identity, invocation, hash, aicore, aicpu);
    if (!complete) {
        constexpr size_t limit = 64;
        std::fprintf(
            stderr,
            "COMPLETION_PROOF_READER_FAILURE gen=%llu disp=%llu slot=%u inv=%llu hid=%llx "
            "aicore=%p aicpu=%p waited=%d host_strace=%d sdk_complete=%d sdk_pending=%d "
            "threshold=%d producer=%llu pending=%llu dropped=%llu records=%zu truncated=%d\n",
            static_cast<unsigned long long>(identity.generation), static_cast<unsigned long long>(identity.dispatch_id),
            identity.pipeline_slot, static_cast<unsigned long long>(invocation), static_cast<unsigned long long>(hash),
            aicore, aicpu, waited ? 1 : 0, SIMPLER_HOST_STRACE, static_cast<int>(ACL_EVENT_RECORDED_STATUS_COMPLETE),
            static_cast<int>(ACL_EVENT_RECORDED_STATUS_NOT_READY), runtime_log_state.threshold,
            static_cast<unsigned long long>(runtime_log_state.sink_producer_state),
            static_cast<unsigned long long>(runtime_log_state.pending_record_count),
            static_cast<unsigned long long>(runtime_log_state.dropped_record_count), runtime_diagnostics.size(),
            runtime_diagnostics.size() > limit ? 1 : 0
        );
        for (size_t index = 0; index < std::min(limit, runtime_diagnostics.size()); ++index) {
            const auto &record = runtime_diagnostics[index];
            std::fprintf(stderr, "COMPLETION_PROOF_RAW index=%zu bytes=%zu ", index, record.size());
            std::fwrite(record.data(), 1, std::min(record.size(), size_t{1024}), stderr);
            if (record.size() > 1024) std::fputs(" [truncated]", stderr);
            if (record.empty() || record.back() != '\n') std::fputc('\n', stderr);
        }
        std::fflush(stderr);
    }
    assert(complete);
    // These mutations start from actual SDK/owner records, not generated JSON.
    const char *raw_marker = waited ? "chip.run.proof.event_wait" : "chip.run.proof.event_query";
    for (const char *marker : {"chip.run.proof.record", raw_marker, "chip.run.proof.consume"}) {
        auto missing = runtime_diagnostics;
        const auto found = std::find_if(missing.begin(), missing.end(), [&](const auto &line) {
            const auto row = proof_fields(line);
            if (row.find("name") == row.end() || row.at("name") != marker) return false;
            if (row.at("name") == "chip.run.proof.record") return true;
            return std::any_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [&](const auto &record) {
                const auto owner = proof_fields(record);
                return owner.count("name") && owner.at("name") == "chip.run.proof.consume" &&
                       owner.at("owner") == "1" && owner.at("e") == row.at("e");
            });
        });
        assert(found != missing.end());
        missing.erase(found);
        assert(!complete_proof(missing, identity, invocation, hash, aicore, aicpu));
    }
    for (const char *key : {"gen", "disp", "slot", "role", "f", "e", "s", "inv", "hid", "pid"}) {
        auto changed = runtime_diagnostics;
        const auto found = std::find_if(changed.begin(), changed.end(), [](const auto &line) {
            return line.find("name=chip.run.proof.record ") != std::string::npos;
        });
        assert(found != changed.end());
        const std::string field = std::string(key) + '=';
        const auto start = found->find(' ' + field);
        assert(start != std::string::npos);
        const auto end = found->find_first_of(" \n", start + 1);
        found->replace(start + 1, end - start - 1, field + "999999");
        assert(!complete_proof(changed, identity, invocation, hash, aicore, aicpu));
    }
    for (const auto &[marker, key, value] : std::vector<std::tuple<const char *, const char *, const char *>>{
             {raw_marker, "status_valid", waited ? "1" : "0"},
             {raw_marker, waited ? "name" : "status", "999999"},
             {raw_marker, "rc", "507018"},
             {raw_marker, "tid", "999999"},
             {"chip.run.proof.consume", "c", "0"},
             {"chip.run.proof.consume", "owner", "0"},
             {"chip.run.proof.consume", "cache", "3"},
         }) {
        auto changed = runtime_diagnostics;
        const auto found = std::find_if(changed.begin(), changed.end(), [&](const auto &line) {
            const auto row = proof_fields(line);
            if (!row.count("name") || row.at("name") != marker) return false;
            return std::any_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [&](const auto &record) {
                const auto owner = proof_fields(record);
                return owner.count("name") && owner.at("name") == "chip.run.proof.consume" &&
                       owner.at("owner") == "1" && owner.at("e") == row.at("e");
            });
        });
        assert(found != changed.end());
        const std::string field = std::string(key) + '=';
        const auto start = found->find(' ' + field);
        const auto end = found->find_first_of(" \n", start + 1);
        found->replace(start + 1, end - start - 1, field + value);
        assert(!complete_proof(changed, identity, invocation, hash, aicore, aicpu));
    }
    runtime_log_state.dropped_record_count = 1;
    assert(!complete_proof(runtime_diagnostics, identity, invocation, hash, aicore, aicpu));
    runtime_log_state.dropped_record_count = 0;
    runtime_log_state.pending_record_count = 1;
    assert(!complete_proof(runtime_diagnostics, identity, invocation, hash, aicore, aicpu));
    runtime_log_state.pending_record_count = 0;
}

static void check_stream_proof(const NativeRunIdentity &identity, void *aicore, void *aicpu, int rc, bool cached) {
    std::vector<ProofFields> waits;
    ProofFields result;
    bool observing = false;
    for (const auto &record : runtime_diagnostics) {
        auto row = proof_fields(record);
        if (!row.count("name")) continue;
        // A failed observer can be followed by a separate drain of the queued
        // AICore-to-AICPU wait. Validate only this observation's stream waits.
        if (row.at("name") == "chip.run.proof.observe_begin") {
            assert(!observing && result.empty());
            observing = true;
        } else if (row.at("name") == "chip.run.proof.stream_wait" && observing) {
            waits.push_back(row);
        } else if (row.at("name") == "chip.run.proof.observe_return") {
            assert(observing);
            observing = false;
            result = row;
        }
    }
    assert(!observing && !result.empty());
    assert(result.at("gen") == std::to_string(identity.generation));
    assert(result.at("disp") == std::to_string(identity.dispatch_id));
    assert(result.at("slot") == std::to_string(identity.pipeline_slot));
    assert(result.at("rc") == std::to_string(rc));
    assert(result.at("cached") == (cached ? "1" : "0"));
    assert(result.at("physical") == (cached || rc == 0 ? "1" : "0"));
    assert(result.at("polled") == (!cached && rc != 0 ? "1" : "0"));
    assert(waits.size() == (sync_error != 0 ? 1 : 2));
    for (size_t index = 0; index != waits.size(); ++index) {
        const auto &wait = waits[index];
        std::ostringstream stream;
        stream << (index == 0 ? aicpu : aicore);
        assert(wait.at("s") == stream.str());
        assert(wait.at("role") == (index == 0 ? "AICPU" : "AICore"));
        assert(wait.at("rc") == std::to_string(index == 0 ? sync_error : aicore_sync_error));
        assert(wait.at("fresh") == "1" && std::stol(wait.at("timeout_ms")) > 0);
        assert(wait.at("pid") == result.at("pid") && wait.at("tid") == result.at("tid"));
    }
    for (const auto &record : runtime_diagnostics)
        if (record.find("name=chip.run.proof.") != std::string::npos)
            std::fwrite(record.data(), 1, record.size(), stderr);
}

static void check_proof_identity_widths() {
    const size_t first_record = runtime_diagnostics.size();
    size_t event = 0;
    RunCompletionFence::DeviceEventOps ops;
    ops.create = [&](void **out) {
        *out = reinterpret_cast<void *>(UINTPTR_MAX - event++);
        return 0;
    };
    ops.record = [](void *, void *) {
        return 0;
    };
    ops.query = [](void *, bool *complete) {
        *complete = true;
        return 0;
    };
    ops.destroy = [](void *) {
        return 0;
    };
    RunCompletionFence fence(std::move(ops));
    const NativeRunIdentity identity{UINT64_MAX, UINT64_MAX, UINT32_MAX};
    assert(fence.arm(identity) == 0);
    for (auto role : {RunCompletionFence::StreamRole::Aicore, RunCompletionFence::StreamRole::Aicpu}) {
        fence.note_kernel_submitted(identity, role);
        assert(fence.record(identity, role, reinterpret_cast<void *>(UINTPTR_MAX)) == 0);
    }
    assert(fence.poll(identity) == RunCompletionFence::Completion::Complete);
    assert(runtime_diagnostics.size() - first_record == 4);
    for (size_t index = first_record; index < runtime_diagnostics.size(); ++index) {
        const auto row = proof_fields(runtime_diagnostics[index]);
        assert(row.at("name") != "chip.run.proof.invalid");
        assert(std::stoul(row.at("depth")) > 0);
        assert(row.count("ep") == 0);
        assert(row.at("gen") == "18446744073709551615");
        assert(row.at("disp") == "18446744073709551615");
        assert(row.at("slot") == "4294967295");
    }
    std::fprintf(stderr, "proof maximum_width_formatter_records=4 untruncated=1 SDK_calls=0\n");
}
static DeviceRunResultRegion observation_region;
static bool publish_success;
// The fake AICPU executes inline. Capture its bytes at enqueue, then publish
// the copy to Host only when the covering event or stream completes.
struct ResultDownload {
    DeviceRunResultRegion snapshot{};
    void *destination{};
    aclrtStream stream{};
    aclrtEvent event{};
    void complete() {
        assert(destination);
        std::memcpy(destination, &snapshot, sizeof(snapshot));
        destination = nullptr;
    }
};
static ResultDownload download;
static bool capture_kernel_packet;
static bool owned_close_active, completion_events_ready = true;
static int force_resets, stale_resource_calls, normal_reset_calls;
static bool fail_force_reset, fail_reset_probe, fail_probe_release;
static bool fail_acl_finalize_once, fail_acl_reference_once;
static uint64_t acl_init_refs;
static int acl_deinit_calls;
static std::vector<void *> reset_allocations, reset_streams, reset_events;
static std::vector<void *> destroyed_streams, observed_streams;
static std::vector<void *> private_upload_streams;
static void *timing_target;
static const void *timing_source;
static size_t timing_bytes;
static void *result_target;
static const void *result_source;
static bool fail_result_initialization;
static void *fail_cancel_after_write;
bool device_phase_capture_enabled(bool) { return true; }
extern "C" const char *get_platform();
extern "C" bool publish_runtime_chip_swimlane_extensions(Runtime *) noexcept {
    ++metadata_extensions;
    return true;
}
static void *failed_destroy_event;
static void *failed_free;
static void *failed_host_free;
static void *caller = &tokens[60];
static std::vector<std::string> trace;
static std::vector<void *> stream_trace, event_trace;
static int step(const char *op, void *stream, void *event = nullptr) {
    trace.emplace_back(op);
    stream_trace.push_back(stream);
    event_trace.push_back(event);
    return ++submits == fail_at ? -777 : 0;
}
static bool old_device_address(const void *address) {
    const auto target = reinterpret_cast<uintptr_t>(address);
    for (void *base : reset_allocations) {
        const auto found = live_allocations.find(base);
        if (found != live_allocations.end()) {
            const auto begin = reinterpret_cast<uintptr_t>(base);
            if (target >= begin && target - begin < found->second) return true;
        }
    }
    return false;
}
static bool stale_stream(void *stream) {
    return std::find(reset_streams.begin(), reset_streams.end(), stream) != reset_streams.end();
}
static bool stale_event(void *event) {
    return std::find(reset_events.begin(), reset_events.end(), event) != reset_events.end();
}
extern "C" rtError_t rtMalloc(void **out, uint64_t bytes, uint32_t, uint16_t) {
    ++allocation_attempts;
    if (allocation_attempts == fail_allocation) {
        *out = nullptr;
        return -777;
    }
    *out = nullptr;
    if (posix_memalign(out, CALLABLE_ALIGN, bytes) != 0) return -1;
    live_allocations.emplace(*out, bytes);
    std::memset(*out, 0xa5, bytes);
    return 0;
}
extern "C" rtError_t rtFree(void *ptr) {
    ++resource_release_calls;
    if (ptr == failed_free) {
        failed_free = nullptr;
        return -779;
    }
    if (std::find(reset_allocations.begin(), reset_allocations.end(), ptr) != reset_allocations.end()) {
        ++stale_resource_calls;
        return -983;
    }
    assert(live_allocations.erase(ptr) == 1);
    std::free(ptr);
    return 0;
}
extern "C" rtError_t rtMallocHost(void **out, uint64_t bytes, uint16_t) {
    *out = std::malloc(bytes);
    return *out ? 0 : -1;
}
extern "C" rtError_t rtFreeHost(void *ptr) {
    ++resource_release_calls;
    if (ptr == failed_host_free) {
        failed_host_free = nullptr;
        return -780;
    }
    std::free(ptr);
    return 0;
}
extern "C" rtError_t rtMemcpy(void *dst, uint64_t, const void *src, uint64_t bytes, rtMemcpyKind_t kind) {
    if (old_device_address(dst) || old_device_address(src)) {
        ++stale_resource_calls;
        return -983;
    }
    if (kind == RT_MEMCPY_HOST_TO_DEVICE && bytes == offsetof(RuntimeSharedState, teardown_gates)) {
        std::memcpy(dst, src, bytes);
        return 0;
    }
    // Background collector polls are independent of the caller's copy sequence.
    if (!borrowed_collector_thread) ++copies;
    if (fail_result_initialization && kind == RT_MEMCPY_HOST_TO_DEVICE &&
        bytes == sizeof(NativeInvocationResultStorage))
        return -785;
    if (kind == RT_MEMCPY_HOST_TO_DEVICE && dst == fail_cancel_after_write) {
        std::memcpy(dst, src, bytes);
        return -786;
    }
    if (observation_probe && kind == RT_MEMCPY_DEVICE_TO_HOST) {
        if (src == observation_record) {
            ++private_reads;
            observation_steps.emplace_back("private-read");
            if (private_copy_error != 0) return private_copy_error;
        }
        if (dst == observation_output_host) {
            ++output_reads;
            observation_steps.emplace_back("output-read");
        }
    }
    std::memcpy(dst, src, bytes);
    if (calendar_record && src == calendar_record && kind == RT_MEMCPY_DEVICE_TO_HOST && bytes == sizeof(uint32_t))
        calendar_read.set_value();
    return 0;
}
extern "C" rtError_t
rtMemcpyAsync(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t stream) {
    const int rc = step("publish", stream);
    if (rc == 0 && dst == result_target) {
        assert(bytes == sizeof(uint64_t));
        result_source = src;
        return 0;
    }
    if (rc == 0 && dst == timing_target) {
        timing_source = src;
        timing_bytes = bytes;
        return 0;
    }
    return rc == 0 ? rtMemcpy(dst, capacity, src, bytes, kind) : rc;
}
extern "C" rtError_t rtStreamCreate(rtStream_t *out, int32_t) {
    *out = &tokens[next_stream++];
    return 0;
}
extern "C" aclError aclrtSetStreamFailureMode(aclrtStream stream, uint64_t mode) {
    assert(stream != caller && mode == ACL_STOP_ON_FAILURE);
    return 0;
}
extern "C" aclError aclrtGetStreamAttribute(aclrtStream stream, aclrtStreamAttr attr, aclrtStreamAttrValue *result) {
    assert(stream != caller && attr == ACL_STREAM_ATTR_FAILURE_MODE);
    result->failureMode = ACL_STOP_ON_FAILURE;
    return 0;
}
extern "C" rtError_t rtStreamDestroy(rtStream_t stream) {
    if (destroy_stream_error != 0) return destroy_stream_error;
    if (std::find(reset_streams.begin(), reset_streams.end(), stream) != reset_streams.end()) {
        ++stale_resource_calls;
        return -983;
    }
    assert(stream != caller);
    destroyed_streams.push_back(stream);
    return 0;
}
extern "C" aclError aclrtCreateEventExWithFlag(aclrtEvent *out, uint32_t) {
    *out = &tokens[16 + next_event++];
    return 0;
}
extern "C" aclError aclrtDestroyEvent(aclrtEvent event) {
    ++resource_release_calls;
    if (stale_event(event)) {
        ++stale_resource_calls;
        return -983;
    }
    if (event == failed_destroy_event) {
        failed_destroy_event = nullptr;
        return -778;
    }
    return 0;
}
extern "C" aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream) {
    if (stale_event(event) || stale_stream(stream)) {
        ++stale_resource_calls;
        return -983;
    }
    const int rc = step("record", stream, event);
    if (rc == 0 && download.destination && download.stream == stream && !download.event) download.event = event;
    return rc;
}
extern "C" aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event) {
    if (stale_event(event) || stale_stream(stream)) {
        ++stale_resource_calls;
        return -983;
    }
    return step("wait", stream, event);
}
extern "C" aclError aclrtGetThreadLastTaskId(uint32_t *out) {
    *out = ++last_task_id;
    return 0;
}
extern "C" aclError aclrtStreamGetId(aclrtStream stream, int32_t *out) {
    *out = static_cast<int32_t>(reinterpret_cast<uintptr_t>(stream) & INT32_MAX);
    return 0;
}
extern "C" rtError_t rtStreamQuery(rtStream_t stream) {
    // A failed enqueue leaves no AICPU event for the partial-launch drain.
    assert(observation_probe && output_copy_error && sync_error && stream && !stale_stream(stream));
    return sync_error;
}
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t) {
    if (stale_stream(stream)) {
        ++stale_resource_calls;
        return -983;
    }
    observed_streams.push_back(stream);
    ++syncs;
    if (observation_probe) observation_steps.emplace_back("stream-observer");
    if (sync_error != 0 && (sync_error_stream == nullptr || sync_error_stream == stream)) return sync_error;
    const int rc = stream == observation_core_stream ? aicore_sync_error : 0;
    if (rc == 0 && download.destination && download.stream == stream) download.complete();
    return rc;
}
extern "C" aclError aclrtSynchronizeEventWithTimeout(aclrtEvent event, int32_t) {
    if (stale_event(event)) {
        ++stale_resource_calls;
        return -983;
    }
    if (sync_error == 0 && download.destination && download.event == event) download.complete();
    return sync_error;
}
extern "C" aclError aclrtQueryEventStatus(aclrtEvent event, aclrtEventRecordedStatus *status) {
    ++event_queries;
    if (stale_event(event)) {
        ++stale_resource_calls;
        return -983;
    }
    if (event_query_error != 0 && event == event_query_error_event) return event_query_error;
    if (completion_events_ready && download.destination && download.event == event) download.complete();
    *status = completion_events_ready ? ACL_EVENT_RECORDED_STATUS_COMPLETE : ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return 0;
}
extern "C" aclError aclrtSynchronizeDeviceWithTimeout(int32_t) {
    assert(owned_close_active);
    ++device_drains;
    return sync_error;
}
extern "C" rtError_t rtSetDevice(int32_t) {
    if (!owned_close_active) {
        // Only a newly spawned collector thread may bind its own context.
        assert(std::strcmp(get_platform(), "a6") == 0 && !current_rts_context);
        borrowed_collector_thread = true;
    }
    if (bind_thread_error != 0) return bind_thread_error;
    current_rts_context = &context_token;
    return 0;
}
extern "C" rtError_t rtCtxGetCurrent(rtContext_t *context) {
    *context = current_rts_context;
    return 0;
}
extern "C" rtError_t rtCtxSetCurrent(rtContext_t context) {
    assert(owned_close_active);
    assert(context == &context_token);
    if (bind_thread_error != 0) return bind_thread_error;
    current_rts_context = context;
    return 0;
}
extern "C" rtError_t rtDeviceReset(int32_t) {
    assert(owned_close_active);
    ++normal_reset_calls;
    current_rts_context = nullptr;
    return 0;
}
extern "C" aclError aclInit(const char *) {
    assert(owned_close_active);
    return acl_init_refs++ == 0 ? 0 : 100002;
}
extern "C" aclError aclFinalize() {
    assert(owned_close_active);
    assert(acl_init_refs != 0);
    ++acl_deinit_calls;
    if (fail_acl_finalize_once) {
        fail_acl_finalize_once = false;
        return -982;
    }
    acl_init_refs = 0;
    return 0;
}
extern "C" aclError aclFinalizeReference(uint64_t *ref_count) {
    assert(owned_close_active);
    assert(acl_init_refs != 0);
    if (fail_acl_reference_once) {
        fail_acl_reference_once = false;
        ++acl_deinit_calls;
        return -982;
    }
    if (acl_init_refs == 1) {
        const int rc = aclFinalize();
        if (rc != 0) return rc;
    } else {
        --acl_init_refs;
    }
    if (ref_count != nullptr) *ref_count = acl_init_refs;
    return 0;
}
extern "C" aclError aclrtSetDevice(int32_t) {
    assert(owned_close_active);
    current_rts_context = &context_token;
    return 0;
}
extern "C" aclError aclrtGetCurrentContext(aclrtContext *context) { return rtCtxGetCurrent(context); }
extern "C" aclError aclrtSetCurrentContext(aclrtContext context) {
    if (context != &tokens[61]) return rtCtxSetCurrent(context);
    current_rts_context = context;
    return 0;
}
extern "C" aclError aclrtMemsetAsync(void *dst, size_t capacity, int32_t value, size_t bytes, aclrtStream stream) {
    if (bytes > capacity) return -1;
    if (observation_probe && dst == observation_record) {
        assert(bytes == sizeof(observation_region.verdict) && value == 0);
        assert(stream && !stale_stream(stream));
        ++clear_enqueues;
    }
    std::memset(dst, value, bytes);
    return 0;
}
extern "C" aclError
aclrtMemcpyAsync(void *dst, size_t capacity, const void *src, size_t bytes, aclrtMemcpyKind kind, aclrtStream stream) {
    // The registration stream is a test token. Keep its upload separate from
    // the caller's recorded publication steps and their fault indices.
    assert(stream != nullptr && !stale_stream(stream));
    assert(bytes > 0 && bytes <= capacity);
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
        if (observation_probe && src == observation_record) {
            assert(bytes == sizeof(download.snapshot) && !download.destination);
            assert(dst != observation_output_host && dst != src);
            ++private_enqueues;
            if (private_copy_error != 0) return private_copy_error;
            std::memcpy(&download.snapshot, src, bytes);
            download.destination = dst;
            download.stream = stream;
            download.event = nullptr;
            std::memset(dst, 0xa5, bytes);
            return 0;
        }
        if (observation_probe) {
            assert(observation_outputs.size() == 1 && src == observation_outputs.front().first);
            assert(bytes == observation_outputs.front().second && dst != observation_output_host);
            ++output_enqueues;
            output_position = trace.size();
            output_stream = stream;
            if (output_copy_error != 0) return output_copy_error;
        }
        // The fake kernel has written its result. DMA fills runner-owned staging;
        // only a proven physical completion can scatter to the accepted host view.
        std::memcpy(dst, src, bytes);
        return 0;
    }
    assert(kind == ACL_MEMCPY_HOST_TO_DEVICE);
    private_upload_streams.push_back(stream);
    return rtMemcpy(dst, capacity, src, bytes, RT_MEMCPY_HOST_TO_DEVICE);
}
extern "C" aclError aclrtResetDevice(int32_t) {
    assert(owned_close_active);
    ++normal_reset_calls;
    if (fail_probe_release) return -983;
    current_rts_context = nullptr;
    return 0;
}
extern "C" aclError aclrtResetDeviceForce(int32_t) {
    assert(owned_close_active);
    ++force_resets;
    if (fail_force_reset) return -980;
    current_rts_context = nullptr;
    destroy_stream_error = 0;
    for (const auto &allocation : live_allocations)
        reset_allocations.push_back(allocation.first);
    for (int index = 0; index != next_stream; ++index)
        reset_streams.push_back(&tokens[index]);
    for (int index = 0; index != next_event; ++index)
        reset_events.push_back(&tokens[16 + index]);
    return 0;
}
extern "C" aclError aclrtCreateStream(aclrtStream *stream) {
    if (owned_close_active && fail_reset_probe && force_resets != 0) return -981;
    return rtStreamCreate(stream, 0);
}
extern "C" aclError aclrtDestroyStream(aclrtStream stream) {
    ++resource_release_calls;
    return rtStreamDestroy(stream);
}
static thread_local aclmdlRICaptureMode capture_mode = ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
static thread_local unsigned int capture_mode_exchanges = 0;

extern "C" aclError aclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode *mode) {
    std::swap(*mode, capture_mode);
    ++capture_mode_exchanges;
    return ACL_SUCCESS;
}

extern "C" aclError aclmdlRICaptureGetInfo(aclrtStream, aclmdlRICaptureStatus *status, aclmdlRI *model) {
    *status = capture ? ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE : ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    *model = nullptr;
    return 0;
}
// Kernel submission, recovery and scheduler-export leaves are test transports.
// The production runner performs publication, arming, launch/drain decisions,
// both callbacks, and every event/reference step.
int DeviceRunnerBase::launch_aicore_kernel(rtStream_t stream, const KernelArgsHelper &) {
    if (observation_probe) observation_core_stream = stream;
    return step("core", stream);
}
static int run_fake_aicpu(rtStream_t stream, void *args, size_t bytes, const std::string &name) {
    if (name == host::KernelNames::InitInstanceName) {
        assert(args && bytes > 0);
        return 0;
    }
    if (capture && capture_kernel_packet) {
        assert(bytes >= sizeof(KernelArgs));
        const auto &header = *static_cast<const KernelArgs *>(args);
        RuntimeLaunchView view;
        assert(view.bind(header) != nullptr);
        assert(view.entry_args().source == static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch));
        assert(view.entry_args().tensor_count == 1 && view.entry_args().scalar_count == 0);
    }
    const int rc = step("cpu", stream);
    if (rc == 0 && name == host::KernelNames::RunName && (publish_success || observation_probe)) {
        assert(bytes >= sizeof(KernelArgs));
        const auto &header = *static_cast<const KernelArgs *>(args);
        if (publish_success) {
            auto *record = reinterpret_cast<DeviceRunResultRegion *>(header.run_result_data_base);
            assert(record != nullptr);
            record->verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
            publish_success = false;
            return 0;
        }
        assert(header.run_result_data_base == reinterpret_cast<uint64_t>(observation_record));
        for (const auto &[address, bytes] : observation_outputs)
            std::memset(address, 0x42, bytes);
        std::memcpy(observation_record, &observation_region, sizeof(observation_region));
    }
    return rc;
}
int host::LoadAicpuOp::LaunchBuiltInOp(
    rtStream_t stream, void *args, size_t bytes, int, const std::string &name,
    const std::vector<rtHostInputInfo_t> &relocations
) {
    assert(relocations.empty() || name == host::KernelNames::RunName);
    return run_fake_aicpu(stream, args, bytes, name);
}
static void latch_test_kernel(DeviceRunnerBase &runner) {
    assert(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL) == 0);
}
static void initialize_borrowed_context(DeviceRunnerBase &runner) {
    current_rts_context = &tokens[61];
    latch_test_kernel(runner);
    KernelContextOps ops;
    ops.get_current_device = [](void *, int *out) noexcept {
        *out = 0;
        return 0;
    };
    ops.get_current_context = [](void *, void **out) noexcept {
        *out = current_rts_context;
        return 0;
    };
    ops.create_hidden_stream = [](void *, void **out) noexcept {
        *out = &tokens[next_stream++];
        return 0;
    };
    ops.destroy_hidden_stream = [](void *, void *) noexcept {
        return 0;
    };
    ops.create_event = [](void *, void **out) noexcept {
        *out = &tokens[16 + next_event++];
        return 0;
    };
    ops.destroy_event = [](void *, void *) noexcept {
        return 0;
    };
    assert(runner.kernel_execution_state().initialize(0, ops) == 0);
}
// Private-record controls explicitly request detail through an existing DFX selection.
static DfxRunConfig requested_native_result() {
    DfxRunConfig dfx;
    dfx.scope_stats_enabled = true;
    return dfx;
}
class CpuTransportRunner : public DeviceRunner {
public:
    CpuTransportRunner() {
        RuntimeEnv env{};
        const bool tmr = std::strcmp(SIMPLER_RUNTIME_NAME, "tensormap_and_ringbuffer") == 0;
        for (int ring = 0; ring < (tmr ? RUNTIME_ENV_RING_COUNT : 1); ++ring) {
            env.ring_task_window[ring] = 4;
            env.ring_heap[ring] = 1024;
            if (tmr) env.ring_dep_pool[ring] = 4;
        }
        assert(resolve_worker_layout_impl(env, worker_layout_, &kernel_contract_) == 0);
    }
    int acquire_scheduler_notifications(
        uint32_t, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override {
        // A6 CntNotify slots are 128 bytes with the ADD alias at byte 32.
        if (std::strcmp(get_platform(), "a6") == 0)
            return scheduler_test::acquire_notifications<128>(purpose, count, out);
        return scheduler_test::acquire_notifications(purpose, count, out);
    }
};

class ProbeRunner : public CpuTransportRunner {
public:
    // Partial ownership is real; only the late-health case exercises recovery.
    void recover_device_or_mark_unusable(int rc) override {
        if (check_late_health) {
            ++recovery_calls;
            recovery_rc = rc;
            // The exported backend symbol keeps recovery policy in the runtime
            // DSO without widening its private C++ interface.
            using RecoverFn = void (*)(DeviceRunner *, int);
            Dl_info recovery_owner{}, runtime_owner{};
            // The executable links one runtime DSO with this SONAME. Handle-scoped
            // lookups avoid both canonical PLT addresses and its A5 backend copy.
            void *runtime_dso = dlopen("libhost_runtime.so", RTLD_NOW | RTLD_NOLOAD);
            assert(runtime_dso != nullptr);
            void *runtime_api = dlsym(runtime_dso, "get_runtime_size");
            assert(runtime_api != nullptr && dladdr(runtime_api, &runtime_owner) != 0);
            auto recover =
                reinterpret_cast<RecoverFn>(dlsym(runtime_dso, "_ZN12DeviceRunner31recover_device_or_mark_unusableEi"));
            assert(recover != nullptr && dladdr(reinterpret_cast<void *>(recover), &recovery_owner) != 0);
            assert(recovery_owner.dli_fbase == runtime_owner.dli_fbase);
            std::fprintf(stderr, "RECOVERY_RUNTIME path=%s\n", runtime_owner.dli_fname);
            recover(this, rc);
            assert(dlclose(runtime_dso) == 0);
        }
    }
    bool check_late_health{false};
    int recovery_calls{0};
    int recovery_rc{0};
    using DeviceRunnerBase::acquire_device_fault_monitor;
    using DeviceRunnerBase::prepare_submission_resources;
    void initialize(bool borrowed = true) {
        device_id_ = 0;
        if (!borrowed) {
            timeout_configuration_rc_ = 0;
            assert(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) == 0);
            assert(create_program_stream(&stream_aicpu_) == 0);
            assert(create_program_stream(&stream_aicore_) == 0);
            return;
        }
        latch_test_kernel(*this);
        current_rts_context = &tokens[61];
        KernelContextOps ops;
        ops.context = this;
        ops.get_current_device = [](void *, int *out) noexcept {
            *out = 0;
            return 0;
        };
        ops.get_current_context = [](void *, void **out) noexcept {
            *out = current_rts_context;
            return 0;
        };
        ops.create_hidden_stream = [](void *, void **out) noexcept {
            *out = &tokens[next_stream++];
            return 0;
        };
        ops.destroy_hidden_stream = [](void *, void *) noexcept {
            return 0;
        };
        ops.create_event = [](void *, void **out) noexcept {
            *out = &tokens[16 + next_event++];
            return 0;
        };
        ops.destroy_event = [](void *, void *) noexcept {
            return 0;
        };
        assert(kernel_execution_state().initialize(0, ops) == 0);
    }
    std::shared_ptr<PreparedSubmissionStorage> submission() { return submission_storage_[0]; }
    size_t pending_prepared_uses() const { return prepared_uses_.size(); }
    using DeviceRunnerBase::discharge_boundary_waits;
    using DeviceRunnerBase::ensure_device_run_result_region;
    using DeviceRunnerBase::ensure_device_wall_buffer;
    using DeviceRunnerBase::read_device_wall_ns;
    using DeviceRunnerBase::slot_persistent_args;
    int finish_common() { return finalize_common(); }
    void *whole_event(const NativeRunIdentity &identity) {
        return run_fence(identity.pipeline_slot).boundary_event(identity, RunCompletionFence::StreamRole::Aicpu);
    }
    int retire_boundary(const NativeRunIdentity &identity) {
        return run_fence(identity.pipeline_slot).retire(identity);
    }
    void prepare_diagnostics(Runtime &runtime, int level, int pmu_event_type, int dump_level = 0) {
        max_block_dim_ = 1;
        CallConfig config;
        config.enable_chip_swimlane = level;
        config.enable_pmu = pmu_event_type;
        config.enable_dump_args = dump_level;
        assert(prepare_launch_shape(runtime, config) == 0);
        PreparedExecution execution(NativeRunIdentity{}, runtime, config, 0);
        assert(
            runtime.dev.pmu_event_type ==
            (execution.dfx.pmu_enabled ? static_cast<uint32_t>(execution.dfx.pmu_event_type) : 0)
        );
    }
    bool timing_armed() const { return device_timing_armed_[0]; }
    void consume_timing() { device_timing_armed_[0] = false; }
    void release_timing() {
        free_tensor(submission_storage_[0]->device_wall);
        submission_storage_[0]->device_wall = nullptr;
    }
    MemoryAllocator &allocator() { return mem_alloc_; }
    void check_failed_event_close() {
        Runtime runtime;
        runtime.dev = {};
        runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
        const NativeRunIdentity id{1, 1, 0};
        PreparedExecution prepared(id, runtime, CallConfig{}, 0);
        prepared.caller_stream = caller;
        prepared.streams = borrowed_run_streams();
        assert(arm_run_fence(prepared) == 0);
        retire_run_fence(prepared);
        // The last created event is the caller tail, not a context event.
        failed_destroy_event = &tokens[16 + next_event - 1];
        void *control_stream = kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu);
        assert(finalize_common() == -778);
        assert(kernel_execution_state().has_live_resources());
        assert(kernel_execution_state().phase() == KernelContextPhase::Closing);
        assert(!kernel_execution_state().accepts_dispatch());
        assert(kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu) == control_stream);
        assert(kernel_resources_live());
        assert(finalize_common() == 0);
        assert(!kernel_execution_state().has_live_resources());
    }
    void finish() {
        // This probe owns only host-backed stub objects. No device task can
        // retain the partial launches deliberately left uncompleted here.
        (void)abandon_common_after_device_failure();
        kernel_execution_state().close();
        device_id_ = -1;
    }
};
static const std::vector<std::string> kCallerLaunchSteps{"publish", "record", "wait",   "core",  "record",
                                                         "cpu",     "wait",   "record", "record"};
static void check(int fault, bool capturing) {
    fail_at = fault;
    capture = capturing;
    next_stream = next_event = submits = syncs = copies = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    MemoryAllocator allocator;
    SlotPersistentArgs slot;
    NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    prepared->caller_stream = caller;
    assert(prepare_test_packet(prepared->kernel_args, runtime, allocator, slot) == 0);
    assert(simpler_validate_execution_context(nullptr) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    assert(simpler_validate_execution_context(&runner) == 0);
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(id));
    assert(syncs == 0);
    if (fault != 0) {
        assert(outcome.rc == -777);
        assert(outcome.progress == LaunchProgress::Partial);
        assert(submits == fault);
        assert(outcome.active != nullptr && outcome.prepared == nullptr);
    } else {
        assert(outcome.rc == 0 && outcome.progress == LaunchProgress::Complete);
        const auto streams = outcome.active->prepared->streams;
        assert(streams.aicpu == caller && streams.aicore != caller);
        assert(trace == kCallerLaunchSteps);
        assert(
            (stream_trace ==
             std::vector<void *>{
                 caller, caller, streams.aicore, streams.aicore, streams.aicore, caller, caller, caller, caller
             })
        );
    }
    if (fault == 0) {
        // Each wait names its own record, not just the expected stream.
        for (const auto edge : {std::pair{1, 2}, std::pair{4, 6}}) {
            assert(event_trace[edge.first] != nullptr);
            assert(event_trace[edge.first] == event_trace[edge.second]);
        }
        assert(event_trace[1] != event_trace[4]);
        assert(event_trace[8] != event_trace[7]);
    }
    runner.finish();
    assert(release_slot_persistent_args(slot, allocator) == 0);
}
static void
check_joined_callers(void *first_caller, void *second_caller, bool fail_proof = false, bool image_publication = false) {
    fail_at = 0;
    capture = false;
    next_stream = next_event = submits = syncs = copies = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    ProbeRunner runner;
    runner.initialize();
    Runtime first_runtime, second_runtime;
    first_runtime.dev = second_runtime.dev = {};
    first_runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&first_runtime.host_shared_state_);
    second_runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&second_runtime.host_shared_state_);
    MemoryAllocator allocator;
    SlotPersistentArgs first_slot, second_slot;
    uint64_t image_target = 0, image_source = 37;
    if (image_publication) {
        const HostMetadataRegion image{&image_target, &image_source, sizeof(image_source)};
        assert(second_slot.staged_launch_metadata.prepare(&image, 1) == 0);
        image_source = 99;
    }
    const NativeRunIdentity first_id{1, 1, 0}, second_id{1, 2, 1};
    auto first = std::make_unique<DeviceRunnerBase::PreparedExecution>(first_id, first_runtime, CallConfig{}, 0);
    first->caller_stream = first_caller;
    first->joinable_boundary = true;
    assert(prepare_test_packet(first->kernel_args, first_runtime, allocator, first_slot) == 0);
    auto preceding = runner.launch_execution(std::move(first), NativeRunExecutionTestPeer::mint(first_id));
    assert(preceding.rc == 0 && preceding.active != nullptr);
    void *whole_done = runner.whole_event(first_id);
    assert(whole_done != nullptr);
    auto second = std::make_unique<DeviceRunnerBase::PreparedExecution>(second_id, second_runtime, CallConfig{}, 1);
    second->caller_stream = second_caller;
    second->joinable_boundary = true;
    second->join = NativeRunJoin{preceding.active->prepared.get(), first_id};
    assert(prepare_test_packet(second->kernel_args, second_runtime, allocator, second_slot) == 0);
    assert(image_target == 0);
    submits = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    fail_at = fail_proof ? (image_publication ? 3 : 2) : 0;
    auto following = runner.launch_execution(std::move(second), NativeRunExecutionTestPeer::mint(second_id));
    assert(syncs == 0);
    assert(following.active != nullptr);
    const auto streams = following.active->prepared->streams;
    if (second_caller != nullptr) assert(streams.aicpu == second_caller);
    if (image_publication) {
        assert(trace[0] == "wait" && "run image must follow the predecessor whole-operator boundary");
    }
    assert(trace[0] == "wait" && trace[1] == "record");
    assert(stream_trace[0] == streams.aicpu && stream_trace[1] == streams.aicpu);
    assert(event_trace[0] == whole_done);
    if (fail_proof) {
        assert(following.rc == -777 && following.progress == LaunchProgress::Partial);
        assert(trace.size() == (image_publication ? 3u : 2u));
        if (image_publication) {
            assert(trace[2] == "publish" && stream_trace[2] == streams.aicpu);
            assert(image_target == 0);
            assert(second_slot.runtime_upload_source != nullptr);
            assert(runner.discharge_boundary_waits(*preceding.active->prepared, true) == 0);
            assert(runner.retire_boundary(first_id) == 0);
            void *const pinned_source = second_slot.runtime_upload_source;
            preceding.active->prepared->kernel_args.release_run_view();
            following.active->prepared->kernel_args.release_run_view();
            assert(second_slot.runtime_upload_source == pinned_source);
            return;
        }
        const size_t pending = runner.queued_boundary_wait_count();
        assert(pending == 2);
        for (int retry = 0; retry != 2; ++retry) {
            assert(runner.discharge_boundary_waits(*preceding.active->prepared, true) != 0);
            assert(runner.queued_boundary_wait_count() == 1);
            assert(runner.finish_common() != 0);
            assert(runner.queued_boundary_wait_count() == 1);
        }
    } else {
        assert(following.rc == 0 && following.progress == LaunchProgress::Complete);
        assert(trace[2] == "publish" && stream_trace[2] == streams.aicpu);
        const size_t fork_index = 3;
        if (image_publication) assert(image_target == 37);
        assert(trace[fork_index] == "record" && stream_trace[fork_index] == streams.aicpu);
        assert(trace[fork_index + 1] == "wait" && stream_trace[fork_index + 1] == streams.aicore);
        assert(event_trace[fork_index] == event_trace[fork_index + 1]);
        assert(runner.retire_boundary(first_id) == PTO_RUNTIME_ERR_INTERNAL);
        assert(runner.discharge_boundary_waits(*preceding.active->prepared, true) == 0);
        assert(runner.retire_boundary(first_id) == 0);
    }
    preceding.active->prepared->kernel_args.release_run_view();
    following.active->prepared->kernel_args.release_run_view();
}

struct ChipTaskArgs;
struct OrchContext;

class OwnedCloseRunner : public CpuTransportRunner {
public:
    void initialize(bool borrowed) {
        if (borrowed) initialize_borrowed_context(*this);
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        max_block_dim_ = block_dim_ = 1;
        if (!borrowed) {
            assert(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) == 0);
            // Program initialization owns the bootstrap streams.
            assert(create_program_stream(&stream_aicpu_) == 0);
            assert(create_program_stream(&stream_aicore_) == 0);
        }
        assert(install_staged_workspace() == 0);
        assert(set_run_resource_grant(2));
        enable_automatic_admission();
        struct EntryPoints {
            void (*entry)(const ChipTaskArgs &);
            void (*bind)(OrchContext *);
            void (*finish)();
        };
        static EntryPoints empty_orchestration{[](const ChipTaskArgs &) {}, [](OrchContext *) {}, []() {}};
        CallableState callable;
        callable.hash = callable.chip_buffer_hash = 1;
        callable.signature = {ArgDirection::INOUT};
        if (std::strcmp(SIMPLER_RUNTIME_NAME, "host_build_graph") == 0) {
            callable.host_orch_func_ptr = &empty_orchestration;
        }
        callables_[1] = std::move(callable);
        chip_callable_buffers_[1] = ChipCallableBuffer{};
    }
    void initialize_scope_stats() {
        assert(
            scope_stats_collector_.init(
                1,
                [this](size_t bytes) {
                    return mem_alloc_.alloc(bytes);
                },
                nullptr,
                [this](void *ptr) {
                    return mem_alloc_.free(ptr);
                },
                device_id_
            ) == 0
        );
        assert(scope_stats_collector_.get_scope_stats_shm_device_ptr() != nullptr);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        *out = std::make_unique<PreparedExecution>(identity, runtime, config, slot);
        (*out)->resources_owned = true;
        const auto result_request = observation_probe ? requested_native_result() : (*out)->dfx;
        int rc = ensure_device_run_result_region(identity, (*out)->kernel_args, result_request);
        if (observation_probe) {
            (*out)->scheduler_runtime_mode = observation_mode;
            observation_record = reinterpret_cast<void *>((*out)->kernel_args.args.run_result_data_base);
            if (runtime.has_pending_outputs()) {
                const auto &args = runtime.get_orch_args();
                assert(args.tensor_count() == 1);
                const auto &output = args.tensor(0);
                observation_outputs.emplace_back(output.data_as<void>(), output.nbytes());
            }
        }
        if (rc == 0) rc = prepare_test_packet((*out)->kernel_args, runtime, mem_alloc_, slot_persistent_args(slot));
        return rc;
    }
};

class ObservationRunner : public OwnedCloseRunner {
public:
    void *boundary_event(const NativeRunIdentity &identity, RunCompletionFence::StreamRole role) {
        return run_fence(identity.pipeline_slot).boundary_event(identity, role);
    }
    void recover_device_or_mark_unusable(int) override {}
    bool clock_timing{false};
    int retire_completed_execution(ActiveExecution &active) override {
        const int rc = OwnedCloseRunner::retire_completed_execution(active);
        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE && clock_timing) {
            // Device timing is the controlled transport leaf; emission/export stay real.
            device_run_timing_[active.prepared->pipeline_slot].phase_ns[static_cast<int>(AicpuPhase::RunWall)] = 1000;
        }
        return rc;
    }
};

static void check_original_core_observation(
    uint32_t mode = 0, bool stream_fails = false, bool borrowed = true, bool joinable = false
);

// A2/A3 TMR excludes trailing header padding from its published payload.
template <class Header>
static constexpr auto diagnostic_tail_end(int) -> decltype(sizeof(Header::orch_error_detail)) {
    return offsetof(Header, orch_error_detail) + sizeof(Header::orch_error_detail);
}
template <class Header>
static constexpr size_t diagnostic_tail_end(long) {
    return sizeof(Header);
}

template <class Header>
static auto write_diagnostic_error_tail(DeviceRunResultRegion &region, int)
    -> decltype(&Header::orch_error_code, void()) {
    Header header{};
    header.sched_error_code.store(100, std::memory_order_relaxed);
    constexpr size_t offset = offsetof(Header, orch_error_code);
    constexpr size_t bytes = diagnostic_tail_end<Header>(0) - offset;
    static_assert(bytes <= sizeof(region.payload));
    region.payload_bytes = bytes;
    std::memcpy(region.payload, reinterpret_cast<const uint8_t *>(&header) + offset, bytes);
}
template <class Header>
static void write_diagnostic_error_tail(DeviceRunResultRegion &, long) {}

static void check_clock_export(uint32_t mode, const std::filesystem::path &directory) {
    assert(std::filesystem::create_directories(directory));
    bind_runtime_log(directory.string());
    observation_probe = true;
    observation_mode = mode;
    observation_region.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    owned_close_active = true;
    ObservationRunner runner;
    runner.initialize(false);
    runner.clock_timing = true;
    void *original = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    void *successor = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(original != nullptr && successor != nullptr);
    std::memset(original, 0, get_runtime_size());
    std::memset(successor, 0, get_runtime_size());
    CallConfig config;
    const std::string prefix = directory.string();
    assert(prefix.size() < sizeof(config.output_prefix));
    std::memcpy(config.output_prefix, prefix.c_str(), prefix.size() + 1);
    std::vector<uint8_t> output(16, 0x71);
    observation_output_host = output.data();
    const uint32_t shape[]{16};
    ChipTensor tensor;
    tensor.init_external(output.data(), output.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    assert(simpler_prepare_run(&runner, original, 1, &args, &config, &descriptor) == 0);
    const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(original);
    const uint64_t invocation = state->trace_inv;
    const auto runner_records = [&] {
        return std::count_if(runtime_diagnostics.begin(), runtime_diagnostics.end(), [&](const auto &record) {
            return record.find(" name=chip.run.runner_run ") != std::string::npos &&
                   record.find(" inv=" + std::to_string(invocation) + " ") != std::string::npos;
        });
    };
    DfxRunConfig dfx;
    dfx.chip_swimlane_level = ChipSwimlaneLevel::SCHED_PHASES;
    dfx.output_prefix = prefix;
    (void)runner.host_phase_pool_arm(0, false);
    runner.begin_host_phase_run(0, dfx);
    assert(!runner.host_clock_alignment_log_required(0));
    assert(runner.host_phase_pool_arm(0, true) != nullptr);
    assert(!runner.host_clock_alignment_log_required(0));
    runner.host_phase_pool_finish(0, 0, invocation);
    assert(runner.host_clock_alignment_log_required(0));
    assert(simpler_launch_run(&runner, original) == 0);
    assert(simpler_poll_run(&runner, original) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(state->active_execution->prepared->retirement_diagnostics_rc == 0);
    assert(runner_records() == 1);
    const auto target = directory / ("host_clock_alignment." + std::to_string(getpid()) + ".log");
    assert(!std::filesystem::exists(target));

    descriptor.run_id = descriptor.dispatch_id = 2;
    assert(simpler_prepare_run(&runner, successor, 1, &args, &config, &descriptor) == 0);
    assert(!runner.host_clock_alignment_log_required(0));
    const uint64_t successor_invocation = static_cast<NativeRunContext<DeviceRunnerBase> *>(successor)->trace_inv;
    assert(simpler_finalize_run(&runner, original) == 0);
    assert(runner_records() == 1);
    assert(output == std::vector<uint8_t>(output.size(), 0x42));
    std::ifstream file(target);
    assert(file);
    bool root = false, execution = false, wall = false;
    std::string exported;
    for (std::string line; std::getline(file, line);) {
        assert(line.find(" inv=" + std::to_string(invocation) + " ") != std::string::npos);
        assert(line.find(" inv=" + std::to_string(successor_invocation) + " ") == std::string::npos);
        root |= line.find(" name=chip.run ") != std::string::npos;
        execution |= line.find(" name=chip.run.runner_run ") != std::string::npos;
        wall |= line.find(" name=chip.run.runner_run.device_wall ") != std::string::npos;
        exported += line + '\n';
    }
    assert(root && execution && wall);
    assert(simpler_finalize_run(&runner, successor) == 0);
    std::ifstream unchanged(target);
    assert(std::string(std::istreambuf_iterator<char>(unchanged), {}) == exported);
    std::fprintf(
        stderr, "CLOCK_EXPORT path=%s inv=%llu successor_inv=%llu root=1 runner=1 wall=1 slot_reused=1\n",
        target.c_str(), static_cast<unsigned long long>(invocation),
        static_cast<unsigned long long>(successor_invocation)
    );
    std::free(original);
    std::free(successor);
    std::puts("PASS: original clock export follows root span and survives slot reuse");
}

// Reuse one result allocation without any normal-path status DMA.
static void check_reused_result(uint32_t mode) {
    observation_probe = owned_close_active = true;
    observation_mode = mode;
    ObservationRunner runner;
    runner.initialize(false);
    auto *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage);
    std::memset(storage, 0, get_runtime_size());
    uint8_t data[16]{};
    const uint32_t shape[]{sizeof(data)};
    ChipTensor tensor;
    tensor.init_external(data, sizeof(data), shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    CallConfig config;
    NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    assert(simpler_prepare_run(&runner, storage, 1, &args, &config, &descriptor) == 0);
    auto *record = static_cast<DeviceRunResultRegion *>(observation_record);
    observation_region.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    assert(simpler_launch_run(&runner, storage) == 0);
    assert(simpler_finalize_run(&runner, storage) == 0);
    assert(private_enqueues == 0 && !download.destination && private_reads == 0 && clear_enqueues == 0);

    descriptor.run_id = descriptor.dispatch_id = 2;
    const int before_syncs = syncs;
    assert(simpler_prepare_run(&runner, storage, 1, &args, &config, &descriptor) == 0);
    assert(record == observation_record && record->verdict == static_cast<uint32_t>(DeviceRunVerdict::Ok));
    assert(simpler_launch_run(&runner, storage) == 0);
    assert(clear_enqueues == 0 && private_enqueues == 0 && syncs == before_syncs);
    assert(simpler_poll_run(&runner, storage) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(simpler_wait_run(&runner, storage) == 0);
    assert(simpler_finalize_run(&runner, storage) == 0);
    assert(!download.destination && private_reads == 0 && syncs == before_syncs);
    assert(!runner.native_runs_outstanding());
    assert(finalize_device(&runner) == 0);
    std::free(storage);
    std::puts("PASS: hot reuse succeeds without a status upload or readback");
}

// Each observer case runs in a fresh process. RTS leaves model transfer and
// stream status; prepare, bind, progress, wait, output delivery and finalize
// execute through the real host runtime.
static void check_observation(const std::string &scenario, uint32_t mode) {
    if (scenario == "reuse") {
        check_reused_result(mode);
        return;
    }
    if (scenario == "late-stream-error") {
        for (bool borrowed : {true, false}) {
            check_original_core_observation(mode, false, borrowed);
            check_original_core_observation(mode, true, borrowed);
        }
        if (std::strcmp(get_platform(), "a5") == 0) {
            check_original_core_observation(mode, false, false, true);
            check_original_core_observation(mode, true, false, true);
        }
        std::puts("PASS: late error uses original retained streams after slot retirement");
        return;
    }
    bind_runtime_log();
    observation_probe = true;
    observation_mode = mode;
    const bool borrowed = scenario == "kernel-no-copy";
    const bool event_failure = scenario == "event-error" || scenario == "event-error-with-diagnostic" ||
                               scenario == "diagnostic-copy-error" || scenario == "unknown-stop";
    owned_close_active = true;
    completion_events_ready = !event_failure;
    auto *runner = new ObservationRunner;
    runner->initialize(borrowed);
    void *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage != nullptr);
    std::memset(storage, 0, get_runtime_size());
    std::vector<uint8_t> host_output(16, 0x71);
    observation_output_host = host_output.data();
    const uint32_t shape[]{16};
    ChipTensor tensor;
    tensor.init_external(
        host_output.data(), host_output.size(), shape, 1, DataType::UINT8,
        borrowed ? AddressSpace::DEVICE : AddressSpace::HOST
    );
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    CallConfig config;
    const NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    const int prepare_rc = simpler_prepare_run(runner, storage, 1, &args, &config, &descriptor);
    std::fprintf(stderr, "observer scenario=%s mode=%u prepare_rc=%d\n", scenario.c_str(), mode, prepare_rc);
    assert(prepare_rc == 0);
    // Cold private-worker initialization may synchronize before preparation
    // completes. Only launch and observation must leave streams asynchronous.
    const int prepared_syncs = syncs;
    observation_steps.clear();
    const auto *prepared_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(storage);
    const uint64_t trace_inv = prepared_state->trace_inv;
    const uint64_t trace_hid = prepared_state->trace_hid;
    assert(trace_inv != 0);
    observation_region.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    if (scenario == "event-error-with-diagnostic" || scenario == "diagnostic-copy-error") {
        observation_region.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
        observation_region.completion_code = -100;
        observation_region.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
        write_diagnostic_error_tail<SharedMemoryHeader>(observation_region, 0);
    } else if (event_failure) observation_region = {};
    const bool program_output = !borrowed;
    private_copy_error = scenario == "diagnostic-copy-error" ? -777 : 0;
    output_copy_error = scenario == "output-copy-error" || scenario == "output-copy-error-with-failed-drain" ? -788 : 0;
    const int launch_rc =
        borrowed ? simpler_launch_run_on_stream(runner, storage, caller, nullptr) : simpler_launch_run(runner, storage);
    assert(launch_rc == output_copy_error);
    assert(private_enqueues == 0);
    assert(output_enqueues == (program_output ? 1 : 0));
    if (launch_rc != 0) {
        assert(prepared_state->active_execution->progress == LaunchProgress::Partial);
        assert(!prepared_state->bindings_released && !prepared_state->physical_complete);
        assert(syncs == prepared_syncs && output_reads == 0);
        // A failed drain cannot overwrite the first enqueue error or release live DMA owners.
        const bool drain_fails = scenario == "output-copy-error-with-failed-drain";
        sync_error = drain_fails ? 507018 : 0;
        assert(simpler_finalize_run(runner, storage) == launch_rc);
        assert(runner->native_runs_outstanding() == drain_fails);
        assert(output_enqueues == 1 && output_reads == 0);
        assert(private_enqueues == 0 && !download.destination);
        std::puts("PASS: failed Program download enqueue is a partial launch");
        return;
    }
    const auto original_streams = prepared_state->active_execution->prepared->streams;
    const NativeRunIdentity original_identity{descriptor.generation, descriptor.dispatch_id, descriptor.pipeline_slot};
    assert(!download.destination);
    if (program_output) {
        assert(host_output == std::vector<uint8_t>(host_output.size(), 0x71));
        assert(output_stream == original_streams.aicpu);
        const auto core_done = runner->boundary_event(original_identity, RunCompletionFence::StreamRole::Aicore);
        const auto cpu_done = runner->boundary_event(original_identity, RunCompletionFence::StreamRole::Aicpu);
        assert(core_done && cpu_done);
        bool joined = false, fenced = false;
        for (size_t i = 0; i < trace.size(); ++i) {
            if (stream_trace[i] != output_stream) continue;
            if (i < output_position && trace[i] == "wait" && event_trace[i] == core_done) joined = true;
            if (i >= output_position && trace[i] == "record" && event_trace[i] == cpu_done) fenced = true;
        }
        assert(joined && fenced);
    }
    assert(syncs == prepared_syncs && private_reads == 0 && output_reads == 0);
    if (completion_events_ready) {
        const bool waited = scenario == "program-output";
        if (waited) assert(simpler_wait_run_completion(runner, storage) == 0);
        else assert(simpler_poll_run(runner, storage) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        assert(!download.destination);
        check_completion_proof_records(
            original_identity, trace_inv, trace_hid, original_streams.aicore, original_streams.aicpu, waited
        );
        const auto proof_size = runtime_diagnostics.size();
        assert(simpler_poll_run(runner, storage) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        assert(runtime_diagnostics.size() == proof_size);
        check_claim_release(trace_inv, trace_hid, true);
        if (program_output) {
            assert(prepared_state->bindings_released && prepared_state->runtime == nullptr);
            assert(host_output == std::vector<uint8_t>(host_output.size(), 0x42));
        }
        assert(syncs == prepared_syncs && private_reads == 0 && output_reads == 0);
    } else {
        const auto pending_size = runtime_diagnostics.size();
        for (int poll = 0; poll != 64; ++poll)
            assert(simpler_poll_run(runner, storage) == SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        assert(!download.destination && private_reads == 0);
        assert(runtime_diagnostics.size() == pending_size);
        for (const auto &record : runtime_diagnostics) {
            const auto row = proof_fields(record);
            if (!row.count("name") || row.at("name") != "chip.run.proof.record") continue;
            event_query_error_event = reinterpret_cast<void *>(std::stoull(row.at("e"), nullptr, 16));
            break;
        }
        assert(event_query_error_event != nullptr);
        event_query_error = 507018;
        assert(simpler_poll_run(runner, storage) == SIMPLER_NATIVE_RUN_POLL_ERROR);
        const int errored_queries = event_queries;
        const auto error_size = runtime_diagnostics.size();
        assert(simpler_poll_run(runner, storage) == SIMPLER_NATIVE_RUN_POLL_ERROR);
        assert(event_queries == errored_queries && runtime_diagnostics.size() == error_size);
        assert(std::any_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [](const auto &record) {
            const auto row = proof_fields(record);
            return row.count("name") && row.at("name") == "chip.run.proof.event_query" && row.at("rc") == "507018" &&
                   row.at("status_valid") == "0";
        }));
        event_query_error = 0;
        assert(!complete_proof(
            runtime_diagnostics, original_identity, trace_inv, trace_hid, original_streams.aicore,
            original_streams.aicpu
        ));
        std::fprintf(stderr, "proof pending_polls=64 added_records=0 cached_error_queries=0\n");
    }
    sync_error = event_failure || scenario == "completed-before-later-stream-error" ? 507018 : 0;
    const int expected = event_failure ? 507018 : 0;
    const int wait_rc = simpler_wait_run(runner, storage);
    std::fprintf(
        stderr, "observer case=%s mode=%u wait=%d expected=%d private_reads=%d syncs=%d\n", scenario.c_str(), mode,
        wait_rc, expected, private_reads, syncs
    );
    assert(wait_rc == expected);
    if (!borrowed) {
        if (completion_events_ready) {
            assert(private_reads == 0 && syncs == prepared_syncs);
        } else {
            assert(!download.destination && private_reads >= 1 && observation_steps.front() == "private-read");
        }
        assert(runner->program_fatal_code() == (completion_events_ready ? 0 : 507018));
    } else {
        check_stream_proof(
            original_identity, original_streams.aicore, original_streams.aicpu, expected, completion_events_ready
        );
        if (completion_events_ready) assert(syncs == prepared_syncs + (sync_error != 0 ? 1 : 2));
        else assert(syncs >= prepared_syncs + 1);  // Unknown-stop cleanup can attempt additional drains.
        assert(private_reads == (expected != 0 ? 1 : 0));
        assert(!observation_steps.empty() && observation_steps.front() == "stream-observer");
    }
    assert(output_reads == 0);
    assert(simpler_wait_run(runner, storage) == expected);
    const int syncs_before_finalize = syncs;
    const int final_rc = simpler_finalize_run(runner, storage);
    std::fprintf(stderr, "observer finalize=%d expected=%d output_reads=%d\n", final_rc, expected, output_reads);
    assert(final_rc == expected);
    assert(syncs == syncs_before_finalize);
    if (completion_events_ready) {
        check_claim_release(trace_inv, trace_hid);
        std::fprintf(
            stderr, "claim_release inv=%llu hid=%llu depth=1 count=1 before-finalize\n",
            static_cast<unsigned long long>(trace_inv), static_cast<unsigned long long>(trace_hid)
        );
    }
    if (std::strcmp(SIMPLER_RUNTIME_NAME, "host_build_graph") == 0) {
        if (scenario == "event-error-with-diagnostic") {
            assert(std::any_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [](const auto &message) {
                return message.find("Observed runtime status: -100 (shared scheduler header not read)") !=
                       std::string::npos;
            }));
            assert(std::none_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [](const auto &message) {
                return message.find("sched_error_code=0") != std::string::npos;
            }));
            for (const auto &message : runtime_diagnostics) {
                if (message.find("Observed runtime status:") != std::string::npos)
                    std::fwrite(message.data(), 1, message.size(), stderr);
            }
        }
        assert(std::none_of(runtime_diagnostics.begin(), runtime_diagnostics.end(), [](const auto &message) {
            return message.find("outside the retained temporary block this slot publishes") != std::string::npos;
        }));
    }
    assert(output_enqueues == (program_output ? 1 : 0));
    assert(output_reads == 0);
    if (!borrowed && completion_events_ready) assert(private_enqueues == 0 && private_reads == 0);
    if (event_failure) {
        assert(runner->native_runs_outstanding());
        assert(host_output == std::vector<uint8_t>(host_output.size(), 0x71));
    } else if (program_output && expected == 0) {
        assert(host_output == std::vector<uint8_t>(host_output.size(), 0x42));
    }
    if (scenario == "completed-before-later-stream-error" && mode == 0) check_proof_identity_widths();
    std::puts("PASS: real runtime observer and Program delivery contract");
}

static void check_owned_unknown_close(const std::string &scenario) {
    const bool borrowed = scenario == "borrowed";
    fail_force_reset = scenario == "reset-failure";
    fail_reset_probe = scenario == "probe-failure" || scenario == "probe-and-release-failure";
    fail_probe_release = scenario == "probe-release-failure" || scenario == "probe-and-release-failure";
    const bool confirmed = !borrowed && !fail_force_reset && !fail_reset_probe && !fail_probe_release;
    const bool retry_acl_close = scenario == "acl-finalize-retry" || scenario == "probe-acl-finalize-retry";
    acl_init_refs = 0;
    fail_acl_reference_once = scenario == "probe-acl-finalize-retry" && std::strcmp(get_platform(), "a5") == 0;
    fail_acl_finalize_once = retry_acl_close && !fail_acl_reference_once;
    acl_deinit_calls = 0;
    owned_close_active = true;
    completion_events_ready = false;
    fail_at = force_resets = stale_resource_calls = 0;
    sync_error = 0;
    next_stream = next_event = submits = syncs = copies = 0;
    reset_allocations.clear();
    reset_streams.clear();
    reset_events.clear();
    // Unknown-stop carrier bytes are deliberately retained, never destroyed.
    auto *runner = new OwnedCloseRunner;
    runner->initialize(borrowed);
    if (scenario == "acl-finalize-retry") assert(runner->ensure_acl_ready(0) == 0);
    runner->initialize_scope_stats();
    void *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage != nullptr);
    std::memset(storage, 0, get_runtime_size());
    auto *host_output = new std::vector<uint8_t>(16, 0x71);
    const uint32_t shape[]{16};
    ChipTensor tensor;
    tensor.init_external(
        host_output->data(), host_output->size(), shape, 1, DataType::UINT8,
        borrowed ? AddressSpace::DEVICE : AddressSpace::HOST
    );
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    CallConfig config;
    const NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    const int prepare_rc = simpler_prepare_run(runner, storage, 1, &args, &config, &descriptor);
    std::fprintf(stderr, "owned-close scenario=%s prepare_rc=%d\n", scenario.c_str(), prepare_rc);
    assert(prepare_rc == 0);
    assert(
        (borrowed ? simpler_launch_run_on_stream(runner, storage, caller, nullptr) :
                    simpler_launch_run(runner, storage)) == 0
    );
    assert(finalize_device(runner) != 0 && force_resets == 0);  // Healthy live owners still refuse.
    sync_error = -739;
    const int original_error = simpler_wait_run(runner, storage);
    assert(original_error == -739);
    assert(simpler_poll_run(runner, storage) != SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(simpler_finalize_run(runner, storage) == original_error);
    assert(runner->native_runs_outstanding());
    const uint64_t generation_before = runner->device_health().generation();
    const auto allocations_before_close = live_allocations;
    const int resets_before_close = normal_reset_calls;
    int close_rc = finalize_device(runner);
    if (fail_probe_release) {
        assert(close_rc == (fail_reset_probe ? -981 : -983));
        assert(normal_reset_calls - resets_before_close == force_resets);
        assert(!runner->can_accept_run());
        assert(simpler_wait_run(runner, storage) == original_error);
    }
    if (!confirmed) assert(live_allocations == allocations_before_close);
    if (retry_acl_close) {
        assert(close_rc == -982 && runner->device_id() == 0);
        assert(simpler_execution_environment_releasable_ctx(runner) == 0);
        assert(runner->ensure_acl_ready(0) == PTO_RUNTIME_ERR_INVALID_STATE);
        assert(runner->attach_current_thread(0) == PTO_RUNTIME_ERR_INVALID_STATE);
        assert(runner->device_health().generation() != generation_before);
        assert(force_resets == 1 && acl_deinit_calls == 1 && acl_init_refs != 0);
        const uint64_t reset_generation = runner->device_health().generation();
        const auto operations = std::make_tuple(submits, syncs, copies, stale_resource_calls);
        close_rc = finalize_device(runner);
        assert(close_rc == 0 && force_resets == 1 && acl_deinit_calls == 2 && acl_init_refs == 0);
        assert(runner->device_health().generation() == reset_generation);
        assert(operations == std::make_tuple(submits, syncs, copies, stale_resource_calls));
        std::fprintf(
            stderr, "standalone collector %s: confirmed reset reused; original error=%d\n", scenario.c_str(),
            original_error
        );
    }
    assert((close_rc == 0) == confirmed);
    assert((runner->device_health().generation() != generation_before) == confirmed);
    if (borrowed) assert(force_resets == 0);
    else if (confirmed) assert(force_resets == 1);
    else assert(force_resets != 0);
    assert(stale_resource_calls == 0);
    assert(*host_output == std::vector<uint8_t>(host_output->size(), 0x71));
    if (borrowed) {
        assert(runner->native_runs_outstanding());
        assert(force_resets == 0 && runner->device_id() == 0);
        assert(!live_allocations.empty());
        // The context, canonical carrier and caller backing stay live until
        // this child exits: no reset or physical completion was proved.
        std::fprintf(stderr, "standalone collector borrowed: context retained, no reset\n");
        return;
    }
    if (!confirmed) {
        assert(runner->native_runs_outstanding());
        assert(runner->device_id() == 0);
        std::fprintf(stderr, "standalone collector %s: unconfirmed context retained\n", scenario.c_str());
        const int failed_reset_count = force_resets;
        const auto before_retry = std::make_tuple(submits, syncs, copies, stale_resource_calls);
        fail_force_reset = fail_reset_probe = fail_probe_release = false;
        assert(finalize_device(runner) == 0);
        assert(force_resets == failed_reset_count + 1);
        assert(runner->device_health().generation() != generation_before);
        assert(stale_resource_calls == 0);
        assert(before_retry == std::make_tuple(submits, syncs, copies, stale_resource_calls));
        assert(*host_output == std::vector<uint8_t>(host_output->size(), 0x71));
        std::fprintf(
            stderr, "standalone collector %s: same-runner retry confirmed; original error=%d\n", scenario.c_str(),
            original_error
        );
    }
    const auto operations_after_close = std::make_tuple(submits, syncs, copies, stale_resource_calls);
    assert(simpler_execution_environment_releasable_ctx(runner) == 1);
    assert(runner->ensure_acl_ready(0) == PTO_RUNTIME_ERR_INVALID_STATE);
    assert(runner->device_id() == -1);
    assert(simpler_poll_run(runner, storage) < 0);
    assert(simpler_wait_run(runner, storage) != 0);
    assert(simpler_finalize_run(runner, storage) != 0);
    assert(operations_after_close == std::make_tuple(submits, syncs, copies, stale_resource_calls));
    delete runner;
    delete host_output;
    assert(stale_resource_calls == 0);
    std::fprintf(stderr, "owned-close confirmed: reset proved, old raw handles refused without RTS\n");
    // CPU provider teardown is external to all old-generation RTS leaves.
    for (const auto &allocation : live_allocations)
        std::free(allocation.first);
    live_allocations.clear();
    reset_allocations.clear();
    reset_streams.clear();
    reset_events.clear();
    completion_events_ready = true;
    sync_error = 0;
    owned_close_active = false;
}

// The internal stale mark models code publication after physical retirement.
// A public registration may still refuse while old observation owners exist.
static void check_original_core_observation(uint32_t mode, bool stream_fails, bool borrowed, bool joinable) {
    const size_t proof_start = runtime_diagnostics.size();
    const auto current_proof_records = [&]() {
        return std::vector<std::string>(runtime_diagnostics.begin() + proof_start, runtime_diagnostics.end());
    };
    if (stream_fails) bind_runtime_log();
    fail_at = 0;
    capture = false;
    next_stream = next_event = submits = syncs = copies = 0;
    destroyed_streams.clear();
    observed_streams.clear();
    if (!borrowed) owned_close_active = true;
    ProbeRunner runner;
    runner.initialize(borrowed);
    runner.check_late_health = true;
    const bool check_calendar = joinable && stream_fails && mode == 5;
    static DeviceFaultMonitor monitor({});
    if (check_calendar) {
        simpler_bind_device_fault_monitor(&monitor);
        assert(runner.acquire_device_fault_monitor() == 0);
        assert(runner.ensure_acl_ready(0) == 0);
    }
    Runtime first_runtime, second_runtime;
    first_runtime.dev = second_runtime.dev = {};
    first_runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&first_runtime.host_shared_state_);
    second_runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&second_runtime.host_shared_state_);
    const NativeRunIdentity first_id{1, 1, 0}, second_id{1, 2, 1};
    auto launch = [&](Runtime &runtime, const NativeRunIdentity &identity) {
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(
            identity, runtime, CallConfig{}, identity.pipeline_slot
        );
        prepared->caller_stream = borrowed ? caller : nullptr;
        prepared->resources_owned = true;
        prepared->joinable_boundary = joinable;
        prepared->scheduler_runtime_mode = mode;
        if (!borrowed || (identity == first_id && stream_fails)) {
            assert(
                runner.ensure_device_run_result_region(identity, prepared->kernel_args, requested_native_result()) == 0
            );
            auto *record = reinterpret_cast<void *>(prepared->kernel_args.args.run_result_data_base);
            if (check_calendar && identity == second_id) calendar_record = record;
            publish_success = true;
        }
        assert(
            prepare_test_packet(
                prepared->kernel_args, runtime, runner.allocator(), runner.slot_persistent_args(identity.pipeline_slot)
            ) == 0
        );
        return runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    };
    auto first = launch(first_runtime, first_id);
    assert(first.rc == 0 && first.active != nullptr);
    if (joinable) assert(runner.run_stream_set_create_count() == 1);
    if (check_calendar) assert(first.active->prepared->aicpu_fault_watch);
    const auto original = first.active->prepared->streams;
    const int reads_after_launch = copies;
    assert(runner.retire_completed_execution(*first.active) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(syncs == 0 && copies == reads_after_launch);
    if (!joinable) runner.mark_run_streams_stale();
    auto second = launch(second_runtime, second_id);
    assert(second.rc == 0 && second.active != nullptr);
    const uint32_t successor_task = last_task_id;
    const auto following = second.active->prepared->streams;
    if (joinable) {
        assert(runner.run_stream_set_create_count() == 2);
        if (check_calendar) assert(second.active->prepared->aicpu_fault_watch && calendar_record != nullptr);
        assert(original.aicpu != following.aicpu && original.aicore != following.aicore);
    } else if (std::strcmp(get_platform(), "a2a3") == 0) {
        assert(original.aicore != following.aicore);
    } else {
        assert(original.aicore == following.aicore);
    }
    assert(std::find(destroyed_streams.begin(), destroyed_streams.end(), original.aicore) == destroyed_streams.end());
    if (!stream_fails && !joinable)
        assert(runner.retire_completed_execution(*second.active) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(syncs == 0);
    if (stream_fails) {
        Runtime reused_runtime;
        reused_runtime.dev = {};
        reused_runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&reused_runtime.host_shared_state_);
        const NativeRunIdentity reused_id{2, 3, first_id.pipeline_slot};
        auto reused = launch(reused_runtime, reused_id);
        assert(reused.rc == 0 && reused.active != nullptr);
        if (std::strcmp(get_platform(), "a5") == 0) {
            // A late observer still sees the original proof after slot reuse.
            if (joinable) {
                const auto refill = reused.active->prepared->streams;
                assert(refill.aicpu != original.aicpu && refill.aicore != original.aicore);
            }
            assert(runner.poll_execution(*first.active) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            assert(reused.active->prepared->device_progress.state() == RunProgressState::Submitted);
        }
        assert(runner.retire_completed_execution(*reused.active) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        reused.active.reset();
        assert(complete_proof(current_proof_records(), first_id, 0, 0, original.aicore, original.aicpu));
    }
    const auto successor_allocations = live_allocations;
    const auto *successor_owner = second.active->prepared.get();
    void *successor_args = second.active->prepared->kernel_args.shared_state();
    const int resets_before_observation = force_resets;
    const int drains_before_observation = device_drains;
    assert(runner.can_accept_run());
    assert(runner.accepts_new_run());
    if (joinable) {
        completion_events_ready = false;
        assert(runner.poll_execution(*second.active) == SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    }
    sync_error = stream_fails ? 507018 : 0;
    sync_error_stream = stream_fails ? original.aicore : nullptr;
    assert(runner.drain_execution(*first.active).combined() == (borrowed ? sync_error : 0));
    if (!borrowed) {
        assert(observed_streams.empty() && runner.can_accept_run());
        assert(runner.recovery_calls == 0 && runner.program_fatal_code() == 0);
    } else if (stream_fails) {
        std::fprintf(
            stderr, "LATE_HEALTH borrowed=%d rc=%d recovery_calls=%d admission=%d phase=%d successor_owned=%d\n",
            borrowed ? 1 : 0, sync_error, runner.recovery_calls, runner.can_accept_run() ? 1 : 0,
            static_cast<int>(runner.kernel_execution_state().phase()), second.active->prepared->resources_owned ? 1 : 0
        );
        assert(runner.recovery_calls == 1 && runner.recovery_rc == sync_error);
        assert(!runner.can_accept_run());
        assert(!runner.accepts_new_run());
        assert(runner.kernel_execution_state().phase() == KernelContextPhase::Poisoned);
        assert((observed_streams == std::vector<void *>{original.aicpu, original.aicore}));
        // Each successor publishes its own explicit test metadata, with no descriptor DMA.
        const int publications = 2;
        assert(copies == reads_after_launch + publications + 1);
        const auto own_proof = current_proof_records();
        assert(std::any_of(own_proof.begin(), own_proof.end(), [](const auto &line) {
            const auto row = proof_fields(line);
            return row.count("name") && row.at("name") == "chip.run.proof.observe_return" && row.at("gen") == "1" &&
                   row.at("disp") == "1" && row.at("slot") == "0" && row.at("cached") == "1" &&
                   row.at("physical") == "1" &&
                   row.at("retained") == std::to_string(static_cast<int>(RunCompletionFence::Completion::Complete)) &&
                   row.at("rc") == "507018";
        }));
        auto missing_old = own_proof;
        missing_old.erase(
            std::remove_if(
                missing_old.begin(), missing_old.end(),
                [](const auto &line) {
                    const auto row = proof_fields(line);
                    return row.count("name") && row.at("name") == "chip.run.proof.consume" && row.at("disp") == "1";
                }
            ),
            missing_old.end()
        );
        assert(!complete_proof(missing_old, first_id, 0, 0, original.aicore, original.aicpu));
        std::fprintf(
            stderr, "proof same_slot_reuse=1 old_fresh_proof=1 retained_boundary=complete missing_old=UNKNOWN\n"
        );
    } else {
        assert((observed_streams == std::vector<void *>{original.aicpu, original.aicore}));
        assert(copies == reads_after_launch + 1);  // Only the second run's metadata publication.
    }
    assert(device_drains == drains_before_observation && force_resets == resets_before_observation);
    assert(second.active->prepared.get() == successor_owner);
    assert(second.active->prepared->kernel_args.shared_state() == successor_args);
    assert(live_allocations == successor_allocations);
    if (stream_fails || joinable)
        assert(second.active->prepared->resources_owned && !second.active->prepared->physical_complete);
    sync_error = 0;
    sync_error_stream = nullptr;
    completion_events_ready = true;
    if (check_calendar) {
        int32_t stream_id = -1;
        assert(aclrtStreamGetId(following.aicpu, &stream_id) == 0);
        auto read = calendar_read.get_future();
        monitor.report({0, static_cast<uint32_t>(stream_id), successor_task, ACL_ERROR_RT_AICPU_EXCEPTION, 0});
        assert(read.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        assert(runner.wait_execution_proofs(*second.active) == 0);
        calendar_record = nullptr;
    }
    if (stream_fails || joinable)
        assert(runner.retire_completed_execution(*second.active) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(runner.drain_execution(*second.active).combined() == 0);
    assert(runner.recovery_calls == (stream_fails && borrowed ? 1 : 0));
    if (stream_fails && borrowed) assert(!runner.can_accept_run());
    first.active.reset();
    second.active.reset();
    runner.finish();
}

static void check_metadata_publication(int fault, bool drain_fails = false) {
    metadata_extensions = 0;
    fail_at = fault;
    capture = false;
    next_stream = next_event = submits = syncs = copies = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    MemoryAllocator allocator;
    SlotPersistentArgs slot;
    uint64_t target = 0, source = 37;
    HostMetadataRegion region{&target, &source, sizeof(source)};
    assert(slot.staged_launch_metadata.prepare(&region, 1) == 0);
    source = 99;
    NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    prepared->caller_stream = caller;
    assert(prepare_test_packet(prepared->kernel_args, runtime, allocator, slot) == 0);
    assert(target == 0 && copies == 0);
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(id));
    assert(syncs == 0);
    if (fault != 0) {
        assert(outcome.rc == -777 && outcome.progress == LaunchProgress::Partial);
        assert(submits == fault && outcome.active != nullptr && outcome.prepared == nullptr);
        assert(trace.back() == "publish");
        for (const auto &step : trace)
            assert(step != "core" && step != "cpu");
        assert(target == (fault == 1 ? 0u : 37u));
    } else {
        assert(outcome.rc == 0 && outcome.progress == LaunchProgress::Complete);
        assert(target == 37);
        assert(trace == kCallerLaunchSteps);
        const auto streams = outcome.active->prepared->streams;
        for (size_t i : {0u, 1u})
            assert(stream_trace[i] == streams.aicpu);
        assert(stream_trace[2] == streams.aicore);
        assert(event_trace[1] == event_trace[2] && event_trace[1] != nullptr);
    }
    // A5's production backend is linked into this probe so its private runtime
    // exporter can be observed without replacing the drain's readiness check.
    if (std::strcmp(get_platform(), "a5") == 0) {
        outcome.active->prepared->resources_owned = true;
        const auto &progress = outcome.active->prepared->device_progress;
        assert(progress.state() == (fault == 0 ? RunProgressState::Submitted : RunProgressState::Enqueuing));
        if (fault != 0) assert(runner.poll_execution(*outcome.active) == SIMPLER_NATIVE_RUN_POLL_ERROR);
        outcome.active->prepared->dfx.chip_swimlane_level = ChipSwimlaneLevel::TASK_TIMING;
        sync_error = drain_fails ? -779 : 0;
        const auto drain = runner.drain_execution(*outcome.active);
        assert(drain.device_rc == sync_error);
        assert(progress.state() == RunProgressState::Drained);
        // After a stream error only a full submission has a completed tail event.
        const bool complete = !drain_fails || fault == 0;
        assert(drain.physical_complete == complete);
        assert(
            runner.poll_execution(*outcome.active) ==
            (complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR)
        );
        sync_error = 0;
        assert(metadata_extensions == (fault == 0 ? 1 : 0));
    }
    runner.finish();
    assert(release_slot_persistent_args(slot, allocator) == 0);
}
static void check_level_publication(bool entry_route) {
    unsetenv("SIMPLER_PMU_EVENT_TYPE");
    next_stream = next_event = submits = copies = 0;
    fail_at = 0;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    auto &slot = runner.slot_persistent_args(0);
    for (const auto [level, pmu, dump_level] :
         {std::tuple{4, 0, 0},
          {1, 0, 0},
          {0, 0, 0},
          {3, 0, 0},
          {2, 0, 0},
          {2, 2, 0},
          {2, 4, 0},
          {2, 0, 0},
          {2, 8, 0},
          {0, 0, 3},
          {0, 0, 1},
          {0, 0, 0},
          {0, 0, 2},
          {0, 0, 3}}) {
        runner.prepare_diagnostics(runtime, level, pmu, dump_level);
        assert(runtime.dev.dump_args_level == static_cast<uint32_t>(dump_level));
        assert(runtime.dev.chip_swimlane_level == static_cast<uint32_t>(level));
        KernelArgsHelper helper;
        assert(prepare_test_packet(helper, runtime, runner.allocator(), slot) == 0);
        runtime.dev.chip_swimlane_level = 99;
        runtime.dev.pmu_event_type = 99;
        runtime.dev.dump_args_level = 99;
        LaunchProgressSink sink;
        assert(helper.publish_runtime_args(caller, sink) == 0);
        assert(sink.submitted());
        uint32_t published;
        const auto *device = reinterpret_cast<const std::byte *>(helper.runtime_launch_data());
        std::memcpy(&published, device + offsetof(DeviceRuntimeLaunchDesc, chip_swimlane_level), sizeof(published));
        assert(published == static_cast<uint32_t>(level));
        std::memcpy(&published, device + offsetof(DeviceRuntimeLaunchDesc, pmu_event_type), sizeof(published));
        assert(published == static_cast<uint32_t>(pmu));
        std::memcpy(&published, device + offsetof(DeviceRuntimeLaunchDesc, dump_args_level), sizeof(published));
        assert(published == static_cast<uint32_t>(dump_level));
    }
    assert(setenv("SIMPLER_PMU_EVENT_TYPE", "4", 1) == 0);
    runner.prepare_diagnostics(runtime, 0, 2);
    assert(runtime.dev.pmu_event_type == 4);
    KernelArgsHelper overridden;
    assert(prepare_test_packet(overridden, runtime, runner.allocator(), slot) == 0);
    assert(setenv("SIMPLER_PMU_EVENT_TYPE", "1", 1) == 0);
    LaunchProgressSink sink;
    assert(overridden.publish_runtime_args(caller, sink) == 0);
    uint32_t published;
    const auto *device = reinterpret_cast<const std::byte *>(overridden.runtime_launch_data());
    std::memcpy(&published, device + offsetof(DeviceRuntimeLaunchDesc, pmu_event_type), sizeof(published));
    assert(published == 4);
    unsetenv("SIMPLER_PMU_EVENT_TYPE");
    assert(release_slot_persistent_args(slot, runner.allocator()) == 0);
    runner.finish();
}
static void check_result_prepare_refusal() {
    next_stream = next_event = 0;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    const NativeRunIdentity id{1, 1, 0};
    DeviceRunnerBase::PreparedExecution prepared(id, runtime, CallConfig{}, 0);
    const int before = allocation_attempts;
    assert(
        runner.ensure_device_run_result_region(
            NativeRunIdentity{1, 1, UINT32_MAX}, prepared.kernel_args, requested_native_result()
        ) != 0
    );
    assert(allocation_attempts == before);
    fail_allocation = allocation_attempts + 1;
    assert(runner.ensure_device_run_result_region(id, prepared.kernel_args, requested_native_result()) != 0);
    assert(prepared.kernel_args.args.run_result_data_base == 0);
    fail_allocation = 0;
    for (int retry = 0; retry < 2; ++retry) {
        prepared.resources_owned = true;
        assert(runner.ensure_device_run_result_region(id, prepared.kernel_args, requested_native_result()) == 0);
        assert(prepared.kernel_args.run_result->lease.initialized());
        assert(runner.slot_persistent_args(0).staged_launch_metadata.size() == 0);
        runner.abandon_prepared_execution(prepared);
        assert(runner.slot_persistent_args(0).staged_launch_metadata.size() == 0);
    }
    assert(runner.release_device_run_result(prepared.kernel_args.run_result, true) == 0);
    runner.finish();
}
// A failed DMA may already have written the flag. Neither outcome may
// leave a pending request in the next execution's result allocation.
static void check_cancel_reuse(bool transfer_error) {
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    assert(runner.ensure_device_run_result_region(id, prepared->kernel_args, requested_native_result()) == 0);
    auto *original = static_cast<NativeInvocationResultStorage *>(prepared->kernel_args.run_result->lease.device_ptr());
    DeviceRunnerBase::ActiveExecution active(std::move(prepared), LaunchProgress::Complete);
    if (transfer_error) fail_cancel_after_write = &original->peer_cancel_requested;
    assert(runner.request_peer_cancel(active) == (transfer_error ? -786 : 0));
    fail_cancel_after_write = nullptr;
    assert(original->peer_cancel_requested != 0);
    assert(runner.release_device_run_result(active.prepared->kernel_args.run_result, true) == 0);
    KernelArgsHelper next;
    assert(runner.ensure_device_run_result_region(NativeRunIdentity{1, 2, 0}, next, requested_native_result()) == 0);
    auto *successor = static_cast<NativeInvocationResultStorage *>(next.run_result->lease.device_ptr());
    assert(successor->peer_cancel_requested == 0);
    assert(runner.request_peer_cancel(active) == PTO_RUNTIME_ERR_INVALID_STATE);
    assert(successor->peer_cancel_requested == 0);
    assert(runner.release_device_run_result(next.run_result, true) == 0);
    runner.finish();
}

// Result backing is cold-initialized, never restored by a recorded Host DMA.
// Failed initialization must not make allocator bytes observable as a result.
static void check_result_publication(bool has_caller, int failure_step) {
    capture = false;
    next_stream = next_event = submits = syncs = copies = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    fail_at = failure_step;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    if (has_caller) prepared->caller_stream = caller;
    auto &slot = runner.slot_persistent_args(0);
    fail_result_initialization = true;
    assert(runner.ensure_device_run_result_region(id, prepared->kernel_args, requested_native_result()) == -785);
    assert(prepared->kernel_args.args.run_result_data_base == 0);
    const auto owner = prepared->kernel_args.run_result;
    assert(owner && !owner->lease.initialized());
    // The allocator's uninitialized bytes can even forge success for this call.
    DeviceRunResultRegion forged{};
    forged.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    std::memcpy(owner->lease.device_ptr(), &forged, sizeof(forged));
    const int failed_copies = copies;
    assert(runner.read_device_run_result(owner) == 0);
    assert(copies == failed_copies);
    assert(runner.device_run_result_read_status(owner) == RunRecordRead::NotAttempted);
    assert(runner.device_run_terminal(owner).state == DeviceRunTerminalState::Undecided);
    fail_result_initialization = false;
    assert(runner.ensure_device_run_result_region(id, prepared->kernel_args, requested_native_result()) == 0);
    assert(owner->lease.initialized());
    const auto *result =
        reinterpret_cast<const NativeInvocationResultStorage *>(prepared->kernel_args.args.run_result_data_base);
    const NativeInvocationResultStorage zero{};
    assert(std::memcmp(result, &zero, sizeof(zero)) == 0);
    assert(slot.staged_launch_metadata.size() == 0);
    assert(runner.read_device_run_result(owner) == 0);
    assert(runner.device_run_result_read_status(owner) == RunRecordRead::Ok);
    assert(runner.device_run_terminal(owner).state == DeviceRunTerminalState::Undecided);
    assert(prepare_test_packet(prepared->kernel_args, runtime, runner.allocator(), slot) == 0);
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(id));
    assert(syncs == 0);
    if (failure_step != 0) {
        assert(outcome.rc == -777 && outcome.progress == LaunchProgress::Partial);
        assert(owner->lease.initialized());
    } else {
        assert(outcome.rc == 0 && outcome.progress == LaunchProgress::Complete);
        assert(trace.front() == "publish");
        assert(stream_trace.front() == outcome.active->prepared->streams.aicpu);
    }
    if (outcome.active != nullptr) outcome.active->prepared->kernel_args.release_run_view();
    // Capacity reuse cannot overwrite an earlier call's unconsumed observation.
    assert(runner.prepare_run_storage(0, /*caller_owned=*/false) == 0);
    KernelArgsHelper next;
    assert(runner.ensure_device_run_result_region(NativeRunIdentity{1, 2, 0}, next, requested_native_result()) == 0);
    assert(next.args.run_result_data_base != reinterpret_cast<uint64_t>(result));
    assert(runner.release_device_run_result(next.run_result, true) == 0);
    assert(runner.release_device_run_result(owner, true) == 0);
    runner.finish();
}
static void check_timing_prepare_refusal() {
    next_stream = next_event = 0;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    const NativeRunIdentity id{1, 1, 0};
    DeviceRunnerBase::PreparedExecution prepared(id, runtime, CallConfig{}, 0);
    fail_allocation = allocation_attempts + 1;
    assert(runner.ensure_device_wall_buffer(0, prepared.kernel_args) == 0);
    assert(prepared.kernel_args.args.device_wall_data_base == 0);
    assert(runner.slot_persistent_args(0).staged_launch_metadata.size() == 0);
    fail_allocation = 0;
    prepared.resources_owned = true;
    assert(runner.ensure_device_wall_buffer(0, prepared.kernel_args) == 0);
    const size_t reset_bytes = runner.slot_persistent_args(0).staged_launch_metadata.size();
    assert((reset_bytes == 0) == (std::strcmp(get_platform(), "a5") == 0));
    assert(prepared.kernel_args.args.device_wall_data_base != 0 && !runner.timing_armed());
    runner.abandon_prepared_execution(prepared);
    assert(runner.slot_persistent_args(0).staged_launch_metadata.size() == 0);
    assert(!runner.timing_armed());
    prepared.resources_owned = true;
    assert(runner.ensure_device_wall_buffer(0, prepared.kernel_args) == 0);
    assert(runner.slot_persistent_args(0).staged_launch_metadata.size() == reset_bytes);
    runner.abandon_prepared_execution(prepared);
    runner.release_timing();
    runner.finish();
}
static void check_timing_publication(int fault) {
    fail_at = fault;
    capture = false;
    next_stream = next_event = submits = syncs = copies = 0;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    timing_source = nullptr;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    prepared->caller_stream = caller;
    auto &slot = runner.slot_persistent_args(0);
    uint64_t scheduler_target = 0, scheduler_source = 37;
    const HostMetadataRegion region{&scheduler_target, &scheduler_source, sizeof(scheduler_source)};
    assert(slot.staged_launch_metadata.prepare(&region, 1) == 0);
    assert(runner.ensure_device_wall_buffer(0, prepared->kernel_args) == 0);
    timing_target = reinterpret_cast<void *>(prepared->kernel_args.args.device_wall_data_base);
    assert(timing_target != nullptr);
    constexpr int threads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    constexpr size_t bytes = device_phase_buffer_bytes(threads);
    const bool reset_on_entry = std::strcmp(get_platform(), "a5") == 0;
    assert(slot.staged_launch_metadata.size() == sizeof(scheduler_source) + (reset_on_entry ? 0 : bytes));
    std::memset(timing_target, 0xa5, bytes);
    assert(copies == 0 && !runner.timing_armed());
    assert(prepare_test_packet(prepared->kernel_args, runtime, runner.allocator(), slot) == 0);
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(id));
    assert(syncs == 0);
    if (fault) {
        assert(outcome.rc == -777 && outcome.progress == LaunchProgress::Partial);
        assert(!runner.timing_armed());
        for (const auto &op : trace)
            assert(op != "core" && op != "cpu");
    } else {
        assert(outcome.rc == 0 && outcome.progress == LaunchProgress::Complete);
        assert(runner.timing_armed());
        assert(scheduler_target == scheduler_source);
        assert(trace[0] == "publish");
        assert(stream_trace[0] == outcome.active->prepared->streams.aicpu);
        outcome.active->prepared->kernel_args.release_run_view();
        assert(static_cast<unsigned char *>(timing_target)[0] == 0xa5);
        if (reset_on_entry) {
            assert(timing_source == nullptr);
            assert(std::count(trace.begin(), trace.end(), "publish") == 1);
            const uint32_t generation = runner.submission()->phase_generation;
            assert(generation != 0);
            // Simulate a failure before the AICPU gate, leaving valid but
            // stale records in the allocation. The tail must stay unread.
            reset_device_phase_buffer(timing_target, threads, generation - 1);
            device_phase_buffer_header(timing_target)->task_timing_tail_used = 1;
            device_phase_records(timing_target)[0] = {100, 200};
            const int before = copies;
            runner.read_device_wall_ns(0);
            assert(copies == before + 1 && runner.device_run_timing(0).run_wall_start_cycles == 0);
            reset_device_phase_buffer(timing_target, threads, generation);
            device_phase_records(timing_target)[0] = {300, 400};
            runner.read_device_wall_ns(0);
            assert(copies == before + 2 && runner.device_run_timing(0).run_wall_start_cycles == 300);
        } else {
            // The DMA reader outlives the per-run host snapshot.
            assert(trace[1] == "publish" && stream_trace[1] == outcome.active->prepared->streams.aicpu);
            assert(timing_source != nullptr && timing_bytes == bytes);
            std::memcpy(timing_target, timing_source, timing_bytes);
            DevicePhaseBufferStorage<threads> expected{};
            reset_device_phase_buffer(&expected, threads);
            assert(std::memcmp(timing_target, &expected, bytes) == 0);
        }
        KernelArgsHelper unread;
        assert(runner.ensure_device_wall_buffer(0, unread) == 0);
        assert(unread.args.device_wall_data_base == 0);
        assert(slot.staged_launch_metadata.size() == 0);
    }
    runner.consume_timing();
    runner.release_timing();
    timing_target = nullptr;
    runner.finish();
}
static void check_arena_growth(SimplerExecutionMode mode) {
    const size_t before = live_allocations.size();
    {
        DeviceRunner runner;
        assert(runner.execution_mode_latch().latch(mode) == 0);
        assert(runner.setup_static_arena(0, 4096, 2048, 1024) == 0);
        assert(runner.setup_static_arena(1, 4096, 2048, 1024) == 0);
        void *original[] = {
            runner.acquire_pooled_gm_heap(0), runner.acquire_pooled_gm_sm(0), runner.acquire_pooled_runtime_arena(0)
        };
        void *other_bank[] = {
            runner.acquire_pooled_gm_heap(1), runner.acquire_pooled_gm_sm(1), runner.acquire_pooled_runtime_arena(1)
        };
        for (void *base : original)
            std::memset(base, 0xa5, 1024);
        for (void *base : other_bank)
            std::memset(base, 0x5a, 1024);
        const size_t committed = live_allocations.size();
        for (int failure = 1; failure <= 3; ++failure) {
            fail_allocation = allocation_attempts + failure;
            assert(runner.setup_static_arena(0, 8192, 4096, 2048) != 0);
            assert(allocation_attempts == fail_allocation);
            fail_allocation = 0;
            assert(live_allocations.size() == committed);
            assert(runner.acquire_pooled_gm_heap(0) == original[0]);
            assert(runner.acquire_pooled_gm_sm(0) == original[1]);
            assert(runner.acquire_pooled_runtime_arena(0) == original[2]);
            for (void *base : original)
                for (size_t i = 0; i < 1024; ++i)
                    assert(static_cast<unsigned char *>(base)[i] == 0xa5);
            const int attempts = allocation_attempts;
            assert(runner.setup_static_arena(0, 4096, 2048, 1024) == 0);
            assert(allocation_attempts == attempts);
        }
        assert(runner.setup_static_arena(0, 8192, 4096, 2048) == 0);
        void *grown[] = {
            runner.acquire_pooled_gm_heap(0), runner.acquire_pooled_gm_sm(0), runner.acquire_pooled_runtime_arena(0)
        };
        for (size_t i = 0; i < 3; ++i)
            assert(grown[i] != original[i]);
        const int attempts = allocation_attempts;
        assert(runner.setup_static_arena(0, 4096, 2048, 1024) == 0);
        assert(allocation_attempts == attempts);
        assert(runner.acquire_pooled_gm_heap(0) == grown[0]);
        assert(runner.acquire_pooled_gm_sm(0) == grown[1]);
        assert(runner.acquire_pooled_runtime_arena(0) == grown[2]);
        assert(runner.acquire_pooled_gm_heap(1) == other_bank[0]);
        assert(runner.acquire_pooled_gm_sm(1) == other_bank[1]);
        assert(runner.acquire_pooled_runtime_arena(1) == other_bank[2]);
        for (void *base : other_bank)
            for (size_t i = 0; i < 1024; ++i)
                assert(static_cast<unsigned char *>(base)[i] == 0x5a);
    }
    assert(live_allocations.size() == before);
}
struct ChipTaskArgs;
struct OrchContext;

static uint8_t *host_effect_target;
static int host_effect_calls;
class FatalCollectorProbeRunner : public CpuTransportRunner {
public:
    bool capture_collectors_idle() const {
        return !pmu_collector_.is_initialized() && !chip_swimlane_collector_.is_initialized();
    }
    void initialize_for_registration() {
        initialize(true);
        aicpu_runtime_registered_ = true;
        aicpu_initialized_ = true;
    }
    void install_submission_binary_stub() {
        aicore_bin_handle_ = &tokens[59];
        chip_callable_buffers_[1].refcount = 2;
    }
    void add_unrelated_callable() { callables_.emplace(2, CallableState{}); }
    void *idle_result_address() const { return idle_result_device_ptr(); }
    void *shared_state_address() const { return submission_storage_[0]->args.shared_state; }
    int finish_common() { return finalize_common(); }
    void start_scope_readers() { scope_stats_collector_.start({}); }
    bool scope_readers_started() const { return scope_stats_collector_.collector_threads_started(); }
    void initialize(bool borrowed) {
        if (borrowed) initialize_borrowed_context(*this);
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        max_block_dim_ = block_dim_ = 1;
        if (!borrowed) {
            assert(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) == 0);
            // Program owns its bootstrap streams.
            assert(create_program_stream(&stream_aicpu_) == 0);
            assert(create_program_stream(&stream_aicore_) == 0);
        }
        assert(install_staged_workspace() == 0);
        assert(set_run_resource_grant(2));
        enable_automatic_admission();
        struct EntryPoints {
            void (*entry)(const ChipTaskArgs &);
            void (*bind)(OrchContext *);
            void (*finish)();
        };
        static EntryPoints empty_orchestration{[](const ChipTaskArgs &) {}, [](OrchContext *) {}, []() {}};
        CallableState callable;
        callable.hash = callable.chip_buffer_hash = 1;
        callable.residency_generation = 1;
        callable.signature = {ArgDirection::INOUT};
        if (std::strcmp(SIMPLER_RUNTIME_NAME, "host_build_graph") == 0) {
            callable.host_orch_func_ptr = &empty_orchestration;
        }
        callables_[1] = std::move(callable);
        chip_callable_buffers_[1] = ChipCallableBuffer{};
    }
    void install_host_effect(ArgDirection direction) {
        struct EntryPoints {
            void (*entry)(const ChipTaskArgs &);
            void (*bind)(OrchContext *);
            void (*finish)();
        };
        static EntryPoints effect{
            [](const ChipTaskArgs &) {
                ++host_effect_calls;
                ++*host_effect_target;
            },
            [](OrchContext *) {}, []() {}
        };
        callables_[1].signature = {direction};
        callables_[1].host_orch_func_ptr = &effect;
    }
    void initialize_scope_stats() {
        assert(
            scope_stats_collector_.init(
                1,
                [this](size_t bytes) {
                    return mem_alloc_.alloc(bytes);
                },
                nullptr,
                [this](void *ptr) {
                    return mem_alloc_.free(ptr);
                },
                device_id_
            ) == 0
        );
        assert(scope_stats_collector_.get_scope_stats_shm_device_ptr() != nullptr);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        *out = std::make_unique<PreparedExecution>(identity, runtime, config, slot);
        (*out)->resources_owned = true;
        if ((*out)->dfx.chip_swimlane_enabled()) (*out)->num_aicore = runtime.get_worker_count();
        int rc = ensure_device_run_result_region(identity, (*out)->kernel_args, (*out)->dfx);
        if (rc == 0) rc = init_runtime_args_with_metadata(runtime, (*out)->kernel_args, slot_persistent_args(slot));
        (*out)->scheduler_runtime_mode = last_scheduler_runtime_mode();
        return rc;
    }
};

static void check_capture_host_effect_refusal() {
    if (std::strcmp(SIMPLER_RUNTIME_NAME, "host_build_graph") != 0) return;
    capture = false;
    fail_at = sync_error = 0;
    owned_close_active = false;
    next_stream = next_event = submits = syncs = copies = 0;
    const auto initial_allocations = live_allocations;
    FatalCollectorProbeRunner runner;
    runner.initialize(true);
    uint8_t value = 41;
    host_effect_target = &value;
    host_effect_calls = 0;
    ChipStorageTaskArgs args;
    const uint32_t shape[]{1};
    args.add_tensor(make_tensor_external(&value, shape, 1, DataType::UINT8, AddressSpace::HOST, TensorTransfer::NONE));
    void *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage != nullptr);
    std::memset(storage, 0, get_runtime_size());
    CallConfig config;
    NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    for (auto direction : {ArgDirection::OUT, ArgDirection::INOUT}) {
        runner.install_host_effect(direction);
        args.tensor(0).tag = direction == ArgDirection::OUT ? TensorArgType::OUTPUT_EXISTING : TensorArgType::INOUT;
        const auto before = std::make_tuple(submits, syncs, copies, allocation_attempts);
        assert(
            simpler_prepare_caller_run(&runner, storage, 1, &args, &config, &descriptor) == PTO_RUNTIME_ERR_UNSUPPORTED
        );
        assert(value == 41 && host_effect_calls == 0);
        assert(before == std::make_tuple(submits, syncs, copies, allocation_attempts));
        assert(!runner.native_runs_outstanding());
        uint64_t magic = 1;
        std::memcpy(&magic, storage, sizeof(magic));
        assert(magic == 0);
    }
    assert(simpler_prepare_run(&runner, storage, 1, &args, &config, &descriptor) == 0);
    assert(value == 42 && host_effect_calls == 1);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(storage);
    const auto original_caller = state->prepared_execution->caller_stream;
    capture = true;
    assert(simpler_submit_run_on_stream(&runner, storage, caller) == PTO_RUNTIME_ERR_INVALID_STATE);
    assert(state->phase.load() == NativeRunPhase::Prepared && !state->runner_claimed);
    assert(state->prepared_execution->caller_stream == original_caller);
    assert(value == 42 && host_effect_calls == 1);
    capture = false;
    assert(simpler_launch_run_on_stream(&runner, storage, caller, nullptr) == 0);
    assert(simpler_finalize_run(&runner, storage) == 0);
    assert(value == 42 && host_effect_calls == 1);
    assert(finalize_device(&runner) == 0);
    std::free(storage);
    assert(live_allocations == initial_allocations);
    host_effect_target = nullptr;
    std::fprintf(stderr, "Host effects: capture refused before writes; eager unchanged\n");
}

static void check_standalone_collector_close(const std::string &scenario) {
    owned_close_active = true;
    completion_events_ready = false;
    fail_force_reset = scenario == "reset-failure";
    fail_reset_probe = scenario == "probe-failure";
    const bool live_borrowed_readers = scenario == "held-borrowed";
    const bool borrowed = scenario == "borrowed" || scenario == "held-borrowed" || scenario == "unproven-borrowed";
    const bool confirmed = !borrowed && !fail_force_reset && !fail_reset_probe;
    const bool retry_acl_close = scenario == "acl-finalize-retry";
    acl_init_refs = 0;
    fail_acl_finalize_once = retry_acl_close;
    acl_deinit_calls = 0;
    fail_at = force_resets = stale_resource_calls = 0;
    sync_error = 0;
    next_stream = next_event = submits = syncs = copies = 0;
    reset_allocations.clear();
    reset_streams.clear();
    reset_events.clear();
    auto *runner = new FatalCollectorProbeRunner;
    runner->initialize(borrowed);
    if (retry_acl_close) assert(runner->ensure_acl_ready(0) == 0);
    runner->initialize_scope_stats();
    void *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage != nullptr);
    std::memset(storage, 0, get_runtime_size());
    auto &output = *new std::vector<uint8_t>(16, 0x71);
    const uint32_t shape[]{16};
    ChipTensor tensor;
    tensor.init_external(
        output.data(), output.size(), shape, 1, DataType::UINT8, borrowed ? AddressSpace::DEVICE : AddressSpace::HOST
    );
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    CallConfig config;
    const NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    assert(simpler_prepare_run(runner, storage, 1, &args, &config, &descriptor) == 0);
    // Inject the close failure after private worker initialization completes.
    sync_error = -739;
    std::weak_ptr<const PreparedRunResources> prepared_lifetime =
        static_cast<NativeRunContext<DeviceRunnerBase> *>(storage)->prepared_execution->prepared_use->resources();
    if (scenario.rfind("unused", 0) == 0) {
        sync_error = 0;
        assert(simpler_finalize_run(runner, storage) == 0);
        assert(prepared_lifetime.expired());
        assert(!runner->prepared_storage_in_use());
        if (scenario == "unused-release-retry") {
            const int resets_before = normal_reset_calls;
            void *failed_address = runner->idle_result_address();
            failed_free = failed_address;
            assert(finalize_device(runner) != 0);
            assert(normal_reset_calls == resets_before && runner->device_id() == 0);
            assert(live_allocations.count(failed_address) == 1);
        }
        if (scenario == "unused-sticky-close") {
            destroy_stream_error = 507899;
            assert(finalize_device(runner) == 507899);
            assert(runner->device_id() == -1 && force_resets == 1);
            assert(stale_resource_calls == 0);
            // The reset invalidates device backing; these allocations are CPU substitutes.
            for (const auto &allocation : live_allocations)
                std::free(allocation.first);
            live_allocations.clear();
            reset_allocations.clear();
            reset_streams.clear();
            reset_events.clear();
            destroy_stream_error = 0;
        }
        assert(finalize_device(runner) == 0);
        delete runner;
        delete &output;
        std::free(storage);
        assert(live_allocations.empty() && force_resets == (scenario == "unused-sticky-close" ? 1 : 0));
        owned_close_active = false;
        std::fprintf(stderr, "standalone collector unused: preparation retired without submission\n");
        return;
    }
    if (live_borrowed_readers) {
        assert(runner->prepared_storage_in_use());
        runner->start_scope_readers();
        assert(runner->scope_readers_started());
        const auto allocations = live_allocations;
        assert(runner->finalize() == PTO_RUNTIME_ERR_INVALID_STATE);
        assert(runner->scope_readers_started());
        assert(force_resets == 0 && allocations == live_allocations);
    }
    assert(
        (borrowed ? simpler_launch_run_on_stream(runner, storage, caller, nullptr) :
                    simpler_launch_run(runner, storage)) == 0
    );
    const int original_error = simpler_wait_run(runner, storage);
    assert(original_error == -739);
    // #2829 keeps unknown execution, original IO and observation alive. A
    // failed stream observer must not start copyback/binding destruction.
    const int copybacks_before_finalize = copyback_calls;
    assert(simpler_finalize_run(runner, storage) == original_error);
    assert(simpler_finalize_run(runner, storage) == original_error);
    assert(copyback_calls == copybacks_before_finalize);
    assert(runner->native_runs_outstanding() && !prepared_lifetime.expired());
    assert(runner->prepared_storage_in_use());
    const uint64_t before = runner->device_health().generation();
    const auto allocations_before_close = live_allocations;
    int rc = finalize_device(runner);
    if (live_borrowed_readers) {
        assert(rc != 0);
        assert(runner->scope_readers_started());
        assert(force_resets == 0 && runner->device_health().generation() == before);
        assert(live_allocations == allocations_before_close && runner->prepared_storage_in_use());
        // Borrowed unknown-use close retains the live collector; its reads
        // may continue, but close must not submit, synchronize or reset.
        const auto operations = std::make_tuple(submits, syncs, stale_resource_calls);
        assert(finalize_device(runner) == rc);
        assert(operations == std::make_tuple(submits, syncs, stale_resource_calls));
        assert(force_resets == 0 && live_allocations == allocations_before_close);
        assert(runner->prepared_storage_in_use() && runner->scope_readers_started());
        std::fprintf(stderr, "standalone collector held-borrowed: readers retained\n");
    }
    if (!confirmed) assert(live_allocations == allocations_before_close);
    if (retry_acl_close) {
        assert(rc == -982 && runner->device_id() == 0);
        assert(simpler_execution_environment_releasable_ctx(runner) == 0);
        assert(runner->ensure_acl_ready(0) == PTO_RUNTIME_ERR_INVALID_STATE);
        assert(runner->attach_current_thread(0) == PTO_RUNTIME_ERR_INVALID_STATE);
        assert(runner->device_health().generation() != before);
        assert(force_resets == 1 && acl_deinit_calls == 1 && acl_init_refs != 0);
        const uint64_t reset_generation = runner->device_health().generation();
        const auto operations = std::make_tuple(submits, syncs, copies, stale_resource_calls);
        rc = finalize_device(runner);
        assert(rc == 0 && force_resets == 1 && acl_deinit_calls == 2 && acl_init_refs == 0);
        assert(runner->device_health().generation() == reset_generation);
        assert(operations == std::make_tuple(submits, syncs, copies, stale_resource_calls));
        std::fprintf(
            stderr, "standalone collector acl-finalize-retry: confirmed reset reused; original error=%d\n",
            original_error
        );
    }
    assert((rc == 0) == confirmed);
    assert((runner->device_health().generation() != before) == confirmed);
    assert(stale_resource_calls == 0);
    assert(output == std::vector<uint8_t>(output.size(), 0x71));
    if (borrowed) {
        assert(!prepared_lifetime.expired());
        assert(runner->prepared_storage_in_use());
        assert(force_resets == 0 && runner->device_id() == 0);
        assert(!live_allocations.empty());
        // The borrowed device has no reset proof; its context and backing stay pinned.
        std::fprintf(stderr, "standalone collector borrowed: context retained, no reset\n");
        return;
    }
    assert(force_resets != 0);
    if (!confirmed) {
        assert(runner->device_id() == 0);
        std::fprintf(stderr, "standalone collector %s: unconfirmed context retained\n", scenario.c_str());
        const int failed_reset_count = force_resets;
        const auto before_retry = std::make_tuple(submits, syncs, copies, stale_resource_calls);
        fail_force_reset = fail_reset_probe = false;
        assert(finalize_device(runner) == 0);
        assert(force_resets == failed_reset_count + 1);
        assert(runner->device_health().generation() != before);
        assert(stale_resource_calls == 0);
        assert(before_retry == std::make_tuple(submits, syncs, copies, stale_resource_calls));
        assert(output == std::vector<uint8_t>(output.size(), 0x71));
        std::fprintf(
            stderr, "standalone collector %s: same-runner retry confirmed; original error=%d\n", scenario.c_str(),
            original_error
        );
    }
    assert(runner->ensure_acl_ready(0) == PTO_RUNTIME_ERR_INVALID_STATE);
    assert(runner->device_id() == -1);
    assert(simpler_execution_environment_releasable_ctx(runner) == 1);
    // Only this CPU fixture destroys the old host carrier after confirmed
    // provider reset; no old-generation RTS operation is issued.
    static_cast<NativeRunContext<DeviceRunnerBase> *>(storage)->~NativeRunContext();
    assert(prepared_lifetime.expired());
    delete &output;
    delete runner;
    assert(stale_resource_calls == 0);
    std::free(storage);
    for (const auto &allocation : live_allocations)
        std::free(allocation.first);
    live_allocations.clear();
    reset_allocations.clear();
    reset_streams.clear();
    reset_events.clear();
    completion_events_ready = true;
    sync_error = 0;
    owned_close_active = false;
    std::fprintf(stderr, "standalone collector confirmed: actual reset/probes/delete, no stale RTS\n");
}

// Hold the actual prepared product after its original execution owner exits.
// Same-size and growing metadata must both receive fresh backing, even when
// the old slot is available again. No simulated kernel needs to run here.
static void check_retained_submission_storage(bool grow) {
    next_stream = next_event = submits = syncs = copies = 0;
    const auto allocations_before = live_allocations;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    assert(runner.prepare_run_storage(0, /*caller_owned=*/true) == 0);
    auto old = runner.submission();
    assert(old->fence->prepare_resources() == 0);
    assert(old->caller_order->prepare_resources() == 0);
    assert(runner.ensure_device_run_result_region(id, prepared->kernel_args, requested_native_result()) == 0);
    assert(runner.ensure_device_wall_buffer(0, prepared->kernel_args) == 0);
    assert(prepare_test_packet(prepared->kernel_args, runtime, runner.allocator(), old->args) == 0);
    std::memset(old->args.runtime_upload_source, 0x5a, old->args.runtime_upload_bytes);
    assert(runner.retain_prepared_run_resources(*prepared, 0) == 0);
    auto use = prepared->prepared_use;
    auto retained = use->resources();
    const auto result = prepared->kernel_args.run_result;
    prepared.reset();
    for (auto fact :
         {WorkspaceManager::RunFact::NoDeviceSubmission, WorkspaceManager::RunFact::BindingsReleased,
          WorkspaceManager::RunFact::ContextDestroyed})
        runner.note_prepared_run_fact(use, fact);
    use.reset();
    void *old_source = old->args.runtime_upload_source;
    void *old_device = old->args.shared_state;
    void *old_result = result->lease.device_ptr();
    const auto old_source_bytes = old->args.runtime_upload_bytes;
    std::weak_ptr<PreparedSubmissionStorage> old_weak = old;
    old.reset();
    assert(runner.prepare_run_storage(0, /*caller_owned=*/true) == 0);
    auto current = runner.submission();
    assert(current != old_weak.lock());
    KernelArgsHelper next_args;
    std::vector<std::byte> metadata(grow ? old_source_bytes * 2 : 0);
    if (grow) {
        HostMetadataRegion region{old_result, metadata.data(), metadata.size()};
        assert(current->args.staged_launch_metadata.prepare(&region, 1) == 0);
    }
    assert(
        runner.ensure_device_run_result_region(NativeRunIdentity{1, 2, 0}, next_args, requested_native_result()) == 0
    );
    assert(prepare_test_packet(next_args, runtime, runner.allocator(), current->args) == 0);
    assert(current->args.runtime_upload_source != old_source);
    assert(current->args.shared_state != old_device);
    assert(next_args.args.run_result_data_base != reinterpret_cast<uint64_t>(old_result));
    for (size_t i = 0; i < old_source_bytes; ++i)
        assert(static_cast<unsigned char *>(old_source)[i] == 0x5a);
    assert(runner.reclaim_workspace_obsolete() == 0);
    assert(!old_weak.expired() && live_allocations.count(old_device) == 1);
    assert(runner.prepared_storage_in_use());
    assert(runner.finish_common() == PTO_RUNTIME_ERR_INVALID_STATE);
    current.reset();
    retained.reset();
    // Observation retains its backing independently of the external resource lease.
    assert(runner.release_device_run_result(result, true) == 0);
    assert(runner.release_device_run_result(next_args.run_result, true) == 0);
    // A failed event destroy must not free any of its argument backing.
    failed_destroy_event = &tokens[16 + next_event - 1];
    assert(runner.reclaim_workspace_obsolete() == -778);
    assert(!old_weak.expired() && live_allocations.count(old_device) == 1);
    // The failed host free remains addressable until a later retry.
    failed_host_free = old_source;
    assert(runner.reclaim_workspace_obsolete() != 0);
    // The failed host free retains the storage and its source for the retry;
    // the device argument block is released before the host source is attempted.
    assert(!old_weak.expired());
    assert(old_weak.lock()->args.runtime_upload_source == old_source);
    assert(runner.reclaim_workspace_obsolete() == 0);
    assert(old_weak.expired() && live_allocations.count(old_device) == 0);
    // Both generations initialize their private worker reports before first use.
    assert(submits == 0 && copies == 2 && syncs == 2);
    auto private_stream = runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu);
    assert(observed_streams.end()[-2] == private_stream && observed_streams.back() == private_stream);
    next_args.release_run_view();
    assert(runner.finish_common() == 0);
    assert(live_allocations == allocations_before);
}

static void check_retained_temporary_storage(bool grow) {
    next_stream = next_event = submits = syncs = copies = 0;
    const auto allocations_before = live_allocations;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    runtime.dev = {};
    runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&runtime.host_shared_state_);
    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    void *old = nullptr;
    size_t capacity = 0;
    assert(runner.acquire_retained_temp(0, 128, &old, &capacity) == 0);
    std::memset(old, 0x5a, 128);
    assert(runner.retain_prepared_run_resources(*prepared, 0) == 0);
    auto use = prepared->prepared_use;
    auto retained = use->resources();
    prepared.reset();
    auto stale = std::make_shared<PreparedRunUse>(retained);
    for (auto fact :
         {WorkspaceManager::RunFact::NoDeviceSubmission, WorkspaceManager::RunFact::BindingsReleased,
          WorkspaceManager::RunFact::ContextDestroyed})
        runner.note_prepared_run_fact(stale, fact);
    stale.reset();
    assert(runner.pending_prepared_uses() == 1);
    for (auto fact :
         {WorkspaceManager::RunFact::NoDeviceSubmission, WorkspaceManager::RunFact::BindingsReleased,
          WorkspaceManager::RunFact::ContextDestroyed})
        runner.note_prepared_run_fact(use, fact);
    use.reset();
    assert(runner.pending_prepared_uses() == 0);
    void *next = nullptr;
    assert(runner.acquire_retained_temp(0, grow ? 4096 : 128, &next, &capacity) == 0);
    assert(next != old);
    std::memset(next, 0x71, capacity);
    for (size_t i = 0; i < 128; ++i)
        assert(static_cast<unsigned char *>(old)[i] == 0x5a);
    assert(runner.reclaim_workspace_obsolete() == 0 && live_allocations.count(old) == 1);
    retained.reset();
    failed_free = old;
    assert(runner.reclaim_workspace_obsolete() != 0 && live_allocations.count(old) == 1);
    assert(runner.reclaim_workspace_obsolete() == 0 && live_allocations.count(old) == 0);
    assert(runner.finish_common() == 0);
    assert(live_allocations == allocations_before);
    assert(submits == 0 && syncs == 0 && copies == 0);
}

static int check_capture_submission(bool borrowed, int fault) {
    owned_close_active = !borrowed;
    next_stream = next_event = submits = syncs = copies = 0;
    private_upload_streams.clear();
    fail_at = sync_error = 0;
    capture = false;
    const auto allocations_before = live_allocations;
    FatalCollectorProbeRunner runner;
    runner.initialize(borrowed);
    runner.install_submission_binary_stub();
    void *storage = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
    assert(storage != nullptr);
    std::memset(storage, 0, get_runtime_size());
    std::vector<uint8_t> output(16, 0x71);
    uint32_t shape[]{16};
    ChipTensor tensor;
    tensor.init_external(
        output.data(), output.size(), shape, 1, DataType::UINT8, borrowed ? AddressSpace::DEVICE : AddressSpace::HOST
    );
    tensor.tag = TensorArgType::INOUT;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    CallConfig config;
    NativeRunDescriptor descriptor{0, 0, 1, 1, 1};
    const auto prepare = borrowed ? simpler_prepare_caller_run : simpler_prepare_run;
    const bool a6 = std::strcmp(get_platform(), "a6") == 0;
    uint8_t effects = 0;
    if (a6) {
        runner.install_host_effect(ArgDirection::INOUT);
        host_effect_target = &effects;
        host_effect_calls = 0;
        const auto expect_refusal = [&](const CallConfig &unsupported, int error = PTO_RUNTIME_ERR_UNSUPPORTED) {
            assert(prepare(&runner, storage, 1, &args, &unsupported, &descriptor) == error);
            assert(host_effect_calls == 0 && effects == 0);
            assert(runner.capture_collectors_idle());
            assert(private_upload_streams.empty());
            assert(consume_released_preparation(storage, get_runtime_size(), &runner));
            ++descriptor.run_id;
            ++descriptor.dispatch_id;
            assert(!std::filesystem::exists(unsupported.output_prefix));
        };
        CallConfig diagnostics = config;
        std::snprintf(diagnostics.output_prefix, sizeof(diagnostics.output_prefix), "unsupported_capture");
        for (auto flag : {&CallConfig::enable_pmu, &CallConfig::enable_core_swimlane}) {
            CallConfig unsupported = diagnostics;
            unsupported.*flag = 1;
            expect_refusal(unsupported);
        }
        CallConfig missing_prefix = config;
        missing_prefix.enable_chip_swimlane = 2;
        expect_refusal(missing_prefix, PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        for (int level : {-1, 5}) {
            CallConfig invalid = diagnostics;
            invalid.enable_chip_swimlane = level;
            expect_refusal(invalid, PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        }
        if (borrowed) {
            CallConfig profiled = diagnostics;
            profiled.enable_scope_stats = 1;
            expect_refusal(profiled);
            profiled.enable_chip_swimlane = 2;
            expect_refusal(profiled);
            profiled.enable_scope_stats = 0;
            if (SIMPLER_DFX) {
                std::snprintf(profiled.output_prefix, sizeof(profiled.output_prefix), "caller_chip_capture");
                config = profiled;
            } else {
                expect_refusal(profiled);
            }
        } else {
            CallConfig profiled = config;
            profiled.enable_chip_swimlane = 2;
            std::snprintf(profiled.output_prefix, sizeof(profiled.output_prefix), "chip_capture");
            assert(prepare(&runner, storage, 1, &args, &profiled, &descriptor) == 0);
            assert(host_effect_calls == 1 && effects == 1);
            const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(storage);
            assert(state->prepared_execution->dfx.chip_swimlane_level == ChipSwimlaneLevel::SCHEDULE_TIMING);
            assert(simpler_finalize_run(&runner, storage) == 0);
            ++descriptor.run_id;
            ++descriptor.dispatch_id;
        }
    }
    if (!borrowed) {
        const auto before = std::make_tuple(submits, syncs, copies, allocation_attempts);
        assert(
            simpler_prepare_caller_run(&runner, storage, 1, &args, &config, &descriptor) == PTO_RUNTIME_ERR_UNSUPPORTED
        );
        assert(before == std::make_tuple(submits, syncs, copies, allocation_attempts));
    }
    const auto prior_exchanges = capture_mode_exchanges;
    assert(prepare(&runner, storage, 1, &args, &config, &descriptor) == 0);
    if (a6) {
        const int expected_calls = borrowed ? 1 : 2;
        assert(host_effect_calls == expected_calls && effects == expected_calls);
    }
    std::vector<void *> expected_uploads;
    const bool snapshot =
        PLATFORM_SUPPORTS_HBG_DEVICE_SNAPSHOT && std::strcmp(SIMPLER_RUNTIME_NAME, "host_build_graph") == 0;
    if (borrowed && snapshot)
        expected_uploads.push_back(runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu));
    assert(private_upload_streams == expected_uploads);
    assert(capture_mode_exchanges == prior_exchanges);
    assert(capture_mode == ACL_MODEL_RI_CAPTURE_MODE_GLOBAL);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(storage);
    if (!borrowed) {
        const auto before = std::make_tuple(submits, syncs, copies, allocation_attempts);
        const auto original_caller = state->prepared_execution->caller_stream;
        capture = true;
        assert(simpler_launch_run_on_stream(&runner, storage, caller, nullptr) == PTO_RUNTIME_ERR_UNSUPPORTED);
        assert(before == std::make_tuple(submits, syncs, copies, allocation_attempts));
        assert(state->phase.load() == NativeRunPhase::Prepared);
        assert(!state->runner_claimed);
        assert(state->prepared_execution->caller_stream == original_caller);
        capture = false;
        publish_success = true;
        assert(simpler_launch_run(&runner, storage) == 0);
        assert(!publish_success);
        assert(simpler_finalize_run(&runner, storage) == 0);
        assert(finalize_device(&runner) == 0);
        if (a6) host_effect_target = nullptr;
        std::free(storage);
        assert(live_allocations == allocations_before);
        owned_close_active = false;
        return 0;
    }

    capture_kernel_packet = borrowed && runtime_launch_entry_args_plan(*state->runtime).supported;
    const bool rts_args = state->prepared_execution->kernel_args.uses_rts_runtime_args();
    const auto retained =
        std::weak_ptr<const PreparedRunResources>(state->prepared_execution->prepared_use->resources());
    const int sync_count = syncs;
    int copyback_count = copyback_calls;
    const int resets = force_resets + normal_reset_calls;
    capture = true;
    trace.clear();
    stream_trace.clear();
    event_trace.clear();
    submits = 0;
    fail_at = fault;
    const int rc = simpler_submit_run_on_stream(&runner, storage, caller);
    assert(rc == (fault == 0 ? 0 : -777));
    assert(private_upload_streams == expected_uploads);
    assert(syncs == sync_count && force_resets + normal_reset_calls == resets);
    const int recorded_submits = submits;
    if (fault == 0) {
        const auto first_order = std::find_if(trace.begin(), trace.end(), [](const auto &entry) {
            return entry != "publish";
        });
        // Launch-owned controls need no descriptor DMA, but independent
        // metadata may still publish before the caller's fork/join sequence.
        assert(rts_args || first_order != trace.begin());
        assert(
            (std::vector<std::string>(first_order, trace.end()) ==
             std::vector<std::string>{"record", "wait", "core", "record", "cpu", "wait", "record", "record"})
        );
        if (std::strcmp(get_platform(), "a5") == 0)
            assert(state->active_execution->prepared->device_progress.state() == RunProgressState::Idle);
        assert(simpler_poll_run(&runner, storage) == SIMPLER_NATIVE_RUN_POLL_ERROR);
        assert(simpler_wait_run(&runner, storage) == PTO_RUNTIME_ERR_UNSUPPORTED);
    } else {
        assert(submits == fault);
    }
    assert(!retained.expired());
    assert(simpler_unregister_callable(&runner, 1) == PTO_RUNTIME_ERR_INVALID_STATE);
    capture = false;
    fail_at = 0;
    if (fault == 0) {
        // Replayable backing survives slot reuse and failed finalization.
        void *next = std::aligned_alloc(get_runtime_alignment(), get_runtime_size());
        assert(next != nullptr);
        std::memset(next, 0, get_runtime_size());
        ++descriptor.dispatch_id;
        assert(simpler_prepare_run(&runner, next, 1, &args, &config, &descriptor) == 0);
        assert(copyback_calls == copyback_count);
        assert(simpler_finalize_run(&runner, next) == 0);
        copyback_count = copyback_calls;
        std::free(next);
        sync_error_stream = caller;
        for (const int error : {507046, 507011, 507018}) {
            sync_error = error;
            assert(simpler_finalize_run(&runner, storage) == error);
            assert(!retained.expired());
            assert(simpler_unregister_callable(&runner, 1) == PTO_RUNTIME_ERR_INVALID_STATE);
        }
        sync_error = 0;
        sync_error_stream = nullptr;
    }
    assert(simpler_finalize_run(&runner, storage) == rc);
    if (config.enable_chip_swimlane) assert(simpler_flush_diagnostics_ctx(&runner, 5000, nullptr, 0) == 0);
    assert(retained.expired());
    assert(copyback_calls == copyback_count);
    std::fprintf(stderr, "caller-owned run: last-use finalization and retry passed\n");
    assert(simpler_unregister_callable(&runner, 1) == 0);
    assert((config.enable_chip_swimlane ? finalize_device(&runner) : runner.finish_common()) == 0);
    std::free(storage);
    assert(live_allocations == allocations_before);
    owned_close_active = false;
    capture_kernel_packet = false;
    if (a6) host_effect_target = nullptr;
    return recorded_submits;
}

static void check_submission_resource_binding() {
    next_stream = next_event = 0;
    ProbeRunner runner;
    runner.initialize();
    Runtime runtime;
    const NativeRunIdentity id{1, 1, 0};
    DeviceRunnerBase::PreparedExecution prepared(id, runtime, CallConfig{}, 0);
    const auto before = std::make_tuple(allocation_attempts, next_event, next_stream, submits);
    current_rts_context = &tokens[62];
    assert(runner.prepare_submission_resources(prepared) == PTO_RUNTIME_ERR_INVALID_STATE);
    assert(before == std::make_tuple(allocation_attempts, next_event, next_stream, submits));
    current_rts_context = &tokens[61];
    // A borrowed context does not make Simpler's missing binary registration optional.
    assert(runner.prepare_submission_resources(prepared) != 0);
    assert(before == std::make_tuple(allocation_attempts, next_event, next_stream, submits));
}

static void check_a6_registration(const char *path, bool compatible) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<uint8_t> binary{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    assert(!binary.empty());
    const auto image = make_chip_callable(nullptr, 0, "probe", binary.data(), binary.size(), nullptr, nullptr, 0, "");
    FatalCollectorProbeRunner runner;
    runner.initialize_for_registration();
    const auto rc = simpler_register_callable(&runner, 2, image.data());
    assert(rc == (compatible ? 0 : PTO_RUNTIME_ERR_INTERNAL));
    assert(runner.has_callable(2) == compatible);
    if (compatible) {
        assert(!std::filesystem::exists("unloaded"));
        assert(simpler_unregister_callable(&runner, 2) == 0);
    }
    assert(std::filesystem::exists("unloaded"));
    assert(finalize_device(&runner) == 0);
}

int main(int argc, char **argv) {
    if (argc == 3 && std::strcmp(argv[1], "--a6-pmu-event") == 0) {
        assert(std::strcmp(get_platform(), "a6") == 0);
        auto &logger = HostLogger::get_instance();
        logger.set_level(simpler::log::LogLevel::WARN);
        assert(static_cast<int>(resolve_pmu_event_type(4)) == std::atoi(argv[2]));
        assert(logger.flush());
        return 0;
    }
    if (argc == 4 && std::strcmp(argv[1], "--a6-orch-abi") == 0) {
        assert(std::strcmp(get_platform(), "a6") == 0);
        check_a6_registration(argv[2], std::strcmp(argv[3], "match") == 0);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--a6-caller-diagnostics") == 0) {
        assert(std::strcmp(get_platform(), "a6") == 0);
        check_capture_submission(true, 0);
        check_capture_submission(false, 0);
        return 0;
    }
    if (argc == 4 && std::strcmp(argv[1], "--observer") == 0) {
        if (std::strcmp(argv[2], "clock-export") == 0) {
            check_clock_export(
                static_cast<uint32_t>(std::stoul(argv[3])),
                std::filesystem::absolute(argv[0]).parent_path() / ("clock-export-" + std::string(argv[3]))
            );
            return 0;
        }
        check_observation(argv[2], static_cast<uint32_t>(std::stoul(argv[3])));
        return 0;
    }
    if (argc == 2) {
        const std::string scenario = argv[1];
        if (scenario.rfind("held-", 0) == 0 || scenario.rfind("unused", 0) == 0)
            check_standalone_collector_close(scenario);
        else check_owned_unknown_close(scenario);
        return 0;
    }
    check_owned_unknown_close("confirmed-dfx");
    for (bool borrowed : {false, true}) {
        const int steps = check_capture_submission(borrowed, 0);
        for (int fault = 1; fault <= steps; ++fault)
            check_capture_submission(borrowed, fault);
    }
    check_standalone_collector_close("confirmed");
    check_retained_submission_storage(false);
    check_retained_submission_storage(true);
    check_retained_temporary_storage(false);
    check_retained_temporary_storage(true);
    check_submission_resource_binding();
    check_joined_callers(nullptr, nullptr, false, true);
    check_joined_callers(caller, &tokens[62], false, true);
    check_joined_callers(caller, &tokens[62], true, true);
    check_joined_callers(nullptr, nullptr);
    check_joined_callers(nullptr, caller);
    check_joined_callers(caller, nullptr);
    check_joined_callers(caller, caller);
    check_joined_callers(caller, &tokens[62]);
    check_joined_callers(caller, &tokens[62], true);
    check_original_core_observation();
    check_level_publication(false);
    check_level_publication(true);
    check_capture_host_effect_refusal();
    check_result_prepare_refusal();
    check_cancel_reuse(false);
    check_cancel_reuse(true);
    for (bool has_caller : {false, true})
        for (int failure_step : {0, 1, 2, 3})
            check_result_publication(has_caller, failure_step);
    check_timing_prepare_refusal();
    check_timing_publication(0);
    check_timing_publication(2);
    check_timing_publication(1);
    check_metadata_publication(0);
    check_metadata_publication(1);  // Metadata enqueue failure.

    if (std::strcmp(get_platform(), "a5") == 0) {
        check_metadata_publication(0, true);
        check_metadata_publication(1, true);
    }
    check_arena_growth(SIMPLER_MODE_PROGRAM);
    check_arena_growth(SIMPLER_MODE_KERNEL);
    check(0, false);
    for (int fault = 1; fault <= static_cast<int>(kCallerLaunchSteps.size()); ++fault)
        check(fault, false);
    check(0, true);
    next_stream = next_event = 0;
    ProbeRunner runner;
    runner.initialize();
    const int prior_copies = copies;
    assert(simpler_validate_caller_stream(nullptr, caller) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    assert(simpler_validate_caller_stream(&runner, nullptr) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    assert(simpler_validate_caller_stream(&runner, caller) == 0);
    capture = false;
    assert(simpler_validate_caller_stream(&runner, caller) == 0);
    assert(copies == prior_copies);
    runner.check_failed_event_close();
    runner.finish();
    std::puts(
        "PASS: real launch/drain ordering, publication failures, and retained capture recording and pre-publication "
        "refusals"
    );
}
