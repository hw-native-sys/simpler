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
/** Real onboard workspace adapters and native prepare ownership over CPU transport. */
#include "support/scheduler_notification_cache_fixture.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <new>
#include <limits>
#include <array>
#include <mutex>
#include <future>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/scope_stats_collector_aicpu.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/runtime_launch_view.h"
#include "aicpu_topology_probe.h"
#ifndef CONTEXT_ARCH_A5
#include "common/hbg_thread_plan.h"
#else
#include "kernel_platform_ops.h"
#endif
#include "common/host_api.h"
#include "context_preparation.h"
#include "callable.h"
#include "fixture.h"
#include "device_runner.h"
#include "host_log.h"
#include "executor_elf.h"
#include "native_run_context.h"
#include "host/raii_scope_guard.h"
#include "host/run_stream_pair.h"
#include "host/kernel_pipeline_contract.h"
#include "utils/retained_temp_bump.h"
#include "worker/pipeline_contract.h"
#include "acl/acl.h"
#define private public
#include "chip_worker.h"
#undef private
#include "chip_run_lane.h"

namespace {
const auto aicpu_executor = native_admission_test::executor_elf(SHT_DYNSYM, {simpler::executor_abi::AICPU_ENTRY});
const auto aicore_executor = native_admission_test::executor_elf(
    SHT_SYMTAB, {simpler::executor_abi::AIC_ENTRY, simpler::executor_abi::AIV_ENTRY}
);
}  // namespace

extern "C" int args_dump_capture_supported_impl();
extern "C" void simpler_bind_device_fault_monitor(void *);

namespace native_admission_test {
thread_local bool refuse_next_host_allocation = false;
thread_local size_t refuse_host_allocation_after = std::numeric_limits<size_t>::max();
thread_local size_t refused_host_allocation_bytes = 0;
thread_local size_t refused_host_allocation_count = 0;
}  // namespace native_admission_test

// Use the same allocator for all scalar new/delete pairs, including the
// test framework's nothrow allocations. Aligned allocations are independent.
void *operator new(std::size_t bytes) {
    bool counted_failure = false;
    auto &remaining = native_admission_test::refuse_host_allocation_after;
    if (remaining != std::numeric_limits<size_t>::max() && remaining-- == 0) {
        remaining = std::numeric_limits<size_t>::max();
        counted_failure = true;
    }
    if (std::exchange(native_admission_test::refuse_next_host_allocation, false) || counted_failure) {
        native_admission_test::refused_host_allocation_bytes = bytes;
        ++native_admission_test::refused_host_allocation_count;
        throw std::bad_alloc();
    }
    if (void *storage = std::malloc(bytes == 0 ? 1 : bytes)) return storage;
    throw std::bad_alloc();
}
void *operator new(std::size_t bytes, const std::nothrow_t &) noexcept {
    try {
        return ::operator new(bytes);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}
void operator delete(void *storage) noexcept { std::free(storage); }
void operator delete(void *storage, std::size_t) noexcept { std::free(storage); }
void operator delete(void *storage, const std::nothrow_t &) noexcept { std::free(storage); }

#if defined(__linux__)
namespace {
struct SwimlaneRecordGate {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered{false};
    bool released{false};
    void arrive() {
        std::unique_lock<std::mutex> lock(mutex);
        entered = true;
        changed.notify_all();
        changed.wait(lock, [this] {
            return released;
        });
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        changed.notify_all();
    }
    bool wait_entered() {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(5), [this] {
            return entered;
        });
    }
};
std::atomic<SwimlaneRecordGate *> swimlane_record_gate{nullptr};
}  // namespace
extern "C" void *__real__ZnwmSt11align_val_t(size_t bytes, std::align_val_t alignment);
extern "C" void *__wrap__ZnwmSt11align_val_t(size_t bytes, std::align_val_t alignment) {
    if (bytes == sizeof(ChipSwimlaneAicoreTaskRecord)) {
        if (auto *gate = swimlane_record_gate.exchange(nullptr)) gate->arrive();
    }
    return __real__ZnwmSt11align_val_t(bytes, alignment);
}
#endif

class NativeRunExecutionTestPeer {
public:
    static LaunchPermit mint(const NativeRunIdentity &identity) { return LaunchPermit(identity); }
};

namespace native_admission_test {
namespace {
int fake_current_device(void *, int *device_id) noexcept {
    *device_id = 0;
    return 0;
}
int fake_current_context(void *, void **context) noexcept {
    static int token;
    *context = &token;
    return 0;
}
int fake_create_hidden_stream(void *, void **stream) noexcept {
    static int tokens[2];
    static int next;
    *stream = &tokens[next++ % 2];
    return 0;
}
int fake_destroy_hidden_stream(void *, void *) noexcept { return 0; }
int fake_create_event(void *, void **event) noexcept {
    static int tokens[8];
    static int next;
    *event = &tokens[next++ % 8];
    return 0;
}
int fake_destroy_event(void *, void *) noexcept { return 0; }

int initialize_capture_runner(Runner &runner) {
    int rc = runner.latch_test_kernel();
    if (rc != 0) return rc;
    KernelContextOps ops{&runner,
                         fake_current_device,
                         fake_current_context,
                         fake_create_hidden_stream,
                         fake_destroy_hidden_stream,
                         fake_create_event,
                         fake_destroy_event};
    rc = runner.kernel_execution_state().initialize(0, ops);
    if (rc != 0) return rc;
    rc = runner.warm_capture_result_caches();
    return rc != 0 ? rc : runner.kernel_execution_state().mark_ready_enqueued();
}

void use_caller_preparation(Attempt &attempt) {
    attempt.caller_owned = true;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
}

class TimeoutEnvironment {
public:
    explicit TimeoutEnvironment(const std::array<const char *, 3> &values) {
        for (size_t i = 0; i < names_.size(); ++i) {
            if (const char *old = std::getenv(names_[i])) saved_[i] = old;
            if (values[i] != nullptr) setenv(names_[i], values[i], 1);
            else unsetenv(names_[i]);
        }
    }
    ~TimeoutEnvironment() {
        for (size_t i = 0; i < names_.size(); ++i) {
            const auto &saved = saved_[i];
            if (saved.has_value()) setenv(names_[i], saved.value().c_str(), 1);
            else unsetenv(names_[i]);
        }
    }

private:
    static constexpr std::array<const char *, 3> names_{
        SIMPLER_OP_EXECUTE_TIMEOUT_US_ENV, SIMPLER_STREAM_SYNC_TIMEOUT_MS_ENV, SIMPLER_SCHEDULER_TIMEOUT_MS_ENV
    };
    std::array<std::optional<std::string>, 3> saved_;
};

class CallerOrderRunner : public Runner {
public:
    RunCallerOrder &caller_order(uint32_t slot) { return *submission_storage_[slot]->caller_order; }
};

// Admission follows the onboard arming prologue; transport supplies only
// kernel submission and completion in the inherited runner.
class ArmedAdmissionRunner : public CallerOrderRunner {
public:
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        prepared.streams =
            execution_mode_latch().is_kernel() ? borrowed_run_streams() : RunStreams{&cpu_stream_, &core_stream_};
        const int rc = arm_run_fence(prepared);
        if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
        return Runner::launch_execution_impl(prepared, std::move(permit));
    }

private:
    int cpu_stream_{0};
    int core_stream_{0};
};

class GateAdmissionRunner : public Runner {
public:
    bool fail_rollback_fence{false};
    int gate_bind_rc{0};
    bool supports_execution_gate() const override { return true; }
    int bind_execution_gate(PreparedExecution &prepared) override {
        prepared.kernel_args.args.execution_gate_address = prepared.execution_gate->device_address();
        prepared.kernel_args.args.execution_gate_identity = prepared.identity.dispatch_id;
        prepared.kernel_args.args.execution_gate_generation = prepared.identity.generation;
        return gate_bind_rc;
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        if (prepared.execution_gate && (launch_refusal_rc == 0 || partial_launch)) {
            LaunchProgressSink sink;
            prepared.kernel_args.args.dfx_recording_key = prepared.identity.dispatch_id;
            const int rc = prepared.execution_gate->enqueue_waits(
                &cpu_, &core_, sink, prepared.kernel_args.args.dfx_recording_key
            );
            if (rc != 0) return {rc, LaunchProgress::Partial, {}};
        }
        auto result = Runner::launch_execution_impl(prepared, std::move(permit));
        if (fail_rollback_fence && result.progress == LaunchProgress::NotStarted) control().stream_sync_rc = -991;
        return result;
    }
    ChipSwimlaneCollector &swimlane() { return chip_swimlane_collector_; }
    void start_swimlane() {
        set_retain_runs(true);
        EXPECT_EQ(
            chip_swimlane_collector_.initialize(
                1, 1, 0, ChipSwimlaneLevel::TASK_TIMING,
                [this](size_t bytes) {
                    return mem_alloc_.alloc(bytes);
                },
                nullptr,
                [this](void *ptr) {
                    return mem_alloc_.free(ptr);
                }
            ),
            0
        );
        chip_swimlane_collector_.start([](std::function<void()> fn) {
            return std::thread(std::move(fn));
        });
    }
    int cpu_{0}, core_{0};
    ~GateAdmissionRunner() override {
        chip_swimlane_collector_.finish_retained_runs();
        chip_swimlane_collector_.stop();
        chip_swimlane_collector_.finalize(nullptr, [this](void *ptr) {
            return mem_alloc_.free(ptr);
        });
    }
};

class GateRecoveryRunner : public GateAdmissionRunner {
public:
    GateRecoveryRunner() { EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0); }
    bool reset_succeeds{false};

protected:
    int finalize_impl() override {
        if (can_accept_run()) return finalize_common();
        stop_shared_collectors_for_device_failure();
        begin_fatal_close();
        if (!reset_succeeds) return -992;
        device_health_.retire_generation();
        abandon_shared_collectors_after_device_reset();
        return abandon_common_after_device_failure();
    }
};

// Both onboard backends unbind the physical device after a confirmed reset
// and successful owner close. The old context itself stays terminal.
struct ProgramRetirementRunner : GateRecoveryRunner {
    int finalize_impl() override {
        const int rc = GateRecoveryRunner::finalize_impl();
        if (rc == 0 && terminal_reset_confirmed()) device_id_ = -1;
        return rc;
    }
};

// Model the owner's confirmed device reset for failures that retain backing.
struct ProgramCloseRunner : Runner {
    using Runner::Runner;
    int finalize_impl() override {
        if (can_accept_run()) return finalize_common();
        begin_fatal_close();
        device_health_.retire_generation();
        native_admission_transport::release_provider_state();
        const int rc = abandon_common_after_device_failure();
        if (rc == 0) {
            device_id_ = -1;
            admission_poisoned = false;
        }
        return rc;
    }
};

class TimeoutRunner : public Runner {
public:
    TimeoutRunner() {
        device_id_ = -1;
        callables_.clear();
        chip_callable_buffers_.clear();
    }
    HostRuntimeTimeoutConfig timeouts() const { return timeout_config_; }
};

// This fixture exercises explicit stream observation and the shared C API.
// ProgramUploadLaunchRunner below uses each backend's real Program completion path.
class FencedCompletionRunner : public Runner {
public:
    explicit FencedCompletionRunner(bool managed_workspace = true, AdmissionMode mode = AdmissionMode::Automatic) :
        Runner(managed_workspace, mode) {
        callables_.at(1).residency_generation = 1;
        control().defer_downloads = true;
    }
    bool enter_device{true};
    bool publish_success{true};
    int published_error{0};
    DeviceRunCodeSource published_source{DeviceRunCodeSource::Header};
    int aicpu_submission_error{0};
    int caller_exit_error{0};
    bool refuse_retirement_owner{false};
    enum class ProgressException { None, Allocation, Other };
    ProgressException progress_exception{ProgressException::None};
    bool exception_before_proof{false};
    int progress_exception_calls{0};
    int retire_execution_calls{0};
    void install_throwing_boundary_leaf() {
        RunCompletionFence::DeviceEventOps ops;
        ops.create = [](void **event) {
            return aclrtCreateEventExWithFlag(event, ACL_EVENT_SYNC);
        };
        ops.record = [](void *event, void *stream) {
            return aclrtRecordEvent(event, stream);
        };
        ops.query = [this](void *event, bool *complete) {
            if (exception_before_proof) throw_progress_exception();
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            const int rc = aclrtQueryEventStatus(event, &status);
            *complete = status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
            return rc;
        };
        ops.wait = [this](void *event, int timeout_ms) {
            if (exception_before_proof) throw_progress_exception();
            return aclrtSynchronizeEventWithTimeout(event, timeout_ms);
        };
        ops.destroy = [](void *event) {
            return aclrtDestroyEvent(event);
        };
        submission_storage_[0]->fence = std::make_unique<RunCompletionFence>(std::move(ops));
    }
    void use_input_argument() { use_argument(TensorArgType::INPUT); }
    void use_output_argument() { use_argument(TensorArgType::OUTPUT_EXISTING); }
    std::array<void *, 2> boundary_events(const NativeRunIdentity &identity) const {
        return {
            submission_storage_[identity.pipeline_slot]->fence->boundary_event(
                identity, RunCompletionFence::StreamRole::Aicpu
            ),
            submission_storage_[identity.pipeline_slot]->fence->boundary_event(
                identity, RunCompletionFence::StreamRole::Aicore
            )
        };
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        int rc = Runner::prepare_execution(runtime, config, slot, identity, out);
        if (rc != 0) return rc;
        (*out)->resources_owned = true;
        rc = ensure_device_run_result_region(identity, (*out)->kernel_args, (*out)->dfx);
        if (rc != 0) return rc;
        return init_runtime_args_with_metadata(runtime, (*out)->kernel_args, slot_persistent_args(slot));
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        prepared.streams = {prepared.caller_stream != nullptr ? prepared.caller_stream : &cpu_stream_, &core_stream_};
        const int rc = arm_run_fence(prepared);
        if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
        return exact_launch_transaction(
            prepared.identity, std::move(permit),
            [&](LaunchProgressSink &sink) {
                if (prepared.execution_gate) {
                    const int gate_rc = prepared.execution_gate->enqueue_waits(
                        prepared.streams.aicpu, prepared.streams.aicore, sink,
                        prepared.kernel_args.args.dfx_recording_key
                    );
                    if (gate_rc != 0) return gate_rc;
                }
                if (const int rc = queue_program_inputs(prepared, sink); rc != 0) return rc;
                const int entry_rc = queue_run_entry(prepared, sink);
                if (entry_rc != 0) return entry_rc;
                ++launch_calls;
                sink.mark_submitted();
                return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
            },
            [&](LaunchProgressSink &sink) {
                if (aicpu_submission_error != 0) return aicpu_submission_error;
                sink.mark_submitted();
                if (enter_device) publish_result(prepared);
                const int copy_rc = queue_program_tensors(prepared, prepared.streams.aicpu);
                if (copy_rc != 0) return copy_rc;
                const int rc = record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu);
                if (rc == 0 && caller_exit_error != 0) return caller_exit_error;
                return rc == 0 ? queue_caller_exit(prepared) : rc;
            }
        );
    }
    void publish_result(const PreparedExecution &prepared) const {
        DeviceRunResultRegion published{};
        if (publish_success) {
            published.verdict =
                static_cast<uint32_t>(published_error == 0 ? DeviceRunVerdict::Ok : DeviceRunVerdict::Error);
            published.completion_code = published_error;
            published.code_source =
                static_cast<uint32_t>(published_error == 0 ? DeviceRunCodeSource::None : published_source);
        }
        if (prepared.kernel_args.args.run_result_data_base != 0)
            std::memcpy(
                reinterpret_cast<void *>(prepared.kernel_args.args.run_result_data_base), &published, sizeof(published)
            );
    }
    int poll_execution(const ActiveExecution &active) override { return poll_run_fence(*active.prepared); }
    int retire_completed_execution(ActiveExecution &active) override {
        ++retire_execution_calls;
        auto &prepared = *active.prepared;
        if (!prepared.resources_owned && prepared.physical_complete) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        const int completion = poll_run_fence(prepared);
        if (completion != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return completion;
        const int waits = poll_boundary_waits(prepared);
        if (waits != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return waits;
        prepared.physical_complete = true;
        if (!exception_before_proof) throw_progress_exception();
        retire_run_fence(prepared);
        prepared.resources_owned = false;
        // Retirement must not allocate a separate output owner after the fence.
        if (std::exchange(refuse_retirement_owner, false)) refuse_next_host_allocation = true;
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }
    DrainOutcome drain_execution(ActiveExecution &active) override {
        ++drain_calls;
        auto &prepared = *active.prepared;
        const bool already_retired = !prepared.resources_owned && prepared.physical_complete;
        const int rc = wait_run_fence(prepared);
        if (prepared.physical_complete && !already_retired) {
            const bool discharged = active.progress == LaunchProgress::Partial ?
                                        discharge_boundary_waits(prepared, /*boundaries_complete=*/true) == 0 :
                                        poll_boundary_waits(prepared) == SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            if (!discharged) {
                return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL, prepared.physical_complete);
            }
            retire_run_fence(prepared);
            prepared.resources_owned = false;
        }
        return DrainOutcome{rc, drain_result.diagnostics_rc, prepared.physical_complete};
    }

private:
    void throw_progress_exception() {
        const auto failure = std::exchange(progress_exception, ProgressException::None);
        if (failure == ProgressException::None) return;
        ++progress_exception_calls;
        if (failure == ProgressException::Allocation) throw std::bad_alloc();
        throw std::runtime_error("completion retirement failed");
    }
    int cpu_stream_{0};
    int core_stream_{0};
};
// Hold the production stream-pair mutex in a concurrent query until the
// test releases it. Both cooperative and blocking observers name the same owner.
class GatedRetirementRunner : public FencedCompletionRunner {
public:
    GatedRetirementRunner() { EXPECT_EQ(pair_.ensure(), 0); }
    ~GatedRetirementRunner() override { release_retirement(); }

    void release_retirement() {
        if (!holder_.valid()) return;
        if (!release_signaled_) release_.set_value();
        holder_.get();
    }

    bool gate_first_retirement{true};
    bool release_on_wait{false};
    int pending_retirements{0};
    bool fail_diagnostics{false};
    int diagnostic_calls{0};
    RunStreamPair &pair() { return pair_; }
    void set_lock_timeout_ms(int ms) { timeout_config_.stream_sync_timeout_ms = ms; }

    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        auto result = FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
        if (result.progress == LaunchProgress::Complete) {
            prepared.stream_owner = &pair_;
            prepared.stream_lifetime = pair_.retain_aicore();
            EXPECT_EQ(pair_.mark_submitted(&prepared), 0);
        }
        return result;
    }
    int poll_execution(const ActiveExecution &active) override { return poll_stream_pair_execution(active); }
    int retire_completed_execution(ActiveExecution &active) override { return retire(active, false); }
    int retire_execution_after_wait(ActiveExecution &active) override { return retire(active, true); }

private:
    int retire(ActiveExecution &active, bool after_wait) {
        if (std::exchange(gate_first_retirement, false)) {
            hold_pair(active.prepared.get());
            if (after_wait && release_on_wait) {
                EXPECT_EQ(poll_execution(active), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
                ++pending_retirements;
                release_.set_value();
                release_signaled_ = true;
            }
        }
        const int rc = retire_stream_pair_execution(
            active, after_wait,
            [this](PreparedExecution &) {
                ++diagnostic_calls;
                if (std::exchange(fail_diagnostics, false)) throw std::bad_alloc();
            },
            [this](PreparedExecution &p) {
                ++retire_execution_calls;
                retire_run_fence(p);
                p.resources_owned = false;
            }
        );
        if (rc == SIMPLER_NATIVE_RUN_POLL_NOT_READY) ++pending_retirements;
        return rc;
    }

    void hold_pair(const void *owner) {
        std::promise<void> locked;
        auto acquired = locked.get_future();
        holder_ = std::async(std::launch::async, [this, owner, locked = std::move(locked)]() mutable {
            pair_.poll(owner, [&](void *, void *) {
                locked.set_value();
                release_.get_future().wait();
                return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
            });
        });
        acquired.get();
    }
    bool release_signaled_{false};
    RunStreamPair pair_{
        [this](void **out) {
            *out = this;
            return 0;
        },
        [](void *) {
            return 0;
        }
    };
    std::promise<void> release_;
    std::future<void> holder_;
};
}  // namespace

std::unique_ptr<Runner> make_fenced_completion_runner(int aicpu_submission_error) {
    auto runner = std::make_unique<FencedCompletionRunner>();
    runner->aicpu_submission_error = aicpu_submission_error;
    return runner;
}

extern "C" int simpler_execution_environment_releasable_ctx(DeviceContextHandle);

namespace {
std::vector<int> program_lane_wait_results;
std::vector<int> program_lane_finalize_results;
int program_lane_wait(void *context, void *storage) {
    const int rc = simpler_wait_run(context, storage);
    program_lane_wait_results.push_back(rc);
    return rc;
}
int program_lane_finalize(void *context, void *storage, char *detail, size_t capacity) {
    const int rc = simpler_finalize_run_with_detail(context, storage, detail, capacity);
    program_lane_finalize_results.push_back(rc);
    return rc;
}
void bind_program_lane(ChipWorker &worker, FencedCompletionRunner &runner) {
    worker.initialized_ = true;
    worker.device_ctx_ = &runner;
    worker.pipeline_contract_ = {0, 2, {}};
    worker.pipeline_generations_.resize(2);
    worker.configure_runtime_storage(2, get_runtime_size(), get_runtime_alignment());
    worker.prepare_run_fn_ = simpler_prepare_run;
    worker.launch_run_fn_ = simpler_launch_run;
    worker.launch_run_joined_fn_ = simpler_launch_run_joined;
    worker.poll_run_fn_ = simpler_poll_run;
    worker.wait_run_fn_ = program_lane_wait;
    worker.wait_run_completion_fn_ = simpler_wait_run_completion;
    worker.finalize_run_fn_ = program_lane_finalize;
    worker.supports_concurrent_native_prepare_fn_ = supports_concurrent_native_prepare_ctx;
    worker.supports_joined_native_launch_fn_ = supports_joined_native_launch_ctx;
    worker.supports_joined_diagnostic_launch_fn_ = supports_joined_diagnostic_launch_ctx;
    program_lane_wait_results.clear();
    program_lane_finalize_results.clear();
}

const Runtime &bound_runtime(const Attempt &run) {
    return *static_cast<const NativeRunContext<DeviceRunnerBase> *>(run.storage)->runtime;
}

// A bound tensor names an aligned slice, while rtFree receives the raw allocation base.
void *input_allocation_base(const void *slice, size_t bytes) {
    const auto &blocks = control().allocated_device_blocks;
    const uintptr_t address = reinterpret_cast<uintptr_t>(slice);
    const auto block = std::find_if(blocks.rbegin(), blocks.rend(), [&](const auto &entry) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(entry.first);
        return RetainedTempBump::align_up(raw) == address && bytes <= entry.second &&
               address - raw <= entry.second - bytes;
    });
    return block == blocks.rend() ? nullptr : block->first;
}

class FixedBudgetProgramRunner : public FencedCompletionRunner {
public:
    FixedBudgetProgramRunner() :
        FencedCompletionRunner(false, AdmissionMode::FixedGrant) {
        static int binary;
        aicore_bin_handle_ = &binary;
        EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    }
    int install_workspace_with_budget(size_t bytes) {
        const int rc = simpler_set_workspace_budget_ctx(this, bytes);
        return rc == 0 ? install_staged_workspace() : rc;
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, ExecutionGateStreamRefusalOwnsNoDeviceResources) {
    control().fail_stream_create = 1;
    NativeExecutionGate gate(NativeRunIdentity{1, 1, 0}, 1000);
    EXPECT_NE(gate.initialize(aclrtMallocHost), 0);
    EXPECT_EQ(gate.retire(false), 0);
    EXPECT_EQ(control().stream_destroy_calls, 0u);
    EXPECT_EQ(control().bytes, 0u);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, ExecutionGatePartialNotifyInitializationReleasesKnownOwners) {
    control().fail_notify_create = 2;
    NativeExecutionGate gate(NativeRunIdentity{1, 2, 0}, 1000);
    EXPECT_NE(gate.initialize(aclrtMallocHost), 0);
    EXPECT_EQ(gate.retire(false), 0);
    EXPECT_EQ(control().stream_destroy_calls, 1u);
    EXPECT_EQ(control().bytes, 0u);
    EXPECT_EQ(control().live_host_allocations, 0u);
    EXPECT_EQ(control().live_notifies, 0u);
}

TEST_F(NativeAdmissionTest, ExecutionGateCancellationRequiresEntryProofAndDecisionCannotChange) {
    NativeExecutionGate gate(NativeRunIdentity{2, 3, 0}, 1000);
    ASSERT_EQ(gate.initialize(aclrtMallocHost), 0);
    int cpu = 0, core = 0;
    LaunchProgressSink sink;
    ASSERT_EQ(gate.enqueue_waits(&cpu, &core, sink, 0), 0);
    EXPECT_EQ(control().notify_wait_timeouts, (std::vector<uint32_t>{0, 0}));
    EXPECT_TRUE(sink.submitted());
    EXPECT_EQ(gate.release(ExecutionGateDecision::Pending), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(gate.release(static_cast<ExecutionGateDecision>(UINT32_MAX)), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_TRUE(gate.pending());
    EXPECT_EQ(control().notify_record_calls, 0u);
    ASSERT_EQ(gate.release(ExecutionGateDecision::Cancel), 0);
    EXPECT_EQ(gate.release(ExecutionGateDecision::Cancel), 0);
    EXPECT_EQ(control().notify_record_calls, 2u);
    EXPECT_EQ(gate.release(ExecutionGateDecision::Go), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_NE(gate.retire(true), 0);
    // CPU transport does not execute kernels. Supply their explicit reports;
    // this test covers owner retirement, not hardware wait or kernel behavior.
    auto *record = reinterpret_cast<ExecutionGateRecord *>(gate.device_address());
    record->aicpu.outcome = static_cast<uint32_t>(ExecutionGateOutcome::Cancel);
    record->aic.outcome = static_cast<uint32_t>(ExecutionGateOutcome::Cancel);
    record->aiv.outcome = static_cast<uint32_t>(ExecutionGateOutcome::Cancel);
    ASSERT_EQ(gate.validate_completed(true, true), 0);
    EXPECT_NE(gate.retire(false), 0);
    EXPECT_EQ(gate.retire(true), 0);
    EXPECT_EQ(control().live_notifies, 0u);
    EXPECT_EQ(control().live_host_allocations, 0u);
    EXPECT_EQ(control().stream_destroy_calls, 1u);
}

TEST_F(NativeAdmissionTest, GateReleaseClassifiesEveryErrorWhileUnblockingBothStreams) {
    for (const int upload_rc : {-763, 507015}) {
        SCOPED_TRACE(upload_rc);
        ASSERT_EXIT(
            {
                GateRecoveryRunner runner;
                Attempt attempt(runner, 0, 10019);
                if (attempt.prepare() != 0 || simpler_enqueue_run_held(&runner, attempt.storage, nullptr) != 0)
                    std::_Exit(1);
                auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
                auto &prepared = *state->active_execution->prepared;
                control().private_upload_rc = upload_rc;
                control().notify_record_rc = 507018;
                if (runner.release_execution_gate(prepared, ExecutionGateDecision::Cancel) != upload_rc) std::_Exit(2);
                if (control().notify_record_calls != 2 || runner.accepts_new_run()) std::_Exit(3);
                if (runner.program_fatal_code() != (upload_rc == 507015 ? 507015 : 507018)) std::_Exit(4);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, HeldCapacityRefusalRestoresOrdinaryPreparationAndCanRetry) {
    GateAdmissionRunner runner;
    Attempt attempt(runner, 0, 10010);
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    int cpu = 0, core = 0;
    auto lifetime = std::make_shared<int>(7);
    state->prepared_execution->streams = {&cpu, &core};
    state->prepared_execution->stream_lifetime = lifetime;
    runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    for (int retry = 0; retry < 2; ++retry) {
        EXPECT_EQ(
            simpler_enqueue_run_held(&runner, attempt.storage, nullptr), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL
        );
        ASSERT_NE(state->prepared_execution, nullptr);
        EXPECT_EQ(state->prepared_execution->execution_gate, nullptr);
        EXPECT_EQ(state->prepared_execution->streams.aicpu, &cpu);
        EXPECT_EQ(state->prepared_execution->streams.aicore, &core);
        EXPECT_EQ(state->prepared_execution->stream_lifetime, lifetime);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.execution_gate_address, 0u);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.execution_gate_identity, 0u);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.execution_gate_generation, 0u);
        EXPECT_EQ(control().live_notifies, 0u);
    }
    runner.launch_refusal_rc = 0;
    EXPECT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, HeldGateBindingRefusalRestoresOrdinaryPreparation) {
    GateAdmissionRunner runner;
    Attempt attempt(runner, 0, 10012);
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto streams = state->prepared_execution->streams;
    runner.gate_bind_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    EXPECT_EQ(simpler_enqueue_run_held(&runner, attempt.storage, nullptr), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(state->prepared_execution->execution_gate, nullptr);
    EXPECT_EQ(state->prepared_execution->streams.aicpu, streams.aicpu);
    EXPECT_EQ(state->prepared_execution->streams.aicore, streams.aicore);
    EXPECT_EQ(state->prepared_execution->kernel_args.args.execution_gate_address, 0u);
    EXPECT_EQ(control().live_notifies, 0u);
    runner.gate_bind_rc = 0;
    EXPECT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, HeldGateInitializationFailureAllowsOrdinaryLaunchAfterCleanup) {
    GateAdmissionRunner runner;
    Attempt attempt(runner, 0, 10013);
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto streams = state->prepared_execution->streams;
    control().fail_notify_create = control().notify_create_calls + 2;
    EXPECT_NE(simpler_enqueue_run_held(&runner, attempt.storage, nullptr), 0);
    EXPECT_EQ(state->prepared_execution->execution_gate, nullptr);
    EXPECT_EQ(state->prepared_execution->streams.aicpu, streams.aicpu);
    EXPECT_EQ(state->prepared_execution->streams.aicore, streams.aicore);
    EXPECT_EQ(control().live_notifies, 0u);
    EXPECT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, HeldRollbackCannotReclaimSubmittedWaits) {
    GateAdmissionRunner runner;
    Attempt attempt(runner, 0, 10011);
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    ASSERT_EQ(simpler_enqueue_run_held(&runner, attempt.storage, nullptr), 0);
    auto &prepared = *state->active_execution->prepared;
    auto gate = prepared.execution_gate;
    EXPECT_EQ(runner.rollback_unsubmitted_execution_gate(prepared), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(prepared.execution_gate, gate);
    EXPECT_EQ(simpler_release_execution_gate(&runner, attempt.storage, 0), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_TRUE(gate->pending());
    ASSERT_EQ(
        simpler_release_execution_gate(&runner, attempt.storage, static_cast<uint32_t>(ExecutionGateDecision::Cancel)),
        0
    );
    auto *record = reinterpret_cast<ExecutionGateRecord *>(gate->device_address());
    record->aicpu.outcome = record->aic.outcome = record->aiv.outcome =
        static_cast<uint32_t>(ExecutionGateOutcome::Cancel);
    ASSERT_EQ(gate->validate_completed(true, true), 0);
    // The fake SDK's stream completions were successful; no user entry ran.
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_CANCELLED);
}

TEST_F(NativeAdmissionTest, CancelledSwimlaneWithdrawsOnlyItsAdmissionAfterNativeProof) {
    GateAdmissionRunner runner;
    runner.start_swimlane();
    diagnostic_path = "native-gated-swimlane-withdraw";
    std::filesystem::create_directory(diagnostic_path);
    constexpr uint64_t kept_epoch = 10020;
    constexpr uint64_t cancelled_epoch = 10021;
    auto &collector = runner.swimlane();
    ASSERT_TRUE(collector.run_begin(kept_epoch, diagnostic_path, ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    ASSERT_TRUE(
        collector.run_begin(cancelled_epoch, diagnostic_path, ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false)
    );
    ASSERT_GE(collector.acquire_run_terminal_bank(cancelled_epoch), 0);
    const auto slots = collector.retained_run_stats_for_test().open_slots;
    Attempt attempt(runner, 0, cancelled_epoch);
    attempt.config.enable_chip_swimlane = 1;
    std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    ASSERT_EQ(simpler_enqueue_run_held(&runner, attempt.storage, nullptr), 0);
    auto &prepared = *state->active_execution->prepared;
    prepared.gate_swimlane_admitted = true;
    auto gate = prepared.execution_gate;
    ASSERT_EQ(runner.release_execution_gate(prepared, ExecutionGateDecision::Cancel), 0);
    auto *record = reinterpret_cast<ExecutionGateRecord *>(gate->device_address());
    record->aicpu.outcome = record->aic.outcome = record->aiv.outcome =
        static_cast<uint32_t>(ExecutionGateOutcome::Cancel);
    EXPECT_EQ(runner.withdraw_gate_cancelled_swimlane(prepared), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(collector.retained_run_stats_for_test().open_slots, slots);
    prepared.physical_complete = true;
    ++prepared.identity.generation;
    EXPECT_EQ(runner.withdraw_gate_cancelled_swimlane(prepared), PTO_RUNTIME_ERR_INVALID_STATE);
    --prepared.identity.generation;
    EXPECT_EQ(runner.withdraw_gate_cancelled_swimlane(prepared), 0);
    EXPECT_EQ(collector.retained_run_stats_for_test().open_slots, slots - 1);
    EXPECT_EQ(collector.run_terminal_bank_of(cancelled_epoch), -1);
    EXPECT_EQ(runner.withdraw_gate_cancelled_swimlane(prepared), 0);
    EXPECT_EQ(collector.retained_run_stats_for_test().open_slots, slots - 1);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_CANCELLED);
    EXPECT_TRUE(collector.abandon_run(kept_epoch));
    ASSERT_TRUE(collector.run_begin(10022, diagnostic_path, ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    EXPECT_TRUE(collector.abandon_run(10022));
}

#if defined(__linux__)
TEST_F(NativeAdmissionTest, FailedGateInitializationDoesNotPublishCancellationDuringFinalize) {
    ASSERT_EXIT(
        {
            GateAdmissionRunner runner;
            Attempt attempt(runner, 0, 10014);
            if (attempt.prepare() != 0) std::_Exit(1);
            control().stream_sync_rc = -991;
            if (simpler_enqueue_run_held(&runner, attempt.storage, nullptr) == 0) std::_Exit(2);
            auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
            auto gate = state->prepared_execution->execution_gate;
            if (!gate || !gate->never_submitted()) std::_Exit(3);
            if (simpler_finalize_run(&runner, attempt.storage) == 0) std::_Exit(4);
            if (!gate->pending() || gate->cancelled()) std::_Exit(5);
            if (control().live_host_allocations == 0 || gate->device_address() == 0) std::_Exit(6);
            if (runner.can_accept_run()) std::_Exit(7);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, FailedGateRollbackClosesOnlyAfterConfirmedReset) {
    for (bool stream_failure : {false, true}) {
        SCOPED_TRACE(stream_failure);
        ASSERT_EXIT(
            {
                GateRecoveryRunner runner;
                Attempt attempt(runner, 0, 10015);
                if (attempt.prepare() != 0) std::_Exit(1);
                if (stream_failure) {
                    control().fail_notify_create = control().notify_create_calls + 2;
                    control().stream_destroy_rc = -991;
                } else {
                    control().stream_sync_rc = -991;
                }
                if (simpler_enqueue_run_held(&runner, attempt.storage, nullptr) == 0) std::_Exit(2);
                auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
                auto gate = state->prepared_execution->execution_gate;
                if (!gate || runner.can_accept_run()) std::_Exit(3);
                const auto hosts = control().live_host_allocations;
                if (finalize_device(&runner) != -992 || runner.terminal_reset_confirmed()) std::_Exit(4);
                if (control().live_host_allocations != hosts || !runner.native_runs_outstanding()) std::_Exit(5);
                runner.reset_succeeds = true;
                const auto destroys = control().stream_destroy_calls;
                if (finalize_device(&runner) != 0) std::_Exit(6);
                if (!runner.terminal_reset_confirmed() || runner.native_runs_outstanding()) std::_Exit(7);
                if (gate->device_address() != 0 || gate->retire(false) != 0) std::_Exit(8);
                if (control().stream_destroy_calls != destroys) std::_Exit(9);
                if (gate->release(ExecutionGateDecision::Cancel) == 0) std::_Exit(10);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, HeldRefusalWithUnknownRollbackOrPartialSubmissionCannotRetry) {
    for (bool partial : {false, true}) {
        SCOPED_TRACE(partial);
        ASSERT_EXIT(
            {
                GateAdmissionRunner runner;
                Attempt attempt(runner, 0, 10030);
                if (attempt.prepare() != 0) std::_Exit(1);
                runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
                runner.partial_launch = partial;
                runner.fail_rollback_fence = !partial;
                const int rc = simpler_enqueue_run_held(&runner, attempt.storage, nullptr);
                if (rc == 0 || rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL || rc == PTO_RUNTIME_ERR_UNSUPPORTED)
                    std::_Exit(2);
                auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
                auto *prepared =
                    state->active_execution ? state->active_execution->prepared.get() : state->prepared_execution.get();
                if (prepared == nullptr || !prepared->execution_gate) std::_Exit(3);
                if (partial != static_cast<bool>(state->active_execution)) std::_Exit(4);
                if (control().live_notifies != 2) std::_Exit(5);
                // Unknown last use is intentionally retained until process exit.
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, NeverStartedProofRefusesInvalidIncompleteAndUnacknowledgedRetirement) {
    diagnostic_path = "native-gated-swimlane-negative";
    std::filesystem::create_directory(diagnostic_path);
    for (int failure : {0, 1, 2, 3, 4}) {
        SCOPED_TRACE(failure);
        // Unprovable owners deliberately survive. A child process is the
        // terminal cleanup boundary; no test-only bypass manufactures proof.
        ASSERT_EXIT(
            {
                GateRecoveryRunner runner;
                runner.start_swimlane();
                const uint64_t epoch = 10100 + failure;
                auto &collector = runner.swimlane();
                if (!collector.run_begin(epoch, diagnostic_path, ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false))
                    std::_Exit(1);
                const int bank = collector.acquire_run_terminal_bank(epoch);
                if (bank < 0) std::_Exit(2);
                Attempt attempt(runner, 0, epoch);
                attempt.config.enable_chip_swimlane = 1;
                std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());
                if (attempt.prepare() != 0 || simpler_enqueue_run_held(&runner, attempt.storage, nullptr) != 0)
                    std::_Exit(3);
                auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
                auto &prepared = *state->active_execution->prepared;
                prepared.gate_swimlane_admitted = true;
                prepared.physical_complete = true;
                const auto decision = failure == 0 ? ExecutionGateDecision::Go : ExecutionGateDecision::Cancel;
                if (runner.release_execution_gate(prepared, decision) != 0) std::_Exit(4);
                auto *record = reinterpret_cast<ExecutionGateRecord *>(prepared.execution_gate->device_address());
                record->aicpu.outcome = record->aic.outcome = record->aiv.outcome = static_cast<uint32_t>(decision);
                if (failure == 1) record->aicpu.outcome = 0;
                if (failure == 2) record->header.version = EXECUTION_GATE_VERSION + 1;
                if (failure == 3) control().stream_sync_rc = -991;
                if (failure == 4) collector.stop();
                if (runner.withdraw_gate_cancelled_swimlane(prepared) == 0) std::_Exit(5);
                if (prepared.gate_swimlane_withdrawn) std::_Exit(6);
                if (collector.retained_run_stats_for_test().open_slots != 1 ||
                    collector.run_terminal_bank_of(epoch) != bank)
                    std::_Exit(7);
                if (failure == 4) {
                    const auto stats = collector.retained_run_stats_for_test();
                    if (!stats.fatal || !stats.release_deferred || stats.quarantined != 1) std::_Exit(8);
                    if (runner.withdraw_gate_cancelled_swimlane(prepared) == 0) std::_Exit(10);
                    if (collector.retained_run_stats_for_test().open_slots != 1 ||
                        collector.run_terminal_bank_of(epoch) != bank)
                        std::_Exit(11);
                    if (runner.can_accept_run()) std::_Exit(12);
                    auto gate = prepared.execution_gate;
                    if (finalize_device(&runner) != -992) std::_Exit(13);
                    if (collector.run_terminal_bank_of(epoch) != bank) std::_Exit(14);
                    runner.reset_succeeds = true;
                    if (finalize_device(&runner) != 0) std::_Exit(15);
                    if (runner.native_runs_outstanding()) std::_Exit(16);
                    if (gate->device_address() != 0 || gate->release(ExecutionGateDecision::Cancel) == 0)
                        std::_Exit(17);
                    std::_Exit(0);
                }
                if (runner.retire_execution_gate(prepared, true) == 0) std::_Exit(9);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}
#endif

TEST_F(NativeAdmissionTest, ManualWorkspaceRefusalKeepsRetainedSourceAndSameRequestRecovers) {
    FixedBudgetProgramRunner runner;
    constexpr uint64_t budget = 64 * 1024 * 1024;
    ASSERT_EQ(runner.install_workspace_with_budget(budget), 0);
    EXPECT_FALSE(runner.automatic_admission_enabled());
    runner.use_inout_argument();
    // Retained INOUT staging dominates the small graph metadata, so quota
    // pressure does not depend on whether the graph heap is shared.
    Attempt first(runner, 0, 1, budget / 8);
    ASSERT_EQ(first.prepare(), 0);
    void *backing = nullptr;
    size_t extent = 0;
    runner.get_retained_temp_buffer(0, &backing, &extent);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    const auto *source = static_cast<const uint8_t *>(backing);
    ASSERT_NE(source, nullptr);
    ASSERT_GT(extent, 0u);
    const std::vector<uint8_t> snapshot(source, source + extent);
    SimplerWorkspaceReport held{};
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &held, sizeof(held)), 0);
    ASSERT_GT(held.reserved_bytes, 4096u);
    ASSERT_LT(held.reserved_bytes, budget / 2);
    // Exceed current headroom by half the retained staging extent. Releasing
    // the first run makes room for the exact same request and its metadata.
    Attempt candidate(runner, 1, 2, budget - held.reserved_bytes + extent / 2);
    volatile int32_t accepted = 73;
    candidate.descriptor.accepted_state = &accepted;
    candidate.descriptor.accepted_value = 1;
    const int launches_before_retry = runner.launch_calls;
    const int rc = candidate.prepare();
    EXPECT_EQ(rc, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(runner.launch_calls, launches_before_retry);
    ASSERT_TRUE(candidate.consume_release());
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_EQ(runner.plan(1).phase, AutoAdmissionState::Phase::None);
    EXPECT_EQ(std::memcmp(source, snapshot.data(), extent), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    candidate.descriptor.generation = candidate.descriptor.dispatch_id = 3;
    const int retry = candidate.prepare();
    if (retry != 0) EXPECT_TRUE(candidate.consume_release());
    ASSERT_EQ(retry, 0);
    ASSERT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(runner.charged(), 0u);
}

namespace {
class InputCachePressureTest : public NativeAdmissionTest {
protected:
    void SetUp() override {
        NativeAdmissionTest::SetUp();
        if (std::string_view(SIMPLER_PLATFORM_NAME) != "a2a3sim" ||
            std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") {
            GTEST_SKIP() << "only A2/A3 HBG splits read-only input staging";
        }
    }
    static constexpr size_t mib = 1024 * 1024;

    static void launch_output(Attempt &run, const std::vector<uint8_t> &output, uint8_t value) {
        const auto &runtime = bound_runtime(run);
        const auto &args = runtime.get_orch_args();
        ASSERT_EQ(args.tensor_count(), run.args.tensor_count());
        ASSERT_GT(args.tensor_count(), 0);
        ASSERT_TRUE(runtime.has_pending_outputs());
        const auto &bound = args.tensor(args.tensor_count() - 1);
        ASSERT_EQ(bound.nbytes(), output.size());
        ASSERT_EQ(simpler_launch_run(&run.runner, run.storage), 0);
        std::memset(bound.data_as<void>(), value, output.size());
    }
    static void check_output(Attempt &run, const std::vector<uint8_t> &output, uint8_t value) {
        ASSERT_EQ(simpler_finalize_run(&run.runner, run.storage), 0);
        EXPECT_TRUE(std::all_of(output.begin(), output.end(), [value](uint8_t byte) {
            return byte == value;
        }));
    }
    static void complete_run(Attempt &run) {
        ASSERT_EQ(simpler_launch_run(&run.runner, run.storage), 0);
        ASSERT_EQ(simpler_wait_run(&run.runner, run.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&run.runner, run.storage), 0);
    }
    static void complete_output(Attempt &run, const std::vector<uint8_t> &output, uint8_t value = 0x35) {
        ASSERT_NO_FATAL_FAILURE(launch_output(run, output, value));
        ASSERT_EQ(simpler_wait_run(&run.runner, run.storage), 0);
        ASSERT_NO_FATAL_FAILURE(check_output(run, output, value));
    }
    void run_input(FixedBudgetProgramRunner &runner, uint32_t slot, uint64_t epoch, size_t bytes) {
        Attempt run(runner, slot, epoch, bytes);
        ASSERT_EQ(run.prepare(), 0);
        ASSERT_NO_FATAL_FAILURE(complete_run(run));
    }
    void run_output(FixedBudgetProgramRunner &runner, uint32_t slot, uint64_t epoch, size_t bytes) {
        runner.use_output_argument();
        Attempt run(runner, slot, epoch, bytes);
        ASSERT_EQ(run.prepare(), 0);
        ASSERT_NO_FATAL_FAILURE(complete_output(run, run.bytes));
    }
    void run_mixed(FixedBudgetProgramRunner &runner, uint64_t epoch, size_t input_bytes, uint32_t output_bytes) {
        runner.use_input_argument();
        std::vector<uint8_t> output(output_bytes);
        Attempt next(runner, 0, epoch, input_bytes);
        ChipTensor tensor;
        tensor.init_external(output.data(), output.size(), &output_bytes, 1, DataType::UINT8, AddressSpace::HOST);
        tensor.tag = TensorArgType::OUTPUT_EXISTING;
        next.args.add_tensor(tensor);
        ASSERT_EQ(next.prepare(), 0);
        const auto &bound = bound_runtime(next).get_orch_args();
        ASSERT_EQ(bound.tensor_count(), 2);
        EXPECT_EQ(std::memcmp(bound.tensor(0).data_as<void>(), next.bytes.data(), next.bytes.size()), 0);
        ASSERT_NO_FATAL_FAILURE(complete_output(next, output));
    }
};
}  // namespace

TEST_F(InputCachePressureTest, MixedCallsWithChangingShapesFitTheSameWorkspaceBudget) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(20 * mib), 0);
    ASSERT_NO_FATAL_FAILURE(run_input(runner, 0, 1, 16 * mib));

    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 2, mib / 4, 15 * mib));
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 3, 15 * mib, mib / 4));
}

TEST_F(InputCachePressureTest, OversizedBlockCanYieldSpaceForItsPeer) {
    for (bool device_limit : {false, true}) {
        for (bool large_output : {false, true}) {
            FixedBudgetProgramRunner runner;
            ASSERT_EQ(runner.install_workspace_with_budget((device_limit ? 80 : 20) * mib), 0);
            if (device_limit) control().ceiling = control().bytes + 20 * mib;
            ASSERT_NO_FATAL_FAILURE(run_input(runner, 0, 1, 16 * mib));
            ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 2, (large_output ? 8 : 9) * mib, (large_output ? 9 : 8) * mib));
        }
    }
}

TEST_F(InputCachePressureTest, SerialWarmupKeepsInputSizesForOverlappingSlots) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(14 * mib), 0);
    ASSERT_NO_FATAL_FAILURE(run_input(runner, 0, 1, 4 * mib));
    ASSERT_NO_FATAL_FAILURE(run_input(runner, 1, 2, 8 * mib));

    Attempt small(runner, 0, 3, 4 * mib);
    ASSERT_EQ(small.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, small.storage), 0);
    Attempt large(runner, 1, 4, 8 * mib);
    ASSERT_EQ(large.prepare(), 0);
    ASSERT_EQ(simpler_wait_run(&runner, small.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, small.storage), 0);
    ASSERT_NO_FATAL_FAILURE(complete_run(large));
}

TEST_F(InputCachePressureTest, FixedGrantReclaimsSupersededOutputForTheNextInput) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(80 * mib), 0);
    control().ceiling = control().bytes + 20 * mib;
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 1, 12 * mib, 5 * mib));
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 2, 5 * mib, 11 * mib));
}

TEST_F(InputCachePressureTest, FixedGrantReclaimsIdleInputWhenDeviceAllocationFails) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(80 * mib), 0);
    ASSERT_FALSE(runner.automatic_admission_enabled());
    control().ceiling = control().bytes + 20 * mib;
    ASSERT_NO_FATAL_FAILURE(run_input(runner, 0, 1, 16 * mib));

    ASSERT_LT(control().ceiling - control().bytes, 15 * mib);
    ASSERT_NO_FATAL_FAILURE(run_output(runner, 0, 2, 15 * mib));
}

TEST_F(InputCachePressureTest, MixedOutputGrowthReclaimsItsPreviousBackingAtThePhysicalLimit) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(80 * mib), 0);
    control().ceiling = control().bytes + 20 * mib;
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 1, 8 * mib, 10 * mib));
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 2, 2 * mib, 14 * mib));
}

TEST_F(InputCachePressureTest, OutputOnlyGrowthReclaimsItsPreviousBackingAtTheWorkspaceLimit) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(20 * mib), 0);
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 1, 8 * mib, 10 * mib));
    ASSERT_NO_FATAL_FAILURE(run_output(runner, 0, 2, 14 * mib));
}

TEST_F(InputCachePressureTest, AutomaticOutputGrowthKeepsAnotherSlotsCacheWhenLocalReclaimSuffices) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(80 * mib), 0);
    runner.enable_automatic_admission();
    control().ceiling = control().bytes + 28 * mib;
    ASSERT_NO_FATAL_FAILURE(run_output(runner, 1, 1, mib));
    void *warm = nullptr;
    size_t capacity = 0;
    runner.get_retained_temp_buffer(1, &warm, &capacity);
    ASSERT_NE(warm, nullptr);
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 2, 8 * mib, 10 * mib));
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 3, 2 * mib, 14 * mib));
    void *after = nullptr;
    size_t after_capacity = 0;
    runner.get_retained_temp_buffer(1, &after, &after_capacity);
    EXPECT_EQ(after, warm);
    EXPECT_EQ(after_capacity, capacity);
}

TEST_F(InputCachePressureTest, FailedOutputReplacementWithdrawsTheSlotsAdmissionProof) {
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(80 * mib), 0);
    runner.enable_automatic_admission();
    control().ceiling = control().bytes + 20 * mib;
    ASSERT_NO_FATAL_FAILURE(run_mixed(runner, 1, 8 * mib, 10 * mib));
    ASSERT_EQ(runner.admissible_run_resource_sets(), 2u);

    runner.use_output_argument();
    Attempt too_large(runner, 0, 2, 22 * mib);
    ASSERT_EQ(too_large.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    ASSERT_TRUE(too_large.consume_release());
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    void *backing = nullptr;
    size_t capacity = 0;
    runner.get_retained_temp_buffer(0, &backing, &capacity);
    EXPECT_EQ(backing, nullptr);
    EXPECT_EQ(capacity, 0u);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 1u);
    EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), 0u);

    ASSERT_NO_FATAL_FAILURE(run_output(runner, 0, 3, 14 * mib));
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

namespace {
enum class PressureBoundary { FitsAlongside, NeedsOldOutput, TooLarge };
enum class LimitSource { Workspace, Device };
enum class OutputOwner { Released, PendingObservation, CollectedAfterCompletion };

using OutputPressureParams = std::tuple<LimitSource, AdmissionMode, OutputOwner, PressureBoundary>;

class OutputPressureBoundaryTest : public InputCachePressureTest,
                                   public ::testing::WithParamInterface<OutputPressureParams> {};
}  // namespace

TEST_P(OutputPressureBoundaryTest, OutputGrowthRespectsCapacityAfterRetirement) {
    const auto [limit_source, mode, owner, boundary] = GetParam();
    constexpr size_t limit = 12 * mib;
    FixedBudgetProgramRunner runner;
    ASSERT_EQ(runner.install_workspace_with_budget(limit_source == LimitSource::Workspace ? limit : 4 * limit), 0);
    if (limit_source == LimitSource::Device) control().ceiling = control().bytes + limit;
    if (mode == AdmissionMode::Automatic) runner.enable_automatic_admission();
    runner.use_output_argument();

    Attempt old(runner, 0, 1, limit / 3);
    ASSERT_EQ(old.prepare(), 0);
    void *base = nullptr;
    size_t old_capacity = 0;
    runner.get_retained_temp_buffer(0, &base, &old_capacity);
    ASSERT_NE(base, nullptr);
    ASSERT_NO_FATAL_FAILURE(launch_output(old, old.bytes, 0x42));
    const bool pending = owner == OutputOwner::PendingObservation;
    control().selected_free = base;
    if (owner != OutputOwner::Released) {
        ASSERT_EQ(simpler_wait_run_completion(&runner, old.storage), 0);
    } else {
        ASSERT_EQ(simpler_wait_run(&runner, old.storage), 0);
        ASSERT_NO_FATAL_FAILURE(check_output(old, old.bytes, 0x42));
        void *warm = nullptr;
        size_t warm_capacity = 0;
        runner.get_retained_temp_buffer(0, &warm, &warm_capacity);
        ASSERT_EQ(warm, base);
        ASSERT_EQ(warm_capacity, old_capacity);
    }

    // Size the request from the actual charge. Leave headroom for alignment and per-run metadata.
    ASSERT_LE(runner.charged(), limit_source == LimitSource::Workspace ? limit : 4 * limit);
    ASSERT_LE(control().bytes, control().ceiling);
    const size_t free =
        limit_source == LimitSource::Workspace ? limit - runner.charged() : control().ceiling - control().bytes;
    ASSERT_GT(free, old_capacity + mib);
    size_t requested = free - mib;
    if (boundary == PressureBoundary::NeedsOldOutput) requested = free + old_capacity / 2;
    if (boundary == PressureBoundary::TooLarge) requested = free + old_capacity + mib;
    const bool fits_after_retirement = requested <= free + old_capacity;
    const int refusal = mode == AdmissionMode::FixedGrant && limit_source == LimitSource::Device ?
                            PTO_RUNTIME_ERR_INTERNAL :
                            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    SCOPED_TRACE(testing::Message() << "free=" << free << " old=" << old_capacity << " request=" << requested);

    if (owner == OutputOwner::CollectedAfterCompletion) ASSERT_NO_FATAL_FAILURE(check_output(old, old.bytes, 0x42));
    Attempt next(runner, 0, 2, requested);
    const int launches = runner.launch_calls;
    const int rc = next.prepare();
    if (fits_after_retirement) {
        ASSERT_EQ(rc, 0);
        ASSERT_NO_FATAL_FAILURE(launch_output(next, next.bytes, 0x35));
        ASSERT_NO_FATAL_FAILURE(check_output(next, next.bytes, 0x35));
    } else {
        ASSERT_EQ(rc, refusal);
        EXPECT_EQ(runner.launch_calls, launches);
        ASSERT_TRUE(next.consume_release());
        EXPECT_EQ(control().selected_free_attempts, 1u);
        if (mode == AdmissionMode::Automatic) {
            EXPECT_EQ(runner.admissible_run_resource_sets(), 1u);
            EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), 0u);
        }
        ASSERT_NO_FATAL_FAILURE(run_output(runner, 0, 3, old.bytes.size()));
    }
    if (pending) ASSERT_NO_FATAL_FAILURE(check_output(old, old.bytes, 0x42));
    if (mode == AdmissionMode::Automatic) EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

INSTANTIATE_TEST_SUITE_P(
    Staging, OutputPressureBoundaryTest,
    ::testing::Combine(
        ::testing::Values(LimitSource::Workspace, LimitSource::Device),
        ::testing::Values(AdmissionMode::FixedGrant, AdmissionMode::Automatic),
        ::testing::Values(
            OutputOwner::Released, OutputOwner::PendingObservation, OutputOwner::CollectedAfterCompletion
        ),
        ::testing::Values(PressureBoundary::FitsAlongside, PressureBoundary::NeedsOldOutput, PressureBoundary::TooLarge)
    )
);

TEST_F(InputCachePressureTest, LateObservationKeepsSuccessorProofUntilItsRetainedStagingIsEvicted) {
    FixedBudgetProgramRunner runner;
    constexpr size_t limit = 12 * mib;
    ASSERT_EQ(runner.install_workspace_with_budget(limit), 0);
    runner.enable_automatic_admission();
    runner.use_output_argument();
    Attempt old(runner, 0, 1, limit / 3);
    ASSERT_EQ(old.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, old.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, old.storage), 0);

    // The successor commits its own resources while the old result still awaits observation.
    runner.use_input_argument();
    Attempt successor(runner, 0, 2);
    successor.args.tensor(0).address_space = AddressSpace::DEVICE;
    successor.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(successor.prepare(), 0);
    ASSERT_NO_FATAL_FAILURE(complete_run(successor));
    const auto cost = runner.admission_proven_cost(0).total_bytes();
    ASSERT_GT(cost, 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, old.storage), 0);
    EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), cost);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
    const auto retained = runner.retained_temp_addr(0);
    ASSERT_NE(retained, 0u);
    control().selected_free = reinterpret_cast<void *>(retained);

    runner.use_output_argument();
    Attempt too_large(runner, 0, 3, limit + mib);
    ASSERT_EQ(too_large.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    ASSERT_TRUE(too_large.consume_release());
    EXPECT_EQ(control().selected_free_attempts, 1u);
    EXPECT_EQ(runner.retained_temp_addr(0), 0u);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 1u);
    EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), 0u);
    ASSERT_NO_FATAL_FAILURE(run_output(runner, 0, 4, limit / 3));
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

TEST_F(InputCachePressureTest, ReleasedBlockCanServeEitherRoleAcrossSlots) {
    constexpr size_t first_size = 8 * mib;
    for (const bool first_output : {false, true}) {
        for (const bool next_output : {false, true}) {
            for (const uint32_t slot : {0u, 1u}) {
                SCOPED_TRACE(testing::Message() << first_output << " -> " << next_output << " slot " << slot);
                FixedBudgetProgramRunner runner;
                ASSERT_EQ(runner.install_workspace_with_budget(12 * mib), 0);
                if (first_output) runner.use_output_argument();
                Attempt old(runner, 0, 1, first_size);
                ASSERT_EQ(old.prepare(), 0);
                const auto &bound = bound_runtime(old).get_orch_args();
                ASSERT_EQ(bound.tensor_count(), 1);
                void *base = input_allocation_base(bound.tensor(0).data_as<void>(), first_size);
                ASSERT_NE(base, nullptr);
                ASSERT_NO_FATAL_FAILURE(complete_run(old));
                control().selected_free = base;
                control().selected_free_attempts = 0;
                if (next_output) runner.use_output_argument();
                else runner.use_input_argument();
                Attempt next(runner, slot, 2, first_size - mib);
                ASSERT_EQ(next.prepare(), 0);
                const auto &current = bound_runtime(next).get_orch_args();
                ASSERT_EQ(current.tensor_count(), 1);
                void *const slice = current.tensor(0).data_as<void>();
                EXPECT_EQ(input_allocation_base(slice, next.bytes.size()), base);
                EXPECT_EQ(control().selected_free_attempts, 0u);
                if (next_output) {
                    ASSERT_NO_FATAL_FAILURE(complete_output(next, next.bytes, 0x42));
                } else {
                    EXPECT_EQ(std::memcmp(next.bytes.data(), slice, next.bytes.size()), 0);
                    ASSERT_NO_FATAL_FAILURE(complete_run(next));
                }
                control().selected_free = nullptr;
            }
        }
    }
}

TEST_F(InputCachePressureTest, RetiredOutputCanBackTheNextInputBeforeObservation) {
    FixedBudgetProgramRunner runner;
    constexpr size_t bytes = 8 * mib;
    ASSERT_EQ(runner.install_workspace_with_budget(24 * mib), 0);
    runner.use_output_argument();
    Attempt old(runner, 0, 1, bytes);
    ASSERT_EQ(old.prepare(), 0);
    ASSERT_EQ(bound_runtime(old).get_orch_args().tensor_count(), 1);
    auto *old_ptr = bound_runtime(old).get_orch_args().tensor(0).data_as<void>();
    ASSERT_NO_FATAL_FAILURE(launch_output(old, old.bytes, 0x42));
    ASSERT_EQ(simpler_wait_run_completion(&runner, old.storage), 0);
    runner.use_input_argument();
    Attempt next(runner, 0, 2, bytes);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(bound_runtime(next).get_orch_args().tensor_count(), 1);
    auto *next_ptr = bound_runtime(next).get_orch_args().tensor(0).data_as<void>();
    EXPECT_EQ(old_ptr, next_ptr);
    EXPECT_EQ(std::memcmp(next.bytes.data(), next_ptr, bytes), 0);
    ASSERT_NO_FATAL_FAILURE(complete_run(next));
    ASSERT_NO_FATAL_FAILURE(check_output(old, old.bytes, 0x42));
}

TEST_F(InputCachePressureTest, OversizedHostInputAfterRetiredOutputChecksPriorProof) {
    FixedBudgetProgramRunner runner;
    constexpr size_t limit = 12 * mib;
    ASSERT_EQ(runner.install_workspace_with_budget(limit), 0);
    runner.enable_automatic_admission();
    runner.use_output_argument();
    Attempt old(runner, 0, 1, limit / 3);
    ASSERT_EQ(old.prepare(), 0);
    void *base = nullptr;
    size_t bytes = 0;
    runner.get_retained_temp_buffer(0, &base, &bytes);
    ASSERT_NE(base, nullptr);
    control().selected_free = base;
    ASSERT_EQ(simpler_launch_run(&runner, old.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, old.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, old.storage), 0);
    ASSERT_EQ(runner.admissible_run_resource_sets(), 2u);

    runner.use_input_argument();
    Attempt oversized(runner, 0, 2, limit + mib);
    ASSERT_EQ(oversized.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    ASSERT_TRUE(oversized.consume_release());
    ASSERT_EQ(control().selected_free_attempts, 1u);
    runner.get_retained_temp_buffer(0, &base, &bytes);
    ASSERT_EQ(base, nullptr);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 1u);
    EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), 0u);
    ASSERT_NO_FATAL_FAILURE(run_input(runner, 0, 3, mib));
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

TEST_F(NativeAdmissionTest, FailedIdleInputEvictionReturnsInternalBeforeSubmission) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a2a3sim" ||
        std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") {
        GTEST_SKIP() << "only A2/A3 HBG splits read-only input staging";
    }
    FixedBudgetProgramRunner runner;
    constexpr size_t budget = 64 * 1024 * 1024;
    constexpr size_t input_bytes = budget / 8;
    ASSERT_EQ(runner.install_workspace_with_budget(budget), 0);
    runner.use_input_argument();
    Attempt first(runner, 0, 1, input_bytes);
    uint8_t output{};
    const uint32_t shape[] = {1};
    ChipTensor tensor;
    tensor.init_external(&output, sizeof(output), shape, 1, DataType::UINT8, AddressSpace::HOST);
    tensor.tag = TensorArgType::OUTPUT_EXISTING;
    first.args.add_tensor(tensor);
    ASSERT_EQ(first.prepare(), 0);
    const auto &bound = bound_runtime(first).get_orch_args();
    ASSERT_EQ(bound.tensor_count(), 2);
    void *input_backing = input_allocation_base(bound.tensor(0).data_as<void>(), input_bytes);
    ASSERT_NE(input_backing, nullptr);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    // The next request fits only if the idle input block can be freed.
    runner.use_input_argument();
    ASSERT_LE(runner.charged(), budget);
    Attempt next(runner, 1, 2, budget - runner.charged() + input_bytes / 2);
    control().selected_free = input_backing;
    control().selected_free_rc = -7;
    const int rc = next.prepare();
    control().selected_free_rc = 0;
    EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    SimplerWorkspaceReport report{};
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &report, sizeof(report)), 0);
    EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
    EXPECT_TRUE(report.proof_unavailable);
    EXPECT_TRUE(next.consume_release());
}

TEST_F(NativeAdmissionTest, ManualWorkspaceRefusalRollsBackAttemptClaimsBeforeReturning) {
    class ManualRunner : public Runner {
    public:
        ManualRunner() :
            Runner(false, AdmissionMode::FixedGrant) {}
        bool claim(void *base, const WorkspaceManager::Run &run) {
            if (!workspace_.reference(base, run)) return false;
            AutoAdmissionState::record_claim({base, run, true});
            return true;
        }
        void drop(void *base, const WorkspaceManager::Run &run) { (void)workspace_.release_ref(base, run); }
    } runner;
    constexpr size_t budget = 64 * kUnit;
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, budget), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    ASSERT_EQ(staging(runner, 0, kUnit), 0);
    void *source = nullptr;
    size_t extent = 0;
    runner.get_retained_temp_buffer(0, &source, &extent);
    ASSERT_NE(source, nullptr);
    std::memset(source, 0x5a, extent);
    const std::vector<uint8_t> snapshot(static_cast<uint8_t *>(source), static_cast<uint8_t *>(source) + extent);
    for (bool arena : {false, true}) {
        SCOPED_TRACE(arena);
        DeviceRunnerBase::PrepareWorkspaceScope plan(1, runner.begin_workspace(1));
        // A real reference already acquired by this transaction must be returned
        // at the endpoint refusal, before any outer prepare cleanup runs.
        ASSERT_TRUE(runner.claim(source, runner.direct_runs[1]));
        ASSERT_TRUE(runner.holds(runner.direct_runs[1]));
        void *candidate = nullptr;
        size_t capacity = 0;
        const int rc = arena ? runner.setup_static_arena(1, budget * 2, 0, 0) :
                               runner.acquire_retained_temp(1, budget * 2, &candidate, &capacity);
        EXPECT_EQ(rc, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
        EXPECT_TRUE(AutoAdmissionState::claims().empty());
        EXPECT_FALSE(runner.holds(runner.direct_runs[1]));
        EXPECT_TRUE(runner.holds(runner.direct_runs[0]));
        EXPECT_EQ(std::memcmp(source, snapshot.data(), extent), 0);
        // Leave a failing negative control safe without hiding the observations.
        runner.drop(source, runner.direct_runs[1]);
        AutoAdmissionState::commit_claims();
    }
    runner.drop(source, runner.direct_runs[0]);
}

namespace {
class PartialQuotaProvisionRunner : public Runner {
public:
    PartialQuotaProvisionRunner() :
        Runner(false, AdmissionMode::FixedGrant) {}
    unsigned provision_calls = 0;
    size_t allocations_before_provision = 0;
    size_t allocations_after_provision = 0;
    size_t bytes_before_provision = 0;
    size_t bytes_after_provision = 0;

    int provision_native_run_resources(uint32_t slot) override {
        ++provision_calls;
        allocations_before_provision = control().successful_allocations;
        bytes_before_provision = charged();
        const int rc = setup_static_arena(native_admission_test::arena_bank(slot), 4 * kUnit, 128 * kUnit, 0);
        allocations_after_provision = control().successful_allocations;
        bytes_after_provision = charged();
        return rc;
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, ManualPartialArenaRefusalReclaimsAfterConfirmedThreadAttachment) {
    PartialQuotaProvisionRunner runner;
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, 64 * kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    EXPECT_FALSE(runner.automatic_admission_enabled());
    Attempt attempt(runner, 0, 1);
    use_caller_preparation(attempt);
    volatile int32_t accepted = 73;
    attempt.descriptor.accepted_state = &accepted;
    attempt.descriptor.accepted_value = 1;
    SimplerWorkspaceReport before{};
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &before, sizeof(before)), 0);
    const int rc = attempt.prepare();
    EXPECT_EQ(rc, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(runner.provision_calls, 1u);
    EXPECT_EQ(runner.allocations_after_provision, runner.allocations_before_provision + 1);
    EXPECT_GT(runner.bytes_after_provision, runner.bytes_before_provision);
    EXPECT_EQ(runner.arena_bank_gm_heap_base(native_admission_test::arena_bank(0)), 0u);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(runner.launch_calls, 0);
    ASSERT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    SimplerWorkspaceReport after{};
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &after, sizeof(after)), 0);
    std::printf(
        "manual-partial-refusal before=%llu after_refusal=%llu allocations=%zu rc=%d\n",
        static_cast<unsigned long long>(before.reserved_bytes), static_cast<unsigned long long>(after.reserved_bytes),
        control().successful_allocations, rc
    );
    EXPECT_LE(after.reserved_bytes, before.reserved_bytes);
    ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &after, sizeof(after)), 0);
    std::printf(
        "manual-partial-refusal after_attached_reclaim=%llu\n", static_cast<unsigned long long>(after.reserved_bytes)
    );
    EXPECT_LE(after.reserved_bytes, before.reserved_bytes);
}

TEST_F(NativeAdmissionTest, ManualPrepareAttachFailureKeepsDeferredBacking) {
    Runner runner(false, AdmissionMode::FixedGrant);
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, 64 * kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope plan(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, 4 * kUnit, 128 * kUnit, 0), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    }
    runner.note_workspace_run_fact(runner.direct_runs[0], WorkspaceManager::RunFact::NoDeviceSubmission);
    runner.retire(0);
    const auto retained = runner.charged();
    ASSERT_GT(retained, 0u);
    Attempt attempt(runner, 0, 20);
    control().attach_rc = -6261;
    EXPECT_EQ(attempt.prepare(), -6261);
    EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.charged(), retained);
    control().attach_rc = 0;
    EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, ManualPartialRefusalKeepsFailedFreeOwnedAndOriginalError) {
    PartialQuotaProvisionRunner runner;
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, 64 * kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 1);
    use_caller_preparation(attempt);
    control().free_rc = -6262;
    EXPECT_EQ(attempt.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(runner.provision_calls, 1u);
    EXPECT_EQ(runner.allocations_after_provision, runner.allocations_before_provision + 1);
    EXPECT_GT(runner.bytes_after_provision, runner.bytes_before_provision);
    EXPECT_EQ(runner.arena_bank_gm_heap_base(native_admission_test::arena_bank(0)), 0u);
    EXPECT_TRUE(attempt.consume_release());
    SimplerWorkspaceReport after{};
    ASSERT_EQ(simpler_get_workspace_report_ctx(&runner, &after, sizeof(after)), 0);
    EXPECT_GT(after.reserved_bytes, 0u);
    EXPECT_GT(after.release_unconfirmed_blocks, 0u);
    EXPECT_EQ(after.proof_unavailable, 1u);
    control().free_rc = 0;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, ManualWorkspaceArenaQuotaReturnsUnavailableBeforeSubmission) {
    Runner runner(false, AdmissionMode::FixedGrant);
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    EXPECT_FALSE(runner.automatic_admission_enabled());
    Attempt attempt(runner, 0, 1);
    use_caller_preparation(attempt);
    volatile int32_t accepted = 73;
    attempt.descriptor.accepted_state = &accepted;
    attempt.descriptor.accepted_value = 1;
    EXPECT_EQ(attempt.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(runner.launch_calls, 0);
    EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, ManualWorkspaceBackendFailureRemainsInternal) {
    Runner runner(false, AdmissionMode::FixedGrant);
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, 64 * kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    EXPECT_FALSE(runner.automatic_admission_enabled());
    Attempt attempt(runner, 0, 1, 4 * kUnit);
    volatile int32_t accepted = 73;
    attempt.descriptor.accepted_state = &accepted;
    attempt.descriptor.accepted_value = 1;
    const auto allocations = control().allocations;
    control().fail_allocation = allocations + 1;
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(control().allocations, allocations + 1);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(runner.launch_calls, 0);
    EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, ManualWorkspaceQuotaRefusalReturnsUnavailableBeforeSubmission) {
    Runner runner(false, AdmissionMode::FixedGrant);
    ASSERT_EQ(simpler_set_workspace_budget_ctx(&runner, kUnit), 0);
    ASSERT_EQ(runner.install_staged_workspace(), 0);
    EXPECT_FALSE(runner.automatic_admission_enabled());
    Attempt attempt(runner, 0, 1, 4 * kUnit);
    volatile int32_t accepted = 73;
    attempt.descriptor.accepted_state = &accepted;
    attempt.descriptor.accepted_value = 1;
    const auto allocations = control().allocations;
    EXPECT_EQ(attempt.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(runner.launch_calls, 0);
    EXPECT_EQ(control().allocations, allocations) << "quota refusal precedes the SDK allocation leaf";
    EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, ReusedSlotReleasesCallerBorrowOnlyAfterItsOwnBoundaryProof) {
    for (bool own_complete : {false, true}) {
        SCOPED_TRACE(own_complete);
        // Unknown owners remain live until this process ends; no cleanup or
        // provider reset is used as a substitute for their boundary proof.
        EXPECT_EXIT(
            ([&] {
                auto require = [](bool condition, int code) {
                    if (!condition) {
                        std::fprintf(stderr, "RESIDENT_BORROW failure=%d\n", code);
                        std::_Exit(code);
                    }
                };
                FencedCompletionRunner runner;
                runner.use_inout_argument();
                ChipWorker worker;
                bind_program_lane(worker, runner);
                worker.wait_run_completion_fn_ = [](void *context, void *storage) {
                    const int rc = simpler_wait_run_completion(context, storage);
                    const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(storage);
                    std::fprintf(
                        stderr, "RESIDENT_BORROW completion_rc=%d physical=%d retired=%d\n", rc,
                        state->physical_complete ? 1 : 0, state->execution_retired ? 1 : 0
                    );
                    return rc;
                };
                worker.device_malloc_ctx_fn_ = device_malloc_ctx;
                worker.device_free_caller_buffer_ctx_fn_ = device_free_caller_buffer_ctx;
                worker.device_borrow_caller_buffers_ctx_fn_ = device_borrow_caller_buffers_ctx;
                worker.device_release_caller_buffers_ctx_fn_ = device_release_caller_buffers_ctx;
                ChipRunLane lane(worker);
                const uint64_t buffer = worker.malloc(256);
                require(buffer != 0 && runner.caller_buffer_count() == 1, 1);
                ChipTensor tensor;
                const uint32_t shape[] = {256};
                tensor.init_external(
                    reinterpret_cast<void *>(buffer), 256, shape, 1, DataType::UINT8, AddressSpace::DEVICE
                );
                ChipStorageTaskArgs args;
                tensor.tag = TensorArgType::INOUT;
                args.add_tensor(tensor);
                CallConfig config{};
                auto actual_state = [&]() {
                    require(worker.native_runs_.size() == 1, 2);
                    return static_cast<NativeRunContext<DeviceRunnerBase> *>(
                        (*worker.native_runs_.begin())->storage.data()
                    );
                };
                auto free_refused = [&]() {
                    try {
                        worker.free(buffer);
                    } catch (const std::runtime_error &error) {
                        return std::string(error.what()).find("still in use by a submitted run") != std::string::npos;
                    }
                    return false;
                };

                ChipRun healthy = lane.submit(1, args, config, PipelineSlotLease{0, 0, 1}, 101, 201);
                require(healthy.launched(), 3);
                const NativeRunIdentity first_identity = actual_state()->active_execution->prepared->identity;
                const auto first_events = runner.boundary_events(first_identity);
                require(first_events[0] != nullptr && first_events[1] != nullptr, 4);
                require(runner.caller_buffer_borrow_count() == 1, 5);
                require(healthy.done(), 6);
                require(
                    actual_state()->physical_complete && actual_state()->execution_retired &&
                        !actual_state()->result_observed,
                    44
                );
                require(
                    control().observed_streams.empty() && program_lane_wait_results.empty() &&
                        program_lane_finalize_results.empty(),
                    45
                );
                require(runner.caller_buffer_borrow_count() == 0 && runner.caller_buffer_retained_count() == 0, 7);
                require(
                    actual_state()->active_execution->prepared->boundary_completion ==
                        RunCompletionFence::Completion::Complete,
                    10
                );
                require(healthy.wait_until(ChipRun::Deadline::max()), 8);
                require(worker.native_runs_.empty() && runner.reservations() == 0, 9);
                require(runner.caller_buffer_count() == 1, 11);

                control().events_complete = false;
                runner.published_error = -100;
                ChipRun failed = lane.submit(1, args, config, PipelineSlotLease{0, 0, 2}, 102, 202);
                require(failed.launched(), 12);
                auto *const failed_state = actual_state();
                const NativeRunIdentity second_identity = failed_state->active_execution->prepared->identity;
                require(second_identity.pipeline_slot == first_identity.pipeline_slot, 13);
                require(second_identity.generation != first_identity.generation, 14);
                require(second_identity.dispatch_id != first_identity.dispatch_id, 16);
                require(runner.boundary_events(second_identity) == first_events, 17);
                const auto &boundary = failed_state->active_execution->prepared->boundary_completion;
                require(boundary == RunCompletionFence::Completion::Pending, 43);
                require(runner.caller_buffer_borrow_count() == 1, 18);
                const size_t observer_cursor = control().observed_streams.size();
                require(!failed.done(), 19);
                require(!failed_state->physical_complete && !failed_state->execution_retired, 20);
                require(boundary == RunCompletionFence::Completion::Pending, 21);
                require(free_refused(), 22);

                control().events_complete = own_complete;
                require(failed.done() == own_complete, 23);
                require(
                    !failed_state->result_observed && control().observed_streams.size() == observer_cursor &&
                        program_lane_wait_results == std::vector<int>{0} &&
                        program_lane_finalize_results == std::vector<int>{0},
                    46
                );
                require(failed_state->physical_complete == own_complete, 24);
                require(failed_state->execution_retired == own_complete, 25);
                require(runner.caller_buffer_borrow_count() == (own_complete ? 0u : 1u), 26);
                control().stream_sync_rc = 507018;
                control().event_wait_rc = own_complete ? 0 : 507018;
                try {
                    (void)failed.wait_until(ChipRun::Deadline::max());
                    std::_Exit(27);
                } catch (const std::runtime_error &error) {
                    require(std::string(error.what()).find("507018") != std::string::npos, 28);
                }
                require(control().observed_streams.size() == observer_cursor + 1, 29);
                require(program_lane_wait_results == std::vector<int>({0, 507018}), 30);
                require(program_lane_finalize_results == std::vector<int>({0, 507018}), 31);
                std::fprintf(
                    stderr,
                    "RESIDENT_BORROW observed own_complete=%d owners=%zu reservations=%zu borrow=%zu retained=%zu\n",
                    own_complete ? 1 : 0, worker.native_runs_.size(), runner.reservations(),
                    runner.caller_buffer_borrow_count(), runner.caller_buffer_retained_count()
                );
                require(worker.native_runs_.size() == (own_complete ? 0u : 1u), 32);
                require(runner.reservations() == (own_complete ? 0u : 1u), 33);
                require(runner.caller_buffer_borrow_count() == 0, 34);
                require(runner.caller_buffer_retained_count() == (own_complete ? 0u : 1u), 35);
                if (own_complete) {
                    worker.free(buffer);
                    require(runner.caller_buffer_count() == 0, 36);
                } else {
                    require(!failed_state->physical_complete && !failed_state->execution_retired, 37);
                    require(free_refused() && runner.caller_buffer_count() == 1, 38);
                }
                const size_t observations = control().observed_streams.size();
                control().stream_sync_rc = 0;
                try {
                    (void)failed.wait_until(ChipRun::Deadline::max());
                    std::_Exit(39);
                } catch (const std::runtime_error &error) {
                    require(std::string(error.what()).find("507018") != std::string::npos, 40);
                }
                require(control().observed_streams.size() == observations, 41);
                std::fprintf(
                    stdout,
                    "RESIDENT_BORROW own_complete=%d generations=[%llu,%llu] "
                    "same_events=1 sdk=507018 owners=%zu reservations=%zu retained=%zu free=%s\n",
                    own_complete ? 1 : 0, static_cast<unsigned long long>(first_identity.generation),
                    static_cast<unsigned long long>(second_identity.generation), worker.native_runs_.size(),
                    runner.reservations(), runner.caller_buffer_retained_count(), own_complete ? "released" : "refused"
                );
                std::fflush(stdout);
                std::_Exit(0);
            }()),
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, LaneObserverErrorsSurviveCompletedProgramDownloads) {
    struct Case {
        const char *name;
        int first_error;
        int second_error;
        bool confirm_first;
    };
    for (const auto &test :
         {Case{"healthy", 0, 0, false}, Case{"confirmed-before-fault", 0, -735, true},
          Case{"distinct-own-error", 507018, -735, false}, Case{"known-poison-native-success", 507018, 0, false}}) {
        SCOPED_TRACE(test.name);
        ASSERT_EQ(control().bytes, 0u);
        control() = {};
        FencedCompletionRunner runner;
        runner.use_inout_argument();
        ChipWorker worker;
        bind_program_lane(worker, runner);
        {
            ChipRunLane lane(worker);
            std::vector<uint8_t> first_host(16384 * sizeof(float), 0x71);
            std::vector<uint8_t> second_host(first_host.size(), 0x71);
            CallConfig config{};
            auto submit = [&](std::vector<uint8_t> &host, uint32_t slot, uint64_t run_id, uint8_t result) {
                ChipTensor tensor;
                const uint32_t shape[] = {static_cast<uint32_t>(host.size())};
                tensor.init_external(host.data(), host.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
                ChipStorageTaskArgs args;
                tensor.tag = TensorArgType::INOUT;
                args.add_tensor(tensor);
                ChipRun run = lane.submit(1, args, config, PipelineSlotLease{slot, 0, 1}, run_id, run_id);
                const auto upload =
                    std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &row) {
                        return row.second == host.data();
                    });
                EXPECT_NE(upload, control().uploads.end());
                if (upload != control().uploads.end()) std::memset(upload->first, result, host.size());
                EXPECT_TRUE(run.done());
                EXPECT_EQ(host, std::vector<uint8_t>(host.size(), result));
                EXPECT_EQ(control().async_downloads.size(), slot + 1u);
                if (!control().async_downloads.empty()) EXPECT_TRUE(control().async_downloads.back().complete);
                return run;
            };
            auto observe = [](ChipRun &run) {
                try {
                    EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
                    return std::string{};
                } catch (const std::runtime_error &error) {
                    return std::string(error.what());
                }
            };
            ChipRun first = submit(first_host, 0, 1, 0x42);
            if (test.confirm_first) EXPECT_TRUE(observe(first).empty());
            ChipRun second = submit(second_host, 1, 2, 0x53);
            if (!test.confirm_first) {
                EXPECT_TRUE(control().observed_streams.empty());
                EXPECT_EQ(control().d2h_calls, 0u);
            }
            control().stream_sync_rc = test.first_error;
            const std::string first_error = observe(first);
            control().stream_sync_rc = test.second_error;
            const std::string second_error = observe(second);
            if (test.first_error != 0) EXPECT_NE(first_error.find(std::to_string(test.first_error)), std::string::npos);
            else EXPECT_TRUE(first_error.empty());
            if (test.second_error != 0) {
                EXPECT_NE(second_error.find(std::to_string(test.second_error)), std::string::npos);
                if (test.first_error != 0)
                    EXPECT_NE(second_error.find(std::to_string(test.first_error)), std::string::npos);
            } else if (test.first_error != 0) {
                EXPECT_NE(second_error.find("507018"), std::string::npos);
                EXPECT_NE(second_error.find("run_id=1 slot=0 generation=1 dispatch_id=1"), std::string::npos);
            } else EXPECT_TRUE(second_error.empty());
            EXPECT_EQ(program_lane_wait_results, (std::vector<int>{test.first_error, test.second_error}));
            EXPECT_EQ(program_lane_finalize_results, (std::vector<int>{test.first_error, test.second_error}));
            EXPECT_TRUE(worker.native_runs_.empty());
            EXPECT_EQ(runner.reservations(), 0u);
            if (test.first_error == 0) EXPECT_EQ(first_host, std::vector<uint8_t>(first_host.size(), 0x42));
            if (test.first_error == 0 && test.second_error == 0)
                EXPECT_EQ(second_host, std::vector<uint8_t>(second_host.size(), 0x53));
            EXPECT_EQ(control().async_downloads.size(), 2u);
            if (test.confirm_first) {
                const size_t observations = control().observed_streams.size();
                EXPECT_TRUE(observe(first).empty());
                EXPECT_EQ(control().observed_streams.size(), observations);
                EXPECT_EQ(first_host, std::vector<uint8_t>(first_host.size(), 0x42));
            }
            if (test.first_error || test.second_error) EXPECT_THROW(lane.close(), std::runtime_error);
            else EXPECT_NO_THROW(lane.close());
        }
        worker.device_ctx_ = nullptr;
    }
}

TEST_F(NativeAdmissionTest, OptionalResultKernelHelperAvoidsPrivateSideEffects) {
    FencedCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    KernelArgsHelper args;
    const size_t allocations = control().allocations;
    const size_t uploads = control().uploads.size();
    ASSERT_EQ(runner.ensure_device_run_result_region(NativeRunIdentity{1, 1, 0}, args, {}), 0);
    EXPECT_EQ(args.args.run_result_data_base, 0u);
    EXPECT_EQ(runner.outstanding_result_count(), 0u);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_EQ(control().uploads.size(), uploads);
    EXPECT_EQ(runner.ensure_device_run_result_region(NativeRunIdentity{}, args, {}), 0);
    EXPECT_NE(runner.ensure_device_run_result_region(NativeRunIdentity{1, 1, 99}, args, {}), 0);
}

TEST_F(NativeAdmissionTest, OptionalResultNativeKernelPreparationsDoNotBindAPrivateRecord) {
    for (const bool caller_owned : {false, true}) {
        SCOPED_TRACE(caller_owned);
        FencedCompletionRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 94003 + static_cast<uint64_t>(caller_owned));
        use_caller_preparation(attempt);
        attempt.caller_owned = caller_owned;
        ASSERT_EQ(attempt.prepare(), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.run_result_data_base, 0u);
        EXPECT_FALSE(runner.result_region().retain_evidence);
        const size_t downloads = control().d2h_calls;
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        EXPECT_EQ(control().d2h_calls, downloads);
    }
}

TEST_F(NativeAdmissionTest, FailedPrepareReportsResultFreeFailureAndKeepsItRetryable) {
    class FailedPrepareRunner : public FencedCompletionRunner {
    public:
        std::weak_ptr<OnboardRunResult> failed;
        int prepare_execution(
            Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
            std::unique_ptr<PreparedExecution> *out
        ) override {
            const int rc = FencedCompletionRunner::prepare_execution(runtime, config, slot, identity, out);
            if (rc != 0) return rc;
            const auto &result = (*out)->kernel_args.run_result;
            failed = result;
            set_result_retain_evidence(result);
            control().selected_free = result->lease.device_ptr();
            return -4311;
        }
    } runner;
    control().selected_free_rc = -919;
    auto restore = RAIIScopeGuard([&] {
        control().selected_free_rc = 0;
    });
    Attempt attempt(runner, 0, 94009);
    EXPECT_EQ(attempt.prepare(), -919);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    EXPECT_FALSE(attempt.consume_release());
    EXPECT_FALSE(runner.failed.expired());
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_TRUE(runner.failed.expired());
}

TEST_F(NativeAdmissionTest, ReportedPoolIdleGrowthPreservesFreeFailureClassification) {
    MemoryAllocator allocator;
    ReportedPool pool(allocator);
    ReportedPool::Lease first, next;
    ASSERT_EQ(pool.acquire(0, 64, first), 0);
    control().selected_free = first.device_ptr();
    ASSERT_EQ(pool.recycle(0, first), 0);
    control().selected_free_rc = -918;
    auto restore = RAIIScopeGuard([&] {
        control().selected_free_rc = 0;
    });
    bool free_failure = false;
    EXPECT_EQ(pool.acquire(0, 128, next, &free_failure), -918);
    EXPECT_TRUE(free_failure);
    EXPECT_EQ(pool.idle_device_ptr(), control().selected_free);
    EXPECT_EQ(next.device_ptr(), nullptr);
    EXPECT_EQ(allocator.get_allocation_count(), 1u);
    control().selected_free_rc = 0;
    ASSERT_EQ(pool.acquire(0, 128, next, &free_failure), 0);
    EXPECT_FALSE(free_failure);
    EXPECT_EQ(pool.release(next), 0);
    EXPECT_EQ(pool.finalize(), 0);
}

TEST_F(NativeAdmissionTest, OptionalResultProgramAllocationFailureKeepsItsOriginalErrorAndCleanup) {
    class FailedResultRunner : public FencedCompletionRunner {
    public:
        int prepare_execution(
            Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
            std::unique_ptr<PreparedExecution> *out
        ) override {
            control().fail_allocation = control().allocations + 1;
            return FencedCompletionRunner::prepare_execution(runtime, config, slot, identity, out);
        }
    } runner;
    Attempt attempt(runner, 0, 94007);
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(control().d2h_calls, 0u);
}

TEST_F(NativeAdmissionTest, OptionalResultKernelObserverErrorRemainsTheOriginalSignedCode) {
    EXPECT_EXIT(
        {
            class CallerRunner : public FencedCompletionRunner {
            public:
                LaunchTransactionResult
                launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
                    auto result = FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
                    if (result.rc == 0) result.rc = queue_caller_exit(prepared);
                    return result;
                }
            } runner;
            if (initialize_capture_runner(runner) != 0) std::_Exit(1);
            Attempt attempt(runner, 0, 94008);
            use_caller_preparation(attempt);
            attempt.caller_owned = false;
            if (attempt.prepare() != 0) std::_Exit(2);
            auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
            if (state->prepared_execution->kernel_args.args.run_result_data_base != 0) std::_Exit(3);
            int caller;
            if (simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr) != 0) std::_Exit(4);
            if (simpler_poll_run(&runner, attempt.storage) != SIMPLER_NATIVE_RUN_POLL_COMPLETE) std::_Exit(5);
            control().stream_sync_rc = -946;
            if (simpler_wait_run(&runner, attempt.storage) != -946) std::_Exit(6);
            control().stream_sync_rc = 0;
            if (simpler_wait_run(&runner, attempt.storage) != -946) std::_Exit(7);
            if (simpler_finalize_run(&runner, attempt.storage) != -946) std::_Exit(8);
            if (control().d2h_calls != 0) std::_Exit(9);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, HostBindMeasurementFinalizesWithoutSubmissionAndReleasesItsSlot) {
    FencedCompletionRunner runner;
    runner.use_inout_argument();
    const auto path = std::filesystem::temp_directory_path() / ("simpler-bind-only-" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(path));
    diagnostic_path = path.string();
    for (uint64_t epoch = 10; epoch < 12; ++epoch) {
        Attempt call(runner, 0, epoch);
        std::strncpy(call.config.output_prefix, diagnostic_path.c_str(), sizeof(call.config.output_prefix) - 1);
        ASSERT_EQ(call.prepare(), 0);
        const auto original = call.bytes;
        const auto reads = control().d2h_calls;
        auto *records = runner.host_phase_pool_arm(0, true);
        ASSERT_NE(records, nullptr);
        host_phase_pool_append(records, HostPhaseKind::OrchSubmitTask, 100, 150, epoch, 0);
        runner.host_phase_pool_finish(0, 1, epoch);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_EQ(control().d2h_calls, reads);
        EXPECT_EQ(call.bytes, original);
        EXPECT_EQ(runner.launch_calls, 0);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(runner.reservations(), 0u);
        EXPECT_TRUE(call.empty());
    }
    std::ifstream artifact(std::filesystem::path(diagnostic_path) / "host_phase_records.jsonl");
    ASSERT_TRUE(artifact.is_open());
    const std::string contents{std::istreambuf_iterator<char>(artifact), std::istreambuf_iterator<char>()};
    for (const auto *marker : {"\"inv\": 10,", "\"inv\": 11,"}) {
        const auto first = contents.find(marker);
        ASSERT_NE(first, std::string::npos);
        EXPECT_EQ(contents.find(marker, first + 1), std::string::npos);
    }
}

TEST_F(NativeAdmissionTest, HostBindExportFailureStillReleasesThePreparedSlot) {
    FencedCompletionRunner runner;
    // Keep the prefix in short-string storage so the fault targets artifact
    // construction after the run has released its bindings.
    const auto path = "bind-" + std::to_string(getpid());
    ASSERT_TRUE(std::filesystem::create_directory(path));
    diagnostic_path = path;
    Attempt call(runner, 0, 10);
    std::strncpy(call.config.output_prefix, diagnostic_path.c_str(), sizeof(call.config.output_prefix) - 1);
    ASSERT_EQ(call.prepare(), 0);
    auto *records = runner.host_phase_pool_arm(0, true);
    ASSERT_NE(records, nullptr);
    host_phase_pool_append(records, HostPhaseKind::OrchSubmitTask, 100, 150, 10, 0);
    runner.host_phase_pool_finish(0, 1, 10);
    refuse_next_host_allocation = true;
    const int status = simpler_finalize_run(&runner, call.storage);
    EXPECT_FALSE(std::exchange(refuse_next_host_allocation, false));
    EXPECT_EQ(status, 0);
    EXPECT_TRUE(call.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.launch_calls, 0);
}

TEST_F(NativeAdmissionTest, NormalLaunchAlwaysSubmitsAndDeliversOutputs) {
    const char *variable = "SIMPLER_SKIP_DEVICE_RUN";
    const char *previous_value = std::getenv(variable);
    const std::optional<std::string> saved = previous_value ? std::optional<std::string>(previous_value) : std::nullopt;
    auto restore = RAIIScopeGuard([&] {
        if (saved) setenv(variable, saved->c_str(), 1);
        else unsetenv(variable);
    });
    FencedCompletionRunner runner;
    runner.use_inout_argument();
    uint64_t epoch = 10;
    for (const auto *value : {"0", "1"}) {
        ASSERT_EQ(setenv(variable, value, 1), 0);
        Attempt call(runner, 0, epoch++);
        ASSERT_EQ(call.prepare(), 0);
        const int previous_launches = runner.launch_calls;
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        EXPECT_EQ(runner.launch_calls, previous_launches + 1);
        const auto output = std::find_if(control().uploads.rbegin(), control().uploads.rend(), [&](const auto &row) {
            return row.second == call.bytes.data();
        });
        ASSERT_NE(output, control().uploads.rend());
        std::memset(output->first, 0x42, call.bytes.size());
        control().events_complete = false;
        int complete = 1;
        ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
        EXPECT_EQ(complete, 0);
        control().events_complete = true;
        ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
        ASSERT_EQ(complete, 1);
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));
        EXPECT_TRUE(call.empty());
    }
}

class JoinRunner : public Runner {
public:
    void record_predecessor(const NativeRunIdentity &identity) {
        auto &fence = run_fence(identity.pipeline_slot);
        ASSERT_EQ(fence.arm(identity), 0);
        ASSERT_EQ(fence.record(identity, RunCompletionFence::StreamRole::Aicpu, this, true), 0);
    }
};

TEST_F(NativeAdmissionTest, JoinedLaunchReportsOnlyFatalPredecessorQueryErrors) {
    for (const int status : {-764, 507015}) {
        SCOPED_TRACE(status);
        JoinRunner runner;
        if (!supports_joined_native_launch_ctx(&runner)) GTEST_SKIP() << "runtime has no joined launch";
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        Attempt pred(runner, 0, 10), succ(runner, 1, 20);
        pred.descriptor.joinable_boundary = 1;
        ASSERT_EQ(pred.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, pred.storage), 0);
        ASSERT_EQ(succ.prepare(), 0);
        runner.record_predecessor(static_cast<NativeRunContext<DeviceRunnerBase> *>(pred.storage)->identity());
        control().query_event_rc = status;
        const int expected = status == 507015 ? status : 0;
        EXPECT_EQ(simpler_launch_run_joined(&runner, succ.storage, pred.storage), expected);
        control().query_event_rc = 0;
        EXPECT_EQ(runner.launch_calls, 2);
        EXPECT_EQ(runner.program_fatal_code(), expected);
        if (expected) EXPECT_EQ(simpler_finalize_run(&runner, succ.storage), expected);
    }
}

TEST_F(NativeAdmissionTest, DirectJoinedLaunchChecksDiagnosticsOnEitherRun) {
    enum class Diagnostic { Off, CoreSwimlane, Pmu };
    const auto configure = [](CallConfig &config, Diagnostic channel) {
        config.enable_core_swimlane = channel == Diagnostic::CoreSwimlane;
        config.enable_pmu = channel == Diagnostic::Pmu;
    };
    for (const auto &[before, after] :
         {std::pair{Diagnostic::Off, Diagnostic::Off}, std::pair{Diagnostic::CoreSwimlane, Diagnostic::Off},
          std::pair{Diagnostic::Off, Diagnostic::CoreSwimlane},
          std::pair{Diagnostic::CoreSwimlane, Diagnostic::CoreSwimlane}, std::pair{Diagnostic::Pmu, Diagnostic::Off},
          std::pair{Diagnostic::Off, Diagnostic::Pmu}, std::pair{Diagnostic::Pmu, Diagnostic::Pmu},
          std::pair{Diagnostic::CoreSwimlane, Diagnostic::Pmu}}) {
        SCOPED_TRACE(
            ::testing::Message() << "predecessor=" << static_cast<int>(before)
                                 << ", successor=" << static_cast<int>(after)
        );
        JoinRunner runner;
        if (!supports_joined_native_launch_ctx(&runner)) GTEST_SKIP() << "runtime has no joined launch";
        Attempt pred(runner, 0, 10), succ(runner, 1, 20);
        configure(pred.config, before);
        configure(succ.config, after);
        pred.descriptor.joinable_boundary = 1;
        ASSERT_EQ(pred.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, pred.storage), 0);
        ASSERT_EQ(succ.prepare(), 0);
        auto *pred_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(pred.storage);
        runner.record_predecessor(pred_state->identity());
        EXPECT_EQ(supports_joined_diagnostic_launch_ctx(&runner, succ.storage, pred.storage), 0);
        if (before == Diagnostic::Off && after == Diagnostic::Off) {
            EXPECT_EQ(simpler_launch_run_joined(&runner, succ.storage, pred.storage), 0);
            EXPECT_EQ(runner.launch_calls, 2);
            continue;
        }
        EXPECT_EQ(simpler_launch_run_joined(&runner, succ.storage, pred.storage), PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.launch_calls, 1);
        ASSERT_EQ(simpler_finalize_run(&runner, pred.storage), 0);
        ASSERT_EQ(simpler_launch_run(&runner, succ.storage), 0);
        EXPECT_EQ(runner.launch_calls, 2);
    }
}

TEST_F(NativeAdmissionTest, SuccessfulExplicitObservationDoesNotReadThePrivateResult) {
    FencedCompletionRunner runner;
    Attempt active(runner, 0, 10);
    ASSERT_EQ(active.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    for (int poll = 0; poll != 3; ++poll) {
        EXPECT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
    }
    EXPECT_EQ(simpler_wait_run(&runner, active.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(simpler_wait_run(&runner, active.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(active.empty());
}

TEST_F(NativeAdmissionTest, BlockingPhysicalProgressDoesNotPerformTheStrongObserver) {
    FencedCompletionRunner runner;
    Attempt first(runner, 0, 10);
    ASSERT_EQ(first.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, first.storage), 0);
    EXPECT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(control().observed_streams.empty());
    Attempt successor(runner, 0, 20);
    ASSERT_EQ(successor.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, successor.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, successor.storage), 0);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(simpler_finalize_run(&runner, successor.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 4u);
    EXPECT_EQ(control().d2h_calls, 0u);
}

TEST_F(NativeAdmissionTest, SuccessfulObservationDoesNotRequireAPrivateTerminalPublication) {
    FencedCompletionRunner runner;
    runner.publish_success = false;
    Attempt active(runner, 0, 10);
    ASSERT_EQ(active.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    EXPECT_EQ(simpler_wait_run(&runner, active.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), 0);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(active.empty());
}

class ProgramUploadLaunchRunner : public DeviceRunner {
public:
    ProgramUploadLaunchRunner() {
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        EXPECT_EQ(resolve_worker_layout_impl(test_runtime_env(), worker_layout_, &kernel_contract_), 0);
        EXPECT_TRUE(set_run_resource_grant(2));
        static int binary;
        aicore_bin_handle_ = &binary;
        callables_[1].residency_generation = 1;
    }
    int prepare_persistent_streams() {
        const int rc = create_program_stream(&stream_aicpu_);
        return rc != 0 ? rc : create_program_stream(&stream_aicore_);
    }
    int prepare_launch(PreparedExecution &prepared) {
        prepared.runtime->set_worker_count(cores_per_blockdim_);
        prepared.runtime->set_active_callable_id(1);
        prepared.num_aicore = cores_per_blockdim_;
        prepared.launch_aicpu_num = 2;
        prepared.joinable_boundary = true;
        const int rc = init_runtime_args_with_metadata(
            *prepared.runtime, prepared.kernel_args, slot_persistent_args(prepared.pipeline_slot)
        );
        return rc != 0 ? rc : prepare_submission_resources(prepared);
    }
    void *boundary(const NativeRunIdentity &id) {
        return run_fence(id.pipeline_slot).boundary_event(id, RunCompletionFence::StreamRole::Aicpu);
    }
    using DeviceRunnerBase::discharge_boundary_waits;
    using DeviceRunnerBase::ensure_device_run_result_region;
    using DeviceRunnerBase::poll_run_fence;
    using DeviceRunnerBase::retire_run_fence;
};

TEST_F(NativeAdmissionTest, ProgramRefusesUnverifiedStopBeforeEnqueue) {
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    auto &transport = control();
    for (int failure : {-371, -372, static_cast<int>(PTO_RUNTIME_ERR_UNSUPPORTED)}) {
        Runtime runtime;
        const NativeRunIdentity id{1, 1, 0};
        auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        ASSERT_EQ(runner.prepare_launch(*run), 0);
        transport.set_failure_mode_rc = failure == -371 ? failure : 0;
        transport.failure_mode_rc = failure == -372 ? failure : 0;
        transport.failure_mode = 0;
        auto outcome = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
        ASSERT_EQ(outcome.rc, failure);
        EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
        EXPECT_EQ(transport.stream_create_calls, transport.stream_destroy_calls);
    }
}

TEST_F(NativeAdmissionTest, ProgramCompletionNeedsNoStatusTransferWithOrWithoutCallerStream) {
    for (bool caller_bound : {false, true}) {
        control().retired = false;
        ProgramUploadLaunchRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.prepare_persistent_streams(), 0);
        Runtime runtime;
        const NativeRunIdentity id{1, 1, 0};
        auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        run->resources_owned = true;
        int caller;
        if (caller_bound) run->caller_stream = &caller;
        ASSERT_EQ(runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx), 0);
        const auto result = run->kernel_args.run_result;
        ASSERT_EQ(runner.prepare_launch(*run), 0);
        control().aicore_launch = [](void *) {
            return 0;
        };
        control().aicpu_payload = [](void *, void *, size_t, const std::string &) {
            return 0;
        };
        const auto downloads = control().d2h_calls;
        const auto async_downloads = control().async_downloads.size();
        const auto clears = control().async_memset_calls;
        auto outcome = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
        ASSERT_EQ(outcome.rc, 0);
        EXPECT_EQ(runner.drain_execution(*outcome.active).combined(), 0);
        EXPECT_EQ(control().d2h_calls, downloads);
        EXPECT_EQ(control().async_downloads.size(), async_downloads);
        EXPECT_EQ(control().async_memset_calls, clears);
        EXPECT_EQ(control().observed_streams.size(), caller_bound ? 2U : 0U);
        control().observed_streams.clear();
        EXPECT_EQ(runner.device_run_result_read_status(result), RunRecordRead::NotAttempted);
        EXPECT_EQ(runner.release_device_run_result(result, true, true), 0);
        outcome.active.reset();
        EXPECT_EQ(runner.finalize(), 0);
    }
}

class ReadyEventRetirementRunner : public Runner {
public:
    ReadyEventRetirementRunner() { timeout_config_.stream_sync_timeout_ms = 6000; }
};

TEST_F(NativeAdmissionTest, ProgramRetiresReadyBoundaryEventsOnceWithoutExtraTransfers) {
    ReadyEventRetirementRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    using Role = RunCompletionFence::StreamRole;
    using Completion = RunCompletionFence::Completion;
    auto &fence = *runner.result_storage().fence;
    const NativeRunIdentity first{1, 1, 0};
    int streams[2];
    ASSERT_EQ(fence.arm(first), 0);
    for (const auto role : {Role::Aicore, Role::Aicpu}) {
        fence.note_kernel_submitted(first, role);
        ASSERT_EQ(fence.record(first, role, &streams[static_cast<size_t>(role)]), 0);
    }
    const std::vector<void *> events{
        fence.boundary_event(first, Role::Aicore), fence.boundary_event(first, Role::Aicpu)
    };
    const auto created = control().event_create_calls;
    const auto downloaded = control().d2h_calls;
    const auto async_downloaded = control().async_downloads.size();
    std::vector<void *> retired;
    control().event_wait_hook = [&](void *event, int32_t timeout_ms) {
        EXPECT_EQ(timeout_ms, 6000);
        retired.push_back(event);
        return 0;
    };
    control().events_complete = false;
    EXPECT_EQ(fence.poll(first), Completion::Pending);
    EXPECT_TRUE(retired.empty());
    control().events_complete = true;
    bool observed = false;
    EXPECT_EQ(fence.query_boundary(first, Role::Aicpu, &observed), 0);
    EXPECT_TRUE(observed);
    EXPECT_EQ(fence.query_boundary(first, Role::Aicpu, &observed), 0);
    EXPECT_TRUE(observed);
    EXPECT_TRUE(retired.empty());
    EXPECT_EQ(fence.poll(first), Completion::Complete);
    EXPECT_EQ(retired, events);
    EXPECT_EQ(fence.poll(first), Completion::Complete);
    EXPECT_EQ(fence.wait(first, 6000), 0);
    EXPECT_EQ(retired, events);
    ASSERT_EQ(fence.retire(first), 0);

    const NativeRunIdentity next{2, 2, 0};
    ASSERT_EQ(fence.arm(next), 0);
    for (const auto role : {Role::Aicore, Role::Aicpu}) {
        fence.note_kernel_submitted(next, role);
        ASSERT_EQ(fence.record(next, role, &streams[static_cast<size_t>(role)]), 0);
    }
    EXPECT_EQ(fence.poll(next), Completion::Complete);
    const std::vector<void *> both_runs{events[0], events[1], events[0], events[1]};
    EXPECT_EQ(retired, both_runs);
    EXPECT_EQ(control().event_create_calls, created);
    EXPECT_EQ(control().d2h_calls, downloaded);
    EXPECT_EQ(control().async_downloads.size(), async_downloaded);
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_EQ(control().device_waits, 0);
    EXPECT_EQ(runner.program_fatal_code(), 0);
    ASSERT_EQ(fence.retire(next), 0);
    control().event_wait_hook = {};
}

TEST_F(NativeAdmissionTest, KernelAndStreamCompletionQueriesDoNotRetireReadyEvents) {
    const auto exercise = [](Runner &runner) {
        using Role = RunCompletionFence::StreamRole;
        using Completion = RunCompletionFence::Completion;
        auto &fence = *runner.result_storage().fence;
        const NativeRunIdentity id{1, 1, 0};
        int streams[2];
        ASSERT_EQ(fence.arm(id), 0);
        for (const auto role : {Role::Aicore, Role::Aicpu}) {
            fence.note_kernel_submitted(id, role);
            ASSERT_EQ(fence.record(id, role, &streams[static_cast<size_t>(role)]), 0);
        }
        const auto created = control().event_create_calls;
        const auto stream_waits = control().observed_streams.size();
        size_t waits = 0;
        control().event_wait_hook = [&](void *, int32_t) {
            ++waits;
            return 507015;
        };
        control().events_complete = false;
        EXPECT_EQ(fence.poll(id), Completion::Pending);
        control().events_complete = true;
        EXPECT_EQ(fence.poll(id), Completion::Complete);
        EXPECT_EQ(fence.poll(id), Completion::Complete);
        EXPECT_EQ(waits, 0u);
        EXPECT_EQ(control().event_create_calls, created);
        EXPECT_EQ(control().observed_streams.size(), stream_waits);
        EXPECT_EQ(runner.program_fatal_code(), 0);
        ASSERT_EQ(fence.retire(id), 0);
        control().event_wait_hook = {};
    };
    {
        ReadyEventRetirementRunner kernel;
        ASSERT_EQ(initialize_capture_runner(kernel), 0);
        exercise(kernel);
    }
    {
        class StreamCompletionRunner : public ReadyEventRetirementRunner {
        public:
            bool uses_program_event_completion() const override { return false; }
        } runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        exercise(runner);
    }
}

TEST_F(NativeAdmissionTest, ProgramReadyEventFailuresKeepFirstErrorAndUnprovedResources) {
    const auto exercise = [](bool query_error) {
        ReadyEventRetirementRunner runner;
        if (runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) != 0) std::_Exit(1);
        using Role = RunCompletionFence::StreamRole;
        using Completion = RunCompletionFence::Completion;
        const NativeRunIdentity id{1, 1, 0};
        KernelArgsHelper args;
        if (runner.ensure_device_run_result_region(id, args, {}) != 0) std::_Exit(2);
        void *address = args.run_result->lease.device_ptr();
        auto &fence = *runner.result_storage().fence;
        int streams[2];
        if (fence.arm(id) != 0) std::_Exit(3);
        for (const auto role : {Role::Aicore, Role::Aicpu}) {
            fence.note_kernel_submitted(id, role);
            if (fence.record(id, role, &streams[static_cast<size_t>(role)]) != 0) std::_Exit(4);
        }
        RunCompletionFence::WaitReference reference;
        if (fence.reserve_wait_reference(id, Role::Aicore, Role::Aicpu, &reference) != 0 ||
            fence.commit_wait_reference(reference) != 0)
            std::_Exit(5);
        auto &transport = control();
        const auto created = transport.event_create_calls;
        const auto destroyed = transport.event_destroy_calls;
        const auto downloads = transport.d2h_calls;
        void *const core_event = fence.boundary_event(id, Role::Aicore);
        size_t waits = 0;
        transport.event_wait_hook = [&](void *event, int32_t timeout_ms) {
            if (event != core_event || timeout_ms != 6000) std::_Exit(6);
            ++waits;
            return 507015;
        };
        transport.query_event_rc = query_error ? 507015 : 0;
        transport.events_complete = true;
        if (fence.poll(id) != Completion::Error) std::_Exit(7);
        if (waits != (query_error ? 0U : 1U)) std::_Exit(8);
        if (runner.program_fatal_code() != 507015 || runner.accepts_new_run()) std::_Exit(9);
        if (fence.boundary_error(id, Role::Aicore) != 507015) std::_Exit(10);
        transport.query_event_rc = 507018;
        bool complete = true;
        if (fence.query_boundary(id, Role::Aicore, &complete) != 507018 || complete) std::_Exit(11);
        if (runner.program_fatal_code() != 507015 || fence.poll(id) != Completion::Error) std::_Exit(12);
        if (waits != (query_error ? 0U : 1U)) std::_Exit(13);
        if (runner.release_device_run_result(args.run_result, false) != 0 ||
            args.run_result->lease.device_ptr() != address || runner.outstanding_result_count() != 1)
            std::_Exit(14);
        if (fence.retire(id) == 0 || fence.release() == 0 || !reference.valid() ||
            fence.committed_wait_count(Role::Aicore) != 1)
            std::_Exit(15);
        Attempt refused(runner, 1, 2);
        if (refused.prepare() == 0 || !refused.empty()) std::_Exit(16);
        if (transport.event_create_calls != created || transport.event_destroy_calls != destroyed ||
            transport.d2h_calls != downloads || !transport.observed_streams.empty() || transport.device_waits != 0)
            std::_Exit(17);
        std::_Exit(0);
    };
    for (bool query_error : {false, true}) {
        SCOPED_TRACE(query_error);
        EXPECT_EXIT(exercise(query_error), ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(NativeAdmissionTest, ProgramLatchesFirstEventErrorAndRefusesFurtherAdmission) {
    // The failed device still owns the run, including its stream and buffer leases.
    for (const int status : {107022, 507014, 507015, 507017, 507018}) {
        SCOPED_TRACE(status);
        EXPECT_EXIT(
            {
                ProgramUploadLaunchRunner runner;
                if (runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) != 0) std::_Exit(1);
                Runtime runtime;
                const auto id = (NativeRunIdentity{1, 1, 0});
                auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
                run->resources_owned = true;
                if (runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx) != 0) std::_Exit(10);
                if (runner.prepare_launch(*run) != 0) std::_Exit(2);
                auto &transport = control();
                transport.defer_downloads = true;
                transport.aicore_launch = [](void *) {
                    return 0;
                };
                transport.aicpu_payload = [](void *, void *, size_t, const std::string &) {
                    return 0;
                };
                auto outcome = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
                if (outcome.rc != 0) std::_Exit(3);
                transport.query_event_rc = status;
                if (runner.poll_execution(*outcome.active) != SIMPLER_NATIVE_RUN_POLL_ERROR) std::_Exit(4);
                if (runner.program_fatal_code() != status || runner.accepts_new_run()) std::_Exit(5);
                transport.query_event_rc = 0;
                transport.event_wait_rc = 507018;
                if (runner.wait_execution_proofs(*outcome.active) != status) std::_Exit(8);
                auto drained = runner.drain_execution(*outcome.active);
                if (drained.combined() != status || drained.physical_complete) std::_Exit(6);
                if (!transport.observed_streams.empty() || runner.program_fatal_code() != status) std::_Exit(7);
                if (transport.device_waits != 0) std::_Exit(9);
                if (!transport.async_downloads.empty()) std::_Exit(11);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

#ifndef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, FatalSdmaCloseObservesOnlyNewOwnAicpuFaultsDuringTheSingleDeviceDrain) {
    struct SdmaRunner : ProgramUploadLaunchRunner {
        using DeviceRunnerBase::acquire_device_fault_monitor;
        using DeviceRunnerBase::ensure_dma_workspace_provisioned;
        using DeviceRunnerBase::run_stream_ids_;
        using DeviceRunnerBase::timeout_config_;
    };
    DeviceFaultMonitor monitor({});
    auto *previous = device_fault_monitor();
    auto &log = HostLogger::get_instance();
    const auto level = static_cast<simpler::log::LogLevel>(log.level());
    auto restore = RAIIScopeGuard([&] {
        simpler_bind_device_fault_monitor(previous);
        log.set_level(level, true);
    });
    simpler_bind_device_fault_monitor(&monitor);
    log.set_level(simpler::log::LogLevel::WARN, true);
    for (bool fresh : {false, true}) {
        SCOPED_TRACE(fresh);
        control() = {};
        SdmaRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.ensure_dma_workspace_provisioned(), 0);
        ASSERT_EQ(runner.acquire_device_fault_monitor(), 0);
        runner.run_stream_ids_.note(45);
        runner.timeout_config_.stream_sync_timeout_ms = fresh ? 1000 : 10;
        runner.note_program_sdk_error(ACL_ERROR_RT_AICORE_EXCEPTION);
        monitor.report({0, 45, 0, ACL_ERROR_RT_AICPU_EXCEPTION, 0});  // Already queued before the drain.
        control().device_wait_hook = [&](int32_t timeout) {
            EXPECT_EQ(timeout, runner.stream_sync_timeout_ms());
            monitor.report({1, 45, 0, ACL_ERROR_RT_AICPU_EXCEPTION, 0});
            monitor.report({0, 46, 0, ACL_ERROR_RT_AICPU_EXCEPTION, 0});
            monitor.report({0, 45, 0, ACL_ERROR_RT_AICORE_EXCEPTION, 0});
            if (fresh) monitor.report({0, 45, 0, ACL_ERROR_RT_AICPU_EXCEPTION, 0});
            return ACL_ERROR_RT_AICORE_EXCEPTION;
        };
        int resets = 0;
        control().force_reset_hook = [&] {
            EXPECT_EQ(control().device_waits, 1);
            ++resets;
            return 0;
        };
        testing::internal::CaptureStderr();
        const int rc = finalize_device(&runner);
        EXPECT_TRUE(log.flush());
        const auto messages = testing::internal::GetCapturedStderr();
        EXPECT_EQ(rc, 0) << messages;
        EXPECT_NE(messages.find(fresh ? "AICPU notice=1" : "AICPU notice=0"), std::string::npos) << messages;
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        EXPECT_EQ(resets, 1);
        EXPECT_EQ(control().device_waits, 1);
        EXPECT_TRUE(control().observed_streams.empty());
    }
}
#endif

TEST_F(NativeAdmissionTest, ProgramLatchesStreamErrorBeforeDiagnosticReadAcrossSlots) {
    const auto exercise = [](int sync_rc) {
        ProgramUploadLaunchRunner runner;
        if (runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) != 0 || runner.prepare_persistent_streams() != 0)
            std::_Exit(1);
        auto &transport = control();
        // Neither a Stream error nor a pending boundary proves the result DMA is readable.
        transport.events_complete = false;
        transport.defer_downloads = true;
        transport.aicore_launch = [](void *) {
            return 0;
        };
        transport.aicpu_payload = [](void *, void *, size_t, const std::string &) {
            return 0;
        };
        int caller_stream = 0;
        std::array<Runtime, 2> runtimes;
        std::array<DeviceRunnerBase::LaunchOutcome, 2> launches;
        for (uint32_t slot = 0; slot < runtimes.size(); ++slot) {
            const NativeRunIdentity id{slot + 1, slot + 1, slot};
            auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtimes[slot], CallConfig{}, slot);
            run->resources_owned = true;
            if (runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx) != 0) std::_Exit(2);
            if (runner.prepare_launch(*run) != 0) std::_Exit(3);
            if (slot == 0) run->caller_stream = &caller_stream;
            launches[slot] = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
            if (launches[slot].rc != 0 || !launches[slot].active) std::_Exit(4);
        }
        const auto &first = *launches[0].active->prepared;
        const auto *record = reinterpret_cast<const void *>(first.kernel_args.args.run_result_data_base);
        const int fatal = sync_rc == 507015 ? sync_rc : 0;
        transport.stream_sync_hook = [&] {
            const auto &streams = transport.observed_streams;
            transport.stream_sync_rc = !streams.empty() && streams.back() == first.streams.aicore ? sync_rc : 0;
        };
        bool diagnosed = false;
        bool classified = false;
        transport.download_hook = [&](const void *source) {
            if (source != record) return 0;
            // The outer recovery handler has not yet seen the stream failure.
            if (!diagnosed)
                classified = runner.program_fatal_code() == fatal && runner.accepts_new_run() == (fatal == 0);
            diagnosed = true;
            return fatal ? 507018 : 0;
        };
        if (runner.drain_execution(*launches[0].active).combined() != sync_rc || !diagnosed) std::_Exit(6);
        if (runner.program_fatal_code() != fatal) std::_Exit(7);
        if (!classified) std::_Exit(5);
        if (fatal && (runner.accepts_new_run() || runner.wait_execution_proofs(*launches[1].active) != fatal))
            std::_Exit(8);
        std::_Exit(0);
    };
    for (const int sync_rc : {507015, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT}) {
        SCOPED_TRACE(sync_rc);
        EXPECT_EXIT(exercise(sync_rc), ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(NativeAdmissionTest, ProgramAuxiliaryConsumptionQueriesDoNotRetireEvents) {
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    auto &transport = control();
    transport.events_complete = false;
    transport.aicore_launch = [](void *) {
        return 0;
    };
    transport.aicpu_payload = [](void *, void *, size_t, const std::string &) {
        return 0;
    };
    std::array<Runtime, 2> runtimes;
    std::array<DeviceRunnerBase::LaunchOutcome, 2> launches;
    for (uint32_t slot = 0; slot < runtimes.size(); ++slot) {
        const NativeRunIdentity id{slot + 1, slot + 1, slot};
        auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtimes[slot], CallConfig{}, slot);
        run->resources_owned = true;
        ASSERT_EQ(runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx), 0);
        ASSERT_EQ(runner.prepare_launch(*run), 0);
        if (slot == 1) run->join = {launches[0].active.get(), launches[0].active->prepared->identity};
        launches[slot] = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
        ASSERT_EQ(launches[slot].rc, 0);
        ASSERT_NE(launches[slot].active, nullptr);
    }
    std::vector<void *> retired;
    transport.event_wait_hook = [&](void *event, int32_t) {
        retired.push_back(event);
        return 0;
    };
    transport.events_complete = true;
    for (auto &launch : launches)
        ASSERT_EQ(runner.poll_execution(*launch.active), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(retired.size(), 4u);
    EXPECT_EQ(std::unordered_set<void *>(retired.begin(), retired.end()).size(), 4u);
    const auto owner_retirements = retired;
    ASSERT_NE(runner.queued_boundary_wait_count(), 0u);
    for (auto &launch : launches)
        ASSERT_EQ(runner.discharge_boundary_waits(*launch.active->prepared, true), 0);
    EXPECT_EQ(runner.queued_boundary_wait_count(), 0u);
    EXPECT_EQ(retired, owner_retirements);
    for (auto &launch : launches) {
        const auto result = launch.active->prepared->kernel_args.run_result;
        EXPECT_EQ(runner.drain_execution(*launch.active).combined(), 0);
        EXPECT_EQ(runner.release_device_run_result(result, true, true), 0);
        launch.active.reset();
    }
    EXPECT_EQ(retired, owner_retirements);
    EXPECT_TRUE(transport.observed_streams.empty());
    EXPECT_EQ(runner.program_fatal_code(), 0);
    transport.event_wait_hook = {};
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ProgramLatchesFirstJoinedEventErrorAcrossSlotsWithoutExplicitObservation) {
    const auto exercise = [](bool post_enqueue, int next_rc) {
        ProgramUploadLaunchRunner runner;
        if (runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) != 0) std::_Exit(1);
        auto &transport = control();
        transport.events_complete = false;
        transport.aicore_launch = [](void *) {
            return 0;
        };
        transport.aicpu_payload = [](void *, void *, size_t, const std::string &) {
            return 0;
        };
        std::array<Runtime, 2> runtimes;
        std::array<DeviceRunnerBase::LaunchOutcome, 2> launches;
        for (uint32_t slot = 0; slot < runtimes.size(); ++slot) {
            const NativeRunIdentity id{slot + 1, slot + 1, slot};
            auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtimes[slot], CallConfig{}, slot);
            run->resources_owned = true;
            if (runner.prepare_launch(*run) != 0) std::_Exit(2);
            if (slot == 1) run->join = {launches[0].active.get(), launches[0].active->prepared->identity};
            launches[slot] = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
            if (launches[slot].rc != 0 || !launches[slot].active) std::_Exit(3);
        }
        auto &first = *launches[0].active;
        auto &second = *launches[1].active;
        if (post_enqueue) {
            transport.query_event_rc = 507015;
            const auto record = runner.note_joined_launch(second.prepared->join, second.prepared->identity);
            if (record.observed || record.query_rc != 507015) std::_Exit(4);
        } else {
            // Both owners' boundaries are cached. Only the cross-run consumption event remains to query.
            transport.events_complete = true;
            if (runner.poll_execution(first) != SIMPLER_NATIVE_RUN_POLL_COMPLETE ||
                runner.poll_execution(second) != SIMPLER_NATIVE_RUN_POLL_COMPLETE)
                std::_Exit(5);
            transport.query_event_rc = 507015;
            if (runner.retire_completed_execution(first) != SIMPLER_NATIVE_RUN_POLL_ERROR ||
                !first.prepared->physical_complete)
                std::_Exit(6);
        }
        if (runner.program_fatal_code() != 507015 || runner.accepts_new_run()) std::_Exit(7);
        transport.events_complete = true;
        transport.query_event_rc = next_rc;
        (void)runner.retire_completed_execution(second);
        if (runner.program_fatal_code() != 507015 || runner.accepts_new_run()) std::_Exit(8);
        if (!post_enqueue && next_rc != 0) {
            // Cleanup cannot use a stopped Context to establish consumption.
            if (runner.drain_execution(first).combined() == 0 || !runner.queued_boundary_wait_count()) std::_Exit(10);
        }
        if (!transport.observed_streams.empty() || transport.device_waits != 0) std::_Exit(9);
        std::_Exit(0);
    };
    for (bool post_enqueue : {false, true}) {
        SCOPED_TRACE(post_enqueue);
        for (int next_rc : {0, 507018}) {
            SCOPED_TRACE(next_rc);
            EXPECT_EXIT(exercise(post_enqueue, next_rc), ::testing::ExitedWithCode(0), "");
        }
    }
}

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, CalendarUsesRtsHostPacketWithOrWithoutCallerStream) {
    if (std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") GTEST_SKIP() << "A5 HBG Calendar";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.prepare_persistent_streams(), 0);
    auto &transport = control();
    transport.trace_stream_events = true;
    transport.aicore_launch = [](void *) {
        return 0;
    };
    int caller;
    uint64_t epoch = 0;
    for (bool bound : {false, true}) {
        SCOPED_TRACE(bound);
        Runtime runtime;
        const NativeRunIdentity id{++epoch, epoch, 0};
        auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        run->resources_owned = true;
        run->scheduler_runtime_mode = SCHEDULER_RUNTIME_MODE_CALENDAR;
        auto &slot = runner.slot_persistent_args(0);
        alignas(64) std::array<unsigned char, 128> working{};
        const std::array<unsigned char, 128> image{0x42};
        const HostMetadataRegion region{working.data(), image.data(), image.size(), true};
        ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1, true), 0);
        ASSERT_EQ(runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx), 0);
        const auto result = run->kernel_args.run_result;
        ASSERT_EQ(runner.prepare_launch(*run), 0);
        if (bound) run->caller_stream = &caller;
        auto *record = reinterpret_cast<DeviceRunResultRegion *>(run->kernel_args.args.run_result_data_base);
        transport.aicpu_payload = [&, record](void *, void *args, size_t bytes, const std::string &) {
            EXPECT_NE(args, slot.device_snapshot);
            EXPECT_EQ(static_cast<const KernelArgs *>(args)->runtime_section.packet_bytes, bytes);
            record->verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
            return 0;
        };
        transport.stream_events.clear();
        auto outcome = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
        ASSERT_EQ(outcome.rc, 0);
        ASSERT_NE(outcome.active, nullptr);
        const auto &streams = outcome.active->prepared->streams;
        using Op = native_admission_transport::StreamEvent::Op;
        const auto &events = transport.stream_events;
        const auto upload = std::find_if(events.begin(), events.end(), [&](const auto &entry) {
            return entry.op == Op::Upload && entry.stream == streams.aicpu && entry.event == slot.device_snapshot;
        });
        EXPECT_EQ(upload, events.end());
        EXPECT_EQ(transport.aicpu_argument_copies.size(), epoch);
        EXPECT_EQ(runner.drain_execution(*outcome.active).combined(), 0);
        if (!bound) EXPECT_TRUE(transport.observed_streams.empty());
        EXPECT_EQ(runner.release_device_run_result(result, true), 0);
    }
}

TEST_F(NativeAdmissionTest, CalendarStagesOnlyPrivateDataBeforeThePredecessorWait) {
    if (std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") GTEST_SKIP() << "A5 HBG Calendar";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.prepare_persistent_streams(), 0);
    auto &transport = control();
    transport.trace_stream_events = true;
    transport.aicore_launch = [](void *) {
        return 0;
    };
    transport.aicpu_payload = [](void *, void *args, size_t, const std::string &) {
        auto *result = reinterpret_cast<DeviceRunResultRegion *>(static_cast<KernelArgs *>(args)->run_result_data_base);
        result->verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
        return 0;
    };
    std::array<Runtime, 3> runtimes;
    std::array<DeviceRunnerBase::LaunchOutcome, 3> calls;
    alignas(64) std::array<unsigned char, 128> working{};
    const std::array<unsigned char, 128> image{0x42};
    uint64_t shared = 0;
    const uint64_t metadata = 31;
    const HostMetadataRegion regions[] = {
        {&shared, &metadata, sizeof(metadata)}, {working.data(), image.data(), image.size(), true}
    };
    void *previous = nullptr;
    for (uint32_t i = 0; i < calls.size(); ++i) {
        const NativeRunIdentity id{i + 1, i + 1, i % 2};
        auto run =
            std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtimes[i], CallConfig{}, id.pipeline_slot);
        run->resources_owned = true;
        run->scheduler_runtime_mode = SCHEDULER_RUNTIME_MODE_CALENDAR;
        auto &slot = runner.slot_persistent_args(id.pipeline_slot);
        ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2, true), 0);
        ASSERT_EQ(runner.ensure_device_run_result_region(id, run->kernel_args, run->dfx), 0);
        ASSERT_EQ(runner.prepare_launch(*run), 0);
        if (i == 2) {
            auto &owner = *calls[1].active;
            run->join = {&owner, owner.prepared->identity};
            previous = runner.boundary(owner.prepared->identity);
            ASSERT_NE(previous, nullptr);
            transport.stream_events.clear();
        }
        calls[i] = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
        ASSERT_EQ(calls[i].rc, 0);
        if (i == 1) {
            auto result = calls[0].active->prepared->kernel_args.run_result;
            ASSERT_EQ(runner.drain_execution(*calls[0].active).combined(), 0);
            ASSERT_EQ(runner.release_device_run_result(result, true), 0);
        }
    }
    const auto &next = *calls[2].active->prepared;
    const auto &events = transport.stream_events;
    using Op = native_admission_transport::StreamEvent::Op;
    const auto find = [&](Op op, void *address) {
        return std::find_if(events.begin(), events.end(), [&](const auto &e) {
            return e.op == op && e.stream == next.streams.aicpu && e.event == address;
        });
    };
    const auto wait = find(Op::Wait, previous);
    ASSERT_NE(wait, events.end());
    EXPECT_EQ(find(Op::Upload, runner.slot_persistent_args(0).device_snapshot), events.end());
    EXPECT_EQ(find(Op::Memset, next.kernel_args.run_result->lease.device_ptr()), events.end());
    const auto publish = find(Op::Upload, &shared);
    ASSERT_NE(publish, events.end());
    EXPECT_LT(wait, publish);
    const auto fork = std::find_if(wait, events.end(), [&](const auto &e) {
        return e.op == Op::Wait && e.stream == next.streams.aicore;
    });
    ASSERT_NE(fork, events.end());
    const auto record = find(Op::Record, fork->event);
    EXPECT_LT(publish, record);
    EXPECT_LT(record, fork);
    for (auto i : {1, 2}) {
        auto result = calls[i].active->prepared->kernel_args.run_result;
        EXPECT_EQ(runner.drain_execution(*calls[i].active).combined(), 0);
        EXPECT_EQ(runner.release_device_run_result(result, true), 0);
    }
}
#endif

TEST_F(NativeAdmissionTest, ProgramInputPrecedesPredecessorWaitAndBothConsumersInArchitectureLaunch) {
    ProgramUploadLaunchRunner runner;
    Runtime first_runtime, second_runtime;
    const NativeRunIdentity first_id{1, 1, 0}, second_id{2, 2, 1};
    auto first = std::make_unique<DeviceRunnerBase::PreparedExecution>(first_id, first_runtime, CallConfig{}, 0);
    auto second = std::make_unique<DeviceRunnerBase::PreparedExecution>(second_id, second_runtime, CallConfig{}, 1);
    ASSERT_EQ(runner.prepare_launch(*first), 0);
    ASSERT_EQ(runner.prepare_launch(*second), 0);
    auto &transport = control();
    transport.events_complete = false;
    transport.aicore_launch = [](void *) {
        return 0;
    };
    transport.aicpu_payload = [](void *, void *, size_t, const std::string &) {
        return 0;
    };
    auto predecessor = runner.launch_execution(std::move(first), NativeRunExecutionTestPeer::mint(first_id));
    ASSERT_EQ(predecessor.rc, 0);
    ASSERT_NE(predecessor.active, nullptr);
    void *predecessor_boundary = runner.boundary(first_id);
    ASSERT_NE(predecessor_boundary, nullptr);
    ASSERT_TRUE(runner.has_whole_operator_boundary(first_id));
    std::shared_ptr<void> source;
    ASSERT_EQ(runner.allocate_program_input(16, 64, source), 0);
    std::memset(source.get(), 7, 16);
    std::array<uint8_t, 16> destination{};
    second->program_uploads.push_back({destination.data(), source, destination.size()});
    second->join = {predecessor.active.get(), first_id};
    transport.trace_stream_events = true;
    transport.stream_events.clear();
    transport.aicore_launch = [&](void *) {
        EXPECT_EQ(destination, (std::array<uint8_t, 16>{7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}));
        return 0;
    };
    auto successor = runner.launch_execution(std::move(second), NativeRunExecutionTestPeer::mint(second_id));
    ASSERT_EQ(successor.rc, 0);
    ASSERT_NE(successor.active, nullptr);
    const auto &streams = successor.active->prepared->streams;
    EXPECT_NE(streams.aicpu, predecessor.active->prepared->streams.aicpu);
    using Op = native_admission_transport::StreamEvent::Op;
    const auto &events = transport.stream_events;
    const auto find = [&](Op op, void *stream, void *event) {
        return std::find_if(events.begin(), events.end(), [&](const auto &entry) {
            return entry.op == op && entry.stream == stream && entry.event == event;
        });
    };
    const auto upload = find(Op::Upload, streams.aicpu, destination.data());
    const auto predecessor_wait = find(Op::Wait, streams.aicpu, predecessor_boundary);
    const auto core = find(Op::AicoreLaunch, streams.aicore, nullptr);
    const auto cpu = find(Op::AicpuLaunch, streams.aicpu, nullptr);
    ASSERT_NE(upload, events.end());
    ASSERT_NE(predecessor_wait, events.end());
    ASSERT_NE(core, events.end());
    ASSERT_NE(cpu, events.end());
    EXPECT_LT(upload, predecessor_wait);
    ASSERT_LT(predecessor_wait, core);
    const auto fork_wait = std::find_if(predecessor_wait, core, [&](const auto &entry) {
        return entry.op == Op::Wait && entry.stream == streams.aicore;
    });
    ASSERT_NE(fork_wait, core);
    const auto fork_record = find(Op::Record, streams.aicpu, fork_wait->event);
    ASSERT_NE(fork_record, events.end());
    EXPECT_LT(predecessor_wait, fork_record);
    EXPECT_LT(fork_record, fork_wait);
    EXPECT_LT(fork_wait, core);
    EXPECT_LT(fork_record, cpu);
    transport.trace_stream_events = false;
    transport.events_complete = true;
    ASSERT_EQ(runner.discharge_boundary_waits(*successor.active->prepared, true), 0);
    ASSERT_EQ(runner.discharge_boundary_waits(*predecessor.active->prepared, true), 0);
    for (auto *active : {successor.active.get(), predecessor.active.get()}) {
        ASSERT_EQ(
            active->prepared->stream_owner->retire(RunStreamPair::CompletionStatus::Complete, active->prepared.get()), 0
        );
        runner.retire_run_fence(*active->prepared);
    }
}

TEST_F(NativeAdmissionTest, RegisteredMailboxUsesOneAsyncUploadAndUnregistersAtFinalize) {
    FencedCompletionRunner runner;
    runner.use_input_argument();
    alignas(1024) uint8_t pool[4096]{};
    auto release = [](void *ptr) -> int {
        ++*static_cast<uint8_t *>(ptr);
        return 0;
    };
    runner.attach_program_input_pool(pool, sizeof(pool), release);
    EXPECT_THROW(runner.attach_program_input_pool(pool, sizeof(pool), release), std::logic_error);
    EXPECT_FALSE(runner.retain_program_input(pool + sizeof(pool) - 1, 2));
    EXPECT_TRUE(runner.retain_program_input(pool + sizeof(pool) - 1, 1));
    {
        Attempt active(runner, 0, 1);
        ASSERT_LE(active.bytes.size(), sizeof(pool) - 1024);
        std::memset(pool + 1024, 5, active.bytes.size());
        const void *inputs[] = {pool + 1024};
        active.descriptor.program_inputs = inputs;
        ASSERT_EQ(active.prepare(), 0);
        control().defer_async_copies = true;
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
        const auto &requests = control().deferred_copies;
        ASSERT_FALSE(requests.empty());
        EXPECT_EQ(requests.front().source, pool + 1024);
        EXPECT_EQ(requests.front().bytes, active.bytes.size());
        EXPECT_EQ(requests.front().kind, RT_MEMCPY_HOST_TO_DEVICE);
        for (const auto &copy : requests)
            std::memcpy(copy.destination, copy.source, copy.bytes);
        ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
        EXPECT_EQ(pool[0], 0);
    }
    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_EQ(pool[0], 1);
    EXPECT_FALSE(runner.retain_program_input(pool, 1));
}

TEST_F(NativeAdmissionTest, ProgramInputUploadsSnapshotAtLaunchOnTheRunStream) {
    FencedCompletionRunner runner;
    Attempt active(runner, 0, 1);
    std::shared_ptr<void> snapshot;
    ASSERT_EQ(simpler_allocate_program_input(&runner, active.bytes.size(), 64, &snapshot), 0);
    ASSERT_NE(snapshot, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(snapshot.get()) % 64, 0u);
    std::memset(snapshot.get(), 7, active.bytes.size());
    const void *inputs[] = {snapshot.get()};
    active.descriptor.program_inputs = inputs;
    std::fill(active.bytes.begin(), active.bytes.end(), 9);
    ASSERT_EQ(active.prepare(), 0);
    auto *dst = bound_runtime(active).get_orch_args().tensor(0).data_as<uint8_t>();
    ASSERT_NE(dst, nullptr);
    const auto copies = [&] {
        return std::count_if(control().uploads.begin(), control().uploads.end(), [&](const auto &upload) {
            return upload.first == dst && upload.second == snapshot.get();
        });
    };
    EXPECT_EQ(copies(), 0);
    control().defer_async_copies = true;
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(active.storage);
    const auto &requests = control().deferred_copies;
    ASSERT_FALSE(requests.empty());
    const auto &first = requests.front();
    EXPECT_EQ(first.destination, dst);
    EXPECT_EQ(first.source, snapshot.get());
    EXPECT_EQ(first.bytes, active.bytes.size());
    EXPECT_EQ(first.kind, RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(first.stream, state->active_execution->prepared->streams.aicpu);
    EXPECT_EQ(
        std::count_if(
            requests.begin(), requests.end(),
            [&](const auto &r) {
                return r.destination == dst;
            }
        ),
        1
    );
    EXPECT_EQ(copies(), 0);
    for (const auto &copy : requests)
        std::memcpy(copy.destination, copy.source, copy.bytes);
    EXPECT_EQ(std::vector<uint8_t>(dst, dst + active.bytes.size()), std::vector<uint8_t>(active.bytes.size(), 7));
    EXPECT_EQ(active.bytes.front(), 9);
    ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
}

TEST_F(NativeAdmissionTest, ProgramInputLeaseEndsAtPhysicalCompletionBeforeFinalize) {
    FencedCompletionRunner runner;
    runner.use_input_argument();
    Attempt active(runner, 0, 1);
    std::shared_ptr<void> snapshot;
    ASSERT_EQ(simpler_allocate_program_input(&runner, active.bytes.size(), 64, &snapshot), 0);
    const void *inputs[] = {snapshot.get()};
    active.descriptor.program_inputs = inputs;
    ASSERT_EQ(active.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    snapshot.reset();
    std::shared_ptr<void> next;
    ASSERT_EQ(simpler_allocate_program_input(&runner, active.bytes.size(), 64, &next), 0);
    EXPECT_NE(next.get(), inputs[0]);
    control().events_complete = true;
    ASSERT_EQ(simpler_wait_run_completion(&runner, active.storage), 0);
    ASSERT_EQ(simpler_allocate_program_input(&runner, active.bytes.size(), 64, &snapshot), 0);
    EXPECT_EQ(snapshot.get(), inputs[0]);
    ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
}

TEST_F(NativeAdmissionTest, ProgramInputWithoutAPinnedLeaseIsCopiedDuringBind) {
    FencedCompletionRunner runner;
    runner.use_input_argument();
    Attempt active(runner, 0, 1);
    std::vector<uint8_t> snapshot(active.bytes.size(), 7);
    const void *inputs[] = {snapshot.data()};
    active.descriptor.program_inputs = inputs;
    ASSERT_EQ(active.prepare(), 0);
    const auto &state = *static_cast<const NativeRunContext<DeviceRunnerBase> *>(active.storage);
    EXPECT_TRUE(state.prepared_execution->program_uploads.empty());
    const auto *dst = bound_runtime(active).get_orch_args().tensor(0).data_as<uint8_t>();
    EXPECT_EQ(std::vector<uint8_t>(dst, dst + snapshot.size()), snapshot);
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
}

TEST_F(NativeAdmissionTest, DirectProgramInputLatchesFatalCopyBeforePrepareRollback) {
    for (const int copy_rc : {-761, 507015}) {
        SCOPED_TRACE(copy_rc);
        ProgramCloseRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        Attempt failed(runner, 0, 1, 257);
        auto &transport = control();
        transport.uploads.clear();
        transport.copy_error_bytes = failed.bytes.size();
        transport.copy_rc = copy_rc;
        const int rc = failed.prepare();
        transport.copy_rc = 0;
        transport.copy_error_bytes = 0;
        ASSERT_NE(rc, 0);
        ASSERT_TRUE(std::any_of(transport.uploads.begin(), transport.uploads.end(), [&](const auto &upload) {
            return upload.second == failed.bytes.data();
        }));
        const bool fatal = copy_rc == 507015;
        EXPECT_EQ(runner.program_fatal_code(), fatal ? copy_rc : 0);
        EXPECT_EQ(runner.accepts_new_run(), !fatal);
        // Rollback only publishes a clean release proof for a usable runner.
        EXPECT_EQ(failed.consume_release(), !fatal);
        EXPECT_TRUE(failed.empty());
        EXPECT_EQ(runner.reservations(), 0u);
        EXPECT_EQ(runner.workspace_live_consumers(), 0u);
        EXPECT_EQ(runner.launch_calls, 0);
        Attempt next(runner, 0, 2);
        if (fatal) {
            EXPECT_EQ(next.prepare(), PTO_RUNTIME_ERR_INTERNAL);
            EXPECT_TRUE(next.empty());
            runner.note_program_sdk_error(507018);
            EXPECT_EQ(runner.program_fatal_code(), copy_rc);
            EXPECT_EQ(finalize_device(&runner), 0);
            EXPECT_TRUE(runner.terminal_reset_confirmed());
            EXPECT_EQ(transport.bytes, 0u);
        } else {
            ASSERT_EQ(next.prepare(), 0);
            ASSERT_EQ(simpler_launch_run(&runner, next.storage), 0);
            EXPECT_EQ(simpler_finalize_run(&runner, next.storage), 0);
        }
    }
}

TEST_F(NativeAdmissionTest, ProgramInputEnqueueErrorsRetainPartialRunsUntilDrain) {
    for (int failed : {0, 1}) {
        SCOPED_TRACE(failed);
        FencedCompletionRunner runner;
        runner.use_input_argument();
        Attempt active(runner, 0, 1);
        std::array<uint8_t, 19> other{};
        ChipTensor tensor;
        const uint32_t shape[] = {other.size()};
        tensor.init_external(other.data(), other.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
        tensor.tag = TensorArgType::INPUT;
        active.args.add_tensor(tensor);
        std::shared_ptr<void> first, second;
        ASSERT_EQ(simpler_allocate_program_input(&runner, active.bytes.size(), 64, &first), 0);
        ASSERT_EQ(simpler_allocate_program_input(&runner, other.size(), 64, &second), 0);
        std::memset(first.get(), 7, active.bytes.size());
        std::memset(second.get(), 9, other.size());
        const std::array<std::weak_ptr<void>, 2> owners{first, second};
        const void *inputs[] = {first.get(), second.get()};
        active.descriptor.program_inputs = inputs;
        ASSERT_EQ(active.prepare(), 0);
        auto &transport = control();
        transport.deferred_copies.clear();
        transport.defer_async_copies = true;
        transport.failed_async_destination = bound_runtime(active).get_orch_args().tensor(failed).data_as<void>();
        transport.async_copy_rc = -763;
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), -763);
        EXPECT_EQ(transport.deferred_copies.size(), static_cast<size_t>(failed + 1));
        EXPECT_EQ(runner.launch_calls, 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(active.storage);
        ASSERT_NE(state->active_execution, nullptr);
        EXPECT_EQ(state->active_execution->progress, LaunchProgress::Partial);
        EXPECT_TRUE(runner.holds(active.workspace));
        first.reset();
        second.reset();
        auto expect_inputs_held = [&] {
            for (size_t i = 0; i < owners.size(); ++i) {
                // The allocation pool owns one reference independently of the run.
                EXPECT_GT(owners[i].use_count(), 1);
                const auto source = owners[i].lock();
                ASSERT_NE(source, nullptr);
                const auto *bytes = static_cast<const uint8_t *>(source.get());
                const size_t size = i == 0 ? active.bytes.size() : other.size();
                EXPECT_EQ(std::vector<uint8_t>(bytes, bytes + size), std::vector<uint8_t>(size, i == 0 ? 7 : 9));
            }
        };
        expect_inputs_held();
        size_t drain_observations = 0;
        transport.stream_sync_hook = [&] {
            ++drain_observations;
            expect_inputs_held();
        };
        EXPECT_EQ(simpler_finalize_run(&runner, active.storage), -763);
        transport.stream_sync_hook = {};
        EXPECT_GT(drain_observations, 0u);
        EXPECT_FALSE(runner.holds(active.workspace));
        EXPECT_FALSE(runner.accepts_new_run());
        for (const auto &owner : owners)
            EXPECT_EQ(owner.use_count(), 1);
        transport.defer_async_copies = false;
    }
}

TEST_F(NativeAdmissionTest, ProgramInputReservationCannotEvictAnOutstandingLease) {
    FencedCompletionRunner runner;
    std::shared_ptr<void> first, second;
    control().pinned_available = 64 + 63;
    ASSERT_EQ(simpler_allocate_program_input(&runner, 64, 64, &first), 0);
    std::memset(first.get(), 7, 64);
    EXPECT_EQ(simpler_allocate_program_input(&runner, 64, 64, &second), ACL_ERROR_RT_MEMORY_ALLOCATION);
    EXPECT_EQ(second, nullptr);
    EXPECT_EQ(*static_cast<uint8_t *>(first.get()), 7);
    first.reset();
    ASSERT_EQ(simpler_allocate_program_input(&runner, 64, 64, &second), 0);
    second.reset();
    control().host_free_rc = -725;
    EXPECT_EQ(runner.finalize(), -725);
    EXPECT_EQ(control().live_host_allocations, 1u);
    control().host_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, ProgramInputReclaimsOnlyFinishedCalendarSnapshotsAndRetriesOnce) {
    using namespace std::chrono_literals;
    std::promise<void> training[2], resume[2];
    FencedCompletionRunner runner;
    auto &c = control();
    constexpr size_t bytes = 192;
    c.pinned_available = 2 * (bytes + 63);
    std::shared_ptr<void> tickets[2], input;
    for (unsigned i = 0; i < 2; ++i) {
        void *device{};
        ASSERT_EQ(runner.reserve_calendar_sample(i, bytes, &device, tickets[i]), 0);
        std::memset(device, i + 1, bytes);
    }
    for (unsigned i = 0; i < 2; ++i) {
        runner.submit_calendar_sample(std::move(tickets[i]), [&, i](const void *data) {
            training[i].set_value();
            EXPECT_EQ(resume[i].get_future().wait_for(5s), std::future_status::ready);
            EXPECT_EQ(static_cast<const uint8_t *>(data)[bytes - 1], i + 1);
        });
    }
    EXPECT_EQ(training[0].get_future().wait_for(5s), std::future_status::ready);
    const auto initial = c.host_allocations;
    EXPECT_EQ(simpler_allocate_program_input(&runner, bytes, 64, &input), ACL_ERROR_RT_MEMORY_ALLOCATION);
    EXPECT_EQ(c.host_allocations, initial + 1);
    EXPECT_FALSE(input);
    resume[0].set_value();

    // The single trainer drops the first job before starting the second.
    EXPECT_EQ(training[1].get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(simpler_allocate_program_input(&runner, bytes, 64, &input), 0);
    EXPECT_EQ(c.host_allocations, initial + 3);
    EXPECT_EQ(c.live_host_allocations, 2u);
    EXPECT_NE(input, nullptr);
    resume[1].set_value();
    input.reset();
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(c.live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, ProgramInputReclaimsCalendarSnapshotAfterDeviceAllocationFails) {
    FencedCompletionRunner runner;
    auto &c = control();
    c.pinned_available = 192 + 63;
    c.fail_allocation = c.allocations + 1;
    void *device{};
    std::shared_ptr<void> owner, input;
    ASSERT_NE(runner.reserve_calendar_sample(0, 192, &device, owner), 0);
    ASSERT_FALSE(owner);
    ASSERT_EQ(c.live_host_allocations, 1u);
    const auto initial = c.host_allocations;
    EXPECT_EQ(simpler_allocate_program_input(&runner, 192, 64, &input), 0);
    EXPECT_EQ(c.host_allocations, initial + 2);
    EXPECT_EQ(c.live_host_allocations, 1u);
    EXPECT_NE(input, nullptr);
}

TEST_F(NativeAdmissionTest, RepeatedReadOnlyHostInputReusesDeviceStaging) {
    FencedCompletionRunner runner;
    void *first_destination = nullptr;
    for (uint64_t epoch : {1u, 2u}) {
        SCOPED_TRACE(epoch);
        Attempt input(runner, 0, epoch, 2048);
        std::fill(input.bytes.begin(), input.bytes.end(), static_cast<uint8_t>(epoch));
        const auto expected = input.bytes;
        control().uploads.clear();
        const auto streams_before = control().stream_create_calls;

        ASSERT_EQ(input.prepare(), 0);
        const auto &uploads = control().uploads;
        const auto upload = std::find_if(uploads.begin(), uploads.end(), [&](const auto &copy) {
            return copy.second == input.bytes.data();
        });
        ASSERT_NE(upload, uploads.end());
        if (epoch == 1) {
            first_destination = upload->first;
            void *backing = nullptr;
            size_t capacity = 0;
            runner.get_retained_temp_buffer(0, &backing, &capacity);
            if (std::string_view(SIMPLER_PLATFORM_NAME) == "a2a3sim" &&
                std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph") {
                EXPECT_EQ(backing, nullptr);
                control().selected_free = input_allocation_base(first_destination, input.bytes.size());
                ASSERT_NE(control().selected_free, nullptr);
            } else {
                ASSERT_NE(backing, nullptr);
                const auto base = reinterpret_cast<uintptr_t>(backing);
                const auto destination = reinterpret_cast<uintptr_t>(first_destination);
                ASSERT_GE(destination, base);
                ASSERT_LE(input.bytes.size(), capacity);
                ASSERT_LE(destination - base, capacity - input.bytes.size());
                control().selected_free = backing;
            }
        } else {
            EXPECT_EQ(control().selected_free_attempts, 0u);
            EXPECT_EQ(upload->first, first_destination);
            EXPECT_EQ(control().stream_create_calls, streams_before);
        }
        std::fill(input.bytes.begin(), input.bytes.end(), 0);
        EXPECT_EQ(std::memcmp(upload->first, expected.data(), expected.size()), 0);
        ASSERT_EQ(simpler_launch_run(&runner, input.storage), 0);
        ASSERT_EQ(simpler_wait_run(&runner, input.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, input.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, ProgramRefreshesHostOperandsAndReusesResidentInput) {
    FencedCompletionRunner runner;
    std::array<uint8_t, 16> input{}, inout{}, resident{};
    const uint32_t shape[] = {input.size()};
    ChipTensor source, state, weight;
    source.init_external(input.data(), input.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    state.init_external(inout.data(), inout.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    state.tag = TensorArgType::INOUT;
    weight.init_external(resident.data(), resident.size(), shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    resident.fill(3);
    for (uint64_t epoch : {1u, 2u}) {
        SCOPED_TRACE(epoch);
        const auto value = static_cast<uint8_t>(5 + 2 * epoch);
        input.fill(value);
        inout.fill(value + 1);
        Attempt active(runner, 0, epoch);
        active.args.tensor(0) = source;
        active.args.add_tensor(state);
        active.args.add_tensor(weight);
        control().uploads.clear();
        ASSERT_EQ(active.prepare(), 0);
        const auto &bound = bound_runtime(active).get_orch_args();
        auto *x = bound.tensor(0).data_as<uint8_t>();
        auto *y = bound.tensor(1).data_as<uint8_t>();
        auto *w = bound.tensor(2).data_as<uint8_t>();
        EXPECT_NE(x, input.data());
        EXPECT_NE(y, inout.data());
        EXPECT_EQ(std::memcmp(x, input.data(), input.size()), 0);
        EXPECT_EQ(std::memcmp(y, inout.data(), inout.size()), 0);
        ASSERT_EQ(w, resident.data());
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
        // Emulate the kernel before the completion event makes the host result visible.
        for (size_t i = 0; i < inout.size(); ++i) {
            y[i] += x[i] + w[i];
        }
        control().events_complete = true;
        ASSERT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        ASSERT_EQ(simpler_wait_run(&runner, active.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
        for (const auto &copy : control().uploads) {
            EXPECT_NE(copy.first, resident.data());
            EXPECT_NE(copy.second, resident.data());
        }
        EXPECT_TRUE(std::all_of(inout.begin(), inout.end(), [value](uint8_t b) {
            return b == 2 * value + 4;
        }));
    }
}

TEST_F(NativeAdmissionTest, ProgramDownloadIsFencedAndScatteredAtRetirement) {
    FencedCompletionRunner runner;
    runner.use_output_argument();
    std::array<uint8_t, 19> other{};
    ChipTensor tensor;
    const uint32_t shape[] = {other.size()};
    tensor.init_external(other.data(), other.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    Attempt active(runner, 0, 10);
    tensor.tag = TensorArgType::INOUT;
    active.args.add_tensor(tensor);
    ASSERT_EQ(active.prepare(), 0);
    const auto &bound = bound_runtime(active).get_orch_args();
    auto *output_backing = bound.tensor(0).data_as<uint8_t>();
    auto *inout_backing = bound.tensor(1).data_as<uint8_t>();
    ASSERT_NE(output_backing, active.bytes.data());
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(active.storage);
    ASSERT_EQ(control().async_downloads.size(), 1u);
    const auto &copy = control().async_downloads.front();
    // HBG may place INOUT before OUT. Both slices share one transfer in device order.
    const auto *first = std::min(output_backing, inout_backing);
    EXPECT_EQ(copy.source, first);
    EXPECT_NE(copy.destination, active.bytes.data());
    EXPECT_EQ(
        copy.bytes,
        static_cast<size_t>(std::max(output_backing + active.bytes.size(), inout_backing + other.size()) - first)
    );
    ASSERT_NE(copy.event, nullptr);
    EXPECT_EQ(copy.stream, state->active_execution->prepared->streams.aicpu);
    EXPECT_EQ(copy.event, runner.boundary_events(state->identity())[0]);
    std::memset(output_backing, 0x42, active.bytes.size());
    std::memset(inout_backing, 0x5d, other.size());
    control().events_complete = false;
    ASSERT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_FALSE(copy.complete);
    EXPECT_TRUE(runner.holds(active.workspace));
    EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x71));
    control().events_complete = true;
    ASSERT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_TRUE(copy.complete);
    EXPECT_TRUE(std::all_of(other.begin(), other.end(), [](uint8_t b) {
        return b == 0x5d;
    }));
    EXPECT_TRUE(state->bindings_released);
    EXPECT_FALSE(runner.holds(active.workspace));
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x42));
    EXPECT_EQ(simpler_wait_run(&runner, active.storage), 0);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), 0);
    EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x42));
    EXPECT_EQ(control().async_downloads.size(), 1u);
    EXPECT_EQ(control().d2h_calls, 0u);
}

#ifdef CONTEXT_ARCH_A5
class TimedRunner : public FencedCompletionRunner {
public:
    static constexpr int threads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    DevicePhaseBufferStorage<threads> *image{nullptr};
    DeviceRunTiming timing{};
    TimedRunner() {
        if (const char *env = std::getenv(key)) saved = env;
        EXPECT_EQ(setenv(key, "1", 1), 0);
        HostLogger::get_instance().set_level(simpler::log::LogLevel::TIMING, true);
    }
    ~TimedRunner() override {
        if (saved) setenv(key, saved->c_str(), 1);
        else unsetenv(key);
        HostLogger::get_instance().set_level(level, true);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        int rc = FencedCompletionRunner::prepare_execution(runtime, config, slot, identity, out);
        if (rc != 0) return rc;
        rc = ensure_device_wall_buffer(slot, (*out)->kernel_args);
        if (rc != 0) return rc;
        image = reinterpret_cast<DevicePhaseBufferStorage<threads> *>((*out)->kernel_args.args.device_wall_data_base);
        return 0;
    }
    int retire_completed_execution(ActiveExecution &active) override {
        const int rc = FencedCompletionRunner::retire_completed_execution(active);
        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
            const auto &prepared = *active.prepared;
            read_device_wall_ns(prepared.pipeline_slot, prepared.phase_staging);
            timing = device_run_timing(prepared.pipeline_slot);
        }
        return rc;
    }

private:
    static constexpr char key[] = "SIMPLER_DEVICE_STRACE_ENABLE";
    std::optional<std::string> saved;
    const simpler::log::LogLevel level = static_cast<simpler::log::LogLevel>(HostLogger::get_instance().level());
};

TEST_F(NativeAdmissionTest, ProgramTimingUsesTheAicpuBoundaryEvenWithoutHostOutputs) {
    TimedRunner runner;
    runner.use_input_argument();
    Attempt run(runner, 0, 10);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    auto *image = runner.image;
    ASSERT_NE(image, nullptr);
    reset_device_phase_buffer(image, runner.threads);
    constexpr auto wall = static_cast<int>(AicpuPhase::RunWall);
    constexpr auto executor = static_cast<int>(AicpuPhase::Executor);
    constexpr auto preamble = static_cast<int>(runtime_phase<0>());
    image->phases[wall] = {300, 1700};
    image->phases[NUM_AICPU_PHASES + wall] = {100, 1200};
    // Callback and role indices are independent. Different execution roles
    // supply the first call and the last return.
    image->phases[executor] = {350, 1400};
    image->phases[NUM_AICPU_PHASES + executor] = {300, 950};
    image->phases[preamble] = {400, 700};
    image->header.aicore_work = {500, 1500};
    image->header.task_timing_tail_used = 1;
    image->tail[3] = {700, 1200};
    ASSERT_EQ(control().async_downloads.size(), 1u);
    const auto &copy = control().async_downloads.front();
    EXPECT_EQ(copy.stream, state->active_execution->prepared->streams.aicpu);
    EXPECT_EQ(copy.event, runner.boundary_events(state->identity())[0]);
    EXPECT_EQ(copy.source, image);
    EXPECT_EQ(copy.bytes, sizeof(*image));
    control().events_complete = false;
    EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(runner.timing.aicore_end_cycle, 0u);
    control().events_complete = true;
    ASSERT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(runner.timing.aicore_start_cycle, 500u);
    EXPECT_EQ(runner.timing.aicore_end_cycle, 1500u);
    EXPECT_EQ(runner.timing.run_wall_start_cycles, 100u);
    EXPECT_EQ(runner.timing.run_wall_end_cycles, 1700u);
    EXPECT_EQ(runner.timing.phase_start_ns[executor], static_cast<uint64_t>(cycles_to_us(200) * 1000.0));
    EXPECT_EQ(
        runner.timing.phase_start_ns[executor] + runner.timing.phase_ns[executor],
        static_cast<uint64_t>(cycles_to_us(1300) * 1000.0)
    );
    EXPECT_GT(runner.timing.phase_start_ns[preamble], 0u);
    EXPECT_EQ(runner.timing.phase_start_ns[preamble], runner.timing.phase_ns[preamble]);
    EXPECT_GT(runner.timing.task_slot_dispatch_ns[3], runner.timing.phase_start_ns[preamble]);
    EXPECT_GT(runner.timing.task_slot_finish_ns[3], 0u);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
}

TEST_F(NativeAdmissionTest, ExecuteRequiresContainedExecutorTicksAndResetsOnReuse) {
    TimedRunner runner;
    runner.use_input_argument();
    struct Window {
        AicpuPhaseRecord executor;
        uint64_t start_offset;
        uint64_t end_offset;
    };
    const Window windows[] = {
        {{100, 700}, 0, 600}, {{200, 900}, 100, 800}, {{100, 900}, 0, 800},     {{200, 0}, 0, 0},
        {{50, 700}, 0, 0},    {{200, 950}, 0, 0},     {{kPhaseUnset, 0}, 0, 0},
    };
    constexpr auto executor = static_cast<int>(AicpuPhase::Executor);
    int run_id = 10;
    for (const auto &window : windows) {
        SCOPED_TRACE(run_id);
        Attempt run(runner, 0, run_id++);
        ASSERT_EQ(run.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
        ASSERT_NE(runner.image, nullptr);
        reset_device_phase_buffer(runner.image, runner.threads);
        runner.image->phases[static_cast<int>(AicpuPhase::RunWall)] = {100, 900};
        runner.image->phases[executor] = window.executor;
        ASSERT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_GT(runner.timing.wall_ns, 0u);
        EXPECT_EQ(
            runner.timing.phase_start_ns[executor], static_cast<uint64_t>(cycles_to_us(window.start_offset) * 1000.0)
        );
        EXPECT_EQ(
            runner.timing.phase_start_ns[executor] + runner.timing.phase_ns[executor],
            static_cast<uint64_t>(cycles_to_us(window.end_offset) * 1000.0)
        );
        EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, ProgramTimingKeepsHostOutputSeparateAndRejectsStaleRecords) {
    TimedRunner runner;
    runner.use_output_argument();
    for (const uint32_t generation : {0u, 1u}) {
        Attempt run(runner, 0, 10 + generation);
        ASSERT_EQ(run.prepare(), 0);
        const auto copies = control().async_downloads.size();
        auto *output = bound_runtime(run).get_orch_args().tensor(0).data_as<uint8_t>();
        ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
        ASSERT_EQ(control().async_downloads.size(), copies + 2);
        ASSERT_NE(runner.image, nullptr);
        // The simulated launch expects generation zero. A missed entry can leave a previous generation behind.
        reset_device_phase_buffer(runner.image, runner.threads, generation);
        runner.image->header.aicore_work = {200, 400};
        runner.image->tail[3] = {250, 350};
        std::memset(output, 0x42, run.bytes.size());
        ASSERT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(runner.timing.aicore_end_cycle, generation == 0 ? 400u : 0u);
        EXPECT_EQ(runner.timing.task_slot_finish_ns[3], 0u);
        EXPECT_EQ(run.bytes, std::vector<uint8_t>(run.bytes.size(), 0x42));
        EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    }
    EXPECT_EQ(control().d2h_calls, 0u);
}

TEST_F(NativeAdmissionTest, FailedProgramTimingEnqueuePreservesTheSdkErrorAndClosesAdmission) {
    for (bool with_output : {false, true}) {
        SCOPED_TRACE(with_output);
        TimedRunner runner;
        if (with_output) runner.use_output_argument();
        else runner.use_input_argument();
        Attempt run(runner, 0, 10);
        ASSERT_EQ(run.prepare(), 0);
        ASSERT_NE(runner.image, nullptr);
        control().failed_download_source = runner.image;
        control().async_copy_rc = -765;
        ASSERT_EQ(simpler_launch_run(&runner, run.storage), -765);
        control().failed_download_source = nullptr;
        control().async_copy_rc = 0;
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(run.storage);
        ASSERT_NE(state->active_execution, nullptr);
        EXPECT_EQ(state->active_execution->progress, LaunchProgress::Partial);
        EXPECT_EQ(runner.recovery_calls, 1);
        EXPECT_EQ(runner.recovery_rc, -765);
        EXPECT_TRUE(control().async_downloads.empty());
        EXPECT_TRUE(runner.holds(run.workspace));
        EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -765);
        EXPECT_FALSE(runner.holds(run.workspace));
        EXPECT_EQ(run.bytes, std::vector<uint8_t>(run.bytes.size(), 0x71));
        EXPECT_EQ(runner.timing.aicore_end_cycle, 0u);

        // A successful cleanup of this run does not reopen a failed runner.
        EXPECT_FALSE(runner.can_accept_run());
        Attempt blocked(runner, 0, 11);
        EXPECT_EQ(blocked.prepare(), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_TRUE(blocked.empty());
    }

    TimedRunner fresh;
    fresh.use_input_argument();
    Attempt next(fresh, 0, 12);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&fresh, next.storage), 0);
    ASSERT_NE(fresh.image, nullptr);
    reset_device_phase_buffer(fresh.image, fresh.threads);
    fresh.image->header.aicore_work = {300, 600};
    ASSERT_EQ(simpler_poll_run(&fresh, next.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(fresh.timing.aicore_end_cycle, 600u);
    EXPECT_EQ(simpler_finalize_run(&fresh, next.storage), 0);
}
#endif

class PinnedStorageFailureRunner : public Runner {
public:
    using DeviceRunnerBase::acquire_transfer_storage_locked;
    size_t retained_pinned() const { return retired_pinned_host_storage_.size(); }
};

TEST_F(NativeAdmissionTest, ProgramStagingGrowthMustPreserveFatalOldFree) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *p = nullptr;
    ASSERT_EQ(r.acquire_host_transfer_staging(0, 64, 64, &p), 0);
    r.release_host_transfer_staging(0);
    control().host_free_rc = 507018;
    const int rc = r.acquire_host_transfer_staging(0, 128, 64, &p);
    control().host_free_rc = 0;
    EXPECT_EQ(rc, 507018);
    EXPECT_EQ(r.program_fatal_code(), 507018);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(r.retained_pinned(), 1u);
    EXPECT_EQ(p, nullptr);
    EXPECT_EQ(control().live_host_allocations, 2u);
    r.release_host_transfer_staging(0);
}

TEST_F(NativeAdmissionTest, ProgramStagingAllocationFatalMustSurviveCleanupError) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *p = nullptr;
    control().host_alloc_rc = 507015;
    control().host_alloc_failure_with_storage = true;
    control().host_free_rc = -762;
    const int rc = r.acquire_host_transfer_staging(0, 64, 64, &p);
    control().host_alloc_rc = control().host_free_rc = 0;
    EXPECT_EQ(rc, 507015);
    EXPECT_EQ(r.program_fatal_code(), 507015);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(r.retained_pinned(), 1u);
    EXPECT_EQ(p, nullptr);
    EXPECT_EQ(control().live_host_allocations, 1u);
}

TEST_F(NativeAdmissionTest, OrdinaryCacheFreeErrorDoesNotBecomeProgramFatal) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *p = nullptr;
    ASSERT_EQ(r.acquire_host_transfer_staging(0, 64, 64, &p), 0);
    r.release_host_transfer_staging(0);
    control().host_free_rc = -762;
    EXPECT_EQ(r.acquire_host_transfer_staging(0, 128, 64, &p), 0);
    control().host_free_rc = 0;
    EXPECT_EQ(r.program_fatal_code(), 0);
    EXPECT_TRUE(r.can_accept_run());
    EXPECT_EQ(r.retained_pinned(), 1u);
    r.release_host_transfer_staging(0);
}

TEST_F(NativeAdmissionTest, KernelStagingDoesNotAcquireProgramFailureOwnership) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.latch_test_kernel(), 0);
    void *p = nullptr;
    ASSERT_EQ(r.acquire_transfer_storage_locked(0, 64, 64, &p), 0);
    control().host_free_rc = 507018;
    EXPECT_EQ(r.acquire_transfer_storage_locked(0, 128, 64, &p), 0);
    control().host_free_rc = 0;
    EXPECT_EQ(r.program_fatal_code(), 0);
    EXPECT_TRUE(r.can_accept_run());
    EXPECT_EQ(r.retained_pinned(), 1u);
}

TEST_F(NativeAdmissionTest, SchedulerFatalPinnedAllocationCannotFallBackToSuccess) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *device = nullptr, *host = nullptr;
    control().host_alloc_rc = 507018;
    const int rc = r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution);
    control().host_alloc_rc = 0;
    EXPECT_EQ(rc, 507018);
    EXPECT_EQ(r.program_fatal_code(), 507018);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(device, nullptr);
    EXPECT_EQ(host, nullptr);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, SchedulerGrowthMustPreserveFatalOldPinnedFree) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *device = nullptr, *host = nullptr;
    ASSERT_EQ(r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution), 0);
    control().host_free_rc = 507018;
    const int rc = r.acquire_scheduler_state_storage(0, 128, 64, &device, &host, SchedulerStorageKind::Execution);
    control().host_free_rc = 0;
    EXPECT_EQ(rc, 507018);
    EXPECT_EQ(r.program_fatal_code(), 507018);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(device, nullptr);
    EXPECT_EQ(host, nullptr);
    EXPECT_EQ(control().live_host_allocations, 2u);
    EXPECT_EQ(r.retained_pinned(), 1u);
}

TEST_F(NativeAdmissionTest, SchedulerUnpinnedRestoreMustLatchFatalCleanup) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *device = nullptr, *host = nullptr;
    control().host_alloc_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
    ASSERT_EQ(r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution), 0);
    control().host_alloc_rc = 0;
    control().fail_allocation = control().allocations + 1;
    control().host_free_rc = 507018;
    const int rc = r.acquire_scheduler_state_storage(0, 128, 64, &device, &host, SchedulerStorageKind::Execution);
    control().host_free_rc = 0;
    EXPECT_EQ(rc, 507018);
    EXPECT_EQ(r.program_fatal_code(), 507018);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(device, nullptr);
    EXPECT_EQ(host, nullptr);
    EXPECT_EQ(control().live_host_allocations, 1u);
    EXPECT_EQ(r.retained_pinned(), 1u);
}

TEST_F(NativeAdmissionTest, SchedulerFatalDeviceAllocationCannotBecomeOrdinaryRefusal) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *device = nullptr, *host = nullptr;
    control().fail_allocation = control().allocations + 1;
    control().allocation_failure_rc = 507015;
    const int rc = r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution);
    EXPECT_EQ(rc, 507015);
    EXPECT_EQ(r.program_fatal_code(), 507015);
    EXPECT_FALSE(r.can_accept_run());
    EXPECT_EQ(device, nullptr);
    EXPECT_EQ(host, nullptr);
    EXPECT_EQ(control().live_host_allocations, 1u);
}

TEST_F(NativeAdmissionTest, SchedulerOrdinaryPinnedAllocationRefusalStillFallsBack) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *device = nullptr, *host = nullptr;
    control().host_alloc_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
    EXPECT_EQ(r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution), 0);
    control().host_alloc_rc = 0;
    EXPECT_NE(device, nullptr);
    EXPECT_NE(host, nullptr);
    EXPECT_EQ(r.program_fatal_code(), 0);
    EXPECT_TRUE(r.can_accept_run());
}

TEST_F(NativeAdmissionTest, SchedulerKernelDeviceErrorIsNotOwnedByProgram) {
    PinnedStorageFailureRunner r;
    ASSERT_EQ(r.latch_test_kernel(), 0);
    void *device = nullptr, *host = nullptr;
    control().fail_allocation = control().allocations + 1;
    control().allocation_failure_rc = 507015;
    EXPECT_EQ(r.acquire_scheduler_state_storage(0, 64, 64, &device, &host, SchedulerStorageKind::Execution), -1);
    EXPECT_EQ(r.program_fatal_code(), 0);
    EXPECT_TRUE(r.can_accept_run());
}

TEST_F(NativeAdmissionTest, ProgramOutputGrowthReclaimsOnlyIdlePinnedStorage) {
    FencedCompletionRunner runner;
    runner.use_output_argument();
    auto &transport = control();
    // The same slot grows from 64 to 80 KiB. Either fits, but holding both would
    // exceed 100 KiB. A 128 KiB output must be read directly after completion.
    constexpr size_t budget = 100 * 1024;
    uint64_t epoch = 0;
    struct Request {
        size_t bytes;
        size_t refusals;
    };
    for (const auto [bytes, refusals] : {Request{64 * 1024, 0}, Request{80 * 1024, 1}, Request{128 * 1024, 3}}) {
        Attempt call(runner, 0, ++epoch, bytes);
        ASSERT_EQ(call.prepare(), 0);
        if (epoch == 1) transport.pinned_available = budget;
        auto *device = bound_runtime(call).get_orch_args().tensor(0).data_as<uint8_t>();
        const auto copies = transport.async_downloads.size();
        const auto direct = transport.d2h_calls;
        const bool fits = bytes <= budget;
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        EXPECT_EQ(transport.async_downloads.size(), copies + fits);
        EXPECT_EQ(transport.pinned_refusals.size(), refusals);
        transport.events_complete = false;
        ASSERT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_TRUE(runner.holds(call.workspace));
        EXPECT_EQ(transport.d2h_calls, direct);
        EXPECT_EQ(call.bytes.front(), 0x71);
        std::memset(device, static_cast<int>(epoch), bytes);
        transport.events_complete = true;
        ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), 0);
        EXPECT_FALSE(runner.holds(call.workspace));
        EXPECT_EQ(transport.d2h_calls, direct + !fits);
        EXPECT_EQ(call.bytes, std::vector<uint8_t>(bytes, epoch));
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_EQ(transport.d2h_calls, direct + !fits);
    }
    EXPECT_EQ(transport.pinned_available, budget);

    // The direct copy can fail during polling or during finalization. Its error
    // must survive cleanup without a second read of an already released slice.
    struct Failure {
        bool poll;
        int stream_rc;
    };
    for (const auto [poll, stream_rc] : {Failure{false, 0}, Failure{true, 0}, Failure{true, 507018}}) {
        Attempt call(runner, 0, ++epoch, 128 * 1024);
        ASSERT_EQ(call.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        transport.downloads.clear();
        const auto device = bound_runtime(call).get_orch_args().tensor(0).data_as<void>();
        transport.copy_error_bytes = call.bytes.size();
        transport.copy_rc = -764;
        if (poll) {
            ASSERT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            EXPECT_FALSE(runner.holds(call.workspace));
            transport.stream_sync_rc = stream_rc;
            EXPECT_EQ(simpler_wait_run(&runner, call.storage), stream_rc);
            transport.stream_sync_rc = 0;
        }
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), stream_rc == 0 ? -764 : stream_rc);
        transport.copy_rc = 0;
        EXPECT_TRUE(call.empty());
        EXPECT_EQ(std::count(transport.downloads.begin(), transport.downloads.end(), device), 1);
    }
}

TEST_F(NativeAdmissionTest, DirectProgramOutputsLatchFatalCopyBeforeContinuingWithTheNextTensor) {
    struct Case {
        int first;
        int second;
        int fatal_after_first;
        int fatal_after_both;
    };
    const Case cases[] = {{0, -764, 0, 0}, {507015, -764, 507015, 507015}, {-764, 507015, 0, 507015}};
    for (const auto &test : cases) {
        SCOPED_TRACE(testing::Message() << test.first << " then " << test.second);
        FencedCompletionRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        runner.use_output_argument();
        Attempt call(runner, 0, 1, 128 * 1024);
        std::array<uint8_t, 19> other{};
        ChipTensor tensor;
        const uint32_t shape[] = {other.size()};
        tensor.init_external(other.data(), other.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
        tensor.tag = TensorArgType::OUTPUT_EXISTING;
        call.args.add_tensor(tensor);
        ASSERT_EQ(call.prepare(), 0);
        auto &transport = control();
        transport.pinned_available = 100 * 1024;
        const auto prior = transport.async_downloads.size();
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        ASSERT_EQ(transport.async_downloads.size(), prior);
        const auto &bound = bound_runtime(call).get_orch_args();
        const auto *first = bound.tensor(0).data_as<void>();
        const auto *second = bound.tensor(1).data_as<void>();
        transport.downloads.clear();
        transport.download_hook = [&](const void *src) {
            if (src == first) return test.first;
            if (src != second) return 0;
            EXPECT_EQ(runner.program_fatal_code(), test.fatal_after_first);
            EXPECT_EQ(runner.accepts_new_run(), test.fatal_after_first == 0);
            return test.second;
        };
        EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        transport.download_hook = nullptr;
        EXPECT_EQ(transport.downloads, (std::vector<const void *>{first, second}));
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), test.first == 0 ? test.second : test.first);
        EXPECT_EQ(runner.program_fatal_code(), test.fatal_after_both);
        EXPECT_EQ(runner.accepts_new_run(), test.fatal_after_both == 0);
    }
}

TEST_F(NativeAdmissionTest, ProgramDownloadFailuresDistinguishReservationFromPartialSubmission) {
    FencedCompletionRunner runner;
    runner.use_output_argument();
    std::array<uint8_t, 19> other{};
    ChipTensor tensor;
    const uint32_t shape[] = {other.size()};
    tensor.init_external(other.data(), other.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);

    // A discarded output occupies a device slice with no host destination.
    // Fail the second download after the first has reached the stream.
    ChipTensor discarded;
    discarded.init_external(nullptr, other.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    discarded.tag = TensorArgType::OUTPUT;
    Attempt rejected(runner, 0, 10);
    rejected.args.add_tensor(discarded);
    tensor.tag = TensorArgType::OUTPUT_EXISTING;
    rejected.args.add_tensor(tensor);
    ASSERT_EQ(rejected.prepare(), 0);
    const auto pinned = control().live_host_allocations;
    control().host_alloc_rc = -762;
    const int rc = simpler_launch_run(&runner, rejected.storage);
    control().host_alloc_rc = 0;
    ASSERT_EQ(rc, -762);
    EXPECT_EQ(runner.launch_calls, 0);
    EXPECT_TRUE(control().async_downloads.empty());
    EXPECT_EQ(control().live_host_allocations, pinned);
    EXPECT_EQ(simpler_finalize_run(&runner, rejected.storage), 0);
    EXPECT_TRUE(rejected.consume_release());

    Attempt partial(runner, 0, 11);
    partial.args.add_tensor(discarded);
    partial.args.add_tensor(tensor);
    ASSERT_EQ(partial.prepare(), 0);
    const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(partial.storage);
    const void *record =
        reinterpret_cast<const void *>(state->prepared_execution->kernel_args.args.run_result_data_base);
    const auto &bound = bound_runtime(partial).get_orch_args();
    ASSERT_EQ(bound.tensor_count(), 3);
    control().failed_download_source = bound.tensor(2).data_as<void>();
    control().async_copy_rc = -763;
    ASSERT_EQ(simpler_launch_run(&runner, partial.storage), -763);
    ASSERT_EQ(control().async_downloads.size(), 1u);
    const auto &first = control().async_downloads.front();
    EXPECT_EQ(first.source, bound.tensor(0).data_as<void>());
    EXPECT_FALSE(first.complete);
    EXPECT_EQ(first.event, nullptr);
    EXPECT_TRUE(runner.holds(partial.workspace));
    EXPECT_EQ(simpler_finalize_run(&runner, partial.storage), -763);
    EXPECT_TRUE(first.complete);
    EXPECT_TRUE(partial.empty());
    EXPECT_FALSE(partial.consume_release());
    EXPECT_FALSE(runner.holds(partial.workspace));
    EXPECT_EQ(control().downloads, std::vector<const void *>{record});
    EXPECT_EQ(control().d2h_bytes, sizeof(DeviceRunResultRegion));
}

TEST_F(NativeAdmissionTest, PhysicalProgressExceptionsKeepTheSameOwnerRetryable) {
    for (bool blocking : {false, true}) {
        for (bool before_proof : {false, true}) {
            for (bool allocation : {false, true}) {
                SCOPED_TRACE(blocking);
                SCOPED_TRACE(before_proof);
                SCOPED_TRACE(allocation);
                ASSERT_EQ(control().bytes, 0u);
                control() = {};
                FencedCompletionRunner runner;
                runner.use_inout_argument();
                runner.install_throwing_boundary_leaf();
                Attempt active(runner, 0, 10);
                ASSERT_EQ(active.prepare(), 0);
                ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
                auto *const state = static_cast<NativeRunContext<DeviceRunnerBase> *>(active.storage);
                auto *const runtime_owner = state->runtime.get();
                auto *const execution_owner = state->active_execution.get();
                const auto charged = runner.charged();
                runner.exception_before_proof = before_proof;
                runner.progress_exception = allocation ? FencedCompletionRunner::ProgressException::Allocation :
                                                         FencedCompletionRunner::ProgressException::Other;
                bool escaped = false;
                int rc = 12345;
                try {
                    rc = blocking ? simpler_wait_run_completion(&runner, active.storage) :
                                    simpler_poll_run(&runner, active.storage);
                } catch (...) {
                    escaped = true;
                }
                EXPECT_FALSE(escaped);
                const int expected_rc = blocking ? static_cast<int>(PTO_RUNTIME_ERR_INTERNAL) :
                                                   static_cast<int>(SIMPLER_NATIVE_RUN_POLL_ERROR);
                EXPECT_EQ(rc, expected_rc);
                EXPECT_EQ(runner.progress_exception_calls, 1);
                EXPECT_FALSE(active.empty());
                EXPECT_EQ(state->runtime.get(), runtime_owner);
                EXPECT_EQ(state->active_execution.get(), execution_owner);
                EXPECT_EQ(state->active_execution->prepared->physical_complete, !before_proof);
                EXPECT_FALSE(state->physical_complete);
                EXPECT_FALSE(state->execution_retired);
                EXPECT_FALSE(state->result_observed);
                EXPECT_EQ(state->phase.load(), NativeRunPhase::Running);
                EXPECT_EQ(state->completion_rc, 0);
                EXPECT_TRUE(runner.owns_native_run_observation(active.storage));
                EXPECT_TRUE(runner.holds(active.workspace));
                EXPECT_EQ(runner.reservations(), 1u);
                EXPECT_EQ(runner.charged(), charged);
                EXPECT_EQ(control().d2h_calls, 0u);
                EXPECT_TRUE(control().observed_streams.empty());
                EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x71));
                std::fprintf(
                    stderr, "PROGRESS_EXCEPTION entry=%s before_proof=%d allocation=%d escaped=%d rc=%d physical=%d\n",
                    blocking ? "wait_completion" : "poll", before_proof, allocation, escaped, rc,
                    state->active_execution->prepared->physical_complete
                );
                if (blocking) ASSERT_EQ(simpler_wait_run_completion(&runner, active.storage), 0);
                else ASSERT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
                EXPECT_EQ(runner.reservations(), 0u);
                EXPECT_TRUE(control().observed_streams.empty());
                ASSERT_EQ(simpler_wait_run(&runner, active.storage), 0);
                ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
                EXPECT_TRUE(active.empty());
                EXPECT_EQ(control().d2h_calls, 0u);
                ASSERT_EQ(control().async_downloads.size(), 1u);
                EXPECT_TRUE(control().async_downloads.front().complete);
            }
        }
    }
}

TEST_F(NativeAdmissionTest, WorkspaceRetirementReturnsOutputStorageWithoutAllocating) {
    for (bool blocking : {false, true}) {
        SCOPED_TRACE(blocking ? "wait_completion" : "poll");
        ASSERT_EQ(control().bytes, 0u);
        control() = {};
        FencedCompletionRunner runner;
        runner.use_inout_argument();
        Attempt active(runner, 0, 10);
        ASSERT_EQ(active.prepare(), 0);
        const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
            return item.second == active.bytes.data();
        });
        ASSERT_NE(upload, control().uploads.end());
        void *const output_backing = upload->first;
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
        std::memset(output_backing, 0x42, active.bytes.size());
        const auto charged = runner.charged();
        const auto staging = runner.retained_temp_addr(0);
        std::array<bool, 3> arena_refs{};
        for (size_t region = 0; region != arena_refs.size(); ++region)
            arena_refs[region] = runner.arena_referenced(arena_bank(0), region);
        EXPECT_TRUE(std::any_of(arena_refs.begin(), arena_refs.end(), [](bool held) {
            return held;
        }));
        runner.refuse_retirement_owner = true;
        bool escaped = false;
        int rc = 12345;
        try {
            rc = blocking ? simpler_wait_run_completion(&runner, active.storage) :
                            simpler_poll_run(&runner, active.storage);
        } catch (const std::bad_alloc &) {
            escaped = true;
        }
        const bool allocation_attempted = !std::exchange(refuse_next_host_allocation, false);
        EXPECT_FALSE(allocation_attempted);
        EXPECT_FALSE(runner.refuse_retirement_owner);
        EXPECT_FALSE(escaped);
        ASSERT_EQ(rc, blocking ? 0 : SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_FALSE(active.empty());
        EXPECT_TRUE(runner.owns_native_run_observation(active.storage));
        EXPECT_FALSE(runner.holds(active.workspace));
        EXPECT_EQ(runner.reservations(), 0u);
        EXPECT_EQ(runner.charged(), charged);
        EXPECT_EQ(runner.retained_temp_addr(0), staging);
        // The observation still owns the prepared arena, independently of the released run bindings.
        for (size_t region = 0; region != arena_refs.size(); ++region)
            EXPECT_EQ(runner.arena_referenced(arena_bank(0), region), arena_refs[region]);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x42));
        EXPECT_EQ(simpler_wait_run(&runner, active.storage), 0);
        EXPECT_EQ(control().observed_streams.size(), 2u);
        EXPECT_EQ(simpler_finalize_run(&runner, active.storage), 0);
        EXPECT_TRUE(active.empty());
        EXPECT_FALSE(runner.native_runs_outstanding());
        for (size_t region = 0; region != arena_refs.size(); ++region)
            EXPECT_FALSE(runner.arena_referenced(arena_bank(0), region));
        EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x42));
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_EQ(control().async_downloads.size(), 1u);
    }
}

TEST_F(NativeAdmissionTest, PreparedUsesWithEqualMetadataNeedTheirOwnWaitAndObservation) {
    class ProofRunner : public Runner {
    public:
        using Runner::discharge_boundary_waits;
        size_t pending() const { return prepared_uses_.size(); }
    } runner;
    Runtime runtime;
    const NativeRunIdentity id{10, 10, 0};
    auto prepare = [&] {
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        EXPECT_EQ(runner.retain_prepared_run_resources(*prepared, 0), 0);
        runner.note_prepared_run_fact(prepared->prepared_use, Fact::Launched);
        runner.note_prepared_run_fact(prepared->prepared_use, Fact::DrainProvedComplete);
        return prepared;
    };
    auto observe = [&](const DeviceRunnerBase::PreparedExecution &prepared) {
        for (auto fact : {Fact::BindingsReleased, Fact::ContextDestroyed})
            runner.note_prepared_run_fact(prepared.prepared_use, fact);
    };
    auto first = prepare();
    std::weak_ptr<const PreparedRunResources> first_backing = first->prepared_use->resources();
    auto second = prepare();
    std::weak_ptr<const PreparedRunResources> second_backing = second->prepared_use->resources();
    ASSERT_NE(first_backing.lock(), second_backing.lock());

    ASSERT_EQ(runner.discharge_boundary_waits(*second, true), 0);
    observe(*first);
    // The first use still needs its wait. The second still needs observation.
    EXPECT_EQ(runner.pending(), 2u);
    EXPECT_FALSE(first_backing.expired());
    EXPECT_FALSE(second_backing.expired());
    observe(*second);
    second.reset();
    EXPECT_TRUE(second_backing.expired());
    EXPECT_FALSE(first_backing.expired());
    ASSERT_EQ(runner.discharge_boundary_waits(*first, true), 0);
    first.reset();
    EXPECT_TRUE(first_backing.expired());
    EXPECT_FALSE(runner.prepared_storage_in_use());
}

TEST_F(NativeAdmissionTest, DroppingPreparedExecutionDoesNotSettleItsOutstandingUse) {
    Runner runner;
    Runtime runtime;
    auto prepared =
        std::make_unique<DeviceRunnerBase::PreparedExecution>(NativeRunIdentity{10, 10, 0}, runtime, CallConfig{}, 0);
    ASSERT_EQ(runner.retain_prepared_run_resources(*prepared, 0), 0);
    std::weak_ptr<PreparedRunUse> outstanding = prepared->prepared_use;
    runner.note_prepared_run_fact(prepared->prepared_use, Fact::NoDeviceSubmission);
    prepared.reset();
    ASSERT_FALSE(outstanding.expired());
    EXPECT_TRUE(runner.prepared_storage_in_use());
    auto retained = outstanding.lock()->resources();
    for (auto fact : {Fact::BindingsReleased, Fact::ContextDestroyed})
        runner.note_prepared_run_fact(outstanding.lock(), fact);
    EXPECT_TRUE(outstanding.expired());
    EXPECT_TRUE(runner.prepared_storage_in_use());
    retained.reset();
    EXPECT_FALSE(runner.prepared_storage_in_use());
}

TEST_F(NativeAdmissionTest, ConfirmedProgramResetDropsOnlyTheAbandonedCarrierLease) {
    ProgramRetirementRunner runner;
    Runtime runtime;
    DeviceRunnerBase::PreparedExecution prepared(NativeRunIdentity{10, 10, 0}, runtime, CallConfig{}, 0);
    ASSERT_EQ(runner.retain_prepared_run_resources(prepared, 0), 0);
    auto external = prepared.prepared_use->resources();
    ASSERT_NE(external, nullptr);
    runner.note_program_sdk_error(507018);
    EXPECT_EQ(finalize_device(&runner), -992);
    EXPECT_EQ(prepared.prepared_use->resources(), external);
    EXPECT_TRUE(runner.prepared_storage_in_use());
    runner.reset_succeeds = true;
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_TRUE(runner.prepared_storage_in_use());
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    external.reset();
    // The carrier can survive owner close when its lifetime is unproven.
    // It must no longer keep the reset generation's backing or context alive.
    EXPECT_EQ(prepared.prepared_use->resources(), nullptr);
    EXPECT_FALSE(runner.prepared_storage_in_use());
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
}

TEST_F(NativeAdmissionTest, PreparedBackingSurvivesSlotReuseUntilItsObservationEnds) {
    FencedCompletionRunner runner;
    runner.use_inout_argument();
    Attempt first(runner, 0, 10);
    ASSERT_EQ(first.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(first.storage);
    const std::weak_ptr<const PreparedRunResources> original = state->prepared_execution->prepared_use->resources();
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, first.storage), 0);
    EXPECT_FALSE(original.expired());
    EXPECT_FALSE(state->result_observed);
    EXPECT_EQ(runner.reservations(), 0u);
    Attempt successor(runner, 0, 20);
    ASSERT_EQ(successor.prepare(), 0);
    auto *next = static_cast<NativeRunContext<DeviceRunnerBase> *>(successor.storage);
    EXPECT_NE(original.lock(), next->prepared_execution->prepared_use->resources());
    ASSERT_EQ(simpler_launch_run(&runner, successor.storage), 0);
    EXPECT_FALSE(original.expired());
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(control().observed_streams.empty());
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_TRUE(original.expired());
    EXPECT_EQ(first.bytes, std::vector<uint8_t>(first.bytes.size(), 0x71));
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(simpler_poll_run(&runner, successor.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(simpler_finalize_run(&runner, successor.storage), 0);
}

TEST_F(NativeAdmissionTest, ReassigningRetainedInputStagingChangesAdmission) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) == "a2a3sim" &&
        std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph") {
        GTEST_SKIP() << "A2/A3 HBG splits read-only input staging";
    }
    FencedCompletionRunner runner;
    uint64_t staging = 0;
    uint64_t invocation = 0;
    for (uint32_t slot : {0u, 1u, 0u}) {
        SCOPED_TRACE(slot);
        Attempt call(runner, slot, ++invocation, 2048);
        ASSERT_EQ(call.prepare(), 0);
        if (invocation == 1) {
            staging = runner.retained_temp_addr(slot);
            ASSERT_NE(staging, 0u);
        }
        EXPECT_EQ(runner.retained_temp_addr(slot), staging);
        EXPECT_EQ(runner.retained_temp_addr(1 - slot), 0u);
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_EQ(runner.admissible_run_resource_sets(), slot == 0 ? 2u : 1u);
    }
}

class HeldOutputRunner : public FencedCompletionRunner {
public:
    bool supports_execution_gate() const override { return true; }
    int bind_execution_gate(PreparedExecution &) override { return 0; }
};

TEST_F(NativeAdmissionTest, ExecutionGateReclaimsIdleOutputWithoutDisturbingPendingDownload) {
    HeldOutputRunner runner;
    runner.use_output_argument();
    Attempt previous(runner, 1, 1, 64 * 1024);
    Attempt pending(runner, 0, 2, 1024);
    ASSERT_EQ(previous.prepare(), 0);
    auto &transport = control();
    constexpr size_t budget = 1u << 30;
    transport.pinned_available = budget;
    ASSERT_EQ(simpler_launch_run(&runner, previous.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, previous.storage), 0);
    const auto idle_bytes = budget - transport.pinned_available;
    ASSERT_EQ(pending.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, pending.storage), 0);
    ASSERT_EQ(transport.async_downloads.size(), 2u);
    std::memset(bound_runtime(pending).get_orch_args().tensor(0).data_as<void>(), 0x43, pending.bytes.size());

    // Gate preparation precedes reservation of the next run's output bytes.
    Attempt next(runner, 1, 3);
    ASSERT_EQ(next.prepare(), 0);
    auto &prepared = *static_cast<NativeRunContext<DeviceRunnerBase> *>(next.storage)->prepared_execution;
    // Account for architecture-specific metadata before applying pressure.
    ASSERT_TRUE(transport.pinned_refusals.empty());
    transport.pinned_available = 0;
    ASSERT_EQ(runner.prepare_execution_gate(prepared), 0);
    EXPECT_EQ(transport.pinned_refusals, std::vector<size_t>{sizeof(ExecutionGateRecord)});
    EXPECT_EQ(transport.pinned_available, idle_bytes - sizeof(ExecutionGateRecord));
    ASSERT_EQ(runner.rollback_unsubmitted_execution_gate(prepared), 0);
    EXPECT_EQ(transport.pinned_available, idle_bytes);
    EXPECT_FALSE(transport.async_downloads.back().complete);
    ASSERT_EQ(simpler_finalize_run(&runner, pending.storage), 0);
    EXPECT_EQ(pending.bytes, std::vector<uint8_t>(pending.bytes.size(), 0x43));
}

TEST_F(NativeAdmissionTest, ObservedProgramOutputReusesStagingWithoutPublishingAnotherBlock) {
    HeldOutputRunner runner;
    runner.use_output_argument();
    uint64_t staging = 0;
    SimplerWorkspaceReport first{};
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
        Attempt call(runner, 0, epoch, 1031);
        ASSERT_EQ(call.prepare(), 0);
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(runner.workspace_report(&report));
        if (epoch == 1) {
            staging = runner.retained_temp_addr(0);
            ASSERT_NE(staging, 0u);
            first = report;
        }
        EXPECT_EQ(runner.retained_temp_addr(0), staging);
        EXPECT_EQ(report.blocks_published, first.blocks_published);
        const bool cancel = epoch == 2;
        const size_t download = control().async_downloads.size();
        ASSERT_EQ(simpler_enqueue_run_held(&runner, call.storage, nullptr), 0);
        ASSERT_EQ(control().async_downloads.size(), download + 1);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(call.storage);
        const auto &prepared = *state->active_execution->prepared;
        const auto decision = cancel ? ExecutionGateDecision::Cancel : ExecutionGateDecision::Go;
        ASSERT_EQ(simpler_release_execution_gate(&runner, call.storage, static_cast<uint32_t>(decision)), 0);
        auto *record = reinterpret_cast<ExecutionGateRecord *>(prepared.execution_gate->device_address());
        record->aicpu.outcome = record->aic.outcome = record->aiv.outcome =
            static_cast<uint32_t>(cancel ? ExecutionGateOutcome::Cancel : ExecutionGateOutcome::Go);
        // CANCEL leaves the preceding GO's bytes in the same pure OUT slice.
        auto *out = bound_runtime(call).get_orch_args().tensor(0).data_as<uint8_t>();
        if (cancel) {
            EXPECT_EQ(*out, 0x41);
        } else {
            std::memset(out, static_cast<int>(0x40 + epoch), call.bytes.size());
        }
        control().events_complete = false;
        EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_TRUE(prepared.output_staging);
        EXPECT_FALSE(control().async_downloads[download].complete);
        control().events_complete = true;
        ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), 0);
        ASSERT_EQ(prepared.execution_gate->validate_completed(true, true), 0);
        EXPECT_TRUE(control().async_downloads[download].complete);
        EXPECT_FALSE(prepared.output_staging);
        ASSERT_EQ(runner.retained_temp_addr(0), staging);
        const int expected = cancel ? SIMPLER_NATIVE_RUN_CANCELLED : 0;
        EXPECT_EQ(simpler_wait_run(&runner, call.storage), expected);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), expected);
        EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), cancel ? 0x71 : 0x40 + epoch));
    }
}

TEST_F(NativeAdmissionTest, CurrentInputStagingCoversNextBindAfterLateOutputObservation) {
    FencedCompletionRunner runner;
    runner.use_inout_argument();
    Attempt output(runner, 0, 1);
    ASSERT_EQ(output.prepare(), 0);
    const auto old = runner.retained_temp_addr(0);
    ASSERT_NE(old, 0u);
    ASSERT_EQ(simpler_launch_run(&runner, output.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, output.storage), 0);

    runner.use_input_argument();
    Attempt input(runner, 0, 2, 2048);
    ASSERT_EQ(input.prepare(), 0);
    void *const current = bound_runtime(input).get_orch_args().tensor(0).data_as<void>();
    ASSERT_NE(current, nullptr);
    control().selected_free = input_allocation_base(current, input.bytes.size());
    ASSERT_NE(control().selected_free, nullptr);
    ASSERT_EQ(simpler_launch_run(&runner, input.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, input.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, input.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, output.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, output.storage), 0);
    ASSERT_EQ(control().selected_free_attempts, 0u);

    Attempt next(runner, 0, 3, input.bytes.size());
    ASSERT_EQ(next.prepare(), 0);
    EXPECT_EQ(bound_runtime(next).get_orch_args().tensor(0).data_as<void>(), current);
    EXPECT_EQ(control().selected_free_attempts, 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
}

TEST_F(NativeAdmissionTest, MissingOrOutOfRangeArgumentsPreserveReusableStaging) {
    for (bool missing : {true, false}) {
        FencedCompletionRunner runner;
        runner.use_inout_argument();
        Attempt output(runner, 0, 1);
        ASSERT_EQ(output.prepare(), 0);
        const auto staging = runner.retained_temp_addr(0);
        ASSERT_NE(staging, 0u);
        ASSERT_EQ(simpler_launch_run(&runner, output.storage), 0);
        ASSERT_EQ(simpler_wait_run_completion(&runner, output.storage), 0);
        ASSERT_EQ(runner.retained_temp_addr(0), staging);
        ASSERT_EQ(simpler_wait_run(&runner, output.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, output.storage), 0);

        Attempt next(runner, 0, 2);
        --next.args.tensor(0).buffer.size;
        const auto *args = missing ? nullptr : &next.args;
        control().selected_free = reinterpret_cast<void *>(staging);
        const int rc = simpler_prepare_run(&runner, next.storage, 1, args, &next.config, &next.descriptor);
        EXPECT_EQ(rc, missing ? PTO_RUNTIME_ERR_INTERNAL : PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(control().selected_free_attempts, 0u);
        ASSERT_EQ(runner.retained_temp_addr(0), staging);
        Attempt retry(runner, 0, 3);
        ASSERT_EQ(retry.prepare(), 0);
        EXPECT_EQ(runner.retained_temp_addr(0), staging);
        EXPECT_EQ(control().selected_free_attempts, 0u);
        ASSERT_EQ(simpler_finalize_run(&runner, retry.storage), 0);
        control().selected_free = nullptr;
    }
}

TEST_F(NativeAdmissionTest, ReusedExecutionSlotsPreserveSixUnobservedProgramOutputs) {
    FencedCompletionRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    runner.use_inout_argument();
    std::vector<std::unique_ptr<Attempt>> calls;
    std::array<void *, 2> pinned{};
    for (uint64_t invocation = 0; invocation != 6; ++invocation) {
        auto call = std::make_unique<Attempt>(runner, invocation % 2, invocation + 10);
        ASSERT_EQ(call->prepare(), 0) << "an unobserved output is not an execution-slot occupant";
        const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
            return item.second == call->bytes.data();
        });
        ASSERT_NE(upload, control().uploads.end());
        void *const backing = upload->first;
        ASSERT_EQ(simpler_launch_run(&runner, call->storage), 0);
        std::memset(backing, static_cast<int>(0x40 + invocation), call->bytes.size());
        ASSERT_EQ(simpler_poll_run(&runner, call->storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        ASSERT_EQ(control().async_downloads.size(), invocation + 1);
        const auto &copy = control().async_downloads.back();
        EXPECT_TRUE(copy.complete);
        EXPECT_EQ(copy.source, backing);
        auto &slot = pinned[invocation % 2];
        if (invocation < 2) slot = copy.destination;
        EXPECT_EQ(copy.destination, slot);
        EXPECT_FALSE(runner.holds(call->workspace));
        calls.push_back(std::move(call));
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto &bytes = calls[i]->bytes;
            EXPECT_EQ(bytes, std::vector<uint8_t>(bytes.size(), static_cast<uint8_t>(0x40 + i)));
        }
    }
    EXPECT_NE(pinned[0], pinned[1]);
    for (size_t remaining = calls.size(); remaining != 0; --remaining) {
        const size_t index = remaining - 1;
        auto &call = *calls[index];
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_TRUE(call.empty());
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto &bytes = calls[i]->bytes;
            const uint8_t expected = static_cast<uint8_t>(0x40 + i);
            EXPECT_EQ(bytes, std::vector<uint8_t>(bytes.size(), expected)) << "output " << i << " after " << index;
        }
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_EQ(control().async_downloads.size(), calls.size());
        EXPECT_EQ(control().observed_streams.size(), 2 * (calls.size() - index));
    }
}

TEST_F(NativeAdmissionTest, HbgReusesCompletedInputsWithUnobservedOutputs) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a2a3sim" ||
        std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") {
        GTEST_SKIP() << "the A2/A3 onboard HBG host path is exercised over CPU transport";
    }
    FencedCompletionRunner runner;
    runner.use_input_argument();
    constexpr size_t input_bytes = 4 * 1024 * 1024;
    constexpr uint32_t output_bytes = 4096;
    struct Call {
        Call(FencedCompletionRunner &runner, uint64_t epoch) :
            attempt(runner, 0, epoch, input_bytes),
            output(output_bytes, 0) {
            ChipTensor tensor;
            const uint32_t shape[] = {output_bytes};
            tensor.init_external(output.data(), output.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
            tensor.tag = TensorArgType::OUTPUT_EXISTING;
            attempt.args.add_tensor(tensor);
        }
        Attempt attempt;
        std::vector<uint8_t> output;
    };
    {
        Call failed(runner, 1);
        control().copy_rc = -761;
        control().copy_error_bytes = input_bytes;
        const int rc = failed.attempt.prepare();
        control().copy_rc = 0;
        control().copy_error_bytes = 0;
        ASSERT_NE(rc, 0);
        EXPECT_EQ(callbacks, 0);
        EXPECT_TRUE(failed.attempt.consume_release());
        EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    }
    std::vector<std::unique_ptr<Call>> calls;
    void *first_output = nullptr;
    void *input = nullptr;
    size_t first_charge = 0;
    for (size_t index = 0; index != 4; ++index) {
        auto call = std::make_unique<Call>(runner, index + 2);
        const auto input_value = static_cast<uint8_t>(index + 1);
        auto &input_bytes_for_run = call->attempt.bytes;
        std::fill(input_bytes_for_run.begin(), input_bytes_for_run.end(), input_value);
        auto *storage = call->attempt.storage;
        calls.push_back(std::move(call));
        ASSERT_EQ(calls.back()->attempt.prepare(), 0);
        const auto &runtime = bound_runtime(calls.back()->attempt);
        const auto &args = runtime.get_orch_args();
        ASSERT_EQ(args.tensor_count(), 2);
        ASSERT_TRUE(runtime.has_pending_outputs());
        if (index == 0) {
            input = args.tensor(0).data_as<void>();
            first_charge = runner.charged();
        }
        ASSERT_EQ(args.tensor(0).data_as<void>(), input);
        ASSERT_NE(input, nullptr);
        EXPECT_EQ(std::memcmp(input, input_bytes_for_run.data(), input_bytes_for_run.size()), 0);
        void *output = args.tensor(1).data_as<void>();
        if (index == 0) first_output = output;
        EXPECT_EQ(output, first_output);
        EXPECT_EQ(runner.charged(), first_charge);
        ASSERT_EQ(simpler_launch_run(&runner, storage), 0);
        std::memset(output, static_cast<int>(0x41 + index), output_bytes);
        ASSERT_EQ(simpler_wait_run_completion(&runner, storage), 0);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_EQ(calls.back()->output, std::vector<uint8_t>(output_bytes, 0x41 + index));
    }
    for (size_t remaining = calls.size(); remaining > 0; --remaining) {
        auto &call = *calls[remaining - 1];
        ASSERT_EQ(simpler_finalize_run(&runner, call.attempt.storage), 0);
        EXPECT_EQ(call.output, std::vector<uint8_t>(output_bytes, 0x40 + remaining));
        EXPECT_TRUE(std::all_of(call.attempt.bytes.begin(), call.attempt.bytes.end(), [remaining](uint8_t value) {
            return value == remaining;
        }));
    }
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(control().async_downloads.size(), calls.size());
}

TEST_F(NativeAdmissionTest, UnmanagedWorkspaceKeepsCompletedHostOutputsAcrossSlotReuse) {
    FencedCompletionRunner runner(false);
    ASSERT_FALSE(runner.workspace_enabled());
    runner.use_inout_argument();
    std::vector<std::unique_ptr<Attempt>> calls;
    void *first_backing = nullptr;
    for (uint64_t index = 0; index != 2; ++index) {
        auto call = std::make_unique<Attempt>(runner, 0, index + 10);
        ASSERT_EQ(call->prepare(), 0);
        const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
            return item.second == call->bytes.data();
        });
        ASSERT_NE(upload, control().uploads.end());
        void *const backing = upload->first;
        if (index == 0) first_backing = backing;
        EXPECT_EQ(backing, first_backing);
        ASSERT_EQ(simpler_launch_run(&runner, call->storage), 0);
        std::memset(backing, static_cast<int>(0x50 + index), call->bytes.size());
        ASSERT_EQ(simpler_poll_run(&runner, call->storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(control().d2h_calls, 0u);
        calls.push_back(std::move(call));
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto &bytes = calls[i]->bytes;
            EXPECT_EQ(bytes, std::vector<uint8_t>(bytes.size(), static_cast<uint8_t>(0x50 + i)));
        }
    }
    for (size_t remaining = calls.size(); remaining != 0; --remaining) {
        const size_t index = remaining - 1;
        auto &call = *calls[index];
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), static_cast<uint8_t>(0x50 + index)));
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_TRUE(call.empty());
        EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), static_cast<uint8_t>(0x50 + index)));
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_EQ(control().async_downloads.size(), calls.size());
        EXPECT_EQ(control().observed_streams.size(), 2 * (calls.size() - index));
    }
}

TEST_F(NativeAdmissionTest, CooperativeObservationDoesNotRetireUntilPhysicalProof) {
    FencedCompletionRunner runner;
    Attempt call(runner, 0, 10);
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    int complete = 1;
    EXPECT_EQ(simpler_progress_run_observation(&runner, call.storage, nullptr), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    control().events_complete = false;
    ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
    EXPECT_EQ(complete, 0);
    EXPECT_FALSE(call.empty());
    control().events_complete = true;
    ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
    EXPECT_EQ(complete, 1);
    ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_TRUE(call.empty());
}

TEST_F(NativeAdmissionTest, CooperativeObservationKeepsProofWhileRetirementIsPending) {
    GatedRetirementRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    runner.use_inout_argument();
    Attempt first(runner, 0, 10);
    Attempt second(runner, 1, 20);
    ASSERT_EQ(first.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(first.storage);
    const std::weak_ptr<const PreparedRunResources> backing = state->prepared_execution->prepared_use->resources();
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(second.prepare(), 0);
    const size_t reservations = runner.reservations();
    const auto output = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &row) {
        return row.second == first.bytes.data();
    });
    ASSERT_NE(output, control().uploads.end());
    std::memset(output->first, 0x42, first.bytes.size());

    // The device and queued waits have completed. Only the retirement
    // operation is held, as when the next prepare reclaims a stream pair.
    control().events_complete = true;
    int complete = 1;
    EXPECT_EQ(simpler_progress_run_observation(&runner, first.storage, &complete), 0);
    EXPECT_EQ(complete, 0);
    EXPECT_EQ(runner.pending_retirements, 1);
    EXPECT_EQ(runner.retire_execution_calls, 0);
    EXPECT_TRUE(state->active_execution->prepared->physical_complete);
    EXPECT_TRUE(state->active_execution->prepared->resources_owned);
    EXPECT_FALSE(state->execution_retired);
    EXPECT_FALSE(backing.expired());
    EXPECT_EQ(runner.reservations(), reservations);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(first.bytes, std::vector<uint8_t>(first.bytes.size(), 0x71));

    runner.release_retirement();
    ASSERT_EQ(simpler_progress_run_observation(&runner, first.storage, &complete), 0);
    EXPECT_EQ(complete, 1);
    EXPECT_EQ(runner.retire_execution_calls, 1);
    ASSERT_EQ(simpler_launch_run(&runner, second.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_EQ(first.bytes, std::vector<uint8_t>(first.bytes.size(), 0x42));
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(control().async_downloads.size(), 2u);
    ASSERT_EQ(simpler_wait_run_completion(&runner, second.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, second.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    EXPECT_TRUE(first.empty());
    EXPECT_TRUE(second.empty());
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, CooperativeRetryCleansUpAfterBlockingRetirementAndJoinedOwner) {
    GatedRetirementRunner runner;
    runner.use_inout_argument();
    Attempt call(runner, 0, 10);
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    runner.gate_first_retirement = false;
    int joined_owner = 0;
    ASSERT_EQ(runner.pair().mark_submitted(&joined_owner), 0);
    runner.fail_diagnostics = true;
    ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.diagnostic_calls, 1);
    EXPECT_EQ(runner.recovery_calls, 0);
    EXPECT_EQ(runner.retire_execution_calls, 0);
    EXPECT_TRUE(runner.holds(call.workspace));
    EXPECT_EQ(control().d2h_calls, 0u);
    ASSERT_EQ(runner.pair().live_owner_count(), 1u);
    ASSERT_EQ(runner.pair().retire(RunStreamPair::CompletionStatus::Complete, &joined_owner), 0);
    int complete = 0;
    ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
    EXPECT_EQ(complete, 1);
    EXPECT_EQ(runner.diagnostic_calls, 2);
    EXPECT_EQ(runner.retire_execution_calls, 1);
    ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
    EXPECT_EQ(runner.retire_execution_calls, 1);
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(control().d2h_calls, 0u);
    ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(control().async_downloads.size(), 1u);
    EXPECT_FALSE(runner.holds(call.workspace));

    Attempt next(runner, 0, 11);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, next.storage), 0);
    ASSERT_EQ(simpler_wait_run_completion(&runner, next.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, next.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
    EXPECT_EQ(runner.retire_execution_calls, 2);
    EXPECT_EQ(runner.recovery_calls, 0);
}

TEST_F(NativeAdmissionTest, BlockingRetirementLockTimeoutPreservesRunForRetry) {
    GatedRetirementRunner runner;
    Attempt call(runner, 0, 10);
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    runner.set_lock_timeout_ms(25);
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(simpler_wait_run_completion(&runner, call.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(25));
    EXPECT_EQ(runner.retire_execution_calls, 0);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(runner.holds(call.workspace));
    runner.release_retirement();
    ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), 0);
    EXPECT_EQ(runner.retire_execution_calls, 1);
    ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_EQ(runner.reservations(), 0u);
}

static void check_retirement_pending_program_lane(bool blocking) {
    GatedRetirementRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    runner.use_inout_argument();
    ChipWorker worker;
    bind_program_lane(worker, runner);
    worker.progress_run_observation_fn_ = simpler_progress_run_observation;
    if (blocking) {
        // Keep the initial lane probe pending so wait_until enters the blocking C API.
        worker.poll_run_fn_ = [](void *, void *) {
            return static_cast<int>(SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        };
        runner.release_on_wait = true;
    }
    auto reset_worker = RAIIScopeGuard([&]() {
        worker.initialized_ = false;
        worker.device_ctx_ = nullptr;
    });
    {
        ChipRunLane lane(worker);
        CallConfig config{};
        std::array<std::vector<uint8_t>, 3> host{
            std::vector<uint8_t>(64, 0x71), std::vector<uint8_t>(64, 0x71), std::vector<uint8_t>(64, 0x71)
        };
        auto submit = [&](size_t index, uint32_t slot, uint64_t id) {
            ChipTensor tensor;
            const uint32_t shape[] = {static_cast<uint32_t>(host[index].size())};
            tensor.init_external(host[index].data(), host[index].size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
            ChipStorageTaskArgs args;
            tensor.tag = TensorArgType::INOUT;
            args.add_tensor(tensor);
            return lane.submit(1, args, config, PipelineSlotLease{slot, 0, id}, id, id);
        };
        auto set_result = [&](size_t index, uint8_t result) {
            const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &row) {
                return row.second == host[index].data();
            });
            EXPECT_NE(upload, control().uploads.end());
            if (upload != control().uploads.end()) std::memset(upload->first, result, host[index].size());
        };

        control().events_complete = false;
        ChipRun first = submit(0, 0, 1);
        ChipRun second = submit(1, 1, 2);
        EXPECT_TRUE(first.launched());
        set_result(0, 0x42);
        // A blocking observation can drain both downloads on the shared stream.
        set_result(1, 0x53);
        control().events_complete = true;
        if (!blocking) {
            EXPECT_FALSE(first.progress_observation());
            EXPECT_FALSE(first.lane_poisoned());
            EXPECT_FALSE(first.execution_ended());
            EXPECT_EQ(runner.pending_retirements, 1);
            EXPECT_EQ(host[0], std::vector<uint8_t>(host[0].size(), 0x71));
            runner.release_retirement();
            EXPECT_TRUE(first.progress_observation());
            EXPECT_TRUE(first.execution_ended());
        }
        ASSERT_NO_THROW(ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max())));
        EXPECT_EQ(runner.pending_retirements, 1);
        EXPECT_EQ(host[0], std::vector<uint8_t>(host[0].size(), 0x42));
        EXPECT_TRUE(second.launched());
        EXPECT_TRUE(second.progress_observation());
        EXPECT_NO_THROW(EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max())));
        EXPECT_EQ(host[1], std::vector<uint8_t>(host[1].size(), 0x53));
        EXPECT_FALSE(second.lane_poisoned());
        ChipRun third = submit(2, 0, 3);
        set_result(2, 0x64);
        EXPECT_TRUE(third.progress_observation());
        EXPECT_NO_THROW(EXPECT_TRUE(third.wait_until(ChipRun::Deadline::max())));
        EXPECT_EQ(host[2], std::vector<uint8_t>(host[2].size(), 0x64));
        EXPECT_FALSE(third.lane_poisoned());
        EXPECT_NO_THROW(lane.close());
    }
}

TEST_F(NativeAdmissionTest, CooperativeRetirementPendingDoesNotPoisonProgramLane) {
    check_retirement_pending_program_lane(false);
}

TEST_F(NativeAdmissionTest, BlockingRetirementPendingDoesNotPoisonProgramLane) {
    check_retirement_pending_program_lane(true);
}

// Physical proof and its native resource retirement have one owner.
TEST_F(NativeAdmissionTest, CompletionObservationRetiresExecutionExactlyOnce) {
    for (bool cooperative : {false, true}) {
        FencedCompletionRunner runner;
        Attempt call(runner, 0, 10);
        ASSERT_EQ(call.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        int complete = 0;
        if (cooperative) {
            control().events_complete = false;
            ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
            EXPECT_EQ(complete, 0);
            EXPECT_EQ(runner.retire_execution_calls, 0);
            control().events_complete = true;
            ASSERT_EQ(simpler_progress_run_observation(&runner, call.storage, &complete), 0);
            EXPECT_EQ(complete, 1);
        } else {
            ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), 0);
        }
        EXPECT_EQ(runner.retire_execution_calls, 1);
        ASSERT_EQ(simpler_wait_run_completion(&runner, call.storage), 0);
        EXPECT_EQ(runner.retire_execution_calls, 1);
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_TRUE(call.empty());
    }
}

TEST_F(NativeAdmissionTest, CooperativeObservationReportsSdkExpiryWithoutClaimingLastUse) {
    EXPECT_EXIT(
        {
            class ConfiguredRunner : public FencedCompletionRunner {
            public:
                ConfiguredRunner() { timeout_config_.stream_sync_timeout_ms = 0; }
            } runner;
            Attempt call(runner, 0, 10);
            if (call.prepare() != 0 || simpler_launch_run(&runner, call.storage) != 0) std::_Exit(1);
            control().events_complete = false;
            control().event_wait_rc = 507047;
            int complete = 1;
            if (simpler_progress_run_observation(&runner, call.storage, &complete) != 507047 || complete != 0)
                std::_Exit(2);
            const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(call.storage);
            if (state->physical_complete || state->execution_retired || call.empty() || !runner.holds(call.workspace))
                std::_Exit(3);
            if (!control().observed_streams.empty() || control().d2h_calls != 0) std::_Exit(4);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, FinalizeTimeoutLeavesTheOutcomeAndOutputForRetry) {
    class DelayedRunner : public FencedCompletionRunner {
    public:
        DelayedRunner() { timeout_config_.stream_sync_timeout_ms = 0; }
        bool ready{false};
        int poll_execution(const ActiveExecution &active) override {
            return ready ? FencedCompletionRunner::poll_execution(active) : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        }
    } runner;
    runner.use_inout_argument();
    Attempt call(runner, 0, 10);
    ASSERT_EQ(call.prepare(), 0);
    int32_t cancel = 0;
    const int bound = simpler_bind_peer_cancel(&runner, call.storage, &cancel);
    if (bound == PTO_RUNTIME_ERR_UNSUPPORTED) {
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        GTEST_SKIP() << "runtime does not support peer cancellation";
    }
    ASSERT_EQ(bound, 0);
    const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
        return item.second == call.bytes.data();
    });
    ASSERT_NE(upload, control().uploads.end());
    void *const backing = upload->first;
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    std::memset(backing, 0x42, call.bytes.size());
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
    EXPECT_FALSE(call.empty());
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x71));
    runner.ready = true;
    EXPECT_EQ(simpler_wait_run(&runner, call.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));
    EXPECT_TRUE(call.empty());
}

TEST_F(NativeAdmissionTest, RetiredProgramCallKeepsItsOutputAndIdentityAcrossBindRefusal) {
    FencedCompletionRunner runner(false);
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    runner.use_inout_argument();
    Attempt first(runner, 0, 10);
    ASSERT_EQ(first.prepare(), 0);
    const auto first_upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
        return item.second == first.bytes.data();
    });
    ASSERT_NE(first_upload, control().uploads.end());
    void *const first_output = first_upload->first;
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    std::memset(first_output, 0x42, first.bytes.size());
    ASSERT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);

    Attempt second(runner, 0, 11);
    ASSERT_EQ(second.prepare(), 0);
    const auto second_upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
        return item.second == second.bytes.data();
    });
    ASSERT_NE(second_upload, control().uploads.end());
    void *const second_output = second_upload->first;
    ASSERT_EQ(second_output, first_output);
    ASSERT_EQ(simpler_launch_run(&runner, second.storage), 0);
    std::memset(second_output, 0x53, second.bytes.size());
    ASSERT_EQ(simpler_poll_run(&runner, second.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    const size_t owned_bytes = control().bytes;
    ASSERT_TRUE(control().observed_streams.empty());
    ASSERT_EQ(control().d2h_calls, 0u);

    control().attach_rc = -37;
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), -37);
    EXPECT_FALSE(first.empty()) << "a refused Program binding must retain its canonical carrier";
    EXPECT_EQ(control().bytes, owned_bytes) << "refused binding freed call-owned backing";
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_EQ(first.bytes, std::vector<uint8_t>(first.bytes.size(), 0x42));

    control().attach_rc = 0;
    EXPECT_EQ(simpler_wait_run(&runner, first.storage), 0) << "binding refusal must not cache a call error";
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_EQ(first.bytes, std::vector<uint8_t>(first.bytes.size(), 0x42));
    EXPECT_EQ(simpler_wait_run(&runner, second.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    EXPECT_EQ(second.bytes, std::vector<uint8_t>(second.bytes.size(), 0x53));
}

TEST_F(NativeAdmissionTest, LateErrorsReadEachCallsRecordAfterTheSharedArenaIsReused) {
    auto &logger = HostLogger::get_instance();
    const auto previous = static_cast<simpler::log::LogLevel>(logger.level());
    auto restore = RAIIScopeGuard([&] {
        logger.set_level(previous, true);
    });
    logger.set_level(simpler::log::LogLevel::WARN, true);
    FencedCompletionRunner runner;
    std::vector<std::unique_ptr<Attempt>> calls;
    std::vector<const void *> records;
    for (int index = 0; index != 2; ++index) {
        auto call = std::make_unique<Attempt>(runner, 0, index + 10);
        runner.published_error = -101 - index;
        ASSERT_EQ(call->prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, call->storage), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(call->storage);
        records.push_back(
            reinterpret_cast<const void *>(state->active_execution->prepared->kernel_args.args.run_result_data_base)
        );
        ASSERT_EQ(simpler_poll_run(&runner, call->storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        calls.push_back(std::move(call));
    }
    ASSERT_NE(records[0], records[1]);
    EXPECT_EQ(control().d2h_calls, 0u);
    EXPECT_TRUE(control().observed_streams.empty());
    for (size_t remaining = calls.size(); remaining != 0; --remaining) {
        const size_t index = remaining - 1;
        auto &call = *calls[index];
        const int stream_error = -735 - static_cast<int>(index);
        control().stream_sync_rc = stream_error;
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), stream_error);
        testing::internal::CaptureStderr();
        const int finalized = simpler_finalize_run(&runner, call.storage);
        const std::string log = testing::internal::GetCapturedStderr();
        EXPECT_EQ(finalized, stream_error);
        EXPECT_NE(log.find("Skipping tensor copy-back because execution failed"), std::string::npos);
        EXPECT_TRUE(call.empty());
        ASSERT_EQ(control().downloads.size(), calls.size() - index);
        EXPECT_EQ(control().downloads.back(), records[index]);
        EXPECT_EQ(control().d2h_bytes, sizeof(DeviceRunResultRegion) * (calls.size() - index));
    }
    control().stream_sync_rc = 0;
}

TEST_F(NativeAdmissionTest, CompletedBoundariesCannotHideALaterStreamObserverError) {
    // The failed observer leaves quarantined device storage. The subprocess
    // owns its final disposal without fabricating a successful drain.
    EXPECT_EXIT(
        {
            FencedCompletionRunner runner;
            runner.use_inout_argument();
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
                return item.second == active.bytes.data();
            });
            if (upload == control().uploads.end()) std::_Exit(9);
            std::memset(upload->first, 0x42, active.bytes.size());
            if (simpler_poll_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_POLL_COMPLETE) std::_Exit(2);
            if (control().d2h_calls != 0 || !control().observed_streams.empty()) std::_Exit(3);
            control().stream_sync_rc = -735;
            if (simpler_wait_run(&runner, active.storage) != -735) std::_Exit(4);
            const size_t observations = control().observed_streams.size();
            if (observations == 0) std::_Exit(5);
            control().stream_sync_rc = 0;
            if (simpler_wait_run(&runner, active.storage) != -735) std::_Exit(6);
            if (simpler_finalize_run(&runner, active.storage) != -735) std::_Exit(7);
            if (control().observed_streams.size() != observations) std::_Exit(8);
            if (control().async_downloads.size() != 1 || !control().async_downloads.front().complete) std::_Exit(10);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, FailedObservationWithoutBoundaryProofRetainsTheCall) {
    EXPECT_EXIT(
        {
            FencedCompletionRunner runner;
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            control().events_complete = false;
            control().event_wait_rc = -753;
            control().stream_sync_rc = -754;
            if (simpler_poll_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_POLL_NOT_READY) std::_Exit(2);
            const int first_error = simpler_wait_run(&runner, active.storage);
            if (first_error == 0) std::_Exit(3);
            if (simpler_poll_run(&runner, active.storage) == SIMPLER_NATIVE_RUN_POLL_COMPLETE) std::_Exit(4);
            if (!runner.holds(active.workspace) || runner.reservations() != 1) std::_Exit(5);
            Attempt successor(runner, 0, 20);
            if (successor.prepare() == 0) std::_Exit(6);
            if (simpler_wait_run(&runner, active.storage) != first_error) std::_Exit(7);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, SdkObserverErrorOutranksPrivateFailureAfterDownload) {
    for (int private_error : {-100, -5}) {
        SCOPED_TRACE(private_error);
        EXPECT_EXIT(
            {
                FencedCompletionRunner runner;
                runner.use_inout_argument();
                runner.published_error = private_error;
                Attempt active(runner, 0, 10);
                if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
                const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(active.storage);
                const void *record = reinterpret_cast<const void *>(
                    state->active_execution->prepared->kernel_args.args.run_result_data_base
                );
                void *cpu_stream = state->active_execution->prepared->streams.aicpu;
                auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
                    return item.second == active.bytes.data();
                });
                if (upload == control().uploads.end()) std::_Exit(2);
                std::memset(upload->first, 0x42, active.bytes.size());
                if (simpler_poll_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_POLL_COMPLETE) std::_Exit(3);
                if (control().d2h_calls != 0 || !control().observed_streams.empty()) std::_Exit(4);
                control().stream_sync_rc = 507018;
                if (simpler_wait_run(&runner, active.storage) != 507018) std::_Exit(5);
                if (control().observed_streams != std::vector<void *>{cpu_stream}) std::_Exit(6);
                if (control().downloads != std::vector<const void *>{record}) std::_Exit(7);
                control().stream_sync_rc = 0;
                if (simpler_wait_run(&runner, active.storage) != 507018) std::_Exit(8);
                if (simpler_finalize_run(&runner, active.storage) != 507018) std::_Exit(9);
                if (!active.empty()) std::_Exit(10);
                if (control().observed_streams != std::vector<void *>{cpu_stream}) std::_Exit(11);
                if (control().downloads != std::vector<const void *>{record}) std::_Exit(12);
                if (control().d2h_bytes != sizeof(DeviceRunResultRegion)) std::_Exit(13);
                if (control().async_downloads.size() != 1 || !control().async_downloads.front().complete)
                    std::_Exit(14);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, FatalRunPublishesOnceAndCannotReenterAfterResetDuringCloseRetry) {
    class RetryRunner : public GateRecoveryRunner {
        int finalize_impl() override {
            if (terminal_reset_confirmed()) {
                device_id_ = -1;
                return 0;
            }
            const int rc = GateRecoveryRunner::finalize_impl();
            return rc != 0 ? rc : -993;  // Final SDK shutdown failed after the reset.
        }
    };
    ASSERT_EXIT(
        {
            RetryRunner runner;
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(active.storage);
            state->trace_start_ns = 1;
            runner.drain_result = DrainOutcome::device_error(507018);
            runner.note_program_sdk_error(507018);
            if (simpler_wait_run(&runner, active.storage) != 507018) std::_Exit(2);
            for (int i = 0; i < 2; ++i) {
                if (simpler_finalize_run(&runner, active.storage) != 507018) std::_Exit(3);
                if (state->physical_complete || state->trace_start_ns != 0 || active.empty()) std::_Exit(4);
            }
            runner.reset_succeeds = true;
            if (finalize_device(&runner) != -993 || !runner.terminal_reset_confirmed()) std::_Exit(5);
            if (simpler_execution_environment_releasable_ctx(&runner) != 0) std::_Exit(11);
            if (!runner.native_runs_outstanding()) std::_Exit(6);
            if (simpler_poll_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_POLL_ERROR) std::_Exit(7);
            if (simpler_wait_run(&runner, active.storage) != PTO_RUNTIME_ERR_INTERNAL) std::_Exit(8);
            if (simpler_finalize_run(&runner, active.storage) != PTO_RUNTIME_ERR_INTERNAL) std::_Exit(9);
            if (finalize_device(&runner) != 0 || runner.native_runs_outstanding()) std::_Exit(10);
            if (simpler_execution_environment_releasable_ctx(&runner) != 1) std::_Exit(12);
            if (may_initialize_context(runner.teardown_proof(), false, false)) std::_Exit(13);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, SdkErrorWithoutPhysicalCompletionRetainsTheOwner) {
    EXPECT_EXIT(
        {
            FencedCompletionRunner runner;
            runner.use_inout_argument();
            runner.published_error = -100;
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(active.storage);
            const void *record = reinterpret_cast<const void *>(
                state->active_execution->prepared->kernel_args.args.run_result_data_base
            );
            void *cpu_stream = state->active_execution->prepared->streams.aicpu;
            control().events_complete = false;
            control().stream_sync_rc = 507018;
            if (simpler_poll_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_POLL_NOT_READY) std::_Exit(2);
            if (control().d2h_calls != 0 || !control().observed_streams.empty()) std::_Exit(3);
            if (simpler_wait_run(&runner, active.storage) != 507018) std::_Exit(4);
            if (state->physical_complete || active.empty()) std::_Exit(5);
            if (control().observed_streams != std::vector<void *>{cpu_stream}) std::_Exit(6);
            control().stream_sync_rc = 0;
            if (simpler_wait_run(&runner, active.storage) != 507018) std::_Exit(7);
            if (simpler_finalize_run(&runner, active.storage) != 507018) std::_Exit(8);
            if (state->physical_complete || active.empty()) std::_Exit(9);
            if (!runner.holds(active.workspace) || runner.reservations() != 1) std::_Exit(10);
            Attempt successor(runner, 0, 20);
            if (successor.prepare() == 0) std::_Exit(11);
            if (control().observed_streams != std::vector<void *>{cpu_stream}) std::_Exit(12);
            // SDK failure leaves the producer live. Confirm the commit before the full copy.
            if (control().downloads != (std::vector<const void *>{record, record})) std::_Exit(13);
            if (control().d2h_bytes != sizeof(uint32_t) + sizeof(DeviceRunResultRegion)) std::_Exit(14);
            if (active.bytes != std::vector<uint8_t>(active.bytes.size(), 0x71)) std::_Exit(15);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, ProgramColdCleanupDebtAbandonsOnlyAfterResetAttempt) {
    class CloseRunner : public Runner {
    public:
        void own_sources() {
            ASSERT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
            ASSERT_NE(mem_alloc_.alloc(64), nullptr);
            ASSERT_EQ(rtStreamCreate(&stream_aicpu_, 0), 0);
        }
        int abandon_without_reset() { return abandon_common_after_device_failure(); }
    };
    CloseRunner runner;
    runner.own_sources();
    control().loader_finalize_error = -4243;
    EXPECT_EQ(finalize_device(&runner), -4243);
    EXPECT_EQ(control().bytes, 64u);
    EXPECT_EQ(runner.teardown_proof(), TeardownProof::Unresolved);
    EXPECT_EQ(runner.abandon_without_reset(), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(control().retired);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    control().loader_finalize_error = 0;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(control().bytes, 0u);
    EXPECT_EQ(control().calls_after_retire, 0u);
}

TEST_F(NativeAdmissionTest, NativeReleasableProofReadsRealSuccessfulCloseAndOutstandingUsers) {
    Runner runner;
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
    int owner = 0;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 1, arena_bank(1), true));
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    const size_t close_calls = control().loader_finalize_calls;
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(control().loader_finalize_calls, close_calls);
    runner.release_native_run_reservation(&owner);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(control().loader_finalize_calls, close_calls);
    runner.release_native_run_observation(&owner);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
}

TEST_F(NativeAdmissionTest, KernelColdCleanupFailureStopsAdmissionAndRetainsItsControlStream) {
    Runner runner;
    ASSERT_EQ(runner.latch_test_kernel(), 0);
    KernelContextOps ops{&runner,
                         fake_current_device,
                         fake_current_context,
                         fake_create_hidden_stream,
                         fake_destroy_hidden_stream,
                         fake_create_event,
                         fake_destroy_event};
    ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
    ASSERT_TRUE(runner.kernel_execution_state().accepts_dispatch());
    void *stream = runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu);
    control().loader_finalize_error = -4243;
    ASSERT_EQ(finalize_device(&runner), -4243);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Closing);
    EXPECT_FALSE(runner.kernel_execution_state().accepts_dispatch());
    EXPECT_EQ(runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu), stream);
    const uint8_t binary[] = {1};
    const auto image = make_chip_callable(nullptr, 0, "orch", binary, sizeof(binary), nullptr, nullptr, 0, "");
    EXPECT_EQ(
        simpler_kernel_mode_prepare_callable(&runner, 3, image.data(), image.size()), PTO_RUNTIME_ERR_INVALID_STATE
    );
    control().loader_finalize_error = 0;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Closed);
    EXPECT_FALSE(runner.kernel_execution_state().has_live_resources());
}

TEST_F(NativeAdmissionTest, RoundedTimeoutContinuesAndPreservesStreamCreationFailure) {
    TimeoutEnvironment env({"3000000", "4000", "2000"});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    control().actual_op_timeout_us = 4294967;
    control().fail_stream_create = 1;
    const uint8_t binary[] = {1};
    EXPECT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            nullptr, 0, nullptr, nullptr, 0
        ),
        -4242
    );
    EXPECT_EQ(control().stream_create_calls, 1u);
    EXPECT_EQ(control().op_timeout_calls, 1u);
    EXPECT_EQ(runner.device_id(), 0);
    EXPECT_EQ(runner.timeouts().op_execute_timeout_us, 3000000u);
    EXPECT_EQ(runner.timeouts().actual_op_execute_timeout_us, 4294967u);
    EXPECT_EQ(runner.timeouts().stream_sync_timeout_ms, 4000);
    EXPECT_EQ(runner.timeouts().scheduler_timeout_ms, 2000);
    EXPECT_EQ(runner.initialization_error(), nullptr);
    EXPECT_FALSE(runner.program_initialized());
    EXPECT_EQ(runner.teardown_proof(), TeardownProof::Unresolved);
    for (int attempt = 0; attempt != 2; ++attempt) {
        EXPECT_EQ(runner.attach_current_thread(0), 0);
    }
    EXPECT_EQ(control().stream_create_calls, 1u);
    EXPECT_EQ(control().op_timeout_calls, 1u);
    EXPECT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            nullptr, 0, nullptr, nullptr, 0
        ),
        PTO_RUNTIME_ERR_INVALID_STATE
    );
    EXPECT_EQ(control().op_timeout_calls, 1u);
}

TEST_F(NativeAdmissionTest, OperatorTimeoutSetterFailureIsPreservedBeforeStreams) {
    TimeoutEnvironment env({nullptr, nullptr, nullptr});
    TimeoutRunner runner;
    control().op_timeout_rc = -4243;
    control().fail_stream_create = 1;
    const uint8_t binary[] = {1};
    EXPECT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            nullptr, 0, nullptr, nullptr, 0
        ),
        -4243
    );
    EXPECT_EQ(control().stream_create_calls, 0u);
    EXPECT_EQ(runner.device_id(), 0);
    EXPECT_FALSE(runner.program_initialized());
    EXPECT_EQ(runner.teardown_proof(), TeardownProof::Unresolved);
    for (int attempt = 0; attempt != 2; ++attempt) {
        EXPECT_EQ(runner.attach_current_thread(0), -4243);
        EXPECT_EQ(runner.ensure_device_initialized(), -4243);
    }
    EXPECT_EQ(control().stream_create_calls, 0u);
    EXPECT_EQ(control().op_timeout_calls, 1u);
}

TEST_F(NativeAdmissionTest, ActualTimeoutAtDefaultSchedulerDoesNotRejectAttachment) {
    TimeoutEnvironment env({nullptr, nullptr, nullptr});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    control().actual_op_timeout_us = static_cast<uint64_t>(PLATFORM_SCHEDULER_TIMEOUT_MS) * 1000;
    EXPECT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(runner.timeouts().scheduler_timeout_ms, 0);
    EXPECT_EQ(runner.timeouts().op_execute_timeout_us, PLATFORM_OP_EXECUTE_TIMEOUT_US);
    EXPECT_EQ(runner.device_id(), 0);
}

TEST_F(NativeAdmissionTest, ActualTimeoutAtStreamBudgetDoesNotRejectAttachment) {
    TimeoutEnvironment env({"3000000", "5000", "1000"});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    control().actual_op_timeout_us = 5000000;
    EXPECT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(runner.timeouts().stream_sync_timeout_ms, 5000);
    EXPECT_EQ(runner.initialization_error(), nullptr);
}

TEST_F(NativeAdmissionTest, ZeroReportedTimeoutDoesNotRejectSuccessfulSetter) {
    TimeoutEnvironment env({nullptr, nullptr, nullptr});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    EXPECT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(runner.timeouts().actual_op_execute_timeout_us, 0u);
    EXPECT_EQ(runner.initialization_error(), nullptr);
}

TEST_F(NativeAdmissionTest, ValidAdjustedTimeoutPreservesRequestAndIsConfiguredOnce) {
    TimeoutEnvironment env({"3000000", "8000", "1000"});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    control().actual_op_timeout_us = 4294967;
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(runner.timeouts().op_execute_timeout_us, 3000000u);
    EXPECT_EQ(runner.timeouts().actual_op_execute_timeout_us, 4294967u);
    EXPECT_EQ(control().requested_op_timeout_us, 3000000u);
    EXPECT_EQ(runner.timeouts().stream_sync_timeout_ms, 8000);
    EXPECT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(control().op_timeout_calls, 1u);
}

TEST_F(NativeAdmissionTest, ValidDownwardAdjustmentIsAccepted) {
    TimeoutEnvironment env({nullptr, nullptr, nullptr});
    TimeoutRunner runner;
    control().replace_op_timeout = true;
    control().actual_op_timeout_us = 30000000;
    EXPECT_EQ(runner.attach_current_thread(0), 0);
    EXPECT_EQ(runner.timeouts().op_execute_timeout_us, PLATFORM_OP_EXECUTE_TIMEOUT_US);
}

TEST_F(NativeAdmissionTest, BorrowedDeviceDoesNotConfigureTheGlobalOperatorTimeout) {
    TimeoutEnvironment env({"3000000", "4000", "2000"});
    TimeoutRunner runner;
    ASSERT_EQ(runner.latch_test_kernel(), 0);
    KernelContextOps ops;
    ops.get_current_device = fake_current_device;
    ops.get_current_context = fake_current_context;
    ops.create_hidden_stream = fake_create_hidden_stream;
    ops.destroy_hidden_stream = fake_destroy_hidden_stream;
    ops.create_event = fake_create_event;
    ops.destroy_event = fake_destroy_event;
    ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
    control().op_timeout_rc = -4243;
    EXPECT_EQ(runner.adopt_borrowed_device(0), 0);
    EXPECT_EQ(control().op_timeout_calls, 0u);
    EXPECT_EQ(runner.timeouts().actual_op_execute_timeout_us, 0u);
}

TEST_F(NativeAdmissionTest, OnlyAnotherEagerResultCanSupplyCalendarQuotaOnRetirement) {
    Runner runner;
    int prior, current;
    for (bool caller_owned : {false, true}) {
        ASSERT_TRUE(runner.try_reserve_native_run(&prior, 0, arena_bank(0), true, caller_owned));
        runner.release_native_run_reservation(&prior);
        ASSERT_TRUE(runner.try_reserve_native_run(&current, 1, arena_bank(1), true));
        EXPECT_EQ(runner.has_retirable_predecessor(1), !caller_owned);
        runner.release_native_run_observation(&prior);
        EXPECT_FALSE(runner.has_retirable_predecessor(1));
        runner.release_native_run_reservation(&current);
        runner.release_native_run_observation(&current);
    }
}

TEST_F(NativeAdmissionTest, CalendarSharingRequiresALiveOrderedProgramReservation) {
    class ReservationRunner : public Runner {
    public:
        using DeviceRunnerBase::has_ordered_calendar_reservation;
    };
    for (int mode : {-1, static_cast<int>(SIMPLER_MODE_PROGRAM), static_cast<int>(SIMPLER_MODE_KERNEL)}) {
        SCOPED_TRACE(mode);
        ReservationRunner runner;
        if (mode >= 0) ASSERT_EQ(runner.execution_mode_latch().latch(static_cast<SimplerExecutionMode>(mode)), 0);
        int owner;
        EXPECT_FALSE(runner.has_ordered_calendar_reservation(0));
        for (bool independent : {false, true}) {
            SCOPED_TRACE(independent);
            ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true, independent));
            EXPECT_EQ(runner.has_ordered_calendar_reservation(0), mode == SIMPLER_MODE_PROGRAM && !independent);
            EXPECT_FALSE(runner.has_ordered_calendar_reservation(1));
            runner.release_native_run_reservation(&owner);
            EXPECT_FALSE(runner.has_ordered_calendar_reservation(0));
            runner.release_native_run_observation(&owner);
        }
    }
}

TEST_F(NativeAdmissionTest, OrderedCalendarBindingsUseOneSdkGrantAcrossAlternatingSlotsAndRetainedResults) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 11;
    std::array<int, 4> owners{};
    std::array<SchedulerDoneNotifications, 4> results;
    size_t creates = 0;
    const std::array<size_t, 4> demands{5, 5, 6, 6};
    for (size_t i = 0; i < demands.size(); ++i) {
        SCOPED_TRACE(i);
        const auto slot = static_cast<uint32_t>(i % 2);
        ASSERT_TRUE(runner.try_reserve_native_run(&owners[i], slot, arena_bank(slot), true));
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(
                slot, SchedulerNotificationPurpose::CALENDAR_COUNTER, demands[i], &results[i]
            ),
            0
        );
        if (i == 0) creates = control().cnt_notify_create_calls;
        ASSERT_EQ(results[i].addresses().size(), 8u);
        EXPECT_EQ(results[i].owner, results[0].owner);
        EXPECT_EQ(results[i].mapping, results[0].mapping);
        EXPECT_EQ(control().cnt_notify_slots.size(), 8u);
        EXPECT_EQ(control().cnt_notify_map_calls, 8u);
        EXPECT_EQ(control().cnt_notify_create_calls, creates);
        auto *lifecycle = reinterpret_cast<uint32_t *>(results[i].addresses().front());
        if (i == 0) *lifecycle = 0x80000005;
        EXPECT_EQ(*lifecycle, 0x80000005u);
        if (i == 3) {
            SchedulerDoneNotifications too_large;
            EXPECT_THROW(
                runner.acquire_scheduler_notifications(
                    slot, SchedulerNotificationPurpose::CALENDAR_COUNTER, 9, &too_large
                ),
                SchedulerNotificationQuotaExceeded
            );
            EXPECT_FALSE(too_large.owner);
            EXPECT_EQ(control().cnt_notify_slots.size(), 8u);
            EXPECT_EQ(control().cnt_notify_map_calls, 8u);
            EXPECT_EQ(control().cnt_notify_create_calls, creates);
        }
        if (i != 0) {
            EXPECT_TRUE(runner.native_run_owned_by(&owners[i - 1]));
            runner.release_native_run(&owners[i - 1]);
            runner.release_native_run_reservation(&owners[i - 1]);
        }
        LaunchPermit permit;
        ASSERT_TRUE(runner.try_acquire_native_run(&owners[i], NativeRunIdentity{i + 1, i + 1, slot}, &permit));
    }
    runner.release_native_run(&owners.back());
    runner.release_native_run_reservation(&owners.back());
    EXPECT_NE(runner.finalize(), 0);
    EXPECT_EQ(control().cnt_notify_slots.size(), 8u);
    for (auto &owner : owners)
        runner.release_native_run_observation(&owner);
    results = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    EXPECT_EQ(control().cnt_notify_release_calls, 8u);
}

TEST_F(NativeAdmissionTest, StreamEventCounterIsReleasedAfterBothStreamAndLastRecord) {
    control().cnt_notify_capacity = 2;
    control().cnt_notify_shared_with_stream_events = true;
    aclrtStream first_stream = nullptr, second_stream = nullptr;
    aclrtEvent first_event = nullptr, second_event = nullptr;
    aclrtCntNotify counter = nullptr;
    ASSERT_EQ(aclrtCreateStream(&first_stream), 0);
    ASSERT_EQ(aclrtCreateStream(&second_stream), 0);
    ASSERT_EQ(aclrtCreateEventExWithFlag(&first_event, ACL_EVENT_SYNC), 0);
    ASSERT_EQ(aclrtCreateEventExWithFlag(&second_event, ACL_EVENT_SYNC), 0);
    EXPECT_TRUE(control().event_cnt_notify_streams.empty());
    ASSERT_EQ(aclrtRecordEvent(first_event, first_stream), 0);
    ASSERT_EQ(aclrtRecordEvent(second_event, first_stream), 0);
    EXPECT_EQ(control().event_cnt_notify_created, 1u);
    ASSERT_EQ(aclrtCntNotifyCreate(&counter, 0), 0);
    EXPECT_EQ(aclrtRecordEvent(second_event, second_stream), ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    ASSERT_EQ(aclrtDestroyEvent(first_event), 0);
    EXPECT_EQ(aclrtRecordEvent(second_event, second_stream), ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    ASSERT_EQ(aclrtDestroyStream(first_stream), 0);
    EXPECT_EQ(control().event_cnt_notify_destroyed, 0u);
    aclrtCntNotify pinned = nullptr;
    EXPECT_EQ(aclrtCntNotifyCreate(&pinned, 0), ACL_ERROR_RT_NO_NOTIFY_RESOURCE);
    ASSERT_EQ(aclrtDestroyEvent(second_event), 0);
    EXPECT_EQ(control().event_cnt_notify_destroyed, 1u);
    ASSERT_EQ(aclrtCreateEventExWithFlag(&second_event, ACL_EVENT_SYNC), 0);
    ASSERT_EQ(aclrtRecordEvent(second_event, second_stream), 0);
    aclrtCntNotify refused = nullptr;
    EXPECT_EQ(aclrtCntNotifyCreate(&refused, 0), ACL_ERROR_RT_NO_NOTIFY_RESOURCE);
    EXPECT_EQ(refused, nullptr);
    ASSERT_EQ(aclrtCntNotifyDestroy(counter), 0);
    ASSERT_EQ(aclrtDestroyEvent(second_event), 0);
    EXPECT_EQ(control().event_cnt_notify_streams.size(), 1u);
    ASSERT_EQ(aclrtDestroyStream(second_stream), 0);
    EXPECT_TRUE(control().event_cnt_notify_streams.empty());
    EXPECT_EQ(control().event_cnt_notify_destroyed, 2u);
}

static void check_joined_calendar_quota(uint32_t grant, size_t capacity, size_t demand, bool reject_third = false) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    SCOPED_TRACE(grant);
    SCOPED_TRACE(demand);
    control() = {};
    ProgramUploadLaunchRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(grant));
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    auto &transport = control();
    transport.cnt_notify_capacity = capacity;
    transport.cnt_notify_shared_with_stream_events = true;
    transport.events_complete = false;
    size_t core_launches = 0;
    size_t cpu_launches = 0;
    transport.aicore_launch = [&](void *) {
        ++core_launches;
        return 0;
    };
    transport.aicpu_payload = [&](void *, void *, size_t, const std::string &) {
        ++cpu_launches;
        return 0;
    };
    const uint32_t slots = std::min(grant, 3u);
    std::vector<Runtime> runtimes(slots);
    std::vector<SchedulerDoneNotifications> calendars(slots);
    std::vector<DeviceRunnerBase::LaunchOutcome> launches(slots);
    uint64_t generation = 0;
    const auto launch = [&](uint32_t slot, bool reject) {
        SCOPED_TRACE(slot);
        auto *owner = &runtimes[slot];
        ASSERT_TRUE(runner.try_reserve_native_run(owner, slot, arena_bank(slot), true));
        const auto creates = transport.cnt_notify_create_calls;
        const auto mappings = transport.cnt_notify_map_calls;
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(
                slot, SchedulerNotificationPurpose::CALENDAR_COUNTER, demand, &calendars[slot]
            ),
            0
        );
        ++generation;
        const NativeRunIdentity id{generation, generation, slot};
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtimes[slot], CallConfig{}, slot);
        ASSERT_EQ(runner.prepare_launch(*prepared), 0);
        if (generation == 1) {
            EXPECT_EQ(transport.cnt_notify_create_calls, capacity * 3 / 4);
            EXPECT_EQ(transport.cnt_notify_map_calls, transport.cnt_notify_create_calls);
            EXPECT_EQ(transport.cnt_notify_destroyed, 0u);
        } else {
            EXPECT_EQ(transport.cnt_notify_create_calls, creates);
            EXPECT_EQ(transport.cnt_notify_map_calls, mappings);
        }
        if (slot != 0) {
            EXPECT_EQ(calendars[slot].mapping, calendars[0].mapping);
            prepared->join = {&runtimes[slot - 1], launches[slot - 1].active->prepared->identity};
        }
        LaunchPermit permit;
        ASSERT_TRUE(runner.try_acquire_native_run(owner, id, &permit, slot == 0 ? nullptr : &prepared->join));
        if (reject) {
            ASSERT_EQ(transport.event_cnt_notify_streams.size(), 4u);
            // Only the first stream of the third pair can acquire a counter.
            ASSERT_EQ(transport.cnt_notify_slots.size(), 13u);
            ASSERT_EQ(transport.cnt_notify_capacity, 18u);
            transport.trace_stream_events = true;
            const auto refused = runner.launch_execution(std::move(prepared), std::move(permit));
            EXPECT_EQ(refused.rc, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
            ASSERT_EQ(refused.progress, LaunchProgress::NotStarted);
            EXPECT_EQ(refused.active, nullptr);
            EXPECT_TRUE(runner.can_accept_run());
            EXPECT_EQ(core_launches, 2u);
            EXPECT_EQ(cpu_launches, 2u);
            for (const auto &event : transport.stream_events)
                EXPECT_EQ(event.op, native_admission_transport::StreamEvent::Op::Record);
            EXPECT_EQ(transport.event_cnt_notify_created, 5u);
            EXPECT_EQ(transport.event_cnt_notify_destroyed, 1u);
            runner.release_native_run(owner);
            runner.release_native_run_reservation(owner);
            runner.release_native_run_observation(owner);
            return;
        }
        auto &launched = launches[slot];
        launched = runner.launch_execution(std::move(prepared), std::move(permit));
        EXPECT_EQ(launched.progress, LaunchProgress::Complete);
        ASSERT_EQ(launched.rc, 0);
        ASSERT_NE(launched.active, nullptr);
        EXPECT_TRUE(runner.has_whole_operator_boundary(id));
    };
    const auto complete = [&](uint32_t count) {
        EXPECT_EQ(runner.native_run_claim_count(), count);
        for (uint32_t slot = 0; slot < count; ++slot)
            EXPECT_EQ(runner.poll_run_fence(*launches[slot].active->prepared), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        transport.events_complete = true;
        for (uint32_t slot = count; slot-- > 0;) {
            auto &prepared = *launches[slot].active->prepared;
            ASSERT_EQ(runner.poll_run_fence(prepared), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            ASSERT_EQ(runner.discharge_boundary_waits(prepared, true), 0);
            ASSERT_EQ(prepared.stream_owner->retire(RunStreamPair::CompletionStatus::Complete, &prepared), 0);
            runner.retire_run_fence(prepared);
            launches[slot].active.reset();
            runner.release_native_run(&runtimes[slot]);
            runner.release_native_run_reservation(&runtimes[slot]);
            runner.release_native_run_observation(&runtimes[slot]);
        }
    };
    for (uint32_t slot = 0; slot < slots; ++slot)
        ASSERT_NO_FATAL_FAILURE(launch(slot, reject_third && slot == 2));
    const uint32_t active = reject_third ? 2u : slots;
    EXPECT_EQ(transport.event_cnt_notify_streams.size(), 2u * active);
    ASSERT_NO_FATAL_FAILURE(complete(active));
    if (reject_third) {
        const auto streams = transport.stream_create_calls;
        transport.events_complete = false;
        ASSERT_NO_FATAL_FAILURE(launch(0, false));
        EXPECT_EQ(transport.stream_create_calls, streams);
        EXPECT_EQ(transport.event_cnt_notify_created, 5u);
        ASSERT_NO_FATAL_FAILURE(complete(1));
    }
    calendars.clear();
    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(transport.cnt_notify_slots.empty());
    EXPECT_TRUE(transport.event_cnt_notify_refs.empty());
    EXPECT_EQ(transport.live_events, 0u);
    EXPECT_EQ(transport.bytes, 0u);
}

TEST_F(NativeAdmissionTest, OrderedCalendarLeavesEnoughQuotaForJoinedStreamPairs) {
    check_joined_calendar_quota(2, 13, 3);
    check_joined_calendar_quota(2, 13, 4);
    check_joined_calendar_quota(3, 21, 4);
    check_joined_calendar_quota(168, 21, 4);
    check_joined_calendar_quota(168, 2047, 5);
}

TEST_F(NativeAdmissionTest, OrderedCalendarRefusesThirdStreamPairBeforeSubmissionAndReusesIdlePairs) {
    check_joined_calendar_quota(168, 18, 4, true);
}

#ifdef CONTEXT_ARCH_A5
class CalendarStreamRunner : public ProgramUploadLaunchRunner {
public:
    std::shared_ptr<const void> retain_submission(uint32_t slot) { return submission_storage_[slot]; }

    void initialize(size_t capacity, size_t depth) {
        ASSERT_TRUE(set_run_resource_grant(depth));
        ASSERT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(attach_current_thread(0), 0);
        ASSERT_EQ(rtStreamCreate(&stream_aicpu_, 0), 0);
        ASSERT_EQ(rtStreamCreate(&stream_aicore_, 0), 0);
        control().cnt_notify_capacity = capacity;
        control().cnt_notify_shared_with_stream_events = true;
        control().events_complete = true;
        control().aicore_launch = [](void *) {
            return 0;
        };
        control().aicpu_payload = [](void *, void *, size_t, const std::string &) {
            return 0;
        };
    }

    void run_calendar(uint64_t generation, uint32_t slot = 0, aclrtStream caller = nullptr, int expected_rc = 0) {
        SCOPED_TRACE(generation);
        Runtime runtime;
        const NativeRunIdentity id{generation, generation, slot};
        const bool joinable = run_resource_grant() > 1;
        ASSERT_TRUE(
            try_reserve_native_run(&runtime, slot, native_admission_test::arena_bank(slot), joinable, false, id)
        );
        auto release = RAIIScopeGuard([&] {
            release_native_run(&runtime);
            release_native_run_reservation(&runtime);
            release_native_run_observation(&runtime);
        });
        ASSERT_EQ(prepare_run_storage(slot, false), 0);
        SchedulerDoneNotifications calendar;
        ASSERT_EQ(
            acquire_scheduler_notifications(slot, SchedulerNotificationPurpose::CALENDAR_COUNTER, 3, &calendar), 0
        );
        auto prepared = std::make_unique<PreparedExecution>(id, runtime, CallConfig{}, slot);
        ASSERT_EQ(prepare_launch(*prepared), 0);
        prepared->joinable_boundary = joinable;
        prepared->scheduler_runtime_mode = SCHEDULER_RUNTIME_MODE_CALENDAR;
        prepared->caller_stream = caller;
        LaunchPermit permit;
        ASSERT_TRUE(try_acquire_native_run(&runtime, id, &permit));
        control().trace_stream_events = true;
        control().stream_events.clear();
        auto outcome = launch_execution(std::move(prepared), std::move(permit));
        EXPECT_EQ(outcome.rc, expected_rc);
        EXPECT_TRUE(can_accept_run());
        if (expected_rc != 0) {
            EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
            EXPECT_EQ(outcome.active, nullptr);
            for (const auto &event : control().stream_events)
                EXPECT_EQ(event.op, native_admission_transport::StreamEvent::Op::Record);
            return;
        }
        ASSERT_EQ(outcome.progress, LaunchProgress::Complete);
        ASSERT_NE(outcome.active, nullptr);
        auto &run = *outcome.active->prepared;
        if (caller) EXPECT_EQ(run.streams.aicpu, caller);
        ASSERT_EQ(poll_run_fence(run), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        ASSERT_EQ(discharge_boundary_waits(run, true), 0);
        if (run.stream_owner) ASSERT_EQ(run.stream_owner->retire(RunStreamPair::CompletionStatus::Complete, &run), 0);
        retire_run_fence(run);
    }
};

TEST_F(NativeAdmissionTest, SingleSlotCalendarRefusesBeforeEitherKernelAndRetriesWithTwoCounters) {
    CalendarStreamRunner runner;
    ASSERT_NO_FATAL_FAILURE(runner.initialize(4, 1));
    runner.run_calendar(1, 0, nullptr, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    control().cnt_notify_capacity = 5;
    runner.run_calendar(2);
    const auto creates = control().event_create_calls;
    runner.run_calendar(3);
    EXPECT_EQ(control().event_create_calls, creates);
    EXPECT_EQ(control().cnt_notify_map_calls, 3u);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().event_cnt_notify_refs.empty());
}

TEST_F(NativeAdmissionTest, CallerStreamCalendarRefusesBeforeEitherKernelAndRetriesWithTwoCounters) {
    CalendarStreamRunner runner;
    ASSERT_NO_FATAL_FAILURE(runner.initialize(4, 2));
    aclrtStream caller = nullptr;
    ASSERT_EQ(aclrtCreateStream(&caller), 0);
    runner.run_calendar(1, 0, caller, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    control().cnt_notify_capacity = 5;
    runner.run_calendar(2, 0, caller);
    EXPECT_EQ(control().cnt_notify_map_calls, 3u);
    EXPECT_EQ(aclrtDestroyStream(caller), 0);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().event_cnt_notify_refs.empty());
}

TEST_F(NativeAdmissionTest, RetiredCallerEventsDoNotBlockTheNextCallerStreamAtFullQuota) {
    CalendarStreamRunner runner;
    ASSERT_NO_FATAL_FAILURE(runner.initialize(5, 2));
    aclrtStream first = nullptr, next = nullptr;
    ASSERT_EQ(aclrtCreateStream(&first), 0);
    ASSERT_EQ(aclrtCreateStream(&next), 0);
    runner.run_calendar(1, 0, first);
    ASSERT_EQ(aclrtDestroyStream(first), 0);
    runner.run_calendar(2, 0, next);
    // A retained result forces the slot to take a different backing on reuse.
    auto result = runner.retain_submission(0);
    aclrtStream third = nullptr;
    ASSERT_EQ(aclrtCreateStream(&third), 0);
    ASSERT_EQ(aclrtDestroyStream(next), 0);
    runner.run_calendar(3, 0, third);
    result.reset();
    EXPECT_EQ(aclrtDestroyStream(third), 0);
    EXPECT_EQ(control().cnt_notify_map_calls, 3u);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().event_cnt_notify_refs.empty());
}

TEST_F(NativeAdmissionTest, CallerOnAnotherSlotRetriesOnceTheFirstStreamReleasesItsCounter) {
    CalendarStreamRunner runner;
    ASSERT_NO_FATAL_FAILURE(runner.initialize(5, 2));
    aclrtStream first = nullptr, next = nullptr;
    ASSERT_EQ(aclrtCreateStream(&first), 0);
    ASSERT_EQ(aclrtCreateStream(&next), 0);
    runner.run_calendar(1, 0, first);
    const auto live_streams = control().event_cnt_notify_streams;
    ASSERT_EQ(live_streams.count(first), 1u);
    runner.run_calendar(2, 1, next, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    EXPECT_EQ(control().event_cnt_notify_streams, live_streams);
    ASSERT_EQ(aclrtDestroyStream(first), 0);
    runner.run_calendar(3, 1, next);
    EXPECT_EQ(aclrtDestroyStream(next), 0);
    EXPECT_EQ(control().cnt_notify_map_calls, 3u);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().event_cnt_notify_refs.empty());
}

TEST_F(NativeAdmissionTest, RetiredCompletionEventsDoNotBlockAicoreReplacementAtFullQuota) {
    CalendarStreamRunner runner;
    ASSERT_NO_FATAL_FAILURE(runner.initialize(8, 2));
    runner.run_calendar(1);
    runner.run_calendar(2);
    ASSERT_FALSE(runner.native_runs_outstanding());
    ASSERT_EQ(runner.queued_boundary_wait_count(), 0u);
    runner.mark_run_streams_stale();
    runner.run_calendar(3);
    EXPECT_EQ(control().cnt_notify_map_calls, 6u);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().event_cnt_notify_refs.empty());
}

TEST_F(NativeAdmissionTest, FailedKernelCalendarBindReturnsPartialQuotaToExternalStreams) {
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
    ASSERT_EQ(runner.kernel_execution_state().initialize(0, make_onboard_kernel_context_ops()), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    control().cnt_notify_capacity = 7;
    control().cnt_notify_shared_with_stream_events = true;
    SchedulerDoneNotifications calendar;
    int owner;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true, true));
    EXPECT_THROW(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 8, &calendar),
        SchedulerNotificationQuotaExceeded
    );
    runner.release_native_run_reservation(&owner);
    runner.release_native_run_observation(&owner);
    EXPECT_FALSE(calendar.owner);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
    aclrtStream caller = nullptr;
    aclrtEvent event = nullptr;
    ASSERT_EQ(aclrtCreateStream(&caller), 0);
    ASSERT_EQ(aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC), 0);
    EXPECT_EQ(aclrtRecordEvent(event, caller), 0);
    EXPECT_EQ(aclrtDestroyEvent(event), 0);
    EXPECT_EQ(aclrtDestroyStream(caller), 0);
    EXPECT_EQ(runner.finalize(), 0);
}
#endif

TEST_F(NativeAdmissionTest, OrderedCalendarChecksFirstStreamPairEvenWhenTheEntireGrantWasAvailable) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    auto &transport = control();
    transport.cnt_notify_resource_snapshot = {{24, 0}};
    transport.cnt_notify_capacity = 18;
    transport.cnt_notify_shared_with_stream_events = true;
    Runtime runtime;
    SchedulerDoneNotifications calendar;
    ASSERT_TRUE(runner.try_reserve_native_run(&runtime, 0, arena_bank(0), true));
    ASSERT_EQ(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &calendar), 0
    );
    ASSERT_EQ(calendar.addresses().size(), 18u);
    EXPECT_EQ(transport.cnt_notify_create_calls, 18u);
    EXPECT_EQ(transport.cnt_notify_destroyed, 0u);

    const NativeRunIdentity id{1, 1, 0};
    auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
    ASSERT_EQ(runner.prepare_launch(*prepared), 0);
    LaunchPermit permit;
    ASSERT_TRUE(runner.try_acquire_native_run(&runtime, id, &permit));
    transport.trace_stream_events = true;
    const auto refused = runner.launch_execution(std::move(prepared), std::move(permit));
    EXPECT_EQ(refused.rc, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL);
    EXPECT_EQ(refused.progress, LaunchProgress::NotStarted);
    EXPECT_EQ(refused.active, nullptr);
    EXPECT_TRUE(transport.stream_events.empty());
    EXPECT_TRUE(transport.event_cnt_notify_refs.empty());
    runner.release_native_run(&runtime);
    runner.release_native_run_reservation(&runtime);
    runner.release_native_run_observation(&runtime);
    calendar = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(transport.cnt_notify_slots.empty());
    EXPECT_EQ(transport.live_events, 0u);
}

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, ExclusiveStreamAdmissionLatchesFirstDeviceErrorBeforeRollback) {
    // A failed rollback retains the event and stream pair until owner exit.
    for (const int record_rc : {ACL_ERROR_RT_AICORE_EXCEPTION, ACL_ERROR_RT_RESOURCE_ALLOC_FAIL}) {
        SCOPED_TRACE(record_rc);
        EXPECT_EXIT(
            {
                ProgramUploadLaunchRunner runner;
                if (runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM) != 0) std::_Exit(1);
                Runtime runtime;
                const auto id = (NativeRunIdentity{1, 1, 0});
                auto run = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
                if (runner.prepare_launch(*run) != 0) std::_Exit(2);
                auto &transport = control();
                transport.event_record_rc = record_rc;
                transport.event_destroy_rc = ACL_ERROR_RT_AICPU_EXCEPTION;
                transport.stream_destroy_rc = -4211;
                const auto result = runner.launch_execution(std::move(run), NativeRunExecutionTestPeer::mint(id));
                if (result.progress != LaunchProgress::NotStarted || result.rc != -4211) std::_Exit(3);
                const int first = record_rc == ACL_ERROR_RT_AICORE_EXCEPTION ? record_rc : ACL_ERROR_RT_AICPU_EXCEPTION;
                if (runner.program_fatal_code() != first || runner.accepts_new_run()) std::_Exit(4);
                if (!transport.observed_streams.empty() || transport.device_waits != 0) std::_Exit(5);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}
#endif

TEST_F(NativeAdmissionTest, ExclusiveStreamAdmissionRetriesFailedEventCleanupBeforeCreatingAnotherEvent) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    Runtime runtime;
    auto &transport = control();
    transport.cnt_notify_shared_with_stream_events = true;
    transport.cnt_notify_capacity = 1;
    transport.event_destroy_rc = -4211;
    for (uint64_t generation = 1; generation <= 3; ++generation) {
        SCOPED_TRACE(generation);
        const NativeRunIdentity id{generation, generation, 0};
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        ASSERT_EQ(runner.prepare_launch(*prepared), 0);
        const auto creates = transport.event_create_calls;
        if (generation == 3) transport.event_destroy_rc = 0;
        const auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(id));
        EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
        EXPECT_EQ(outcome.rc, generation == 3 ? ACL_ERROR_RT_RESOURCE_ALLOC_FAIL : -4211);
        EXPECT_EQ(runner.program_fatal_code(), 0);
        // The second attempt must retain the only handle to the pinned counter.
        EXPECT_EQ(transport.event_create_calls - creates, generation == 2 ? 0u : 1u);
        EXPECT_TRUE(transport.event_cnt_notify_streams.empty());
        EXPECT_EQ(transport.event_cnt_notify_refs.size(), generation == 3 ? 0u : 1u);
    }
    EXPECT_EQ(transport.event_cnt_notify_created, 2u);
    EXPECT_EQ(transport.event_cnt_notify_destroyed, 2u);
    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_EQ(transport.live_events, 0u);
}

TEST_F(NativeAdmissionTest, OrderedCalendarGrantIsIndependentOfTheFirstDemand) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    for (const size_t first_demand : {4u, 13u}) {
        SCOPED_TRACE(first_demand);
        control() = {};
        ProgramUploadLaunchRunner runner;
        ASSERT_TRUE(runner.set_run_resource_grant(168));
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        control().cnt_notify_capacity = 18;
        control().cnt_notify_shared_with_stream_events = true;
        constexpr size_t grant = 13;
        constexpr auto purpose = SchedulerNotificationPurpose::CALENDAR_COUNTER;
        int first_owner, next_owner;
        ASSERT_TRUE(runner.try_reserve_native_run(&first_owner, 0, arena_bank(0), true));
        SchedulerDoneNotifications first;
        ASSERT_EQ(runner.acquire_scheduler_notifications(0, purpose, first_demand, &first), 0);
        ASSERT_EQ(first.addresses().size(), grant);
        const auto creates = control().cnt_notify_create_calls;
        std::weak_ptr<const std::vector<uint64_t>> mapping = first.mapping;
        LaunchPermit permit;
        ASSERT_TRUE(runner.try_acquire_native_run(&first_owner, NativeRunIdentity{1, 1, 0}, &permit));
        runner.release_native_run(&first_owner);
        runner.release_native_run_reservation(&first_owner);
        runner.release_native_run_observation(&first_owner);
        first = {};

        ASSERT_TRUE(runner.try_reserve_native_run(&next_owner, 1, arena_bank(1), true));
        SchedulerDoneNotifications next;
        ASSERT_EQ(runner.acquire_scheduler_notifications(1, purpose, first_demand == 4 ? 13 : 4, &next), 0);
        EXPECT_EQ(next.mapping, mapping.lock());
        EXPECT_EQ(next.addresses().size(), grant);
        EXPECT_EQ(control().cnt_notify_query_calls, 1u);
        EXPECT_EQ(control().cnt_notify_create_calls, creates);
        EXPECT_EQ(control().cnt_notify_map_calls, grant);
        runner.release_native_run_reservation(&next_owner);
        runner.release_native_run_observation(&next_owner);
        next = {};
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(mapping.expired());
        EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    }
}

TEST_F(NativeAdmissionTest, OrderedCalendarRejectsFirstDemandAboveThreeQuartersBeforeCreatingHandles) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 18;
    control().cnt_notify_shared_with_stream_events = true;
    SchedulerDoneNotifications calendar;
    ASSERT_TRUE(runner.try_reserve_native_run(&calendar, 0, arena_bank(0), true));
    EXPECT_THROW(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 14, &calendar),
        SchedulerNotificationQuotaExceeded
    );
    EXPECT_FALSE(calendar.owner);
    EXPECT_EQ(control().cnt_notify_create_calls, 0u);
    EXPECT_EQ(control().cnt_notify_map_calls, 0u);
    EXPECT_TRUE(control().event_cnt_notify_streams.empty());
    runner.release_native_run_reservation(&calendar);
    runner.release_native_run_observation(&calendar);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, OrderedCalendarGrantLeavesQuotaForFreshRunBoundaryStreamsAcrossRetainedRounds) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    class BoundaryCalendarRunner : public ProgramUploadLaunchRunner {
    public:
        using DeviceRunnerBase::arm_run_fence;
        using DeviceRunnerBase::prepare_submission_resources;
        using DeviceRunnerBase::record_run_boundary;
    } runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 2048;
    control().cnt_notify_shared_with_stream_events = true;
    std::array<int, 6> owners{};
    std::array<SchedulerDoneNotifications, 6> results;
    const std::array<size_t, 6> demands{5, 5, 6, 6, 1025, 1025};
    std::array<std::pair<aclrtStream, aclrtStream>, 6> retained_streams{};
    size_t mapped_grant = 0;
    size_t create_calls = 0;
    Runtime runtime;
    for (size_t i = 0; i < demands.size(); ++i) {
        SCOPED_TRACE(i);
        const auto slot = static_cast<uint32_t>(i % 2);
        ASSERT_TRUE(runner.try_reserve_native_run(&owners[i], slot, arena_bank(slot), true));
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(
                slot, SchedulerNotificationPurpose::CALENDAR_COUNTER, demands[i], &results[i]
            ),
            0
        );
        if (i == 0) {
            mapped_grant = control().cnt_notify_map_calls;
            create_calls = control().cnt_notify_create_calls;
            control().cnt_notify_query_rc = -911;
            control().cnt_notify_resource_snapshot = {{0, 0}};
        }
        EXPECT_EQ(results[i].mapping, results[0].mapping);
        EXPECT_EQ(results[i].owner, results[0].owner);
        EXPECT_EQ(control().cnt_notify_map_calls, mapped_grant);
        EXPECT_EQ(control().cnt_notify_create_calls, create_calls);
        EXPECT_EQ(control().cnt_notify_query_calls, 1u);
        if (i != 0) {
            EXPECT_TRUE(runner.native_run_owned_by(&owners[i - 1]));
            runner.release_native_run(&owners[i - 1]);
            runner.release_native_run_reservation(&owners[i - 1]);
        }
        const NativeRunIdentity identity{i + 1, i + 1, slot};
        LaunchPermit permit;
        ASSERT_TRUE(runner.try_acquire_native_run(&owners[i], identity, &permit));
        DeviceRunnerBase::PreparedExecution prepared(identity, runtime, CallConfig{}, slot);
        ASSERT_EQ(aclrtCreateStream(&prepared.streams.aicpu), 0);
        ASSERT_EQ(aclrtCreateStream(&prepared.streams.aicore), 0);
        retained_streams[i] = {prepared.streams.aicpu, prepared.streams.aicore};
        ASSERT_EQ(runner.prepare_submission_resources(prepared), 0);
        ASSERT_EQ(runner.arm_run_fence(prepared), 0);
        EXPECT_EQ(runner.record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu), 0);
        EXPECT_EQ(runner.record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore), 0);
        runner.retire_run_fence(prepared);
    }
    EXPECT_EQ(control().event_cnt_notify_created, 2 * demands.size());
    for (const auto &[cpu, core] : retained_streams) {
        ASSERT_EQ(aclrtDestroyStream(cpu), 0);
        ASSERT_EQ(aclrtDestroyStream(core), 0);
    }
    EXPECT_TRUE(control().event_cnt_notify_streams.empty());
    EXPECT_EQ(control().cnt_notify_map_calls, mapped_grant);
    runner.release_native_run(&owners.back());
    runner.release_native_run_reservation(&owners.back());
    for (auto &owner : owners)
        runner.release_native_run_observation(&owner);
    results = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().event_cnt_notify_destroyed, control().event_cnt_notify_created);
}

TEST_F(NativeAdmissionTest, OrderedCalendarQueryFailureLeavesNoResourcesAndCanRetry) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 14;
    control().cnt_notify_query_rc = -911;
    int owner;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
    SchedulerDoneNotifications lease;
    EXPECT_THROW(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease),
        std::runtime_error
    );
    EXPECT_FALSE(lease.owner);
    EXPECT_EQ(control().cnt_notify_create_calls, 0u);
    EXPECT_EQ(control().cnt_notify_map_calls, 0u);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
    control().cnt_notify_query_rc = 0;
    ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), 0);
    EXPECT_EQ(control().cnt_notify_query_calls, 2u);
    runner.release_native_run_reservation(&owner);
    runner.release_native_run_observation(&owner);
    lease = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
}

TEST_F(NativeAdmissionTest, OrderedCalendarFreezesSmallerGrantWhenTheSnapshotOverstatesCapacity) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    for (const size_t capacity : {7u, 9u, 17u}) {
        SCOPED_TRACE(capacity);
        constexpr size_t demand = 5;
        const size_t grant = capacity * 3 / 4;
        control() = {};
        ProgramUploadLaunchRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        control().cnt_notify_capacity = capacity;
        control().cnt_notify_resource_snapshot = {{24, 0}};
        control().cnt_notify_shared_with_stream_events = true;
        int owner;
        ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
        SchedulerDoneNotifications first, next;
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, demand, &first), 0
        );
        ASSERT_EQ(first.addresses().size(), grant);
        ASSERT_EQ(control().cnt_notify_slots.size(), grant);
        EXPECT_EQ(control().cnt_notify_created, capacity);
        EXPECT_EQ(control().cnt_notify_destroyed, capacity - grant);
        const auto creates = control().cnt_notify_create_calls;
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, demand, &next), 0
        );
        EXPECT_EQ(next.mapping, first.mapping);
        EXPECT_EQ(control().cnt_notify_query_calls, 1u);
        EXPECT_EQ(control().cnt_notify_create_calls, creates);
        EXPECT_EQ(control().cnt_notify_map_calls, grant);
        runner.release_native_run_reservation(&owner);
        runner.release_native_run_observation(&owner);
        first = next = {};
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(control().cnt_notify_slots.empty());
        EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    }
}

TEST_F(NativeAdmissionTest, OrderedCalendarStaleSnapshotReleasesPartialGrantBeforeRetry) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 6;
    control().cnt_notify_resource_snapshot = {{24, 0}};
    int owner;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
    SchedulerDoneNotifications lease;
    EXPECT_THROW(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease),
        SchedulerNotificationQuotaExceeded
    );
    EXPECT_FALSE(lease.owner);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
    EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    EXPECT_EQ(control().cnt_notify_release_calls, control().cnt_notify_map_calls);
    EXPECT_GT(control().cnt_notify_destroyed, 0u);
    control().cnt_notify_capacity = 14;
    control().cnt_notify_resource_snapshot.reset();
    ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), 0);
    EXPECT_EQ(control().cnt_notify_query_calls, 2u);
    runner.release_native_run_reservation(&owner);
    runner.release_native_run_observation(&owner);
    lease = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
    EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
}

TEST_F(NativeAdmissionTest, OrderedCalendarFailedCleanupKeepsPartialMappingsUntilAnExplicitRetry) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 14;
    control().fail_cnt_notify_map = 6;
    control().cnt_notify_release_rc = -922;
    int owner;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
    SchedulerDoneNotifications lease;
    EXPECT_THROW(
        runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease),
        std::runtime_error
    );
    EXPECT_FALSE(lease.owner);
    const size_t partial_count = control().cnt_notify_slots.size();
    const size_t create_calls = control().cnt_notify_create_calls;
    const size_t map_calls = control().cnt_notify_map_calls;
    EXPECT_EQ(partial_count, 5u);
    const size_t destroyed = control().cnt_notify_destroyed;
    EXPECT_TRUE(std::all_of(control().cnt_notify_slots.begin(), control().cnt_notify_slots.end(), [](const auto &slot) {
        return slot.second.mapped;
    }));
    for (int retry = 0; retry != 2; ++retry) {
        EXPECT_EQ(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), -922
        );
        EXPECT_FALSE(lease.owner);
        EXPECT_EQ(control().cnt_notify_slots.size(), partial_count);
        EXPECT_EQ(control().cnt_notify_destroyed, destroyed);
        EXPECT_EQ(control().cnt_notify_query_calls, 1u);
        EXPECT_EQ(control().cnt_notify_create_calls, create_calls);
        EXPECT_EQ(control().cnt_notify_map_calls, map_calls);
    }
    control().cnt_notify_release_rc = 0;
    control().fail_cnt_notify_map = 0;
    ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), 0);
    EXPECT_EQ(control().cnt_notify_query_calls, 2u);
    EXPECT_EQ(control().cnt_notify_created - control().cnt_notify_destroyed, lease.addresses().size());
    const size_t final_grant = lease.addresses().size();
    const size_t release_calls = control().cnt_notify_release_calls;
    runner.release_native_run_reservation(&owner);
    runner.release_native_run_observation(&owner);
    lease = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().cnt_notify_slots.empty());
    EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    EXPECT_EQ(control().cnt_notify_release_calls, release_calls + final_grant);
}

TEST_F(NativeAdmissionTest, OrderedCalendarEmptyBudgetRejectsBeforeAnySdkAllocation) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    for (uint32_t available : {0u, 1u}) {
        SCOPED_TRACE(available);
        control() = {};
        ProgramUploadLaunchRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        control().cnt_notify_capacity = 14;
        control().cnt_notify_resource_snapshot = {{14, 14 - available}};
        int owner;
        ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
        SchedulerDoneNotifications lease;
        EXPECT_THROW(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease),
            SchedulerNotificationQuotaExceeded
        );
        EXPECT_FALSE(lease.owner);
        EXPECT_EQ(control().cnt_notify_query_calls, 1u);
        EXPECT_EQ(control().cnt_notify_create_calls, 0u);
        EXPECT_EQ(control().cnt_notify_map_calls, 0u);
        EXPECT_TRUE(control().cnt_notify_slots.empty());
        runner.release_native_run_reservation(&owner);
        runner.release_native_run_observation(&owner);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, UnreservedCalendarBindingsKeepSdkMappingsIsolatedWhileLeased) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    ProgramUploadLaunchRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    control().cnt_notify_capacity = 12;
    SchedulerDoneNotifications first, replay;
    ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &first), 0);
    ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &replay), 0);
    EXPECT_NE(first.owner, replay.owner);
    EXPECT_NE(first.addresses().front(), replay.addresses().front());
    EXPECT_EQ(control().cnt_notify_created, 10u);
    first = {};
    EXPECT_NE(runner.finalize(), 0);
    EXPECT_EQ(control().cnt_notify_destroyed, 0u);
    replay = {};
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().cnt_notify_destroyed, 10u);
}

TEST_F(NativeAdmissionTest, OrderedCalendarMappingFailureRetiresPartialSdkResourcesBeforeRetry) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    for (int operation : {0, 1, 2}) {
        SCOPED_TRACE(operation);
        control() = {};
        ProgramUploadLaunchRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        control().cnt_notify_capacity = 11;
        if (operation == 0) control().fail_cnt_notify_create = 3;
        if (operation == 1) control().fail_cnt_notify_get_id = 3;
        if (operation == 2) control().fail_cnt_notify_map = 3;
        int owner;
        ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, arena_bank(0), true));
        SchedulerDoneNotifications lease;
        EXPECT_THROW(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease),
            std::runtime_error
        );
        EXPECT_FALSE(lease.owner);
        EXPECT_TRUE(control().cnt_notify_slots.empty());
        EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
        EXPECT_EQ(control().cnt_notify_release_calls, operation == 0 ? 0u : 2u);
        control().fail_cnt_notify_create = control().fail_cnt_notify_get_id = control().fail_cnt_notify_map = 0;
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), 0
        );
        EXPECT_EQ(lease.addresses().size(), 8u);
        runner.release_native_run_reservation(&owner);
        runner.release_native_run_observation(&owner);
        lease = {};
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
    }
}

TEST_F(NativeAdmissionTest, OwnedProgramReinitializationReopensCalendarMappingsAfterClose) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a5" && std::string_view(SIMPLER_PLATFORM_NAME) != "a5sim")
        GTEST_SKIP() << "A5 CntNotify mappings";
    DeviceRunner runner;
    control().cnt_notify_capacity = 11;
    for (size_t generation = 1; generation <= 3; ++generation) {
        SCOPED_TRACE(generation);
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_TRUE(runner.set_run_resource_grant(2));
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        int owner;
        ASSERT_TRUE(runner.try_reserve_native_run(&owner, 0, 0, true));
        SchedulerDoneNotifications lease;
        ASSERT_EQ(
            runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::CALENDAR_COUNTER, 5, &lease), 0
        );
        EXPECT_EQ(lease.addresses().size(), 8u);
        EXPECT_EQ(control().cnt_notify_slots.size(), 8u);
        EXPECT_EQ(control().cnt_notify_map_calls, 8 * generation);
        runner.release_native_run_reservation(&owner);
        runner.release_native_run_observation(&owner);
        lease = {};
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().cnt_notify_destroyed, control().cnt_notify_created);
        EXPECT_TRUE(control().cnt_notify_slots.empty());
    }
}

TEST_F(NativeAdmissionTest, RegistrationRefusesWhileANativeRunIsOutstanding) {
    Runner runner;
    ASSERT_EQ(runner.latch_test_kernel(), 0);
    KernelContextOps ops;
    ops.context = &runner;
    ops.get_current_device = fake_current_device;
    ops.get_current_context = fake_current_context;
    ops.create_hidden_stream = fake_create_hidden_stream;
    ops.destroy_hidden_stream = fake_destroy_hidden_stream;
    ops.create_event = fake_create_event;
    ops.destroy_event = fake_destroy_event;
    ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    ASSERT_TRUE(runner.kernel_execution_state().accepts_dispatch());

    int owner = 0;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 1, arena_bank(1), true));
    ASSERT_TRUE(runner.native_runs_outstanding());

    const uint8_t binary[] = {0x01};
    const auto image = make_chip_callable(nullptr, 0, "orch", binary, sizeof(binary), nullptr, nullptr, 0, "");
    int32_t auto_id = 99;
    EXPECT_EQ(simpler_register_callable(&runner, 2, image.data()), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(simpler_kernel_mode_prepare_callable(&runner, 3, image.data(), image.size()), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(simpler_register_callable_v2(&runner, image.data(), image.size(), &auto_id), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(auto_id, -1);
    runner.release_native_run_reservation(&owner);
}

TEST_F(NativeAdmissionTest, AutomaticRegistrationDoesNotRetryFailedProgramInitialization) {
    class FreshRunner : public Runner {
    public:
        FreshRunner() {
            device_id_ = -1;
            callables_.clear();
            chip_callable_buffers_.clear();
        }
    } runner;
    const uint8_t binary[] = {0x01};
    control().fail_stream_create = 1;
    ASSERT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            nullptr, 0, nullptr, nullptr, 0
        ),
        -4242
    );
    ASSERT_EQ(control().stream_create_calls, 1u);
    ASSERT_EQ(runner.device_id(), 0);
    ASSERT_EQ(runner.execution_mode_latch().latched_mode(), SIMPLER_MODE_PROGRAM);
    ASSERT_EQ(runner.teardown_proof(), TeardownProof::Unresolved);

    const auto image = make_chip_callable(nullptr, 0, "orch", binary, sizeof(binary), nullptr, nullptr, 0, "");
    const auto allocations = control().allocations;
    for (int attempt = 0; attempt < 2; ++attempt) {
        int32_t id = 99;
        EXPECT_EQ(
            simpler_register_callable_v2(&runner, image.data(), image.size(), &id), PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(id, -1);
        EXPECT_EQ(control().stream_create_calls, 1u);
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_FALSE(runner.has_callable(0));
    }
    EXPECT_EQ(finalize_device(&runner), 0);
    int32_t id = 99;
    EXPECT_EQ(simpler_register_callable_v2(&runner, image.data(), image.size(), &id), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(id, -1);
}

TEST_F(NativeAdmissionTest, ProgramPrewarmFailureRollsBackTheIdAndPinsTheImageUntilReset) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    struct RegistrationRunner : ProgramRetirementRunner {
        RegistrationRunner() {
            aicpu_runtime_registered_ = true;
            aicpu_initialized_ = true;
        }
        size_t image_count() const { return chip_callable_buffers_.size(); }
    };
    const uint8_t binary[] = {0x01};
    const auto image = make_chip_callable(nullptr, 0, "missing_entry", binary, sizeof(binary), nullptr, nullptr, 0, "");
    for (int error : {507018, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT}) {
        SCOPED_TRACE(error);
        auto &c = control();
        c = {};
        c.allow_registration = true;
        RegistrationRunner runner;
        const size_t images = runner.image_count();
        // A rejected submission has no reader and the same ID can be retried.
        c.registration_launch_rc = -937;
        ASSERT_EQ(simpler_register_callable(&runner, 2, image.data()), -937);
        EXPECT_FALSE(runner.has_callable(2));
        EXPECT_EQ(runner.image_count(), images);
        EXPECT_TRUE(runner.can_accept_run());

        c.registration_launch_rc = 0;
        c.stream_sync_rc = error;
        ASSERT_EQ(simpler_register_callable(&runner, 2, image.data()), error);
        EXPECT_EQ(runner.program_fatal_code(), error == 507018 ? error : 0);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.aicpu_dlopen_count(), 0u);
        EXPECT_FALSE(runner.has_callable(2));
        EXPECT_EQ(simpler_unregister_callable(&runner, 2), 0);
        EXPECT_EQ(simpler_unregister_callable(&runner, 1), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(runner.image_count(), images + 1);
        EXPECT_EQ(simpler_register_callable(&runner, 2, image.data()), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(c.registered_ids.size(), 2u);

        // A failed reset must surface independently of the registration error.
        EXPECT_EQ(finalize_device(&runner), -992);
        EXPECT_EQ(runner.image_count(), images + 1);
        EXPECT_FALSE(runner.terminal_reset_confirmed());
        EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
        runner.reset_succeeds = true;
        EXPECT_EQ(finalize_device(&runner), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
        EXPECT_FALSE(may_initialize_context(runner.teardown_proof(), false, false));
        EXPECT_EQ(runner.ensure_device_initialized(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(runner.image_count(), 0u);
        EXPECT_EQ(c.loader_finalize_calls, 0u);
        native_admission_transport::release_provider_state();
    }
}

TEST_F(NativeAdmissionTest, InvalidCalendarPgoModeRejectedAndContextRemainsReusable) {
    Runner runner;
    for (int32_t invalid : {-1, 3, 99}) {
        Attempt bad(runner, 0, 10 + static_cast<uint64_t>(invalid & 0xff));
        bad.config.calendar_pgo_mode = invalid;
        EXPECT_EQ(bad.prepare(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        EXPECT_TRUE(bad.empty());
        EXPECT_EQ(
            simpler_run(&runner, bad.storage, 1, &bad.args, &bad.config, &bad.descriptor),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
        EXPECT_TRUE(bad.empty());
    }
    Attempt valid(runner, 0, 20);
    valid.config.calendar_pgo_mode = static_cast<int32_t>(CalendarPgoMode::GraphOnly);
    EXPECT_EQ(simpler_run(&runner, valid.storage, 1, &valid.args, &valid.config, &valid.descriptor), 0);
    EXPECT_TRUE(valid.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
}

class CalendarHostRunner : public Runner {
public:
    using Runner::Runner;

    // Only a registered Host orchestration image owns a Calendar cache.
    void attach_image() {
        auto &image = callables_.at(1).host_dlopen_handle;
        image = dlopen(nullptr, RTLD_NOW | RTLD_LOCAL);
        ASSERT_NE(image, nullptr);
    }
};

TEST_F(NativeAdmissionTest, OuterCalendarHashRequiredInAllModesWhenA5HbgCacheIsEnabled) {
    CalendarHostRunner runner;
    const auto platform = std::string_view(SIMPLER_PLATFORM_NAME);
    const bool a5_hbg =
        (platform == "a5" || platform == "a5sim") && std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph";
    if (a5_hbg) ASSERT_NO_FATAL_FAILURE(runner.attach_image());

    outer_calendar_hash.reset();
    for (int32_t mode :
         {CallConfig::kCalendarPgoDefault, CallConfig::kCalendarPgoGraphOnly, CallConfig::kCalendarPgoDisabled}) {
        SCOPED_TRACE(mode);
        Attempt omitted(runner, 0, 10 + mode);
        omitted.config.calendar_pgo_mode = mode;
        if (a5_hbg) {
            const int prior = callbacks;
            ASSERT_EQ(omitted.prepare(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
            EXPECT_EQ(callbacks, prior + 1);
            ASSERT_TRUE(omitted.consume_release());
        }
        EXPECT_EQ(
            simpler_run(&runner, omitted.storage, 1, &omitted.args, &omitted.config, &omitted.descriptor),
            a5_hbg ? PTO_RUNTIME_ERR_INVALID_ARGUMENT : 0
        );
        if (a5_hbg) ASSERT_TRUE(omitted.consume_release());
        EXPECT_TRUE(omitted.empty());
    }
    if (a5_hbg) {
        CalendarHostRunner pgo_off_runner;
        ASSERT_NO_FATAL_FAILURE(pgo_off_runner.attach_image());
        pgo_off_runner.disable_calendar_pgo();
        Attempt worker_disabled(pgo_off_runner, 0, 13);
        EXPECT_EQ(
            simpler_run(
                &pgo_off_runner, worker_disabled.storage, 1, &worker_disabled.args, &worker_disabled.config,
                &worker_disabled.descriptor
            ),
            0
        );

        outer_calendar_hash = 0;
        Attempt explicit_zero(runner, 0, 14);
        EXPECT_EQ(
            simpler_run(
                &runner, explicit_zero.storage, 1, &explicit_zero.args, &explicit_zero.config, &explicit_zero.descriptor
            ),
            0
        );
    }
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
}

TEST_F(NativeAdmissionTest, EarlyPrepareFailureDoesNotBlockTheNormalRunComposition) {
    EXPECT_EQ(simpler_prepare_run(nullptr, nullptr, 0, nullptr, nullptr, nullptr), PTO_RUNTIME_ERR_INTERNAL);
    Runner runner;
    Attempt failed(runner, 0, 10);
    runner.set_max_block_dim(0);
    EXPECT_EQ(failed.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    runner.set_max_block_dim(1);
    EXPECT_TRUE(failed.consume_release());
    EXPECT_TRUE(failed.empty());
    Attempt next(runner, 0, 20);
    EXPECT_EQ(simpler_run(&runner, next.storage, 1, &next.args, &next.config, &next.descriptor), 0);
    EXPECT_TRUE(next.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
}

class BoundaryRunner : public FencedCompletionRunner {
public:
    using Runner::arm_run_fence;
    using Runner::poll_run_fence;
    using Runner::record_run_boundary;
    using Runner::retire_run_fence;
};

TEST_F(NativeAdmissionTest, IdleFenceCleanupPreservesFatalAfterOrdinaryBoundaryDestroyError) {
    Runner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    using Role = RunCompletionFence::StreamRole;
    const NativeRunIdentity id{1, 1, 0};
    auto &fence = *runner.result_storage().fence;
    auto &transport = control();
    const size_t baseline = transport.live_events;
    int cpu, core;
    ASSERT_EQ(fence.arm(id), 0);
    fence.note_kernel_submitted(id, Role::Aicore);
    ASSERT_EQ(fence.record(id, Role::Aicore, &core), 0);
    fence.note_kernel_submitted(id, Role::Aicpu);
    ASSERT_EQ(fence.record(id, Role::Aicpu, &cpu, true), 0);
    ASSERT_EQ(fence.wait(id, 1000), 0);
    void *core_done = fence.boundary_event(id, Role::Aicore);
    ASSERT_EQ(fence.retire(id), 0);

    transport.event_destroy_hook = [=](void *event) {
        return event == core_done ? -4211 : 507018;
    };
    bool released = false;
    EXPECT_EQ(fence.release_idle_events(released), -4211);
    transport.event_destroy_hook = nullptr;
    EXPECT_FALSE(released);
    EXPECT_EQ(transport.live_events, baseline + 2);
    EXPECT_EQ(runner.program_fatal_code(), 507018);
    EXPECT_FALSE(runner.accepts_new_run());

    ASSERT_EQ(fence.release_idle_events(released), 0);
    EXPECT_TRUE(released);
    EXPECT_EQ(transport.live_events, baseline);
    EXPECT_EQ(runner.program_fatal_code(), 507018);
    EXPECT_FALSE(runner.accepts_new_run());
}

TEST_F(NativeAdmissionTest, BoundaryObservationStaysWithTheExecutionAcrossFenceReuse) {
    BoundaryRunner runner;
    using Role = RunCompletionFence::StreamRole;
    using Completion = RunCompletionFence::Completion;
    Runtime runtime;
    const NativeRunIdentity identity{1, 1, 0};
    Runner::PreparedExecution first(identity, runtime, CallConfig{}, 0);
    Runner::PreparedExecution next(identity, runtime, CallConfig{}, 0);
    int cpu, core;
    const auto arm = [&](auto &execution) {
        execution.streams = {&cpu, &core};
        ASSERT_EQ(runner.arm_run_fence(execution), 0);
        ASSERT_EQ(runner.record_run_boundary(execution, Role::Aicpu), 0);
        ASSERT_EQ(runner.record_run_boundary(execution, Role::Aicore), 0);
    };
    arm(first);
    control().events_complete = true;
    ASSERT_EQ(runner.poll_run_fence(first), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    runner.retire_run_fence(first);
    Runner::PreparedExecution observed(std::move(first));

    arm(next);
    EXPECT_EQ(next.boundary_completion, Completion::Pending);
    control().events_complete = false;
    EXPECT_EQ(runner.poll_run_fence(next), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(observed.boundary_completion, Completion::Complete);
    control().events_complete = true;
    EXPECT_EQ(runner.poll_run_fence(next), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    runner.retire_run_fence(next);
}

TEST_F(NativeAdmissionTest, ExecutionKeepsUnfencedPendingAndFailedBoundaryObservationsDistinct) {
    using Role = RunCompletionFence::StreamRole;
    using Completion = RunCompletionFence::Completion;
    BoundaryRunner runner;
    Runtime runtime;
    const NativeRunIdentity identity{1, 1, 0};
    Runner::ActiveExecution active(
        std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0), LaunchProgress::Complete
    );
    auto &prepared = *active.prepared;
    int cpu, core;
    prepared.streams = {&cpu, &core};
    ASSERT_EQ(runner.arm_run_fence(prepared), 0);
    EXPECT_EQ(runner.progress_execution_proofs(active), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(prepared.boundary_completion, Completion::Unfenced);
    EXPECT_EQ(runner.wait_execution_proofs(active), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(prepared.boundary_completion, Completion::Unfenced);

    ASSERT_EQ(runner.record_run_boundary(prepared, Role::Aicpu), 0);
    ASSERT_EQ(runner.record_run_boundary(prepared, Role::Aicore), 0);
    control().events_complete = false;
    EXPECT_FALSE(runner.progress_execution_proofs(active).has_value());
    EXPECT_EQ(prepared.boundary_completion, Completion::Pending);
    control().event_wait_rc = -744;
    EXPECT_EQ(runner.wait_execution_proofs(active), -744);
    EXPECT_FALSE(prepared.physical_complete);
    runner.retire_run_fence(prepared);
    EXPECT_EQ(prepared.boundary_completion, Completion::Error);
}

TEST_F(NativeAdmissionTest, UnfencedProgramClassifiesEachStreamQueryBeforeCombiningPollStatus) {
    for (const int cpu_rc : {507015, -764}) {
        SCOPED_TRACE(cpu_rc);
        BoundaryRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        Runtime runtime;
        Runner::PreparedExecution prepared({1, 1, 0}, runtime, CallConfig{}, 0);
        int cpu, core;
        prepared.streams = {&cpu, &core};
        ASSERT_EQ(runner.arm_run_fence(prepared), 0);
        ASSERT_EQ(runner.record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore), 0);
        std::vector<void *> queried;
        control().stream_query_hook = [&](void *stream) {
            queried.push_back(stream);
            if (stream == &cpu) return cpu_rc;
            EXPECT_EQ(runner.program_fatal_code(), cpu_rc == 507015 ? 507015 : 0);
            EXPECT_EQ(runner.accepts_new_run(), cpu_rc != 507015);
            return 507018;
        };
        EXPECT_EQ(runner.poll_run_fence(prepared), SIMPLER_NATIVE_RUN_POLL_ERROR);
        control().stream_query_hook = nullptr;
        EXPECT_EQ(prepared.boundary_completion, RunCompletionFence::Completion::Unfenced);
        EXPECT_EQ(queried, (std::vector<void *>{&cpu, &core}));
        EXPECT_EQ(runner.program_fatal_code(), cpu_rc == 507015 ? 507015 : 507018);
        EXPECT_FALSE(runner.accepts_new_run());
        EXPECT_TRUE(control().observed_streams.empty());
        runner.retire_run_fence(prepared);
    }
}

TEST_F(NativeAdmissionTest, ExecutionMovePreservesProgressAcrossResourceSlotReuse) {
    Runtime runtime;
    Runner::PreparedExecution first({1, 1, 0}, runtime, CallConfig{}, 0);
    EXPECT_EQ(first.device_progress.state(), RunProgressState::Idle);
    first.device_progress.publish(RunProgressState::Enqueuing);
    Runner::PreparedExecution active(std::move(first));
    EXPECT_EQ(first.device_progress.state(), RunProgressState::Idle);
    EXPECT_EQ(active.device_progress.state(), RunProgressState::Enqueuing);

    active.physical_complete = true;
    active.device_progress.publish(RunProgressState::Drained);
    Runner::PreparedExecution observed(std::move(active));
    EXPECT_EQ(active.device_progress.state(), RunProgressState::Idle);
    EXPECT_FALSE(active.physical_complete);
    Runner::PreparedExecution successor({2, 2, 0}, runtime, CallConfig{}, 0);
    EXPECT_EQ(successor.device_progress.state(), RunProgressState::Idle);
    successor.device_progress.publish(RunProgressState::Submitted);
    EXPECT_EQ(observed.device_progress.state(), RunProgressState::Drained);
    EXPECT_TRUE(observed.physical_complete);
    EXPECT_EQ(successor.device_progress.state(), RunProgressState::Submitted);
    EXPECT_FALSE(successor.physical_complete);
}

TEST_F(NativeAdmissionTest, DrainedPublishesTheExecutionsOwnCompletionProof) {
    Runtime runtime;
    Runner::PreparedExecution prepared({1, 1, 0}, runtime, CallConfig{}, 0);
    prepared.device_progress.publish(RunProgressState::Submitted);
    std::promise<void> polling;
    auto observed = std::async(std::launch::async, [&] {
        polling.set_value();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (prepared.device_progress.state() != RunProgressState::Drained) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();
        }
        return prepared.physical_complete;
    });
    polling.get_future().wait();
    prepared.physical_complete = true;
    prepared.device_progress.publish(RunProgressState::Drained);
    EXPECT_TRUE(observed.get());
}

TEST_F(NativeAdmissionTest, OwnerAllocationFailureReturnsPreparedWithoutEnteringTheBackend) {
    Runner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    refuse_next_host_allocation = true;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    const bool allocation_attempted = !std::exchange(refuse_next_host_allocation, false);
    EXPECT_TRUE(allocation_attempted);
    EXPECT_EQ(outcome.rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
    EXPECT_EQ(outcome.prepared.get(), original);
    EXPECT_EQ(outcome.active, nullptr);
    EXPECT_FALSE(outcome.receipt.valid());
    EXPECT_EQ(runner.launch_calls, 0);
    EXPECT_EQ(runner.recovery_calls, 0);
    EXPECT_TRUE(runner.can_accept_run());
}

TEST_F(NativeAdmissionTest, FailurePolicyCannotReplaceTheResultOrLoseTheOwner) {
    Runner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.launch_refusal_rc = -4321;
    runner.partial_launch = true;
    runner.recovery_throws = true;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    EXPECT_EQ(outcome.rc, -4321);
    EXPECT_EQ(outcome.progress, LaunchProgress::Partial);
    ASSERT_NE(outcome.active, nullptr);
    EXPECT_EQ(outcome.active->prepared.get(), original);
    EXPECT_FALSE(outcome.receipt.valid());
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(runner.recovery_calls, 1);
    EXPECT_EQ(runner.recovery_rc, -4321);
}

TEST_F(NativeAdmissionTest, CaptureColdPreparationsKeepTheirOwnersAndExclusiveExecutionClaims) {
    Runner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt first(runner, 0, 9100), second(runner, 1, 9101);
    use_caller_preparation(first);
    use_caller_preparation(second);
    ASSERT_EQ(first.prepare(), 0);
    auto *first_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(first.storage);
    const auto first_resources = first_state->prepared_execution->prepared_use->resources();
    std::array<void *, 3> backing;
    std::array<std::array<uint8_t, 64>, 3> original;
    for (size_t i = 0; i != backing.size(); ++i) {
        backing[i] = runner.arena_region_backing(arena_bank(0), i);
        if (backing[i] != nullptr) std::memcpy(original[i].data(), backing[i], original[i].size());
    }
    ASSERT_EQ(second.prepare(), 0);
    auto *second_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(second.storage);
    EXPECT_NE(first_resources, second_state->prepared_execution->prepared_use->resources());
    EXPECT_EQ(runner.reservations(), 2u);
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(control().d2h_calls, 0u);
    const auto control_stream = runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu);
    for (void *stream : control().observed_streams)
        EXPECT_EQ(stream, control_stream);
    for (size_t i = 0; i != backing.size(); ++i) {
        if (backing[i] != nullptr) EXPECT_EQ(std::memcmp(original[i].data(), backing[i], original[i].size()), 0);
    }
    LaunchPermit first_permit, second_permit;
    ASSERT_TRUE(runner.try_acquire_native_run(first.storage, first_state->identity(), &first_permit));
    EXPECT_FALSE(runner.try_acquire_native_run(second.storage, second_state->identity(), &second_permit));
    runner.release_native_run(first.storage);
    EXPECT_TRUE(runner.try_acquire_native_run(second.storage, second_state->identity(), &second_permit));
    runner.release_native_run(second.storage);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_EQ(second_state->phase.load(), NativeRunPhase::Prepared);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
}

TEST_F(NativeAdmissionTest, CaptureColdPreparationKeepsSlotCapacityAndEagerReservationGuards) {
    for (bool first_is_capture : {false, true}) {
        SCOPED_TRACE(first_is_capture);
        Runner runner;
        ASSERT_TRUE(runner.set_run_resource_grant(2));
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt first(runner, 0, 9200), second(runner, 1, 9201), duplicate(runner, 0, 9202), excess(runner, 2, 9203);
        use_caller_preparation(first);
        use_caller_preparation(second);
        use_caller_preparation(duplicate);
        use_caller_preparation(excess);
        if (first_is_capture) second.caller_owned = false;
        else first.caller_owned = false;
        ASSERT_EQ(first.prepare(), 0);
        const size_t allocations = control().allocations;
        EXPECT_NE(second.prepare(), 0);
        EXPECT_NE(duplicate.prepare(), 0);
        EXPECT_NE(excess.prepare(), 0);
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_EQ(runner.reservations(), 1u);
        EXPECT_EQ(runner.native_run_claim_count(), 0u);
        ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, CaptureColdPreparationFailurePreservesTheEarlierBackingAndAllowsRetry) {
    Runner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt first(runner, 0, 9300), second(runner, 1, 9301);
    use_caller_preparation(first);
    use_caller_preparation(second);
    ASSERT_EQ(first.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(first.storage);
    const auto resources = state->prepared_execution->prepared_use->resources();
    void *const first_heap = std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph" ?
                                 resources->heap_base() :
                                 runner.acquire_pooled_gm_heap(0, arena_bank(0));
    ASSERT_NE(first_heap, nullptr);
    std::array<uint8_t, 64> original;
    std::memcpy(original.data(), first_heap, original.size());
    const size_t allocation_failures = refused_host_allocation_count;
    refuse_next_host_allocation = true;
    const int failed_prepare_rc = second.prepare();
    const bool allocation_not_reached = std::exchange(refuse_next_host_allocation, false);
    EXPECT_NE(failed_prepare_rc, 0);
    EXPECT_FALSE(allocation_not_reached);
    EXPECT_EQ(refused_host_allocation_count, allocation_failures + 1);
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_EQ(state->prepared_execution->prepared_use->resources(), resources);
    EXPECT_EQ(std::memcmp(original.data(), first_heap, original.size()), 0);
    ASSERT_EQ(second.prepare(), 0);
    EXPECT_EQ(std::memcmp(original.data(), first_heap, original.size()), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
}

TEST_F(NativeAdmissionTest, CaptureColdPreparationRejectsAnotherBindUntilItsOwnerIsPublished) {
    class PausedRunner : public Runner {
    public:
        std::promise<void> arrived;
        std::promise<void> resume;
        bool fail_first{false};
        int prepare_execution(
            Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
            std::unique_ptr<PreparedExecution> *out
        ) override {
            const int rc = Runner::prepare_execution(runtime, config, slot, identity, out);
            if (slot == 0 && !paused_) {
                paused_ = true;
                arrived.set_value();
                resume.get_future().wait();
                if (fail_first) return -4321;
            }
            return rc;
        }

    private:
        bool paused_{false};
    };
    for (bool fail_first : {false, true}) {
        SCOPED_TRACE(fail_first);
        PausedRunner runner;
        runner.fail_first = fail_first;
        ASSERT_TRUE(runner.set_run_resource_grant(2));
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt first(runner, 0, 9400), second(runner, 1, 9401);
        use_caller_preparation(first);
        use_caller_preparation(second);

        std::strcpy(first.config.output_prefix, "first-prepare");
        std::strcpy(second.config.output_prefix, "second-prepare");
        auto arrived = runner.arrived.get_future();
        auto pending = std::async(std::launch::async, [&] {
            return first.prepare();
        });
        const auto ready = arrived.wait_for(std::chrono::seconds(5));
        if (ready != std::future_status::ready) {
            runner.resume.set_value();
            EXPECT_EQ(pending.get(), fail_first ? -4321 : 0);
            FAIL() << "First prepare did not reach the pre-owner barrier";
        }
        void *const first_heap = runner.acquire_pooled_gm_heap(0, arena_bank(0));
        const size_t allocations = control().allocations;
        const int second_rc = second.prepare();
        EXPECT_NE(second_rc, 0);
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_EQ(runner.acquire_pooled_gm_heap(0, arena_bank(0)), first_heap);
        EXPECT_EQ(runner.output_prefix(), "first-prepare");
        runner.resume.set_value();
        EXPECT_EQ(pending.get(), fail_first ? -4321 : 0);
        if (second_rc == 0) ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
        if (fail_first) {
            EXPECT_TRUE(first.consume_release());
            EXPECT_EQ(runner.reservations(), 0u);
        }
        ASSERT_EQ(second.prepare(), 0);
        if (fail_first) {
            ASSERT_EQ(first.prepare(), 0);
        }
        ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, CapacityRefusalAllowsTheSamePreparedIdentityToLaunchAgain) {
    for (bool kernel : {false, true}) {
        SCOPED_TRACE(kernel ? "Kernel" : "Program");
        ArmedAdmissionRunner runner;
        ASSERT_EQ(kernel ? runner.latch_test_kernel() : runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        if (kernel) {
            KernelContextOps ops;
            ops.context = &runner;
            ops.get_current_device = fake_current_device;
            ops.get_current_context = fake_current_context;
            ops.create_hidden_stream = fake_create_hidden_stream;
            ops.destroy_hidden_stream = fake_destroy_hidden_stream;
            ops.create_event = fake_create_event;
            ops.destroy_event = fake_destroy_event;
            ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
            ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
        }
        Attempt candidate(runner, 0, 10);
        if (kernel) {
            candidate.args.tensor(0).address_space = AddressSpace::DEVICE;
            candidate.args.tensor(0).transfer = TensorTransfer::NONE;
        }
        ASSERT_EQ(candidate.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(candidate.storage);
        auto *prepared = state->prepared_execution.get();
        const auto identity = prepared->identity;
        int caller;
        auto launch = [&] {
            return kernel ? simpler_launch_run_on_stream(&runner, candidate.storage, &caller, nullptr) :
                            simpler_launch_run(&runner, candidate.storage);
        };
        runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        EXPECT_EQ(launch(), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
        EXPECT_EQ(simpler_query_run_completion(&runner, candidate.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(state->phase.load(), NativeRunPhase::Prepared);
        EXPECT_EQ(state->prepared_execution.get(), prepared);
        EXPECT_EQ(state->active_execution, nullptr);
        EXPECT_EQ(runner.recovery_calls, 0);
        EXPECT_EQ(runner.launch_calls, 1);

        runner.launch_refusal_rc = 0;
        EXPECT_EQ(launch(), 0);
        EXPECT_EQ(runner.launch_calls, 2);
        // The transport's inherited launch does not enqueue caller dependencies.
        EXPECT_EQ(runner.caller_order(0).retire(identity), 0);
        EXPECT_EQ(simpler_wait_run(&runner, candidate.storage), 0);
        EXPECT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
        if (!candidate.empty()) EXPECT_TRUE(candidate.consume_release());
        EXPECT_TRUE(candidate.empty());
    }
}

TEST_F(NativeAdmissionTest, UnstartedLaunchRetiresOnlyItsUnsubmittedCallerOrder) {
    CallerOrderRunner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    int cpu, core;
    auto &order = runner.caller_order(0);
    ASSERT_EQ(order.arm(identity, nullptr, &cpu, &core), 0);
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    EXPECT_EQ(outcome.rc, SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
    EXPECT_EQ(outcome.prepared.get(), original);
    EXPECT_EQ(outcome.active, nullptr);
    EXPECT_EQ(runner.recovery_calls, 0);
    EXPECT_EQ(order.arm(identity, nullptr, &cpu, &core), 0);
    EXPECT_EQ(order.retire(identity), 0);
}

TEST_F(NativeAdmissionTest, RefusedCallerRollbackKeepsActiveOwnershipAndThePrimaryError) {
    CallerOrderRunner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    const NativeRunIdentity other{11, 11, 0};
    int cpu, core;
    auto &order = runner.caller_order(0);
    ASSERT_EQ(order.arm(other, nullptr, &cpu, &core), 0);
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    runner.recovery_throws = true;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    EXPECT_EQ(outcome.rc, SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_EQ(outcome.progress, LaunchProgress::Partial);
    EXPECT_EQ(outcome.prepared, nullptr);
    EXPECT_NE(outcome.active, nullptr);
    if (outcome.active != nullptr) {
        EXPECT_EQ(outcome.active->prepared.get(), original);
        EXPECT_EQ(outcome.active->progress, LaunchProgress::Partial);
    }
    EXPECT_FALSE(outcome.receipt.valid());
    EXPECT_EQ(runner.recovery_calls, 1);
    EXPECT_EQ(runner.recovery_rc, SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_NE(order.arm(identity, nullptr, &cpu, &core), 0);
    EXPECT_EQ(order.retire(other), 0);
}

TEST_F(NativeAdmissionTest, PartialLaunchDoesNotRetireItsCallerOrder) {
    CallerOrderRunner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    int cpu, core;
    auto &order = runner.caller_order(0);
    ASSERT_EQ(order.arm(identity, nullptr, &cpu, &core), 0);
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    runner.partial_launch = true;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    EXPECT_EQ(outcome.rc, SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_EQ(outcome.progress, LaunchProgress::Partial);
    EXPECT_EQ(outcome.prepared, nullptr);
    ASSERT_NE(outcome.active, nullptr);
    EXPECT_EQ(outcome.active->prepared.get(), original);
    EXPECT_EQ(outcome.active->progress, LaunchProgress::Partial);
    EXPECT_EQ(runner.recovery_calls, 1);
    EXPECT_EQ(order.arm(identity, nullptr, &cpu, &core), PTO_RUNTIME_ERR_INVALID_STATE);
    // The transport's inherited launch does not enqueue caller dependencies.
    EXPECT_EQ(order.retire(identity), 0);
}

TEST_F(NativeAdmissionTest, CompleteSubmissionHandsOffItsOwnerWithoutAnyLaterAllocation) {
    Runner runner;
    Runtime runtime;
    const NativeRunIdentity identity{10, 10, 0};
    auto prepared = std::make_unique<Runner::PreparedExecution>(identity, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.forbid_post_submit_allocation = true;
    auto outcome = runner.launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
    const bool nothing_allocated = std::exchange(refuse_next_host_allocation, false);
    EXPECT_TRUE(nothing_allocated);
    EXPECT_EQ(outcome.rc, 0);
    EXPECT_EQ(outcome.progress, LaunchProgress::Complete);
    ASSERT_NE(outcome.active, nullptr);
    EXPECT_EQ(outcome.active->prepared.get(), original);
    EXPECT_EQ(outcome.active->progress, LaunchProgress::Complete);
    EXPECT_EQ(outcome.prepared, nullptr);
    EXPECT_TRUE(outcome.receipt.matches(identity));
}

TEST_F(NativeAdmissionTest, UnstartedLaunchCleanupPublishesOnlyItsOwnReleaseProof) {
    Runner runner;
    Attempt rejected(runner, 0, 10);
    ASSERT_EQ(rejected.prepare(), 0);
    runner.launch_refusal_rc = -4321;
    EXPECT_EQ(simpler_launch_run(&runner, rejected.storage), -4321);
    EXPECT_EQ(simpler_poll_run(&runner, rejected.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(simpler_finalize_run(&runner, rejected.storage), 0);
    EXPECT_TRUE(rejected.consume_release());
    EXPECT_TRUE(rejected.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_FALSE(runner.holds(rejected.workspace));
    runner.launch_refusal_rc = 0;
    Attempt next(runner, 0, 20);
    EXPECT_EQ(simpler_run(&runner, next.storage, 1, &next.args, &next.config, &next.descriptor), 0);
    EXPECT_TRUE(next.empty());
}

TEST_F(NativeAdmissionTest, PartialLaunchNeverPublishesAnUnstartedReleaseProof) {
    Runner runner;
    Attempt rejected(runner, 0, 10);
    ASSERT_EQ(rejected.prepare(), 0);
    runner.launch_refusal_rc = -4321;
    runner.partial_launch = true;
    EXPECT_EQ(simpler_launch_run(&runner, rejected.storage), -4321);
    EXPECT_EQ(simpler_wait_run(&runner, rejected.storage), -4321);
    EXPECT_EQ(simpler_finalize_run(&runner, rejected.storage), -4321);
    EXPECT_FALSE(rejected.consume_release());
    EXPECT_TRUE(rejected.empty());
}

TEST_F(NativeAdmissionTest, ThrowingBackendRetainsTheOwnerAndNeverPublishesNoSubmission) {
    Runner runner;
    Attempt candidate(runner, 0, 10);
    ASSERT_EQ(candidate.prepare(), 0);
    runner.launch_throws = true;
    EXPECT_EQ(simpler_launch_run(&runner, candidate.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.recovery_calls, 1);
    EXPECT_EQ(runner.recovery_rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(runner.can_accept_run());
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(candidate.storage);
    ASSERT_NE(state->active_execution, nullptr);
    EXPECT_EQ(state->active_execution->progress, LaunchProgress::Partial);
    EXPECT_TRUE(runner.holds(candidate.workspace));
    EXPECT_EQ(runner.drain_calls, 0);
    Attempt blocked(runner, 1, 20);
    const auto allocations = control().allocations;
    EXPECT_EQ(blocked.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(blocked.empty());
    EXPECT_EQ(control().allocations, allocations);

    EXPECT_EQ(simpler_finalize_run(&runner, candidate.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_FALSE(candidate.consume_release());
    EXPECT_TRUE(candidate.empty());
}

TEST_F(NativeAdmissionTest, ThrowAfterSubmissionRetainsTheCarrierAndAllBindingsUntilDrain) {
    Runner runner;
    Attempt candidate(runner, 0, 10);
    volatile int32_t accepted = 73;
    candidate.descriptor.accepted_state = &accepted;
    candidate.descriptor.accepted_value = 1;
    ASSERT_EQ(candidate.prepare(), 0);
    const auto bytes = control().bytes;
    runner.launch_throws_after_submission = true;
    EXPECT_EQ(simpler_launch_run(&runner, candidate.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.recovery_calls, 1);
    EXPECT_EQ(runner.recovery_rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(runner.can_accept_run());
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(candidate.storage);
    ASSERT_NE(state->active_execution, nullptr);
    ASSERT_NE(state->active_execution->prepared, nullptr);
    EXPECT_EQ(state->active_execution->prepared->runtime, state->runtime.get());
    EXPECT_EQ(state->active_execution->progress, LaunchProgress::Partial);
    EXPECT_EQ(accepted, 73);
    EXPECT_EQ(simpler_poll_run(&runner, candidate.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_TRUE(runner.holds(candidate.workspace));
    EXPECT_EQ(control().bytes, bytes);
    EXPECT_EQ(runner.drain_calls, 0);
    EXPECT_EQ(simpler_wait_run(&runner, candidate.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(simpler_finalize_run(&runner, candidate.storage), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(candidate.consume_release());
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_FALSE(runner.holds(candidate.workspace));
    EXPECT_EQ(runner.drain_calls, 1);
}

TEST_F(NativeAdmissionTest, UnstartedLaunchWithFailedCleanupPublishesNoReleaseProof) {
    Runner runner;
    Attempt rejected(runner, 0, 10);
    ASSERT_EQ(rejected.prepare(), 0);
    runner.launch_refusal_rc = -4321;
    EXPECT_EQ(simpler_launch_run(&runner, rejected.storage), -4321);
    control().attach_rc = -77;
    EXPECT_EQ(simpler_finalize_run(&runner, rejected.storage), -77);
    EXPECT_FALSE(rejected.consume_release());
    EXPECT_FALSE(rejected.empty());
    EXPECT_EQ(runner.reservations(), 1u);
    control().attach_rc = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, rejected.storage), 0);
    EXPECT_TRUE(rejected.consume_release());
    EXPECT_TRUE(rejected.empty());
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, BlockingRunKeepsTheCarrierRetryableAfterTransientWaitRefusal) {
    class OneRefusedWait : public FencedCompletionRunner {
        LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
            auto result = FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
            control().next_attach_rc = -77;
            return result;
        }
    } runner;
    Attempt run(runner, 0, 10);
    EXPECT_EQ(
        simpler_run(&runner, run.storage, 1, &run.args, &run.config, &run.descriptor),
        SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE
    );
    EXPECT_FALSE(run.empty());
    EXPECT_EQ(runner.drain_calls, 0);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, LostDrainAttachmentPreservesSubmittedOwnershipAndAllowsObservationRetry) {
    EXPECT_EXIT(
        {
            Runner runner;
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            control().attach_rc = -77;
            if (simpler_wait_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) std::_Exit(2);
            if (!runner.accepts_new_run() || !runner.holds(active.workspace) || active.empty()) std::_Exit(3);
            if (runner.drain_calls != 0 || runner.quarantine_calls != 0 || runner.reservations() != 1) std::_Exit(4);
            control().attach_rc = 0;
            Attempt blocked(runner, 0, 20);
            if (blocked.prepare() == 0 || runner.launch_calls != 1) std::_Exit(5);
            if (simpler_wait_run(&runner, active.storage) != 0 || simpler_finalize_run(&runner, active.storage) != 0)
                std::_Exit(6);
            if (!active.empty() || runner.holds(active.workspace) || runner.native_runs_outstanding()) std::_Exit(7);
            if (blocked.prepare() != 0 || simpler_finalize_run(&runner, blocked.storage) != 0) std::_Exit(8);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
    EXPECT_EXIT(
        {
            Runner runner;
            Attempt active(runner, 0, 10);
            if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
            control().attach_rc = -77;
            if (simpler_finalize_run(&runner, active.storage) != -77) std::_Exit(2);
            if (runner.accepts_new_run() || active.empty() || !runner.holds(active.workspace) ||
                !runner.native_runs_outstanding())
                std::_Exit(3);
            if (runner.drain_calls != 0 || runner.quarantine_rc != -77 || runner.recovery_calls != 0 ||
                runner.reservations() != 1)
                std::_Exit(4);
            control().attach_rc = 0;
            Attempt next(runner, 1, 20);
            if (next.prepare() == 0 || runner.launch_calls != 1) std::_Exit(5);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST_F(NativeAdmissionTest, FinalizeAttachesOnceAndDrainsOnlyAnUnobservedRun) {
    for (bool wait_first : {false, true}) {
        SCOPED_TRACE(wait_first);
        Runner runner;
        Attempt active(runner, 0, 10);
        ASSERT_EQ(active.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
        if (wait_first) {
            ASSERT_EQ(simpler_wait_run(&runner, active.storage), 0);
        }
        ASSERT_EQ(runner.drain_calls, wait_first ? 1 : 0);
        const size_t before = control().attach_calls;
        EXPECT_EQ(simpler_finalize_run(&runner, active.storage), 0);
        EXPECT_EQ(control().attach_calls - before, 1u);
        EXPECT_EQ(runner.drain_calls, 1);
        EXPECT_TRUE(active.empty());
    }
}

TEST_F(NativeAdmissionTest, PartialLaunchErrorSurvivesThrowingDrainAndFinalizeRetry) {
    Runner runner;
    Attempt active(runner, 0, 10);
    ASSERT_EQ(active.prepare(), 0);
    runner.launch_refusal_rc = -4321;
    runner.partial_launch = true;
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), -4321);

    runner.drain_throws = true;
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), -4321);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_FALSE(active.empty());
    EXPECT_TRUE(runner.holds(active.workspace));

    runner.drain_throws = false;
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), -4321);
    EXPECT_EQ(runner.drain_calls, 2);
    EXPECT_TRUE(active.empty());
}

TEST_F(NativeAdmissionTest, EscapingDrainExceptionStopsAdmissionAndPreservesResources) {
    for (bool finalize_without_wait : {false, true}) {
        SCOPED_TRACE(finalize_without_wait);
        EXPECT_EXIT(
            {
                Runner runner;
                Attempt active(runner, 0, 10);
                if (active.prepare() != 0 || simpler_launch_run(&runner, active.storage) != 0) std::_Exit(1);
                runner.drain_throws = true;
                runner.quarantine_throws = true;
                const int rc = finalize_without_wait ? simpler_finalize_run(&runner, active.storage) :
                                                       simpler_wait_run(&runner, active.storage);
                if (rc != PTO_RUNTIME_ERR_INTERNAL) std::_Exit(2);
                if (runner.accepts_new_run() || active.consume_release()) std::_Exit(3);
                SimplerWorkspaceReport report{};
                if (!runner.workspace_report(&report)) std::_Exit(3);
                if (!runner.holds(active.workspace) || active.empty() || !runner.native_runs_outstanding() ||
                    runner.reservations() != 1)
                    std::_Exit(3);
                if (runner.drain_calls != 1 || runner.quarantine_calls != 1) std::_Exit(4);
                Attempt next(runner, 1, 20);
                if (next.prepare() == 0 || runner.launch_calls != 1) std::_Exit(5);
                runner.drain_throws = false;
                if (simpler_finalize_run(&runner, active.storage) != PTO_RUNTIME_ERR_INTERNAL || !active.empty())
                    std::_Exit(6);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, CoreSwimlaneRetirementFaultReturnsWhilePredecessorFeedbackIsHeld) {
    std::promise<void> entered;
    std::promise<void> release;
    class FaultRunner : public FencedCompletionRunner {
    public:
        int retire_completed_execution(ActiveExecution &active) override {
            const int rc = FencedCompletionRunner::retire_completed_execution(active);
            if (rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE || !active.prepared->config.enable_core_swimlane) return rc;
            mark_device_unusable(SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION);
            stop_shared_collectors_for_device_failure();
            return SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION;
        }
    } runner;
    Attempt successor(runner, 0, 20);
    successor.config.enable_core_swimlane = true;
    ASSERT_EQ(successor.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, successor.storage), 0);
    auto gate = release.get_future().share();
    runner.submit_calendar_feedback([&entered, gate] {
        entered.set_value();
        gate.wait();
    });
    auto started = entered.get_future().wait_for(std::chrono::seconds(3));
    if (started != std::future_status::ready) release.set_value();
    ASSERT_EQ(started, std::future_status::ready);
    auto poll = std::async(std::launch::async, [&] {
        return simpler_poll_run(&runner, successor.storage);
    });
    const auto status = poll.wait_for(std::chrono::seconds(3));
    release.set_value();
    EXPECT_EQ(status, std::future_status::ready);
    EXPECT_EQ(poll.get(), SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION);
    EXPECT_FALSE(runner.accepts_new_run());
}

TEST_F(NativeAdmissionTest, CoreSwimlaneSetupFailureIsDeliveredAfterBusinessOutputAndPreservesGraphErrors) {
    FencedCompletionRunner runner;
    runner.use_inout_argument();
    int epoch = 10;
    for (const int graph_rc : {0, -100}) {
        Attempt active(runner, 0, epoch++);
        runner.published_error = graph_rc;
        runner.drain_result = DrainOutcome::device_complete(SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION);
        ASSERT_EQ(active.prepare(), 0);
        auto upload = std::find_if(control().uploads.rbegin(), control().uploads.rend(), [&](const auto &item) {
            return item.second == active.bytes.data();
        });
        ASSERT_NE(upload, control().uploads.rend());
        void *output_backing = upload->first;
        ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
        std::memset(output_backing, 0x42, active.bytes.size());
        ASSERT_EQ(simpler_poll_run(&runner, active.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        control().stream_sync_rc = graph_rc;
        ASSERT_EQ(simpler_wait_run(&runner, active.storage), graph_rc);
        EXPECT_EQ(
            simpler_finalize_run(&runner, active.storage),
            graph_rc ? graph_rc : SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION
        );
        if (graph_rc == 0) EXPECT_EQ(active.bytes, std::vector<uint8_t>(active.bytes.size(), 0x42));
        EXPECT_TRUE(active.empty());
        if (graph_rc == 0) EXPECT_TRUE(runner.accepts_new_run());
    }
}

TEST_F(NativeAdmissionTest, DiagnosticsFailureAfterProvedCompletionDoesNotQuarantine) {
    Runner runner;
    runner.allocate_callable();
    Attempt active(runner, 0, 10);
    ASSERT_EQ(active.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, active.storage), 0);
    runner.drain_result = DrainOutcome::device_complete(-59);
    EXPECT_EQ(simpler_wait_run(&runner, active.storage), -59);
    EXPECT_TRUE(runner.accepts_new_run());
    EXPECT_EQ(runner.quarantine_calls, 0);
    EXPECT_EQ(simpler_finalize_run(&runner, active.storage), -59);
    EXPECT_TRUE(active.empty());
    EXPECT_TRUE(runner.accepts_new_run());
    EXPECT_EQ(runner.quarantine_calls, 0);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(runner.workspace_report(&report));
    EXPECT_EQ(report.quarantined_blocks, 0u);
    const size_t bytes = control().bytes;
    EXPECT_EQ(simpler_unregister_callable(&runner, 1), 0);
    EXPECT_FALSE(runner.has_callable(1));
    EXPECT_EQ(control().bytes, bytes - 64);
}

TEST_F(NativeAdmissionTest, UndrainedFinalizationRetainsCallableCodeAndTables) {
    for (int failure = 0; failure < 4; ++failure) {
        SCOPED_TRACE(failure);
        EXPECT_EXIT(
            {
                Runner runner;
                runner.allocate_callable();
                Attempt active(runner, 0, 10);
                if (active.prepare() != 0) std::_Exit(1);
                if (failure == 3) {
                    runner.partial_launch = true;
                    runner.launch_refusal_rc = -4321;
                }
                if (simpler_launch_run(&runner, active.storage) != (failure == 3 ? -4321 : 0)) std::_Exit(1);
                if (failure < 2) control().attach_rc = -77;
                else if (failure == 2) runner.drain_throws = true;
                const int rc = failure < 2 ? -77 : failure == 2 ? PTO_RUNTIME_ERR_INTERNAL : -4321;
                if (failure == 0 && simpler_wait_run(&runner, active.storage) != SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE)
                    std::_Exit(2);
                if (simpler_finalize_run(&runner, active.storage) != rc) std::_Exit(3);
                control().attach_rc = 0;
                if (runner.accepts_new_run()) std::_Exit(4);
                if (failure < 3 && (!runner.native_runs_outstanding() || active.empty() ||
                                    !runner.holds(active.workspace) || runner.reservations() != 1))
                    std::_Exit(8);
                if (failure == 3 && (runner.native_runs_outstanding() || !active.empty())) std::_Exit(9);
                if (failure == 3 && (runner.recovery_calls != 1 || runner.quarantine_calls != 0)) std::_Exit(4);
                const size_t bytes = control().bytes;
                const int refusal = failure < 3 ? PTO_RUNTIME_ERR_INTERNAL : PTO_RUNTIME_ERR_INVALID_STATE;
                if (simpler_unregister_callable(&runner, 1) != refusal) std::_Exit(5);
                if (runner.unregister_callable(1) != PTO_RUNTIME_ERR_INVALID_STATE) std::_Exit(6);
                if (!runner.has_callable(1) || runner.callable_refcount() != 1 || control().bytes != bytes)
                    std::_Exit(7);
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, DeviceHealthSuspicionDoesNotBlockProvedCallableRelease) {
    Runner runner;
    runner.allocate_callable();
    Attempt completed(runner, 0, 10);
    ASSERT_EQ(simpler_run(&runner, completed.storage, 1, &completed.args, &completed.config, &completed.descriptor), 0);
    runner.note_device_suspicion();
    ASSERT_FALSE(runner.accepts_new_run());
    ASSERT_TRUE(runner.can_accept_run());
    const size_t bytes = control().bytes;
    EXPECT_EQ(simpler_unregister_callable(&runner, 1), 0);
    EXPECT_FALSE(runner.has_callable(1));
    EXPECT_EQ(control().bytes, bytes - 64);
}

TEST_F(NativeAdmissionTest, ActualStagingAdapterTrimsIdleStorageThenRetriesOnce) {
    Runner runner;
    control().ceiling = 50 * kUnit;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    runner.retire(0);
    const auto calls = control().allocations;
    ASSERT_EQ(staging(runner, 1, 40 * kUnit), 0);
    EXPECT_EQ(control().allocations - calls, 2u);
    EXPECT_EQ(runner.retained_temp_addr(0), 0u);
    EXPECT_EQ(runner.charged(), 40 * kUnit);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, FortyWithThirtyFreeWaitsOnlyForItsNamedTwentyByteUnitsConsumer) {
    Runner runner;
    control().ceiling = 50 * kUnit;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    ASSERT_EQ(staging(runner, 1, 40 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).staging_snapshot, std::vector<WorkspaceManager::Run>{runner.direct_runs[0]});
    const auto calls = control().allocations;
    runner.retire(2);
    EXPECT_EQ(staging(runner, 1, 40 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(control().allocations, calls);
    runner.retire(0);
    EXPECT_EQ(staging(runner, 1, 40 * kUnit), 0);
    EXPECT_EQ(runner.charged(), 40 * kUnit);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, ExhaustedConsumersCannotRecaptureALaterRun) {
    Runner runner;
    control().ceiling = 50 * kUnit;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    ASSERT_EQ(staging(runner, 1, 60 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    runner.retire(0);
    EXPECT_EQ(staging(runner, 1, 60 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, NoncapacityAdmissionFailureNeverParks) {
    Runner runner;
    runner.stop_serving();
    EXPECT_EQ(staging(runner, 0, 20 * kUnit), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.plan(0).parked, AutoAdmissionState::Park::None);
    EXPECT_EQ(control().allocations, 0u);
    runner.rollback_run_plan(0);
}

TEST_F(NativeAdmissionTest, MultiregionFailureKeepsEveryPublishedBackingAndRollsBackOnlyNewClaims) {
    Runner runner;
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, 2 * kUnit, 2 * kUnit, 2 * kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    const std::vector<void *> old{
        runner.arena_region_backing(0, 0), runner.arena_region_backing(0, 1), runner.arena_region_backing(0, 2)
    };
    const size_t charged = runner.charged();
    control().ceiling = control().bytes + 4 * kUnit + DeviceArena::kDefaultBaseAlign - 1;
    for (uint64_t epoch : {20u, 30u, 40u}) {
        const auto staged = control().successful_allocations;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            EXPECT_EQ(
                runner.setup_static_arena(0, 4 * kUnit, 4 * kUnit, 4 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        EXPECT_EQ(control().successful_allocations - staged, 2u);  // first region staged on both attempts
        for (size_t i = 0; i < old.size(); ++i)
            EXPECT_EQ(runner.arena_region_backing(0, i), old[i]);
        // Abort may follow attach failure, so it relinquishes claims without
        // freeing on an unproven thread. The final staged region stays charged.
        runner.rollback_run_plan(0);
        EXPECT_EQ(runner.charged(), charged + 4 * kUnit + DeviceArena::kDefaultBaseAlign - 1);
        const auto allocations = control().allocations;
        Attempt next(runner, 0, epoch + 1);
        runner.set_max_block_dim(0);
        // The real C API must reclaim after attach and before launch-shape
        // validation or allocation, even when this next prepare also fails.
        EXPECT_EQ(next.prepare(), PTO_RUNTIME_ERR_INTERNAL);
        runner.set_max_block_dim(1);
        EXPECT_TRUE(next.consume_release());
        EXPECT_TRUE(next.empty());
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_EQ(runner.charged(), charged);
        EXPECT_EQ(control().bytes, charged);
        for (size_t i = 0; i < old.size(); ++i)
            EXPECT_EQ(runner.arena_region_backing(0, i), old[i]);
    }
    // No further prepare: close is the final attached reclamation boundary.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        EXPECT_EQ(
            runner.setup_static_arena(0, 4 * kUnit, 4 * kUnit, 4 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    runner.rollback_run_plan(0);
    EXPECT_GT(runner.charged(), charged);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, UnscopedArenaSetupKeepsContextRegionBackingsDistinct) {
    Runner runner;
    const auto before = control().successful_allocations;
    ASSERT_EQ(runner.setup_static_arena(0, 4096, 2048, 1024), 0);
    void *heap = runner.arena_region_backing(0, 0);
    void *shared = runner.arena_region_backing(0, 1);
    void *runtime = runner.arena_region_backing(0, 2);
    ASSERT_NE(heap, nullptr);
    ASSERT_NE(shared, nullptr);
    ASSERT_NE(runtime, nullptr);
    EXPECT_NE(heap, shared);
    EXPECT_NE(heap, runtime);
    EXPECT_NE(shared, runtime);
    EXPECT_EQ(control().successful_allocations - before, 3u);
}

TEST_F(NativeAdmissionTest, StagingPressurePreservesSharedRegionsWhenTheImageIsPerSlot) {
    Runner runner;
    // A mixed contract places only the image on the pipeline slot's bank.
    const RegionBanks banks{0, 0, 2};
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
        ASSERT_EQ(runner.setup_static_arena(banks, 2 * kUnit, 2 * kUnit, 2 * kUnit), 0);
        runner.note_run_resources_proven(2);
    }
    runner.note_workspace_run_fact(runner.direct_runs[2], Fact::NoDeviceSubmission);
    runner.retire(2);
    void *const heap = runner.arena_region_backing(banks.heap, 0);
    void *const sm = runner.arena_region_backing(banks.sm, 1);
    ASSERT_NE(heap, nullptr);
    ASSERT_NE(sm, nullptr);

    // The next prepare reserves its image before acquiring tensor staging.
    int owner = 0;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 2, banks.image, true));
    EXPECT_LT(runner.admissible_run_resource_sets(), 3u);
    EXPECT_FALSE(runner.set_run_resource_grant(1));
    control().ceiling = control().bytes;
    EXPECT_EQ(staging(runner, 2, kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(runner.arena_region_backing(banks.heap, 0), heap);
    EXPECT_EQ(runner.arena_region_backing(banks.sm, 1), sm);
    runner.rollback_run_plan(2);
    runner.release_native_run_reservation(&owner);
    runner.release_native_run_observation(&owner);
}

TEST_F(NativeAdmissionTest, StagingRetryPreservesTheSharedArena) {
    Runner runner;
    runner.use_inout_argument();
    Attempt first(runner, 0, 1);
    ASSERT_EQ(first.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    void *const image = runner.arena_region_backing(first.descriptor.arena_bank, 2);
    ASSERT_NE(image, nullptr);
    ASSERT_NE(runner.retained_temp_addr(0), 0u);

    Attempt next(runner, 1, 2, 2 * kUnit);
    control().fail_allocation = control().allocations + 1;
    ASSERT_EQ(next.prepare(), 0);
    EXPECT_GT(control().allocations, control().fail_allocation);
    EXPECT_EQ(runner.retained_temp_addr(0), 0u);
    EXPECT_EQ(runner.arena_region_backing(next.descriptor.arena_bank, 2), image);
    EXPECT_TRUE(runner.arena_referenced(next.descriptor.arena_bank, 2));
}

TEST_F(NativeAdmissionTest, PerRegionBanksCommitEachRegionToItsOwnBank) {
    Runner runner;
    DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 1, 0}, 2 * kUnit, 2 * kUnit, 2 * kUnit), 0);
    EXPECT_NE(runner.arena_region_backing(0, 0), nullptr);
    EXPECT_NE(runner.arena_region_backing(1, 1), nullptr);
    EXPECT_NE(runner.arena_region_backing(0, 2), nullptr);
    EXPECT_EQ(runner.arena_region_backing(0, 1), nullptr);
    EXPECT_EQ(runner.arena_region_backing(1, 0), nullptr);
    EXPECT_EQ(runner.arena_region_backing(1, 2), nullptr);
    EXPECT_EQ(runner.finalize(), 0);
}

// The cost includes the execution's result lease alongside the three bank regions.
TEST_F(NativeAdmissionTest, AProvenSetReportsTheBytesItsCommitCommitted) {
    FencedCompletionRunner runner;
    Attempt attempt(runner, 0, 10);
    ASSERT_EQ(attempt.prepare(), 0);
    const RunResourceCost cost = runner.run_resource_cost(0);
    EXPECT_EQ(cost.image_bytes, runner.bank_region_size(0, 2));
    EXPECT_EQ(cost.shared_memory_bytes, runner.bank_region_size(0, 1));
    EXPECT_GT(cost.heap_bytes, 0u);
    EXPECT_EQ(cost.reported_bytes, sizeof(NativeInvocationResultStorage));
    EXPECT_EQ(cost.budgeted_bytes(), cost.heap_bytes + cost.image_bytes + cost.shared_memory_bytes);
    EXPECT_GT(cost.total_bytes(), 0u);
    // The proof carries the same figure into the admission state.
    EXPECT_EQ(runner.admission_proven_cost(0).total_bytes(), cost.total_bytes());
    // No budget was configured, so the proof still offers the exploratory set.
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

TEST_F(NativeAdmissionTest, CalendarSampleReportsLeasedDeviceCapacityOutsideTheWorkspaceBudget) {
    Runner runner;
    Runtime runtime;
    void *first{};
    auto check = [&](uint64_t id, size_t bytes, size_t capacity) {
        std::shared_ptr<void> owner;
        void *device{};
        if (bytes) {
            ASSERT_EQ(runner.reserve_calendar_sample(0, bytes, &device, owner), 0);
            ASSERT_NE(device, nullptr);
            if (!first) first = device;
            EXPECT_EQ(device, first);
        }
        constexpr size_t profile_bytes = 128;
        void *profile{}, *host{};
        ASSERT_EQ(
            runner.acquire_scheduler_state_storage(
                0, profile_bytes, 64, &profile, &host, SchedulerStorageKind::Profiling
            ),
            0
        );
        DeviceRunnerBase::PreparedExecution prepared(NativeRunIdentity{id, id, 0}, runtime, CallConfig{}, 0);
        ASSERT_EQ(runner.retain_prepared_run_resources(prepared, 0), 0);
        EXPECT_EQ(prepared.sample.base, device);
        EXPECT_EQ(prepared.sample.bytes, bytes);
        EXPECT_EQ(prepared.sample.device_capacity, capacity);
        const auto cost = runner.run_resource_cost(0);
        EXPECT_EQ(cost.reported_bytes, profile_bytes + capacity);
        EXPECT_EQ(cost.budgeted_bytes(), 0u);
        for (auto fact : {Fact::NoDeviceSubmission, Fact::BindingsReleased, Fact::ContextDestroyed})
            runner.note_prepared_run_fact(prepared.prepared_use, fact);
    };
    check(1, 320, 320);
    check(2, 192, 320);
    check(3, 0, 0);
}

// A workspace limit constrains allocations, not the count of proven identities.
TEST_F(NativeAdmissionTest, AWorkspaceLimitDoesNotGateProbesUsingFullFootprints) {
    // The first run is prepared with admission off, so the arena it sizes is a
    // measured budget rather than a guessed one. The second run is the one that
    // proves the slot under that budget.
    Runner runner(true, AdmissionMode::FixedGrant);
    {
        Attempt warm(runner, 0, 9);
        ASSERT_EQ(warm.prepare(), 0);
    }
    const RunResourceCost warm_cost = runner.run_resource_cost(0);
    ASSERT_GT(warm_cost.budgeted_bytes(), 0u);
    const uint64_t charged = runner.charged();
    ASSERT_TRUE(runner.set_workspace_limit(charged + warm_cost.budgeted_bytes() - 1));
    runner.enable_automatic_admission();
    ASSERT_TRUE(runner.automatic_admission_enabled());
    Attempt admitted(runner, 0, 10);
    ASSERT_EQ(admitted.prepare(), 0);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

// A larger workspace limit also preserves the proof-based exploratory set.
TEST_F(NativeAdmissionTest, AWorkspaceBudgetThatCanHoldAnotherProvenSetKeepsTheExploratorySet) {
    Runner runner(true, AdmissionMode::FixedGrant);
    {
        Attempt warm(runner, 0, 9);
        ASSERT_EQ(warm.prepare(), 0);
    }
    const RunResourceCost warm_cost = runner.run_resource_cost(0);
    ASSERT_GT(warm_cost.budgeted_bytes(), 0u);
    const uint64_t charged = runner.charged();
    ASSERT_TRUE(runner.set_workspace_limit(charged + warm_cost.budgeted_bytes() + 1));
    runner.enable_automatic_admission();
    ASSERT_TRUE(runner.automatic_admission_enabled());
    Attempt admitted(runner, 0, 10);
    ASSERT_EQ(admitted.prepare(), 0);
    EXPECT_EQ(runner.admissible_run_resource_sets(), 2u);
}

TEST_F(NativeAdmissionTest, ParkingDuringBindKeepsAnIndependentResultWithMatchingMetadata) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    ASSERT_EQ(runner.prepare_result(1, 20), 0);
    const auto owner = runner.take_result(1);
    control().selected_free = owner->lease.device_ptr();
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20, 40 * kUnit);
    NativeRunDescriptor parked{};
    EXPECT_EQ(candidate.prepare(&parked), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(control().selected_free_attempts, 0u);
    EXPECT_TRUE(candidate.empty());
    EXPECT_FALSE(candidate.consume_release());
    EXPECT_TRUE(runner.plan(1).holds_token);
    EXPECT_EQ(owner->lease.device_ptr(), control().selected_free);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &parked), 0);
    EXPECT_EQ(runner.release_device_run_result(owner, true), 0);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    runner.retire(0);
}

TEST_F(NativeAdmissionTest, CalendarRetriesAndCancelsTheSavedGraphUnderOnePoolQuota) {
    const auto platform = std::string_view(SIMPLER_PLATFORM_NAME);
    if ((platform != "a5" && platform != "a5sim") || std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph")
        GTEST_SKIP() << "A5 HBG calendar counter quota";

    class QuotaRunner : public CalendarHostRunner {
    public:
        QuotaRunner() :
            CalendarHostRunner(true, AdmissionMode::FixedGrant) {}
        scheduler_notification_test::Fixture notifications;
        int acquire_scheduler_notifications(
            uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
        ) override {
            if (purpose != SchedulerNotificationPurpose::CALENDAR_COUNTER)
                return Runner::acquire_scheduler_notifications(slot, purpose, count, out);
            return notifications.acquire(*out, count, purpose, slot, has_retirable_predecessor(slot));
        }
    };
    constexpr uint64_t low = 7;
    constexpr uint64_t high = (uint64_t{1} << 63) | low;
    auto &log = HostLogger::get_instance();
    const auto saved_level = static_cast<simpler::log::LogLevel>(log.level());
    auto restore = RAIIScopeGuard([&] {
        log.set_level(saved_level, true);
    });
    log.set_level(simpler::log::LogLevel::INFO, true);
    for (const auto &[automatic, cancel] :
         {std::pair{false, false}, std::pair{false, true}, std::pair{true, false}, std::pair{true, true}}) {
        SCOPED_TRACE(automatic);
        SCOPED_TRACE(cancel);
        QuotaRunner runner;
        ASSERT_NO_FATAL_FAILURE(runner.attach_image());
        ASSERT_TRUE(runner.set_run_resource_grant(2));
        if (automatic) runner.enable_automatic_admission();
        ASSERT_EQ(runner.automatic_admission_enabled(), automatic);
        const int baseline = callbacks;
        Attempt first(runner, 0, 10), next(runner, 1, 20);
        first.args.tensor(0).address_space = AddressSpace::DEVICE;
        first.args.tensor(0).transfer = TensorTransfer::NONE;
        outer_calendar_hash = 0;
        ASSERT_EQ(first.prepare(), 0);
        ASSERT_GT(runner.notifications.counts.allocated, 0u);
        runner.notifications.counts.capacity_limit = runner.notifications.counts.allocated;
        ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
        const uint64_t waiting_key = automatic ? high : low;
        const uint64_t replacement_key = automatic ? low : high;
        outer_calendar_hash = waiting_key;
        NativeRunDescriptor previous{}, current{};
        ASSERT_EQ(next.prepare(&previous), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        ASSERT_TRUE(next.empty());
        // Only a new bind after cancellation may observe this change.
        outer_calendar_hash = replacement_key;
        ASSERT_NE(runner.get_prepare_plan(1), nullptr);
        // The parked graph still names its HOST tensor backing.
        const auto saved = runner.plan(1).run;
        EXPECT_TRUE(runner.holds(saved));
        EXPECT_EQ(callbacks, baseline + 2);
        EXPECT_EQ(runner.launch_calls, 1);
        ASSERT_EQ(next.prepare(&current), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_EQ(callbacks, baseline + 2);
        EXPECT_EQ(runner.plan(1).run, saved);
        EXPECT_TRUE(runner.holds(saved));
        ASSERT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &previous), 0);
        ASSERT_NE(runner.get_prepare_plan(1), nullptr);
        if (cancel) {
            ASSERT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), 0);
            EXPECT_EQ(runner.get_prepare_plan(1), nullptr);
        }
        ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
        // A plan can be cached before the counter wait. Only the successful bind reports the key it selected.
        ASSERT_TRUE(log.flush());
        testing::internal::CaptureStderr();
        const int result = next.prepare();
        EXPECT_TRUE(log.flush());
        const auto messages = testing::internal::GetCapturedStderr();
        ASSERT_EQ(result, 0) << messages;
        const std::string marker = "kind=outer key=";
        const auto key = messages.find(marker);
        ASSERT_NE(key, std::string::npos) << messages;
        EXPECT_EQ(
            std::stoull(messages.substr(key + marker.size(), 16), nullptr, 16), cancel ? replacement_key : waiting_key
        ) << messages;
        EXPECT_EQ(callbacks, baseline + (cancel ? 3 : 2));
        EXPECT_EQ(runner.get_prepare_plan(1), nullptr);
        ASSERT_EQ(simpler_launch_run(&runner, next.storage), 0);
        EXPECT_EQ(runner.launch_calls, 2);
        ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
        EXPECT_EQ(runner.notifications.cache.release(), 0);
        ASSERT_EQ(finalize_device(&runner), 0);
    }
}

TEST_F(NativeAdmissionTest, NativePrepareModeReflectsDeviceArgumentAccess) {
    Runner runner;
    const bool hbg = std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph";
    const auto platform = std::string_view(SIMPLER_PLATFORM_NAME);
    const bool a5 = platform == "a5" || platform == "a5sim";
    const int expected = a5 && hbg ? PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY : PTO_NATIVE_PREPARE_CONCURRENT;
    EXPECT_EQ(supports_concurrent_native_prepare_ctx(&runner), expected);
    EXPECT_EQ(supports_concurrent_native_prepare_ctx(nullptr), PTO_NATIVE_PREPARE_UNAVAILABLE);
}

TEST_F(NativeAdmissionTest, ShippedArenaTopologiesAreServiceable) {
    Runner runner;
    const bool hbg = std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph";
    const PipelineContract *program = get_pipeline_contract();
    ASSERT_NE(program, nullptr);
    EXPECT_TRUE(is_valid_pipeline_contract(program));
    EXPECT_TRUE(has_serviceable_arena_topology(*program));
    EXPECT_EQ(program->resource_count, hbg ? 4u : 6u);
    EXPECT_EQ(program->pipeline_depth, UINT32_MAX);
    const auto *heap = find_pipeline_resource(*program, PTO_PIPELINE_GM_HEAP);
    ASSERT_NE(heap, nullptr);
    EXPECT_EQ(heap->resource_class, hbg ? PTO_PIPELINE_POOLED_SCRATCH : PTO_PIPELINE_SCRATCH);
    EXPECT_EQ(pipeline_resource_banks_for_slot(*program, 1).image, 0u);
    PipelineContract kernel{};
    const auto env = test_runtime_env();
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &kernel), 0);
    EXPECT_TRUE(is_valid_pipeline_contract(&kernel, SIMPLER_MODE_KERNEL));
    EXPECT_TRUE(has_serviceable_arena_topology(kernel));
    EXPECT_EQ(kernel.resource_count, hbg ? 4u : 6u);
    EXPECT_EQ(kernel.pipeline_depth, program->pipeline_depth);
    heap = find_pipeline_resource(kernel, PTO_PIPELINE_GM_HEAP);
    ASSERT_NE(heap, nullptr);
    EXPECT_EQ(heap->resource_class, hbg ? PTO_PIPELINE_POOLED_SCRATCH : PTO_PIPELINE_SCRATCH);
    EXPECT_EQ(pipeline_resource_banks_for_slot(kernel, 1).image, 0u);
}

TEST_F(NativeAdmissionTest, NativePrepareParksAndDestroysTheAttemptBeforeAnEarlyRetryAttachFailure) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20, 40 * kUnit);
    NativeRunDescriptor parked{};
    ASSERT_EQ(candidate.prepare(&parked), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).wait_owner, &parked);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_TRUE(runner.plan(1).holds_token);
    EXPECT_EQ(runner.plan(1).staging_snapshot, std::vector<WorkspaceManager::Run>{runner.direct_runs[0]});
    const auto allocations = control().allocations;
    NativeRunDescriptor retried{};
    EXPECT_EQ(candidate.prepare(&retried), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).wait_owner, &retried);
    EXPECT_EQ(control().allocations, allocations);
    control().attach_rc = -77;
    EXPECT_EQ(candidate.prepare(), -77);
    control().attach_rc = 0;
    EXPECT_TRUE(candidate.consume_release());
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.plan(1).wait_owner, nullptr);
    EXPECT_FALSE(runner.plan(1).holds_token);
    runner.retire(0);
}

TEST_F(NativeAdmissionTest, ParkedHbgPrepareKeepsInputOnlyForASavedGraph) {
    if (std::string_view(SIMPLER_PLATFORM_NAME) != "a2a3sim" ||
        std::string_view(SIMPLER_RUNTIME_NAME) != "host_build_graph") {
        GTEST_SKIP() << "the A2/A3 onboard HBG host path is exercised over CPU transport";
    }
    for (bool save_graph : {false, true}) {
        SCOPED_TRACE(save_graph);
        FencedCompletionRunner runner;
        runner.use_input_argument();
        ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
        launched(runner, 0);
        constexpr uint32_t input_bytes = 8 * kUnit;
        uint8_t output[4 * kUnit]{};
        Attempt candidate(runner, 1, 20, input_bytes);
        ChipTensor tensor;
        const uint32_t shape[] = {sizeof(output)};
        tensor.init_external(output, sizeof(output), shape, 1, DataType::UINT8, AddressSpace::HOST);
        tensor.tag = TensorArgType::OUTPUT_EXISTING;
        candidate.args.add_tensor(tensor);
        const int prior_callbacks = callbacks;
        const auto uploads_begin = control().uploads.size();
        // Leave room for input staging. Let the output fit only when the bind
        // should reach the callback and save the graph before parking.
        control().ceiling = control().bytes + RetainedTempBump::allocation_bytes(input_bytes) +
                            (save_graph ? RetainedTempBump::allocation_bytes(sizeof(output)) : 0);
        ASSERT_EQ(candidate.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_EQ(callbacks, prior_callbacks + (save_graph ? 1 : 0));
        EXPECT_EQ(runner.plan(1).plan_stamped, save_graph);
        const auto saved_output = runner.retained_temp_addr(1);
        const auto saved = runner.plan(1).run;
        EXPECT_EQ(runner.holds(saved), save_graph);
        EXPECT_TRUE(runner.holds(runner.direct_runs[0]));
        EXPECT_TRUE(candidate.empty());
        runner.retire(0);
        control().ceiling = std::numeric_limits<size_t>::max();
        ASSERT_EQ(candidate.prepare(), 0);
        EXPECT_EQ(callbacks, prior_callbacks + 1);
        EXPECT_EQ(candidate.workspace == saved, save_graph);
        EXPECT_TRUE(runner.holds(candidate.workspace));
        const auto &bound = bound_runtime(candidate).get_orch_args();
        ASSERT_EQ(bound.tensor_count(), 2);
        const auto input_uploads = std::count_if(
            control().uploads.begin() + static_cast<std::ptrdiff_t>(uploads_begin), control().uploads.end(),
            [&](const auto &item) {
                return item.second == candidate.bytes.data();
            }
        );
        EXPECT_EQ(input_uploads, 1);
        ASSERT_TRUE(bound_runtime(candidate).has_pending_outputs());
        auto *result = bound.tensor(1).data_as<uint8_t>();
        ASSERT_NE(result, nullptr);
        if (save_graph) {
            ASSERT_NE(saved_output, 0u);
            EXPECT_EQ(bound.tensor(1).buffer.addr, RetainedTempBump::align_up(saved_output));
        }
        ASSERT_EQ(simpler_launch_run(&runner, candidate.storage), 0);
        std::memset(result, 0x42, sizeof(output));
        ASSERT_EQ(simpler_wait_run_completion(&runner, candidate.storage), 0);
        EXPECT_EQ(output[0], 0x42);
        ASSERT_FALSE(control().async_downloads.empty());
        EXPECT_EQ(control().async_downloads.back().source, result);
        EXPECT_TRUE(control().async_downloads.back().complete);
        ASSERT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
        EXPECT_TRUE(std::all_of(std::begin(output), std::end(output), [](uint8_t value) {
            return value == 0x42;
        }));
        EXPECT_FALSE(runner.holds(candidate.workspace));
    }
}

TEST_F(NativeAdmissionTest, NativePrepareResumesAfterItsLaunchedConsumerRetires) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20);
    NativeRunDescriptor parked{};
    ASSERT_EQ(candidate.prepare(&parked), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).wait_owner, &parked);
    runner.retire(0);
    control().ceiling = std::numeric_limits<size_t>::max();
    ASSERT_EQ(candidate.prepare(), 0);
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_EQ(runner.plan(1).wait_owner, nullptr);
    ASSERT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, NativeAbortAndCloseReleaseParkedPlanAndGrowthPermission) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20);
    NativeRunDescriptor previous{}, current{};
    ASSERT_EQ(candidate.prepare(&previous), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    ASSERT_EQ(candidate.prepare(&current), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &previous), 0);
    EXPECT_EQ(runner.plan(1).wait_owner, &current);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, nullptr), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_TRUE(runner.plan(1).holds_token);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), 0);
    EXPECT_FALSE(runner.plan(1).holds_token);
    // Reuse the same descriptor values and carrier for another submission.
    NativeRunDescriptor successor{};
    ASSERT_EQ(candidate.prepare(&successor), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), 0);
    EXPECT_EQ(runner.plan(1).wait_owner, &successor);
    EXPECT_TRUE(runner.plan(1).holds_token);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &successor), 0);
    EXPECT_FALSE(runner.plan(1).holds_token);
    EXPECT_EQ(runner.reservations(), 0u);
    runner.retire(0);
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(runner.charged(), 0u);
}
TEST_F(NativeAdmissionTest, CloseOwnsAParkedAttemptBeforeItsCallback) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20);
    NativeRunDescriptor parked{};
    ASSERT_EQ(candidate.prepare(&parked), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).wait_owner, &parked);
    EXPECT_EQ(callbacks, 0);
    runner.retire(0);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.get_prepare_plan(1), nullptr);
    EXPECT_EQ(runner.charged(), 0u);
    EXPECT_FALSE(runner.plan(1).holds_token);
    EXPECT_EQ(runner.plan(1).wait_owner, nullptr);
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, AWaitingPlanCannotReleaseBorrowsWhileItsSlotStillOwnsExecution) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    control().ceiling = control().bytes;
    Attempt candidate(runner, 1, 20);
    NativeRunDescriptor current{};
    ASSERT_EQ(candidate.prepare(&current), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    control().ceiling = std::numeric_limits<size_t>::max();
    void *caller = runner.allocate_caller_buffer(64);
    ASSERT_NE(caller, nullptr);
    CallerDeviceBuffers::Span span{reinterpret_cast<uint64_t>(caller), 64};
    ASSERT_TRUE(runner.borrow_caller_buffers(20, &span, 1));
    // A live owner prevents cancellation even with a different descriptor.
    // The abort guard and caller allocation table are the production implementations.
    int owner = 0;
    NativeRunIdentity identity{21, 21, 1};
    LaunchPermit permit;
    ASSERT_TRUE(runner.try_reserve_native_run(&owner, 1, candidate.descriptor.arena_bank, true));
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_TRUE(runner.try_acquire_native_run(&owner, identity, &permit));
    const auto charged = runner.charged();
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(runner.charged(), charged);
    EXPECT_NE(simpler_abort_run_plan_ctx(&runner, 1, &current), 0);
    EXPECT_NE(runner.free_caller_buffer(caller), 0);
    EXPECT_TRUE(runner.plan(1).holds_token);
    runner.release_native_run_reservation(&owner);
    EXPECT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), PTO_RUNTIME_ERR_INVALID_STATE);
    runner.release_native_run(&owner);
    ASSERT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &current), 0);
    runner.release_caller_buffers(20, false);
    EXPECT_EQ(runner.free_caller_buffer(caller), 0);
    runner.retire(0);
}

namespace {
void check_finalize_prefix_allocation_failure(bool launched, bool detail_entry) {
    Runner runner;
    Attempt run(runner, 0, 8100);
    const std::string prefix(160, 'p');
    std::memcpy(run.config.output_prefix, prefix.c_str(), prefix.size() + 1);
    volatile int32_t accepted = -9;
    run.descriptor.accepted_state = &accepted;
    run.descriptor.accepted_value = 7;
    ASSERT_EQ(run.prepare(), 0);
    if (launched) ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    const auto phase = state->phase.load();
    const int completion = state->completion_rc;
    const auto *prepared_owner = state->prepared_execution.get();
    const auto *active_owner = state->active_execution.get();
    const int32_t acceptance = accepted;
    const auto payload = run.bytes;
    const auto charged = runner.charged();
    const auto reservations = runner.reservations();
    const int launches = runner.launch_calls;
    const int drains = runner.drain_calls;
    const auto allocated = control().bytes;
    std::vector<unsigned char> carrier(get_runtime_size());
    std::memcpy(carrier.data(), run.storage, carrier.size());

    const auto finalize = [&] {
        char detail[96]{};
        return detail_entry ? simpler_finalize_run_with_detail(&runner, run.storage, detail, sizeof(detail)) :
                              simpler_finalize_run(&runner, run.storage);
    };
    refused_host_allocation_bytes = refused_host_allocation_count = 0;
    refuse_next_host_allocation = true;
    bool escaped = false;
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        rc = finalize();
    } catch (const std::bad_alloc &) {
        escaped = true;
    }
    const bool fault_unconsumed = std::exchange(refuse_next_host_allocation, false);
    std::printf(
        "FINALIZE_PREFIX backend=onboard launched=%d detail_entry=%d consumed=%zu escaped=%d rc=%d bytes=%zu\n",
        launched, detail_entry, refused_host_allocation_count, escaped, rc, refused_host_allocation_bytes
    );
    EXPECT_FALSE(fault_unconsumed);
    EXPECT_EQ(refused_host_allocation_count, 1u);
    EXPECT_GE(refused_host_allocation_bytes, prefix.size() + 1);
    EXPECT_FALSE(escaped);
    EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
    ASSERT_EQ(state->magic, NativeRunContext<DeviceRunnerBase>::kMagic);
    EXPECT_EQ(std::memcmp(carrier.data(), run.storage, carrier.size()), 0);
    EXPECT_EQ(state->phase.load(), phase);
    EXPECT_EQ(state->completion_rc, completion);
    EXPECT_EQ(state->prepared_execution.get(), prepared_owner);
    EXPECT_EQ(state->active_execution.get(), active_owner);
    EXPECT_EQ(accepted, acceptance);
    EXPECT_EQ(run.bytes, payload);
    EXPECT_EQ(runner.charged(), charged);
    EXPECT_EQ(runner.reservations(), reservations);
    EXPECT_EQ(runner.launch_calls, launches);
    EXPECT_EQ(runner.drain_calls, drains);
    EXPECT_EQ(control().bytes, allocated);

    ASSERT_EQ(finalize(), 0);
    EXPECT_TRUE(run.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_FALSE(runner.holds(run.workspace));
    EXPECT_EQ(runner.drain_calls, drains + (launched ? 1 : 0));
    EXPECT_EQ(run.bytes, payload);
    Attempt successor(runner, 0, 8101);
    EXPECT_EQ(simpler_run(&runner, successor.storage, 1, &successor.args, &successor.config, &successor.descriptor), 0);
    EXPECT_TRUE(successor.empty());
    EXPECT_EQ(runner.reservations(), 0u);
}
}  // namespace

TEST_F(NativeAdmissionTest, FinalizePrefixAllocationFailureKeepsPreparedOwnerRetryable) {
    for (bool detail_entry : {false, true}) {
        SCOPED_TRACE(detail_entry);
        check_finalize_prefix_allocation_failure(false, detail_entry);
    }
}

TEST_F(NativeAdmissionTest, FinalizePrefixAllocationFailureKeepsLaunchedOwnerRetryable) {
    for (bool detail_entry : {false, true}) {
        SCOPED_TRACE(detail_entry);
        check_finalize_prefix_allocation_failure(true, detail_entry);
    }
}

}  // namespace native_admission_test

namespace native_admission_test {
class FrameworkCompletionRunner : public FencedCompletionRunner {
public:
    void qualify_registration_transport() {
        aicpu_runtime_registered_ = true;
        aicpu_initialized_ = true;
        control().allow_registration = true;
    }
};

TEST_F(NativeAdmissionTest, KernelOperatorRequiresEagerStopOnFailureWithoutChangingTheCaller) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    int caller;
    EXPECT_EQ(simpler_validate_kernel_operator(&runner, &caller), 0);
    control().recording_stream = &caller;
    EXPECT_EQ(simpler_validate_kernel_operator(&runner, &caller), PTO_RUNTIME_ERR_UNSUPPORTED);
    control().recording_stream = nullptr;
    control().failure_mode_rc = -37;
    EXPECT_EQ(simpler_validate_kernel_operator(&runner, &caller), -37);
    control().failure_mode_rc = 0;
    control().failure_mode = 0;
    EXPECT_EQ(simpler_validate_kernel_operator(&runner, &caller), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(control().failure_mode, 0u);

    Attempt attempt(runner, 0, 10104);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(attempt.prepare(), 0);
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    control().failure_mode = 1;
    EXPECT_EQ(simpler_transfer_completed_kernel_run(&runner, attempt.storage), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(attempt.empty());
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, ExplicitKernelWaitReportsCoreOnlyErrorAfterSuccessfulEvents) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10105);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    auto core = state->active_execution->prepared->streams.aicore;
    ASSERT_NE(core, &caller);
    ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    control().observed_streams.clear();
    control().stream_sync_hook = [core] {
        control().stream_sync_rc = control().observed_streams.back() == core ? -735 : 0;
    };
    EXPECT_EQ(simpler_wait_run(&runner, attempt.storage), -735);
    control().stream_sync_hook = {};
    control().stream_sync_rc = 0;
    EXPECT_EQ(control().observed_streams, (std::vector<void *>{&caller, core}));
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -735);
    EXPECT_TRUE(attempt.empty());
}

TEST_F(NativeAdmissionTest, FrameworkTransferReleasesTheCarrierWithoutAnyDeferredStreamSync) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10100);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.descriptor.framework_operator = 1;
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    ASSERT_TRUE(state->execution_retired);
    ASSERT_FALSE(state->result_observed);
    control().observed_streams.clear();
    control().stream_sync_rc = -901;
    ASSERT_EQ(simpler_transfer_completed_kernel_run(&runner, attempt.storage), 0);
    EXPECT_TRUE(attempt.empty());
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_FALSE(runner.native_runs_outstanding());
    EXPECT_TRUE(runner.fresh_callable_addition_allowed());
    EXPECT_EQ(simpler_unregister_callable(&runner, 1), 0);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(control().observed_streams.empty());
    control().stream_sync_rc = 0;
}

TEST_F(NativeAdmissionTest, FrameworkCleanupRetriesPhysicalRetirementWithoutTakingAStreamVerdict) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    for (bool retired : {true, false}) {
        SCOPED_TRACE(retired);
        Attempt attempt(runner, 0, retired ? 10108 : 10109);
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
        attempt.descriptor.framework_operator = 1;
        ASSERT_EQ(attempt.prepare(), 0);
        int caller;
        ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
        if (retired) {
            ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        } else {
            runner.progress_exception = FencedCompletionRunner::ProgressException::Other;
            ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_ERROR);
        }
        control().observed_streams.clear();
        control().stream_sync_rc = -901;
        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        control().stream_sync_rc = 0;
        EXPECT_TRUE(control().observed_streams.empty());
        ASSERT_TRUE(attempt.empty());
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(runner.reservations(), 0u);
    }
}

TEST_F(NativeAdmissionTest, FailedFrameworkExitOnlyDrainsTheUnfencedCallerAndKeepsTheLaunchError) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10110);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.descriptor.framework_operator = 1;
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;
    runner.caller_exit_error = -903;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), -903);
    control().observed_streams.clear();
    control().stream_sync_rc = -904;
    EXPECT_NE(simpler_finalize_run(&runner, attempt.storage), 0);
    control().stream_sync_rc = 0;
    ASSERT_FALSE(attempt.empty());
    EXPECT_EQ(control().observed_streams, (std::vector<void *>{&caller}));
    control().observed_streams.clear();
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -903);
    EXPECT_EQ(control().observed_streams, (std::vector<void *>{&caller}));
    EXPECT_TRUE(attempt.empty());
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, UnfencedFrameworkLaunchDrainsEachStreamOnlyOnce) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10111);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.descriptor.framework_operator = 1;
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;
    runner.aicpu_submission_error = -905;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), -905);
    control().observed_streams.clear();
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -905);
    EXPECT_EQ(control().observed_streams.size(), 2u);
    EXPECT_EQ(std::count(control().observed_streams.begin(), control().observed_streams.end(), &caller), 1);
    EXPECT_TRUE(attempt.empty());
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, AllThreeFreshCallableEntriesAfterTransferUseOnlyTheirControlStream) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    runner.qualify_registration_transport();
    std::ifstream input(NATIVE_OBSERVATION_ORCH_PATH, std::ios::binary);
    const std::vector<uint8_t> binary{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    ASSERT_FALSE(binary.empty());
    const ArgDirection signature[] = {ArgDirection::IN};
    const auto original = make_chip_callable(
        signature, 1, "framework_observation_orch", binary.data(), binary.size(), nullptr, nullptr, 0, ""
    );
    const auto image = make_chip_callable(
        signature, 1, "framework_observation_orch_b", binary.data(), binary.size(), nullptr, nullptr, 0, ""
    );
    ASSERT_EQ(simpler_unregister_callable(&runner, 1), 0);
    ASSERT_EQ(simpler_kernel_mode_prepare_callable(&runner, 1, original.data(), original.size()), 0);
    const auto original_hash = runner.callable_hash(1);
    const size_t initial_registrations = control().registered_ids.size();
    Attempt attempt(runner, 0, 10103);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.descriptor.framework_operator = 1;
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(simpler_transfer_completed_kernel_run(&runner, attempt.storage), 0);
    control().observed_streams.clear();
    EXPECT_EQ(simpler_register_callable(&runner, 2, image.data()), 0);
    EXPECT_TRUE(runner.has_callable(2));
    EXPECT_EQ(simpler_kernel_mode_prepare_callable(&runner, 3, image.data(), image.size()), 0);
    EXPECT_TRUE(runner.has_callable(3));
    int32_t auto_id = -1;
    EXPECT_EQ(simpler_register_callable_v2(&runner, image.data(), image.size(), &auto_id), 0);
    EXPECT_GE(auto_id, 0);
    EXPECT_TRUE(runner.has_callable(auto_id));
    EXPECT_FALSE(runner.native_runs_outstanding());
    for (void *stream : control().observed_streams)
        EXPECT_EQ(stream, runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu));
    EXPECT_EQ(control().registered_ids.size() - initial_registrations, primary_entry_points() == nullptr ? 3u : 0u);
    EXPECT_EQ(runner.callable_hash(1), original_hash);
    EXPECT_NE(simpler_register_callable(&runner, 1, image.data()), 0);
    EXPECT_EQ(simpler_unregister_callable(&runner, 1), 0);
}

TEST_F(NativeAdmissionTest, FrameworkTransferRefusesBeforePhysicalProofAndPreservesTheOriginalOwner) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10101);
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.descriptor.framework_operator = 1;
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_NE(simpler_transfer_completed_kernel_run(&runner, attempt.storage), 0);
    EXPECT_FALSE(attempt.empty());
    EXPECT_TRUE(runner.native_runs_outstanding());
    EXPECT_FALSE(runner.fresh_callable_addition_allowed());
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, KernelOperatorRefusesHostInputBeforePreparation) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10102);
    attempt.descriptor.framework_operator = 1;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_TRUE(attempt.empty());
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, KernelOperatorRefusesDiagnosticsWithoutAllocatingAnOutputPath) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 10107);
    attempt.descriptor.framework_operator = 1;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    attempt.config.enable_scope_stats = 1;
    std::memset(attempt.config.output_prefix, 'p', sizeof(attempt.config.output_prefix) - 1);
    int rc = 0;
    bool escaped = false;
    refuse_next_host_allocation = true;
    try {
        rc = attempt.prepare();
    } catch (const std::bad_alloc &) {
        escaped = true;
    }
    const bool nothing_allocated = std::exchange(refuse_next_host_allocation, false);
    EXPECT_TRUE(nothing_allocated);
    EXPECT_FALSE(escaped);
    EXPECT_EQ(rc, PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_TRUE(attempt.empty());
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, KernelOperatorRechecksStreamPolicyBeforePublishingAnyDeviceWork) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    int caller;
    ASSERT_EQ(simpler_validate_kernel_operator(&runner, &caller), 0);
    Attempt attempt(runner, 0, 10106);
    attempt.descriptor.framework_operator = 1;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(attempt.prepare(), 0);
    control().recording_stream = &caller;
    EXPECT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), PTO_RUNTIME_ERR_UNSUPPORTED);
    control().recording_stream = nullptr;
    control().failure_mode = 0;
    EXPECT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(simpler_launch_run(&runner, attempt.storage), PTO_RUNTIME_ERR_UNSUPPORTED);
    control().failure_mode_rc = -37;
    EXPECT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), -37);
    EXPECT_EQ(runner.launch_calls, 0);
    control().failure_mode_rc = 0;
    control().failure_mode = 1;
    control().recording_stream = &caller;
    EXPECT_EQ(simpler_launch_run(&runner, attempt.storage), PTO_RUNTIME_ERR_UNSUPPORTED);
    control().recording_stream = nullptr;
    ASSERT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
    ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(simpler_transfer_completed_kernel_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, RetentionProbeRefusesFrameworkOperatorInEitherPositionWithoutChangingOwnership) {
    for (bool operator_first : {false, true}) {
        SCOPED_TRACE(operator_first);
        FrameworkCompletionRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt first(runner, 0, 10108);
        Attempt second(runner, 1, 10109);
        for (auto *attempt : {&first, &second}) {
            attempt->args.tensor(0).address_space = AddressSpace::DEVICE;
            attempt->args.tensor(0).transfer = TensorTransfer::NONE;
        }
        first.descriptor.framework_operator = operator_first;
        second.descriptor.framework_operator = !operator_first;
        int caller;
        ASSERT_EQ(first.prepare(), 0);
        ASSERT_EQ(simpler_launch_run_on_stream(&runner, first.storage, &caller, nullptr), 0);
        ASSERT_EQ(second.prepare(), 0);
        const auto launches = runner.launch_calls;
        control().observed_streams.clear();
        RunRetentionProbeConfig config{};
        RunRetentionProbeReport report{};
        int64_t gate[17]{1};
        config.launch_successor = 1;
        config.successor_gate_addr = reinterpret_cast<uint64_t>(gate);
        EXPECT_EQ(
            simpler_probe_run_retention(&runner, first.storage, second.storage, &config, &report),
            PTO_RUNTIME_ERR_UNSUPPORTED
        );
        EXPECT_EQ(runner.launch_calls, launches);
        EXPECT_TRUE(control().observed_streams.empty());
        ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
        ASSERT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        if (operator_first) ASSERT_EQ(simpler_transfer_completed_kernel_run(&runner, first.storage), 0);
        else ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
        EXPECT_FALSE(runner.native_runs_outstanding());
    }
}

TEST_F(NativeAdmissionTest, RepeatedFrameworkTransfersLeaveOnlyTheLiveRunOwner) {
    FrameworkCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    control().observed_streams.clear();
    for (uint64_t epoch = 10110; epoch != 10114; ++epoch) {
        Attempt attempt(runner, 0, epoch);
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
        attempt.descriptor.framework_operator = 1;
        ASSERT_EQ(attempt.prepare(), 0);
        int caller;
        ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
        ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        ASSERT_EQ(simpler_transfer_completed_kernel_run(&runner, attempt.storage), 0);
        EXPECT_TRUE(runner.fresh_callable_addition_allowed());
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_TRUE(control().observed_streams.empty());
    }
    Attempt live(runner, 1, 10120);
    live.args.tensor(0).address_space = AddressSpace::DEVICE;
    live.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(live.prepare(), 0);
    EXPECT_TRUE(runner.native_runs_outstanding());
    EXPECT_FALSE(runner.fresh_callable_addition_allowed());
    ASSERT_EQ(simpler_finalize_run(&runner, live.storage), 0);
    EXPECT_TRUE(runner.fresh_callable_addition_allowed());
    EXPECT_TRUE(control().observed_streams.empty());
    EXPECT_FALSE(runner.native_runs_outstanding());
}

TEST_F(NativeAdmissionTest, ColdResultCopyFailureRetainsAllocationForInitializationRetry) {
    Runner runner;
    control().copy_rc = -73;
    EXPECT_EQ(runner.prepare_result(), -73);
    auto &owner = runner;
    void *allocation = owner.result_region().device_ptr;
    EXPECT_NE(allocation, nullptr);
    EXPECT_FALSE(owner.result_region().initialized);
    const auto allocations = control().allocations;
    control().copy_rc = 0;
    ASSERT_EQ(runner.prepare_result(), 0);
    EXPECT_EQ(owner.result_region().device_ptr, allocation);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_TRUE(owner.result_region().initialized);
    auto *storage = static_cast<NativeInvocationResultStorage *>(owner.result_region().device_ptr);
    EXPECT_EQ(storage->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
    EXPECT_EQ(storage->evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::None);
    EXPECT_EQ(runner.close_result(), 0);
}

TEST_F(NativeAdmissionTest, ResultReadKeepsTheTransferErrorAndDoesNotRetryOnSlotReuse) {
    Runner runner;
    KernelArgsHelper first;
    KernelArgsHelper next;
    const NativeRunIdentity identity{1, 1, 0};
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, first, {}), 0);
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, next, {}), 0);
    const auto reads = control().d2h_calls;
    EXPECT_EQ(runner.read_device_run_result(nullptr), 0);
    EXPECT_EQ(runner.device_run_result_read_status(nullptr), RunRecordRead::NotAttempted);
    control().copy_rc = -743;
    EXPECT_EQ(runner.read_device_run_result(first.run_result), -743);
    control().copy_rc = 0;
    EXPECT_EQ(runner.read_device_run_result(next.run_result), 0);
    EXPECT_EQ(runner.device_run_result_read_status(next.run_result), RunRecordRead::Ok);
    EXPECT_EQ(runner.device_run_terminal(next.run_result).state, DeviceRunTerminalState::Undecided);
    EXPECT_EQ(runner.read_device_run_result(first.run_result), -743);
    EXPECT_EQ(runner.device_run_result_read_status(first.run_result), RunRecordRead::Failed);
    EXPECT_EQ(runner.device_run_terminal(first.run_result).state, DeviceRunTerminalState::Undecided);
    EXPECT_EQ(control().d2h_calls, reads + 2);
    EXPECT_EQ(runner.release_device_run_result(first.run_result, true), 0);
    EXPECT_EQ(runner.release_device_run_result(next.run_result, true), 0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ResultReuseKeepsPriorSuccessWithoutTreatingItAsANewDiagnostic) {
    FencedCompletionRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 10028);
    ASSERT_EQ(first.prepare(), 0);
    void *address = runner.result_region().device_ptr;
    ASSERT_NE(address, nullptr);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(simpler_wait_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    ASSERT_FALSE(control().observed_streams.empty());
    auto &record = static_cast<NativeInvocationResultStorage *>(address)->result;
    ASSERT_EQ(record.verdict, static_cast<uint32_t>(DeviceRunVerdict::Ok));

    Attempt next(runner, 0, 10028);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(runner.result_region().device_ptr, address);
    EXPECT_EQ(record.verdict, static_cast<uint32_t>(DeviceRunVerdict::Ok));
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(next.storage);
    const auto &result = state->prepared_execution->kernel_args.run_result;
    ASSERT_EQ(runner.read_device_run_result(result, true), 0);
    ASSERT_EQ(runner.read_device_run_result(result), 0);
    EXPECT_EQ(runner.device_run_terminal(result).state, DeviceRunTerminalState::Undecided);

    record.completion_code = -741;
    record.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
    record.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
    ASSERT_EQ(runner.read_device_run_result(result, true), 0);
    EXPECT_EQ(runner.device_run_terminal(result).code, -741);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);

    Attempt after_failure(runner, 0, 10029);
    ASSERT_EQ(after_failure.prepare(), 0);
    EXPECT_EQ(runner.result_region().device_ptr, address);
    EXPECT_EQ(record.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
}

TEST_F(NativeAdmissionTest, MissingDeviceEntryCannotTurnAnObservedStreamErrorIntoSuccess) {
    FencedCompletionRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 10101);
    ASSERT_EQ(first.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    Attempt next(runner, 0, 10102);
    ASSERT_EQ(next.prepare(), 0);
    auto *current = static_cast<NativeRunContext<DeviceRunnerBase> *>(next.storage);
    auto record = current->prepared_execution->kernel_args.run_result;
    auto *address = static_cast<NativeInvocationResultStorage *>(record->lease.device_ptr());
    ASSERT_EQ(address->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::Ok));
    runner.enter_device = false;
    ASSERT_EQ(simpler_launch_run(&runner, next.storage), 0);
    ASSERT_EQ(simpler_poll_run(&runner, next.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    control().stream_sync_rc = 507018;
    EXPECT_EQ(simpler_wait_run(&runner, next.storage), 507018);
    EXPECT_EQ(runner.device_run_terminal(record).state, DeviceRunTerminalState::Undecided);
    EXPECT_EQ(simpler_finalize_run(&runner, next.storage), 507018);
    control().stream_sync_rc = 0;
    EXPECT_EQ(runner.device_run_terminal(record).state, DeviceRunTerminalState::Undecided);

    // A later successful SDK response does not reopen an aborted Program.
    EXPECT_FALSE(runner.can_accept_run());
    Attempt retry(runner, 0, 10103);
    EXPECT_NE(retry.prepare(), 0);
    EXPECT_TRUE(retry.empty());
}

TEST_F(NativeAdmissionTest, AbandonedPreparationCannotPassItsPredecessorsSuccessToAnotherCall) {
    FencedCompletionRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 10104);
    ASSERT_EQ(first.prepare(), 0);
    auto *storage = static_cast<NativeInvocationResultStorage *>(runner.result_region().device_ptr);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    Attempt abandoned(runner, 0, 10105);
    ASSERT_EQ(abandoned.prepare(), 0);
    ASSERT_EQ(runner.result_region().device_ptr, storage);
    ASSERT_EQ(storage->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::Ok));
    ASSERT_EQ(simpler_finalize_run(&runner, abandoned.storage), 0);

    Attempt retry(runner, 0, 10106);
    ASSERT_EQ(retry.prepare(), 0);
    EXPECT_EQ(runner.result_region().device_ptr, storage);
    EXPECT_EQ(storage->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
}

TEST_F(NativeAdmissionTest, NonEventProgramResultReuseKeepsSynchronousSuccessReadable) {
    class StreamCompletionRunner : public FencedCompletionRunner {
    public:
        bool uses_program_event_completion() const override { return false; }
    } runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 10107);
    ASSERT_EQ(first.prepare(), 0);
    void *address = runner.result_region().device_ptr;
    ASSERT_NE(address, nullptr);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    Attempt next(runner, 0, 10108);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(runner.result_region().device_ptr, address);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(next.storage);
    const auto result = state->prepared_execution->kernel_args.run_result;
    EXPECT_EQ(
        static_cast<NativeInvocationResultStorage *>(address)->result.verdict,
        static_cast<uint32_t>(DeviceRunVerdict::None)
    );
    ASSERT_EQ(simpler_launch_run(&runner, next.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, next.storage), 0);
    ASSERT_EQ(runner.read_device_run_result(result), 0);
    EXPECT_EQ(runner.device_run_terminal(result).state, DeviceRunTerminalState::Succeeded);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
}

TEST_F(NativeAdmissionTest, KernelDiagnosticResultReuseKeepsItsInitializationAndCurrentSuccess) {
    FencedCompletionRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    diagnostic_path = "kernel-result-reuse";
    ASSERT_TRUE(std::filesystem::create_directory(diagnostic_path));
    const auto configure = [&](Attempt &attempt) {
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
        attempt.config.enable_pmu = 1;
        std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());
    };
    int caller;
    Attempt first(runner, 0, 10109);
    configure(first);
    ASSERT_EQ(first.prepare(), 0);
    void *address = runner.result_region().device_ptr;
    ASSERT_NE(address, nullptr);
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, first.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    Attempt next(runner, 0, 10110);
    configure(next);
    ASSERT_EQ(next.prepare(), 0);
    ASSERT_EQ(runner.result_region().device_ptr, address);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(next.storage);
    const auto result = state->prepared_execution->kernel_args.run_result;
    EXPECT_EQ(
        static_cast<NativeInvocationResultStorage *>(address)->result.verdict,
        static_cast<uint32_t>(DeviceRunVerdict::None)
    );
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, next.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_wait_run(&runner, next.storage), 0);
    ASSERT_EQ(runner.read_device_run_result(result), 0);
    EXPECT_EQ(runner.device_run_terminal(result).state, DeviceRunTerminalState::Succeeded);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
}

TEST_F(NativeAdmissionTest, ResultReuseInvalidatesPriorSuccessWithAndWithoutDiagnostics) {
    for (bool diagnostic : {false, true}) {
        Runner runner;
        const NativeRunIdentity identity{1, 1, 0};
        KernelArgsHelper prior, next;
        ASSERT_EQ(runner.ensure_device_run_result_region(identity, prior, {}), 0);
        auto *address = reinterpret_cast<NativeInvocationResultStorage *>(prior.args.run_result_data_base);
        address->result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
        ASSERT_EQ(runner.release_device_run_result(prior.run_result, true), 0);
        DfxRunConfig dfx;
        dfx.scope_stats_enabled = diagnostic;
        ASSERT_EQ(runner.ensure_device_run_result_region(identity, next, dfx), 0);
        ASSERT_EQ(next.run_result->lease.device_ptr(), address);
        EXPECT_EQ(address->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        address->result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
        ASSERT_EQ(runner.read_device_run_result(next.run_result), 0);
        EXPECT_EQ(runner.device_run_terminal(next.run_result).state, DeviceRunTerminalState::Succeeded);
        ASSERT_EQ(runner.release_device_run_result(next.run_result, true), 0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, ResultReuseInvalidatesErrorsAndFailedReads) {
    for (int read_rc : {0, -743}) {
        Runner runner;
        const NativeRunIdentity identity{1, 1, 0};
        KernelArgsHelper prior, next;
        ASSERT_EQ(runner.ensure_device_run_result_region(identity, prior, {}), 0);
        auto *address = reinterpret_cast<NativeInvocationResultStorage *>(prior.args.run_result_data_base);
        address->result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
        address->result.completion_code = -741;
        address->result.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
        control().copy_rc = read_rc;
        ASSERT_EQ(runner.read_device_run_result(prior.run_result), read_rc);
        control().copy_rc = 0;
        ASSERT_EQ(runner.release_device_run_result(prior.run_result, true), 0);
        ASSERT_EQ(runner.ensure_device_run_result_region(identity, next, {}), 0);
        ASSERT_EQ(next.run_result->lease.device_ptr(), address);
        EXPECT_EQ(address->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        ASSERT_EQ(runner.read_device_run_result(next.run_result, true), 0);
        EXPECT_EQ(runner.device_run_terminal(next.run_result).state, DeviceRunTerminalState::Undecided);
        EXPECT_EQ(runner.release_device_run_result(next.run_result, true), 0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, ReusedResultIsUndecidedBeforeDeviceEntryEvenWithIdenticalLaunchMetadata) {
    Runner runner;
    const NativeRunIdentity identity{1, 1, 0};
    KernelArgsHelper prior, current;
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, prior, {}), 0);
    const auto address = prior.args.run_result_data_base;
    auto &old = reinterpret_cast<NativeInvocationResultStorage *>(address)->result;
    old.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
    old.completion_code = -741;
    old.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
    ASSERT_EQ(runner.release_device_run_result(prior.run_result, true), 0);

    ASSERT_EQ(runner.ensure_device_run_result_region(identity, current, {}), 0);
    ASSERT_EQ(current.args.run_result_data_base, address);
    const auto bytes = control().d2h_bytes;
    ASSERT_EQ(runner.read_device_run_result(current.run_result, true), 0);
    EXPECT_EQ(control().d2h_bytes, bytes + sizeof(old.verdict));
    EXPECT_EQ(runner.device_run_result_read_status(current.run_result), RunRecordRead::NotAttempted);
    ASSERT_EQ(runner.read_device_run_result(current.run_result), 0);
    EXPECT_EQ(runner.device_run_terminal(current.run_result).state, DeviceRunTerminalState::Undecided);
    ASSERT_EQ(runner.release_device_run_result(current.run_result, true), 0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, FailedVerdictResetDoesNotExposeOldResultAndCanRetry) {
    Runner runner;
    const NativeRunIdentity identity{1, 1, 0};
    KernelArgsHelper prior, next;
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, prior, {}), 0);
    auto *storage = reinterpret_cast<NativeInvocationResultStorage *>(prior.args.run_result_data_base);
    storage->result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    ASSERT_EQ(runner.release_device_run_result(prior.run_result, true), 0);

    control().copy_error_bytes = sizeof(storage->result.verdict);
    control().copy_rc = -73;
    EXPECT_EQ(runner.ensure_device_run_result_region(identity, next, {}), -73);
    control().copy_rc = 0;
    EXPECT_EQ(next.args.run_result_data_base, 0u);
    ASSERT_TRUE(next.run_result);
    EXPECT_EQ(next.run_result->lease.device_ptr(), storage);
    EXPECT_EQ(runner.read_device_run_result(next.run_result), 0);
    EXPECT_EQ(runner.device_run_result_read_status(next.run_result), RunRecordRead::NotAttempted);
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, next, {}), 0);
    EXPECT_EQ(next.args.run_result_data_base, prior.args.run_result_data_base);
    EXPECT_EQ(storage->result.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
    ASSERT_EQ(runner.release_device_run_result(next.run_result, true), 0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, RetainedResultCannotAttributeAnEarlierPrefixToALaterReplay) {
    Runner runner;
    ASSERT_EQ(runner.prepare_result(), 0);
    const auto retained = runner.take_result(0);
    auto *storage = static_cast<NativeInvocationResultStorage *>(retained->lease.device_ptr());
    storage->result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
    storage->result.completion_code = -741;
    storage->result.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
    storage->evidence.begin_after_exit();
    storage->evidence.complete({DeviceRunVerdict::Error, -741, DeviceRunCodeSource::Header}, nullptr, 0, true);

    // The next replay failed before entry. Only the recording's history is attributable.
    EXPECT_EQ(runner.read_device_run_result(retained, true), 0);
    EXPECT_EQ(runner.read_device_run_result(retained), 0);
    EXPECT_EQ(runner.device_run_result_read_status(retained), RunRecordRead::NotAttempted);
    EXPECT_EQ(control().d2h_calls, 0u);
    ASSERT_EQ(runner.release_device_run_result(retained, true), 0);
    EXPECT_EQ(control().d2h_calls, 1u);
    EXPECT_EQ(runner.last_observed_result_region().observed_evidence.terminal.code, -741);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, IndependentExecutionsWithIdenticalLaunchMetadataKeepSeparateResults) {
    Runner runner;
    const NativeRunIdentity identity{1, 1, 0};
    KernelArgsHelper first;
    KernelArgsHelper second;
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, first, {}), 0);
    ASSERT_EQ(runner.ensure_device_run_result_region(identity, second, {}), 0);
    ASSERT_NE(first.args.run_result_data_base, 0u);
    ASSERT_NE(second.args.run_result_data_base, 0u);
    ASSERT_NE(first.args.run_result_data_base, second.args.run_result_data_base);
    EXPECT_EQ(runner.outstanding_result_count(), 2u);

    auto &failure = reinterpret_cast<NativeInvocationResultStorage *>(first.args.run_result_data_base)->result;
    failure.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
    failure.completion_code = -741;
    failure.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
    auto &success = reinterpret_cast<NativeInvocationResultStorage *>(second.args.run_result_data_base)->result;
    success.verdict = static_cast<uint32_t>(DeviceRunVerdict::Ok);
    KernelArgsHelper observed(std::move(first));
    observed.release_run_view();
    EXPECT_FALSE(first.run_result);
    ASSERT_EQ(runner.read_device_run_result(second.run_result), 0);
    EXPECT_EQ(runner.device_run_terminal(second.run_result).state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(runner.device_run_result_read_status(observed.run_result), RunRecordRead::NotAttempted);
    ASSERT_EQ(runner.release_device_run_result(second.run_result, true), 0);
    EXPECT_EQ(runner.outstanding_result_count(), 1u);
    ASSERT_EQ(runner.read_device_run_result(observed.run_result), 0);
    EXPECT_EQ(runner.device_run_terminal(observed.run_result).code, -741);
    EXPECT_EQ(runner.release_device_run_result(observed.run_result, true), 0);
    EXPECT_EQ(runner.outstanding_result_count(), 0u);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, LiveFailureReadRetriesAnInconclusiveObservationAndPublishesToHostApi) {
    FencedCompletionRunner runner;
    Attempt attempt(runner, 0, 10018);
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto &args = state->prepared_execution->kernel_args;
    ASSERT_NE(args.args.run_result_data_base, 0u);
    auto &record = reinterpret_cast<NativeInvocationResultStorage *>(args.args.run_result_data_base)->result;
    record.verdict = static_cast<uint32_t>(DeviceRunVerdict::None);
    record.completion_code = -742;
    record.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
    record.payload_bytes = 1;
    record.payload[0] = 0x37;
    size_t bytes = 0;
    ASSERT_EQ(runner.read_device_run_result(args.run_result), 0);
    EXPECT_EQ(runner.device_run_terminal(args.run_result).state, DeviceRunTerminalState::Undecided);
    EXPECT_EQ(state->host_api.run_result(&bytes), nullptr);
    EXPECT_EQ(bytes, 0u);

    control().copy_rc = -75;
    EXPECT_EQ(runner.read_device_run_result(args.run_result, true), -75);
    control().copy_rc = 0;
    EXPECT_EQ(state->host_api.run_result(&bytes), nullptr);
    record.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
    const auto transferred = control().d2h_bytes;
    ASSERT_EQ(runner.read_device_run_result(args.run_result, true), 0);
    EXPECT_EQ(control().d2h_bytes, transferred + sizeof(record.verdict) + sizeof(record));
    EXPECT_EQ(runner.device_run_terminal(args.run_result).code, -742);
    const auto *payload = static_cast<const uint8_t *>(state->host_api.run_result(&bytes));
    ASSERT_NE(payload, nullptr);
    ASSERT_EQ(bytes, 1u);
    EXPECT_EQ(payload[0], 0x37);
    const auto reads = control().d2h_calls;
    EXPECT_EQ(runner.read_device_run_result(args.run_result, true), 0);
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, ProgramLatchesDeviceFaultDuringEitherLiveResultTransfer) {
    for (const size_t bytes : {sizeof(uint32_t), sizeof(DeviceRunResultRegion)}) {
        SCOPED_TRACE(bytes);
        Runner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        KernelArgsHelper args;
        ASSERT_EQ(runner.ensure_device_run_result_region({1, 1, 0}, args, {}), 0);
        auto *record = reinterpret_cast<DeviceRunResultRegion *>(args.args.run_result_data_base);
        record->verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
        record->completion_code = -742;
        record->code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);

        control().copy_error_bytes = bytes;
        control().copy_rc = 507018;
        EXPECT_EQ(runner.read_device_run_result(args.run_result, /*failure_only=*/true), 507018);
        control().copy_rc = 0;
        EXPECT_EQ(runner.program_fatal_code(), 507018);
        EXPECT_FALSE(runner.accepts_new_run());
        EXPECT_EQ(runner.device_run_result_read_status(args.run_result), RunRecordRead::NotAttempted);
        EXPECT_EQ(runner.device_run_terminal(args.run_result).state, DeviceRunTerminalState::Undecided);
        EXPECT_EQ(runner.release_device_run_result(args.run_result, true), 0);
        EXPECT_EQ(args.run_result->lease.device_ptr(), record);
    }
}

TEST_F(NativeAdmissionTest, ReleasingWithoutLastUseProofPreservesTheOriginalResult) {
    Runner runner;
    ASSERT_EQ(runner.prepare_result(0, 10020), 0);
    const auto original = runner.result_region();
    const auto first = runner.take_result(0);
    EXPECT_EQ(runner.release_device_run_result(first, false), 0);
    EXPECT_EQ(control().d2h_calls, 0u);
    ASSERT_EQ(runner.prepare_result(0, 10021), 0);
    EXPECT_NE(runner.result_region().device_ptr, original.device_ptr);
    ASSERT_EQ(runner.close_result(), 0);
    EXPECT_EQ(first->lease.device_ptr(), original.device_ptr);
    EXPECT_EQ(runner.release_device_run_result(first, true), 0);
    EXPECT_EQ(control().d2h_calls, 2u);
}

TEST_F(NativeAdmissionTest, CancellationTargetsAreFreedEvenWhenTheTransferReportsAnError) {
    for (int copy_rc : {0, -73}) {
        FencedCompletionRunner runner;
        Attempt call(runner, 0, 10024);
        ASSERT_EQ(call.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(call.storage);
        auto &active = *state->active_execution;
        control().copy_rc = copy_rc;
        EXPECT_EQ(runner.request_peer_cancel(active), copy_rc);
        control().copy_rc = 0;
        control().selected_free = reinterpret_cast<void *>(active.prepared->kernel_args.args.run_result_data_base);
        control().selected_free_attempts = 0;
        ASSERT_EQ(simpler_wait_run(&runner, call.storage), 0);
        EXPECT_EQ(control().selected_free_attempts, 0u);
        ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);
        EXPECT_EQ(control().selected_free_attempts, 1u);
        EXPECT_EQ(runner.idle_result_ptr(), nullptr);
        control().selected_free = nullptr;
    }
}

TEST_F(NativeAdmissionTest, ProgramLatchesDeviceFaultWhenCancellingOrFreeingTheCancellationTarget) {
    for (bool fail_cancel : {true, false}) {
        SCOPED_TRACE(fail_cancel);
        Runner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        Runtime runtime;
        const NativeRunIdentity id{1, 1, 0};
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(id, runtime, CallConfig{}, 0);
        ASSERT_EQ(runner.ensure_device_run_result_region(id, prepared->kernel_args, {}), 0);
        const auto result = prepared->kernel_args.run_result;
        DeviceRunnerBase::ActiveExecution active(std::move(prepared), LaunchProgress::Complete);

        control().copy_rc = fail_cancel ? 507018 : 0;
        EXPECT_EQ(runner.request_peer_cancel(active), control().copy_rc);
        control().copy_rc = 0;
        control().selected_free = result->lease.device_ptr();
        control().selected_free_rc = 507015;
        EXPECT_EQ(runner.release_device_run_result(result, true), fail_cancel ? 0 : 507015);
        control().selected_free_rc = 0;
        EXPECT_EQ(result->lease.device_ptr(), control().selected_free);
        control().selected_free = nullptr;
        EXPECT_EQ(runner.program_fatal_code(), fail_cancel ? 507018 : 507015);
        EXPECT_FALSE(runner.accepts_new_run());
        EXPECT_EQ(runner.outstanding_result_count(), 1u);
    }
}

TEST_F(NativeAdmissionTest, ContextFinalizeRetriesOnlyTheOutstandingResultAfterPartialRelease) {
    Runner runner;
    auto cleanup = RAIIScopeGuard([&] {
        control().copy_rc = 0;
        control().selected_free_rc = 0;
    });
    ASSERT_EQ(runner.prepare_result(0, 10022), 0);
    ASSERT_EQ(runner.prepare_result(1, 10023), 0);
    control().selected_free = runner.result_region(0).device_ptr;
    control().selected_free_rc = -83;
    control().copy_rc = -77;
    EXPECT_EQ(runner.finalize(), -77);
    EXPECT_EQ(control().selected_free_attempts, 0u);
    EXPECT_TRUE(runner.result_region(0).found);
    EXPECT_TRUE(runner.result_region(1).found);
    control().copy_rc = 0;
    EXPECT_EQ(runner.finalize(), -83);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    EXPECT_EQ(runner.result_region(0).device_ptr, control().selected_free);
    EXPECT_TRUE(runner.result_region(0).evidence_observed);
    EXPECT_FALSE(runner.result_region(1).found);
    EXPECT_EQ(control().bytes, sizeof(NativeInvocationResultStorage));
    control().selected_free_rc = 0;
    control().copy_rc = -77;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_FALSE(runner.result_region(0).found);
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, FailedEvidenceReadKeepsBackingThenRetryObservesAndReleasesOnce) {
    Runner runner;
    ASSERT_EQ(runner.prepare_result(), 0);
    auto &owner = runner;
    auto *storage = static_cast<NativeInvocationResultStorage *>(owner.result_region().device_ptr);
    const uint8_t payload[] = {9, 7};
    // No device tasks exist in this transport fixture: the owner has exclusive
    // access and no pending device use, independently of the stored verdict.
    storage->evidence.begin_after_exit();
    storage->evidence.complete({DeviceRunVerdict::Error, -51, DeviceRunCodeSource::Header}, payload, 2, true);
    void *allocation = owner.result_region().device_ptr;
    const auto bytes = control().bytes;
    control().copy_rc = -77;
    EXPECT_EQ(runner.close_result(), -77);
    EXPECT_EQ(owner.result_region().device_ptr, allocation);
    EXPECT_EQ(control().bytes, bytes);
    EXPECT_FALSE(owner.result_region().evidence_observed);
    control().copy_rc = 0;
    ASSERT_EQ(runner.close_result(), 0);
    EXPECT_EQ(owner.result_region().device_ptr, nullptr);
    EXPECT_TRUE(owner.last_observed_result_region().evidence_observed);
    EXPECT_EQ(owner.last_observed_result_region().observed_evidence.terminal.code, -51);
    EXPECT_EQ(owner.last_observed_result_region().observed_evidence.payload[0], 9);
    EXPECT_EQ(owner.last_observed_result_region().observed_evidence.payload_bytes, 2);
    const auto remaining = control().bytes;
    control().copy_rc = -88;
    EXPECT_EQ(runner.close_result(), 0);
    EXPECT_EQ(control().bytes, remaining);
    control().copy_rc = 0;
}

TEST_F(NativeAdmissionTest, FailedResultFreeRetainsObservedEvidenceWithoutRepeatingReadback) {
    Runner runner;
    ASSERT_EQ(runner.prepare_result(), 0);
    auto *storage = static_cast<NativeInvocationResultStorage *>(runner.result_region().device_ptr);
    storage->evidence.begin_after_exit();
    storage->evidence.complete({DeviceRunVerdict::Error, -61, DeviceRunCodeSource::ThreadRc}, nullptr, 0, true);
    const auto bytes = control().bytes;
    control().free_rc = -91;
    EXPECT_EQ(runner.finalize(), -91);
    EXPECT_EQ(control().bytes, bytes);
    EXPECT_TRUE(runner.last_observed_result_region().evidence_observed);
    EXPECT_EQ(runner.last_observed_result_region().observed_evidence.terminal.code, -61);
    control().free_rc = 0;
    control().copy_rc = -77;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().bytes, 0u);
    control().copy_rc = 0;
}

TEST_F(NativeAdmissionTest, ContextFinalizeCannotSweepResultBackingAfterReadOrFreeFailure) {
    for (bool fail_free : {false, true}) {
        Runner runner;
        ASSERT_EQ(runner.prepare_result(), 0);
        const auto bytes = control().bytes;
        control().copy_rc = fail_free ? 0 : -77;
        control().free_rc = fail_free ? -91 : 0;
        EXPECT_EQ(runner.finalize(), fail_free ? -91 : -77);
        EXPECT_EQ(control().bytes, bytes);
        control().copy_rc = 0;
        control().free_rc = 0;
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }
}

namespace {
KernelArgs recording_args(const Attempt &attempt) {
    const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto &args = state->prepared_execution->kernel_args.args;
    EXPECT_TRUE(simpler::dfx::ExecutionService::is_recording_key(args.dfx_recording_key));
    return args;
}

bool await_archive(const std::filesystem::path &path) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!std::filesystem::exists(path)) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

void replay_without_payload(const KernelArgs &args) {
    ASSERT_EQ(
        simpler::dfx::device_execution::begin(
            args.dfx_execution_control, args.dfx_recording_key, args.dfx_enabled_features
        ),
        0
    );
    finish_dfx_execution_aicpu(0);
}

TEST(ExecutionCoordinatorTest, SlowPublisherBackpressuresBothQueuesAndCloseCanRetry) {
    using simpler::dfx::PublishResult;
    constexpr auto slow = DfxExecutionFeature::ChipSwimlane;
    constexpr auto fast = DfxExecutionFeature::ArgsDump;
    constexpr auto capacity = DFX_EXECUTION_END_CAPACITY;
    constexpr uint32_t mask = dfx_feature_bit(slow) | dfx_feature_bit(fast);
    std::atomic<bool> blocked{true};
    std::atomic<size_t> slow_count{0};
    std::atomic<size_t> fast_count{0};
    std::atomic<bool> reordered{false};
    simpler::dfx::ExecutionCoordinator service;
    ASSERT_TRUE(service.start(nullptr, {}, {}, [](auto work) {
        return std::thread(std::move(work));
    }));
    KernelArgs args{};
    args.dfx_enabled_features = mask;
    args.dfx_recording_key = service.allocate_recording_key();
    args.dfx_execution_control = reinterpret_cast<uint64_t>(service.device_pointer());
    ASSERT_TRUE(service.open_live(args.dfx_recording_key, mask, [&](auto feature, const auto &end) {
        if (feature == slow && blocked.load()) return PublishResult::Pending;
        auto &count = feature == slow ? slow_count : fast_count;
        if (++count != end.execution_sequence) reordered.store(true);
        return PublishResult::Published;
    }));
    for (size_t i = 0; i < capacity * 2; ++i)
        replay_without_payload(args);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (fast_count.load() < capacity && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_EQ(fast_count.load(), capacity);
    EXPECT_EQ(slow_count.load(), 0u);
    EXPECT_FALSE(service.flush(0));
    bool complete = false;
    EXPECT_FALSE(service.seal_live(args.dfx_recording_key, 0, complete));
    const auto &queue = *static_cast<DfxExecutionEndQueue *>(service.device_pointer());
    EXPECT_EQ(queue.tail - queue.head, capacity);
    blocked.store(false);
    ASSERT_TRUE(service.flush(5000));
    EXPECT_EQ(slow_count.load(), capacity * 2);
    for (size_t i = 0; i < capacity * 4; ++i)
        replay_without_payload(args);
    ASSERT_TRUE(service.seal_live(args.dfx_recording_key, 5000, complete));
    EXPECT_TRUE(complete);
    EXPECT_EQ(slow_count.load(), capacity * 6);
    EXPECT_EQ(fast_count.load(), capacity * 6);
    EXPECT_FALSE(reordered.load());
    EXPECT_EQ(service.error(), nullptr);
}

TEST(ExecutionCoordinatorTest, StalledDeviceReadDoesNotBlockFlushOrCloseBeyondDeadline) {
    DfxExecutionEndQueue device{};
    std::mutex mutex;
    std::condition_variable cv;
    bool reading = false;
    bool release = false;
    simpler::dfx::ExecutionCoordinator service;
    ASSERT_TRUE(service.start(
        &device,
        [](void *dst, const void *src, size_t size) {
            std::memcpy(dst, src, size);
            return 0;
        },
        [&](void *dst, const void *src, size_t size) {
            std::unique_lock<std::mutex> lock(mutex);
            reading = true;
            cv.notify_all();
            cv.wait_for(lock, std::chrono::seconds(5), [&] {
                return release;
            });
            std::memcpy(dst, src, size);
            return 0;
        },
        [](auto work) {
            return std::thread(std::move(work));
        }
    ));
    const auto key = service.allocate_recording_key();
    ASSERT_TRUE(service.open_live(key, dfx_feature_bit(DfxExecutionFeature::Pmu), [](auto, const auto &) {
        return simpler::dfx::PublishResult::Published;
    }));
    {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(5), [&] {
            return reading;
        }));
    }
    bool complete = false;
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(service.flush(1));
    EXPECT_FALSE(service.seal_live(key, 1, complete));
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
    {
        std::lock_guard<std::mutex> lock(mutex);
        release = true;
        cv.notify_all();
    }
    ASSERT_TRUE(service.seal_live(key, 5000, complete));
    EXPECT_TRUE(complete);
}

TEST(ExecutionCoordinatorTest, StopInterruptsFlushWithOutstandingPublications) {
    std::atomic<bool> entered{false};
    simpler::dfx::ExecutionCoordinator service;
    ASSERT_TRUE(service.start(nullptr, {}, {}, [](auto work) {
        return std::thread(std::move(work));
    }));
    KernelArgs args{};
    args.dfx_enabled_features = dfx_feature_bit(DfxExecutionFeature::ScopeStats);
    args.dfx_recording_key = service.allocate_recording_key();
    args.dfx_execution_control = reinterpret_cast<uint64_t>(service.device_pointer());
    ASSERT_TRUE(service.open_live(args.dfx_recording_key, args.dfx_enabled_features, [&](auto, const auto &) {
        entered.store(true);
        return simpler::dfx::PublishResult::Pending;
    }));
    replay_without_payload(args);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_TRUE(entered.load());
    auto result = std::async(std::launch::async, [&] {
        return service.flush(5000);
    });
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    service.stop();
    EXPECT_EQ(result.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_FALSE(result.get());
}

TEST(ExecutionCoordinatorTest, DeviceFailureStillPublishesCommittedEndsWhenDataArrivesLater) {
    std::atomic<bool> arrived{false};
    std::atomic<size_t> published{0};
    simpler::dfx::ExecutionCoordinator service;
    ASSERT_TRUE(service.start(nullptr, {}, {}, [](auto work) {
        return std::thread(std::move(work));
    }));
    const auto key = service.allocate_recording_key();
    constexpr auto mask = dfx_feature_bit(DfxExecutionFeature::ArgsDump);
    auto &queue = *static_cast<DfxExecutionEndQueue *>(service.device_pointer());
    queue.records[0] = DfxExecutionEndRecord{1, key, 1, 2, 0, mask, {}};
    queue.tail = 1;
    queue.failed = 1;
    ASSERT_TRUE(service.open_live(key, mask, [&](auto, const auto &) {
        if (!arrived.load()) return simpler::dfx::PublishResult::Pending;
        ++published;
        return simpler::dfx::PublishResult::Published;
    }));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (service.error() == nullptr && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_NE(service.error(), nullptr);
    EXPECT_FALSE(service.flush(5));
    arrived.store(true);
    bool complete = true;
    ASSERT_TRUE(service.seal_live(key, 5000, complete));
    EXPECT_FALSE(complete);
    EXPECT_EQ(published.load(), 1u);
}

TEST(ExecutionCoordinatorTest, FailedPublicationReturnsCreditAndDoesNotHideLaterExecutions) {
    using simpler::dfx::PublishResult;
    std::vector<uint64_t> written;
    simpler::dfx::ExecutionCoordinator service;
    ASSERT_TRUE(service.start(nullptr, {}, {}, [](auto work) {
        return std::thread(std::move(work));
    }));
    KernelArgs args{};
    args.dfx_enabled_features = dfx_feature_bit(DfxExecutionFeature::ScopeStats);
    args.dfx_recording_key = service.allocate_recording_key();
    args.dfx_execution_control = reinterpret_cast<uint64_t>(service.device_pointer());
    ASSERT_TRUE(service.open_live(args.dfx_recording_key, args.dfx_enabled_features, [&](auto, const auto &end) {
        if (end.execution_sequence == 1) return PublishResult::Failed;
        if (end.execution_sequence == 2) throw std::bad_alloc();
        written.push_back(end.execution_sequence);
        return PublishResult::Published;
    }));
    constexpr size_t rounds = DFX_EXECUTION_END_CAPACITY * 4;
    for (size_t i = 0; i < rounds; ++i)
        replay_without_payload(args);
    ASSERT_TRUE(service.flush(5000));
    ASSERT_EQ(written.size(), rounds - 2);
    for (size_t i = 0; i < written.size(); ++i)
        EXPECT_EQ(written[i], i + 3);
    EXPECT_NE(service.error(), nullptr);
    bool complete = false;
    ASSERT_TRUE(service.seal_live(args.dfx_recording_key, 5000, complete));
    EXPECT_TRUE(complete);
    EXPECT_NE(service.error(), nullptr);
}

class ScopeCaptureRunner : public FencedCompletionRunner {
public:
    ScopeCaptureRunner() {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    ~ScopeCaptureRunner() override {
        if (emit_scope_records) {
            set_scope_stats_enabled(false);
            set_platform_scope_stats_base(0);
            set_platform_scope_stats_run_terminal(0);
        }
        scope_stats_collector_.finalize(nullptr, [this](void *pointer) {
            return mem_alloc_.free(pointer);
        });
    }
    bool supports_caller_scope_stats() const override { return supported; }
    int prepare_collector_storage(const Runtime &, PreparedExecution &prepared) override {
        ++arm_calls;
        if (during_arm) during_arm();
        const int rc = scope_stats_collector_.init(
            1,
            [this](size_t bytes) {
                return mem_alloc_.alloc(bytes);
            },
            nullptr,
            [this](void *pointer) {
                return mem_alloc_.free(pointer);
            },
            0
        );
        prepared.kernel_args.args.scope_stats_data_base =
            reinterpret_cast<uint64_t>(scope_stats_collector_.get_scope_stats_shm_device_ptr());
        SIMPLER_SET_DFX_FLAG(prepared.kernel_args.args.enable_profiling_flag, SIMPLER_DFX_FLAG_SCOPE_STATS);
        return rc;
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        if (emit_scope_records) {
            const int submit_rc = prepare_submission_resources(prepared);
            if (submit_rc != 0) return {submit_rc, LaunchProgress::NotStarted, {}};
            const int setup_rc = prepare_collector_storage(*prepared.runtime, prepared);
            if (setup_rc != 0) return {setup_rc, LaunchProgress::NotStarted, {}};
            const int bank_rc = open_run_terminal_banks_for_enabled_owners(prepared.dfx);
            if (bank_rc != 0) return {bank_rc, LaunchProgress::NotStarted, {}};
            auto &args = prepared.kernel_args.args;
            const int bind_rc = bind_dfx_execution(args, dfx_feature_bit(DfxExecutionFeature::ScopeStats));
            if (bind_rc != 0) return {bind_rc, LaunchProgress::NotStarted, {}};
            const RunLocalDfxMetadata metadata{
                nullptr, 0, false, &prepared.artifact_identity, &prepared.scope_stats_capacity, args.dfx_recording_key
            };
            DiagnosticAdmission admission;
            const int rc = start_shared_collectors_for_run(prepared.dfx, metadata, &admission);
            if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
            resolve_run_terminal_banks(prepared.dfx, args.dfx_recording_key, prepared.kernel_args);
            const int open_rc = open_dfx_execution(args);
            if (open_rc != 0) return {open_rc, LaunchProgress::NotStarted, {}};
        }
        auto result = FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
        if (result.rc == 0 && emit_scope_records) {
            const auto &args = prepared.kernel_args.args;
            EXPECT_EQ(
                simpler::dfx::device_execution::begin(
                    args.dfx_execution_control, args.dfx_recording_key, args.dfx_enabled_features
                ),
                0
            );
            set_scope_stats_enabled(true);
            set_platform_scope_stats_base(prepared.kernel_args.args.scope_stats_data_base);
            set_platform_scope_stats_run_terminal(prepared.kernel_args.args.scope_stats_run_terminal_bank);
            scope_stats_aicpu_set_orch_thread_idx(0);
            scope_stats_aicpu_begin_run();
            scope_stats_set_pending_site("native-eager.cpp", 120);
            scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
            scope_stats_end(0, 1, 3, 1024, 3072, 1, 3, 4);
            scope_stats_aicpu_flush_buffers();
            scope_stats_aicpu_close_run();
            finish_dfx_execution_aicpu(0);
            EXPECT_EQ(queue_caller_exit(prepared), 0);
            ++scope_submissions;
        }
        return result;
    }
    int retire_completed_execution(ActiveExecution &active) override {
        const bool close_scope = emit_scope_records && active.prepared->resources_owned;
        const int rc = FencedCompletionRunner::retire_completed_execution(active);
        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE && close_scope) {
            auto &prepared = *active.prepared;
            EXPECT_EQ(settle_dfx_execution(prepared, prepared.physical_complete), 0);
            prepared.retirement_diagnostics_rc = teardown_shared_collectors_after_run(
                prepared.dfx, prepared.pipeline_slot, prepared.kernel_args.args.dfx_recording_key,
                prepared.physical_complete
            );
        }
        return rc;
    }
    bool emit_scope_records{false};
    int scope_submissions{0};
    bool window(uint64_t key) const { return scope_stats_collector_.recorded_window_open(key); }
    bool ordinary_retention() const { return scope_stats_collector_.retains_runs(); }
    bool flush(std::string *error) { return scope_stats_collector_.flush_retained_runs(5000, error); }
    bool supported{true};
    int arm_calls{0};
    std::function<void()> during_arm;
};
}  // namespace

TEST_F(NativeAdmissionTest, CallerScopePreparationExcludesAContendingExecutionClaim) {
    ScopeCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt first(runner, 0, 9602), second(runner, 1, 9603);
    use_caller_preparation(first);
    use_caller_preparation(second);
    first.config.enable_scope_stats = 1;
    std::strcpy(first.config.output_prefix, "native-scope-claim-exclusion");
    diagnostic_path = first.config.output_prefix;
    Attempt probe(runner, 0, 9601);
    probe.args.tensor(0).address_space = AddressSpace::DEVICE;
    probe.args.tensor(0).transfer = TensorTransfer::NONE;
    probe.config = first.config;
    ASSERT_EQ(probe.prepare(), 0);
    const auto *probe_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(probe.storage);
    if (!probe_state->prepared_execution->scope_stats_capacity.required) GTEST_SKIP() << "no scope producer";
    ASSERT_EQ(simpler_finalize_run(&runner, probe.storage), 0);
    ASSERT_EQ(second.prepare(), 0);
    auto *second_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(second.storage);
    std::promise<void> arming, continue_arm, contender_started;
    auto continue_future = continue_arm.get_future();
    runner.during_arm = [&] {
        arming.set_value();
        continue_future.wait();
    };
    auto preparation = std::async(std::launch::async, [&] {
        return first.prepare();
    });
    const auto entered = arming.get_future().wait_for(std::chrono::seconds(5));
    if (entered != std::future_status::ready) {
        continue_arm.set_value();
        FAIL() << "caller preparation did not enter the scope window setup";
    }
    auto contender = std::async(std::launch::async, [&] {
        contender_started.set_value();
        LaunchPermit permit;
        const bool acquired = runner.try_acquire_native_run(second.storage, second_state->identity(), &permit);
        if (acquired) runner.release_native_run(second.storage);
        return acquired;
    });
    contender_started.get_future().wait();
    EXPECT_EQ(contender.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    continue_arm.set_value();
    EXPECT_EQ(preparation.get(), 0);
    EXPECT_TRUE(contender.get());
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
}

TEST_F(NativeAdmissionTest, EagerScopeCollectionPreservesItsOrdinaryRetentionPolicy) {
    diagnostic_path = "native-scope-successful-eager";
    for (bool retain : {false, true}) {
        SCOPED_TRACE(retain);
        ScopeCaptureRunner runner;
        runner.set_retain_runs(retain);
        runner.emit_scope_records = true;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, retain ? 9611 : 9610);
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
        attempt.config.enable_scope_stats = 1;
        const auto output = std::filesystem::path(diagnostic_path) / (retain ? "retained" : "ordinary");
        std::strcpy(attempt.config.output_prefix, output.c_str());
        ASSERT_EQ(attempt.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        if (!state->prepared_execution->scope_stats_capacity.required)
            GTEST_SKIP() << "runtime has no ScopeStats producer";
        int caller;
        ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
        const auto key = state->active_execution->prepared->kernel_args.args.dfx_recording_key;
        EXPECT_TRUE(simpler::dfx::ExecutionService::is_recording_key(key));
        EXPECT_FALSE(runner.window(key));
        EXPECT_EQ(runner.scope_submissions, 1);
        ASSERT_EQ(simpler_poll_run(&runner, attempt.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        ASSERT_EQ(simpler_wait_run(&runner, attempt.storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        std::string error;
        ASSERT_TRUE(runner.flush(&error)) << error;
        std::ifstream artifact(output / "recording_0/execution_1/scope_stats/scope_stats.jsonl");
        ASSERT_TRUE(artifact.is_open());
        const std::string text{std::istreambuf_iterator<char>(artifact), std::istreambuf_iterator<char>()};
        EXPECT_NE(text.find("native-eager.cpp"), std::string::npos) << text;
        EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 3);
        EXPECT_NE(text.find("\"total\": 2"), std::string::npos) << text;
        EXPECT_NE(text.find(R"("execution_sequence": 1)"), std::string::npos) << text;
        if (retain) {
            EXPECT_NE(text.find("\"host_received_records\": 2"), std::string::npos) << text;
            EXPECT_NE(text.find("\"counts_unknown\": false"), std::string::npos) << text;
        }
        EXPECT_EQ(text.find("\"recorded_window\": true"), std::string::npos) << text;
        EXPECT_EQ(runner.ordinary_retention(), retain);
    }
}

TEST_F(NativeAdmissionTest, CallerScopeWindowSurvivesFailedFinalizeWithoutEnablingOrdinaryRetention) {
    ScopeCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9600);
    use_caller_preparation(attempt);
    diagnostic_path = "native-scope-capture-lifetime";
    attempt.config.enable_scope_stats = 1;
    std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    const int prepare_rc = attempt.prepare();
    if (prepare_rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
        EXPECT_EQ(runner.arm_calls, 0);
        return;
    }
    ASSERT_EQ(prepare_rc, 0);
    const auto recording = recording_args(attempt);
    int caller;
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    auto release = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    EXPECT_FALSE(runner.ordinary_retention());
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    EXPECT_NE(state->prepared_execution->kernel_args.args.scope_stats_data_base, 0u);
    EXPECT_EQ(state->prepared_execution->kernel_args.args.scope_stats_run_terminal_bank, 0u);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    replay_without_payload(recording);
    ASSERT_TRUE(
        await_archive(std::filesystem::path(diagnostic_path) / "recording_0/execution_1/scope_stats/scope_stats.jsonl")
    );

    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    control().stream_sync_rc = -996;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -996);
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    control().stream_sync_rc = 0;
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    release.dismiss();
    EXPECT_FALSE(runner.window(recording.dfx_recording_key));
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    EXPECT_TRUE(
        std::filesystem::exists(
            std::filesystem::path(diagnostic_path) / "recording_0/execution_1/scope_stats/scope_stats.jsonl"
        )
    );
}

TEST_F(NativeAdmissionTest, UnsupportedCaptureDiagnosticsRefuseBeforePoolMutation) {
    for (bool other_diagnostic : {false, true}) {
        ScopeCaptureRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9601);
        use_caller_preparation(attempt);
        attempt.config.enable_scope_stats = 1;
        attempt.config.enable_pmu = other_diagnostic ? 2 : 0;
        std::strcpy(attempt.config.output_prefix, "unused-scope-refusal");
        runner.supported = other_diagnostic;
        EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.arm_calls, 0);
        EXPECT_EQ(runner.reservations(), 0u);
    }
}

TEST_F(NativeAdmissionTest, NativeDomainViewsShareLoansAndProducerFencesWithCallerStorage) {
    Runner runner;
    void *caller = runner.allocate_caller_buffer(64);
    ASSERT_NE(caller, nullptr);
    const CallerDeviceBuffers::Span views[] = {{0x10000, 0x1000}, {0x20000, 0x100}};
    const CallerBufferSpan wire_views[] = {{0x10000, 0x1000}, {0x20000, 0x100}};
    ASSERT_EQ(device_register_domain_owner_ctx(&runner, 7, 11, wire_views, 2), 0);
    EXPECT_EQ(runner.caller_buffer_count(), 1u);
    const CallerDeviceBuffers::Span used[] = {{reinterpret_cast<uint64_t>(caller), 64}, views[0], views[1]};
    EXPECT_TRUE(runner.borrow_caller_buffers(23, used, 3));
    EXPECT_TRUE(runner.declare_caller_buffer_writes(23, views, 1));
    EXPECT_TRUE(runner.caller_buffer_written_by_other_run(24, 0x10000, 1));
    EXPECT_FALSE(runner.caller_buffer_written_by_other_run(24, 0x20000, 1));
    EXPECT_NE(runner.free_caller_buffer(caller), 0);
    EXPECT_NE(device_begin_domain_release_ctx(&runner, 7, 11), 0);
    EXPECT_THROW(runner.borrow_caller_buffers(24, views, 2), std::runtime_error);
    runner.release_caller_buffers(23, false);
    EXPECT_EQ(device_begin_domain_release_ctx(&runner, 7, 11), 0);
    EXPECT_EQ(device_finish_domain_release_ctx(&runner, 7, 11, 1), 0);
    EXPECT_EQ(runner.free_caller_buffer(caller), 0);
}

TEST_F(NativeAdmissionTest, NativeDomainSessionCloseChecksLoansAndClearsAllGrants) {
    Runner runner;
    const CallerBufferSpan views[] = {{0x10000, 0x1000}};
    ASSERT_EQ(device_register_domain_owner_ctx(&runner, 7, 11, views, 1), 0);
    ASSERT_EQ(device_domain_owner_registered_ctx(&runner, 7, 11), 1);
    EXPECT_EQ(device_domain_owner_registered_ctx(&runner, 7, 12), 0);
    const CallerDeviceBuffers::Span loan[] = {{0x10000, 64}};
    ASSERT_TRUE(runner.borrow_caller_buffers(23, loan, 1));
    EXPECT_NE(device_begin_domain_session_release_ctx(&runner, 7), 0);
    EXPECT_THROW(runner.borrow_caller_buffers(24, loan, 1), std::runtime_error);
    runner.release_caller_buffers(23, false);
    ASSERT_EQ(device_begin_domain_session_release_ctx(&runner, 7), 0);
    EXPECT_NE(device_begin_domain_release_ctx(&runner, 7, 11), 0);
    ASSERT_EQ(device_finish_domain_session_release_ctx(&runner, 7, 1), 0);
    EXPECT_EQ(device_domain_owner_registered_ctx(&runner, 7, 11), 0);
    EXPECT_FALSE(runner.borrow_caller_buffers(24, loan, 1));
    runner.release_caller_buffers(24, false);
}

TEST_F(NativeAdmissionTest, NativeDomainSessionFailureRetainsRevokedViews) {
    Runner runner;
    const CallerBufferSpan views[] = {{0x10000, 0x1000}};
    ASSERT_EQ(device_register_domain_owner_ctx(&runner, 7, 11, views, 1), 0);
    ASSERT_EQ(device_begin_domain_session_release_ctx(&runner, 7), 0);
    ASSERT_EQ(device_finish_domain_session_release_ctx(&runner, 7, 0), 0);
    EXPECT_EQ(device_domain_owner_registered_ctx(&runner, 7, 11), 1);
    EXPECT_NE(device_begin_domain_session_release_ctx(&runner, 7), 0);
    const CallerDeviceBuffers::Span loan[] = {{0x10000, 64}};
    EXPECT_THROW(runner.borrow_caller_buffers(24, loan, 1), std::runtime_error);
    EXPECT_LT(device_domain_owner_registered_ctx(nullptr, 7, 11), 0);
}

}  // namespace native_admission_test

namespace native_admission_test {
namespace {
class PmuCaptureRunner : public FencedCompletionRunner {
public:
    explicit PmuCaptureRunner(AdmissionMode mode = AdmissionMode::Automatic) :
        FencedCompletionRunner(true, mode) {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    ~PmuCaptureRunner() override {
        pmu_collector_.finalize(nullptr, [this](void *p) {
            return mem_alloc_.free(p);
        });
    }
    bool supports_caller_pmu() const override { return supported; }
    bool supported{true};
    int prepare_collector_storage(const Runtime &, PreparedExecution &prepared) override {
        ++arm_calls;
        const int rc = pmu_collector_.init(
            1, 1,
            [this](size_t n) {
                return mem_alloc_.alloc(n);
            },
            nullptr,
            [this](void *p) {
                return mem_alloc_.free(p);
            },
            0
        );
        prepared.kernel_args.args.pmu_data_base = reinterpret_cast<uint64_t>(pmu_collector_.get_pmu_shm_device_ptr());
        SIMPLER_SET_DFX_FLAG(prepared.kernel_args.args.enable_profiling_flag, SIMPLER_DFX_FLAG_PMU);
        return rc;
    }
    bool flush(std::string *error) { return pmu_collector_.flush_retained_runs(5000, error); }
    int arm_calls{0};
};
}  // namespace

TEST_F(NativeAdmissionTest, OptionalResultNativeRecordingKeepsFiveModelsWithoutPrivateHistory) {
    class CaptureRunner : public PmuCaptureRunner {
    public:
        LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
            if (!prepared.caller_owns_submission)
                return FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
            prepared.streams = borrowed_run_streams();
            prepared.streams.aicpu = prepared.caller_stream;
            const int rc = arm_run_fence(prepared);
            if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
            return exact_launch_transaction(
                prepared.identity, std::move(permit),
                [&](LaunchProgressSink &sink) {
                    const int entry_rc = queue_run_entry(prepared, sink);
                    if (entry_rc != 0) return entry_rc;
                    sink.mark_submitted();
                    return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
                },
                [&](LaunchProgressSink &sink) {
                    sink.mark_submitted();
                    const int boundary_rc = record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu);
                    return boundary_rc != 0 ? boundary_rc : queue_caller_exit(prepared);
                }
            );
        }
    } runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    std::vector<std::unique_ptr<Attempt>> runs;
    int caller;
    const size_t downloads = control().d2h_calls;
    const auto record_allocations = [] {
        return std::count_if(
            control().allocated_device_blocks.begin(), control().allocated_device_blocks.end(), [](const auto &entry) {
                return entry.second == sizeof(NativeInvocationResultStorage);
            }
        );
    };
    const auto initial_records = record_allocations();
    const std::array<void *, 2> warm_records{runner.result_region(0).device_ptr, runner.result_region(1).device_ptr};
    const auto result_uploads = [&] {
        return std::count_if(control().uploads.begin(), control().uploads.end(), [&](const auto &entry) {
            return entry.first != nullptr &&
                   std::find(warm_records.begin(), warm_records.end(), entry.first) != warm_records.end();
        });
    };
    const auto initial_uploads = result_uploads();
    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        control().stream_sync_rc = 0;
        runs.clear();
    });
    for (uint32_t index = 0; index < 5; ++index) {
        auto &attempt = *runs.emplace_back(std::make_unique<Attempt>(runner, index % 2, 94100 + index));
        use_caller_preparation(attempt);
        ASSERT_FALSE(control().recording_active);
        ASSERT_EQ(attempt.prepare(), 0) << index;
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.run_result_data_base, 0u);
        control().recording_active = true;
        ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
        EXPECT_FALSE(runner.result_region(index % 2).retain_evidence);
        EXPECT_EQ(record_allocations(), initial_records);
        EXPECT_EQ(result_uploads(), initial_uploads);
        EXPECT_EQ(control().d2h_calls, downloads);
        control().recording_active = false;
    }
    control().stream_sync_rc = -947;
    EXPECT_EQ(simpler_finalize_run(&runner, runs.front()->storage), -947);
    control().stream_sync_rc = 0;
    for (auto &run : runs)
        ASSERT_EQ(simpler_finalize_run(&runner, run->storage), 0);
    runs.clear();
    EXPECT_EQ(control().d2h_calls, downloads);
    ASSERT_EQ(runner.finalize(), 0);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, CallerPmuWindowSurvivesFailedFinalize) {
    PmuCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9700);
    use_caller_preparation(attempt);
    diagnostic_path = "native-pmu-capture-lifetime";
    attempt.config.enable_pmu = 2;
    std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    ASSERT_EQ(attempt.prepare(), 0);
    const auto recording = recording_args(attempt);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    int caller;
    auto release = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    EXPECT_EQ(runner.arm_calls, 1);
    EXPECT_EQ(control().pmu_start_calls, 1u);
    EXPECT_EQ(control().pmu_stop_calls, 0u);
    EXPECT_NE(state->prepared_execution->kernel_args.args.pmu_data_base, 0u);
    EXPECT_EQ(state->prepared_execution->kernel_args.args.pmu_run_terminal_bank, 0u);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    replay_without_payload(recording);
    ASSERT_TRUE(await_archive(std::filesystem::path(diagnostic_path) / "recording_0/execution_1/pmu.collection.json"));

    EXPECT_EQ(control().pmu_stop_calls, 0u);
    control().stream_sync_rc = -996;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -996);
    EXPECT_EQ(control().pmu_stop_calls, 0u);
    control().stream_sync_rc = 0;

    // A different owner can occupy this slot with the same submission metadata.
    Attempt eager(runner, 0, 9700);
    eager.args.tensor(0).address_space = AddressSpace::DEVICE;
    eager.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(eager.prepare(), 0);
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, eager.storage, &caller, nullptr), 0);
    const int close_rc = simpler_finalize_run(&runner, attempt.storage);
    EXPECT_EQ(control().pmu_stop_calls, 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, eager.storage), 0);
    if (close_rc == 0) release.dismiss();
    ASSERT_EQ(close_rc, PTO_RUNTIME_ERR_INVALID_STATE);

    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    release.dismiss();
    EXPECT_EQ(control().pmu_stop_calls, 1u);
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    EXPECT_TRUE(
        std::filesystem::exists(std::filesystem::path(diagnostic_path) / "recording_0/execution_1/pmu.collection.json")
    );
}

namespace {
class ArgsDumpCaptureRunner : public FencedCompletionRunner {
public:
    ArgsDumpCaptureRunner() {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    ~ArgsDumpCaptureRunner() override {
        dump_collector_.finalize(nullptr, [this](void *p) {
            return mem_alloc_.free(p);
        });
    }
    bool supports_caller_args_dump() const override { return supported; }
    bool supported{true};
    bool retain_ordinary{false};
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        if (prepared.caller_owns_submission) return Runner::launch_execution_impl(prepared, std::move(permit));
        return FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
    }
    bool window(uint64_t key) const { return dump_collector_.recorded_window_open(key); }
    bool ordinary_retention() const { return dump_collector_.retains_runs(); }
    bool flush(std::string *error) { return dump_collector_.flush_retained_runs(5000, error); }
    int prepare_collector_storage(const Runtime &, PreparedExecution &prepared) override {
        ++arm_calls;
        dump_collector_.configure_retained_runs(retain_ordinary, simpler::dfx::runs::kDefaultBudgetBytes);
        const int rc = dump_collector_.initialize(
            1, 0, prepared.dfx.dump_args_level,
            [this](size_t n) {
                return mem_alloc_.alloc(n);
            },
            nullptr,
            [this](void *p) {
                return mem_alloc_.free(p);
            }
        );
        prepared.kernel_args.args.dump_data_base =
            reinterpret_cast<uint64_t>(dump_collector_.get_dump_shm_device_ptr());
        SIMPLER_SET_DFX_FLAG(prepared.kernel_args.args.enable_profiling_flag, SIMPLER_DFX_FLAG_DUMP_ARGS);
        return rc;
    }
    int arm_calls{0};
};
}  // namespace

TEST_F(NativeAdmissionTest, CallerArgsDumpWindowLivesUntilOriginalRunFinalization) {
    if (args_dump_capture_supported_impl() == 0) GTEST_SKIP() << "runtime has no task-time argument producer";
    ArgsDumpCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9800);
    use_caller_preparation(attempt);
    diagnostic_path = "native-argsdump-capture-lifetime";
    attempt.config.enable_dump_args = static_cast<int>(DumpArgsLevel::FULL);
    std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    ASSERT_EQ(attempt.prepare(), 0);
    const auto recording = recording_args(attempt);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    int caller;
    auto cleanup = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    EXPECT_EQ(runner.arm_calls, 1);
    EXPECT_FALSE(runner.ordinary_retention());
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    EXPECT_NE(state->prepared_execution->kernel_args.args.dump_data_base, 0u);
    EXPECT_EQ(state->prepared_execution->kernel_args.args.args_dump_run_terminal_bank, 0u);
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    control().recording_active = false;
    replay_without_payload(recording);
    ASSERT_TRUE(
        await_archive(std::filesystem::path(diagnostic_path) / "recording_0/execution_1/args_dump/args_dump.json")
    );
    EXPECT_TRUE(state->caller_owns_submission);
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    EXPECT_EQ(runner.arm_calls, 1);

    control().stream_sync_rc = -996;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -996);
    control().stream_sync_rc = 0;
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    cleanup.dismiss();
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    EXPECT_TRUE(
        std::filesystem::exists(
            std::filesystem::path(diagnostic_path) / "recording_0/execution_1/args_dump/args_dump.json"
        )
    );
}

TEST_F(NativeAdmissionTest, UnsubmittedRecordingPreservesItsArgsDumpWindowUntilExplicitClose) {
    if (args_dump_capture_supported_impl() == 0) GTEST_SKIP() << "runtime has no task-time argument producer";
    for (bool retaining : {false, true}) {
        SCOPED_TRACE(retaining);
        ArgsDumpCaptureRunner runner;
        runner.retain_ordinary = retaining;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9850);
        use_caller_preparation(attempt);
        diagnostic_path = "native-argsdump-rollback";
        attempt.config.enable_dump_args = static_cast<int>(DumpArgsLevel::FULL);
        std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
        ASSERT_EQ(attempt.prepare(), 0);
        const auto key = recording_args(attempt).dfx_recording_key;
        int caller;
        auto cleanup = RAIIScopeGuard([&] {
            control().recording_active = false;
            (void)simpler_finalize_run(&runner, attempt.storage);
        });
        EXPECT_EQ(runner.ordinary_retention(), retaining);
        runner.launch_refusal_rc = -989;
        control().recording_active = true;
        EXPECT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), -989);
        control().recording_active = false;
        EXPECT_TRUE(runner.window(key));
        EXPECT_EQ(runner.arm_calls, 1);
        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -989);
        EXPECT_TRUE(attempt.empty());
        cleanup.dismiss();
        std::string error;
        EXPECT_TRUE(runner.flush(&error)) << error;
        EXPECT_FALSE(runner.window(key));
        const auto root = std::filesystem::path(diagnostic_path);
        EXPECT_FALSE(std::filesystem::exists(root / "args_dump.json"));
        EXPECT_FALSE(std::filesystem::exists(root / "recording_0"));
    }
}

TEST_F(NativeAdmissionTest, UnsupportedArgsDumpCaptureRefusesBeforeAnyPoolMutation) {
    if (args_dump_capture_supported_impl() == 0) GTEST_SKIP() << "runtime has no task-time argument producer";
    for (bool mixed : {false, true}) {
        ArgsDumpCaptureRunner runner;
        runner.supported = mixed;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9801);
        use_caller_preparation(attempt);
        attempt.config.enable_dump_args = static_cast<int>(DumpArgsLevel::FULL);
        attempt.config.enable_pmu = mixed ? 2 : 0;
        std::strcpy(attempt.config.output_prefix, "unused-dump-refusal");
        EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.arm_calls, 0);
        EXPECT_EQ(runner.reservations(), 0u);
    }
}

TEST_F(NativeAdmissionTest, UnsupportedPmuCaptureRefusesBeforePoolOrDriverMutation) {
    for (bool mixed : {false, true}) {
        PmuCaptureRunner runner;
        runner.supported = mixed;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9701);
        use_caller_preparation(attempt);
        attempt.config.enable_pmu = 2;
        attempt.config.enable_scope_stats = mixed;
        std::strcpy(attempt.config.output_prefix, "unused-pmu-refusal");
        EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.arm_calls, 0);
        EXPECT_EQ(runner.reservations(), 0u);
        EXPECT_EQ(control().pmu_start_calls, 0u);
    }
}

TEST_F(NativeAdmissionTest, UnavailablePmuProtectionDoesNotRejectBusinessCapture) {
    PmuCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9702);
    use_caller_preparation(attempt);
    diagnostic_path = "native-pmu-unprotected";
    attempt.config.enable_pmu = 2;
    std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    control().pmu_start_rc = -10;
    ASSERT_EQ(attempt.prepare(), 0);
    const auto recording = recording_args(attempt);
    int caller;

    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    replay_without_payload(recording);
    EXPECT_EQ(control().pmu_start_calls, 1u);
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    std::ifstream file(std::filesystem::path(diagnostic_path) / "recording_0/execution_1/pmu.collection.json");
    std::string metadata{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    EXPECT_NE(metadata.find("occupied"), std::string::npos);
}

TEST_F(NativeAdmissionTest, TwoCallerRunsShareOnePmuLeaseUntilBothAreFinalized) {
    PmuCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    diagnostic_path = "native-pmu-two-models";
    int caller;
    Attempt first(runner, 0, 9703), second(runner, 1, 9704);
    auto capture = [&](Attempt &attempt, const char *leaf) {
        use_caller_preparation(attempt);
        attempt.config.enable_pmu = 2;
        const std::string prefix = diagnostic_path + "/" + leaf;
        std::strncpy(attempt.config.output_prefix, prefix.c_str(), sizeof(attempt.config.output_prefix) - 1);
        EXPECT_EQ(attempt.prepare(), 0);
        EXPECT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    };
    capture(first, "a");
    capture(second, "b");
    EXPECT_EQ(control().pmu_start_calls, 1u);
    EXPECT_EQ(control().pmu_stop_calls, 0u);
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_EQ(control().pmu_stop_calls, 0u) << "the second model still protects its counting window";
    EXPECT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    EXPECT_EQ(control().pmu_stop_calls, 1u);
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
}

TEST_F(NativeAdmissionTest, KernelCallerSubmissionDoesNotQueryCaptureStatus) {
    ArgsDumpCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9981);
    use_caller_preparation(attempt);
    ASSERT_EQ(attempt.prepare(), 0);
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        (void)simpler_finalize_run(&runner, attempt.storage);
    });

    const auto sync_count = control().observed_streams.size();
    control().capture_info_rc = -4255;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    EXPECT_TRUE(state->caller_owns_submission);
    EXPECT_EQ(control().observed_streams.size(), sync_count);
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, KernelEagerAndCallerRunsUseTheirRespectiveSubmissionInterfaces) {
    ArgsDumpCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    int caller;
    for (const bool caller_owned : {false, true}) {
        Attempt attempt(runner, 0, 9983 + static_cast<uint64_t>(caller_owned));
        use_caller_preparation(attempt);
        attempt.caller_owned = caller_owned;
        ASSERT_EQ(attempt.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        const std::weak_ptr<const PreparedRunResources> resources =
            state->prepared_execution->prepared_use->resources();
        control().capture_info_rc = -4255;
        if (caller_owned) {
            ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
        } else {
            ASSERT_EQ(simpler_launch_run_on_stream(&runner, attempt.storage, &caller, nullptr), 0);
        }
        EXPECT_EQ(state->caller_owns_submission, caller_owned);
        EXPECT_FALSE(resources.expired());
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        EXPECT_TRUE(resources.expired());
    }
}

TEST_F(NativeAdmissionTest, ProgramRefusesCallerOwnedPreparation) {
    ArgsDumpCaptureRunner runner;
    Attempt attempt(runner, 0, 9982);
    use_caller_preparation(attempt);
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(runner.reservations(), 0u);
}

class ColdKernelRunner : public PmuCaptureRunner {
public:
    const WorkerLayout *layout() const { return worker_layout_.get(); }
    void set_test_signature(std::vector<ArgDirection> signature) { callables_.at(1).signature = std::move(signature); }
    int reserve_metadata(uint32_t slot, size_t bytes) {
        Runtime runtime;
        return reserve_slot_runtime_args(runtime, mem_alloc_, slot_persistent_args(slot), bytes);
    }
    explicit ColdKernelRunner(AdmissionMode mode = AdmissionMode::Automatic) :
        PmuCaptureRunner(mode) {
        device_id_ = -1;
        worker_layout_.reset();
        kernel_contract_ = {};
        // Real Kernel init registers its binary; the PMU fixture's token is not one.
        aicore_bin_handle_ = nullptr;
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        if (!prepared.caller_owns_submission)
            return FencedCompletionRunner::launch_execution_impl(prepared, std::move(permit));
        prepared.streams = borrowed_run_streams();
        prepared.streams.aicpu = prepared.caller_stream;
        const int rc = arm_run_fence(prepared);
        if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
        return exact_launch_transaction(
            prepared.identity, std::move(permit),
            [&](LaunchProgressSink &sink) {
                const int entry_rc = queue_run_entry(prepared, sink);
                if (entry_rc != 0) return entry_rc;
                sink.mark_submitted();
                return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
            },
            [&](LaunchProgressSink &sink) {
                auto &args = prepared.kernel_args;
                const int launch_rc = launch_aicpu_payload(
                    prepared.streams.aicpu, args.launch_payload(), args.launch_payload_bytes(),
                    host::KernelNames::RunName, 1
                );
                if (launch_rc != 0) return launch_rc;
                sink.mark_submitted();
                const int boundary_rc = record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu);
                return boundary_rc != 0 ? boundary_rc : queue_caller_exit(prepared);
            }
        );
    }
};

namespace {
int initialize_cold_kernel_runner(ColdKernelRunner &runner, uint32_t grant) {
    if (!runner.set_run_resource_grant(grant)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    return simpler_kernel_mode_init(
        &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
        &binary, 1, &env, 1
    );
}
size_t uploads_to(const void *target) {
    return static_cast<size_t>(std::count_if(control().uploads.begin(), control().uploads.end(), [target](auto &copy) {
        return copy.first == target;
    }));
}
}  // namespace

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, DeviceClockCalibrationOnlyTouchesIdleWorkerEndpoints) {
    constexpr auto key = "SIMPLER_DEVICE_STRACE_ENABLE";
    std::optional<std::string> saved;
    if (const char *env = std::getenv(key)) saved = env;
    auto &logger = HostLogger::get_instance();
    using simpler::log::LogLevel;
    const auto previous_level = static_cast<LogLevel>(logger.level());
    auto restore = RAIIScopeGuard([&] {
        if (saved) setenv(key, saved->c_str(), 1);
        else unsetenv(key);
        logger.set_level(previous_level, true);
    });
    const auto env = test_runtime_env();
    const uint8_t binary = 1;
    struct Case {
        bool device;
        LogLevel level;
        bool complete;
        size_t events_per_endpoint;
        size_t reads_per_endpoint;
    };
    constexpr Case cases[] = {
        {false, LogLevel::TIMING, true, 0, 0},
        {true, LogLevel::WARN, true, 0, 0},
        {true, LogLevel::TIMING, true, 2, 2},
        {true, LogLevel::TIMING, false, 1, 0},  // An overdue marker must not stall work or leak its event.
    };
    for (const auto &sample : cases) {
        control() = {};
        control().loader_start_rc = 0;
        control().events_complete = sample.complete;
        ASSERT_EQ(setenv(key, sample.device ? "1" : "0", 1), 0);
        logger.set_level(sample.level, true);
        ColdKernelRunner runner;
        ASSERT_EQ(
            simpler_init(
                &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(),
                aicore_executor.size(), &binary, 1, &env, nullptr, 0
            ),
            0
        );
        EXPECT_EQ(control().event_timestamp_reads, sample.reads_per_endpoint);
        // Re-entering the already initialized runner cannot perturb a live stream.
        ASSERT_EQ(runner.ensure_device_initialized(), 0);
        EXPECT_EQ(control().timing_event_creates, sample.events_per_endpoint);
        ASSERT_EQ(finalize_device(&runner), 0);
        EXPECT_EQ(control().timing_event_creates, 2 * sample.events_per_endpoint);
        EXPECT_EQ(control().event_timestamp_reads, 2 * sample.reads_per_endpoint);
        EXPECT_EQ(control().live_events, 0u);
    }
}

TEST_F(NativeAdmissionTest, ProgramRequiresAnSdmaQueueForEveryLaunchLaneBeforePublishing) {
    struct InitRunner : GateRecoveryRunner {
        using GateRecoveryRunner::dma_workspace_addr_;
        using GateRecoveryRunner::dma_workspace_handle_;
        using GateRecoveryRunner::sdma_channel_count_;
        explicit InitRunner(int clusters) {
            device_id_ = -1;
            worker_layout_.reset();
            reset_succeeds = true;
            max_block_dim_ = clusters;
        }
    };
    control().loader_start_rc = 0;
    auto env = test_runtime_env();
    const uint8_t binary = 1;
    struct Case {
        int clusters;
        uint32_t channels;
        int query_rc;
        int expected;
    };
    constexpr Case cases[] = {
        {32, 48, 0, PTO_RUNTIME_ERR_UNSUPPORTED}, {32, 64, 0, 0}, {32, 72, 0, 0}, {32, 0, 507018, 507018},
        {36, 64, 0, PTO_RUNTIME_ERR_UNSUPPORTED}, {36, 72, 0, 0},
    };
    for (const auto &[clusters, width, query_rc, expected] : cases) {
        SCOPED_TRACE(::testing::Message() << "clusters=" << clusters << ", channels=" << width);
        InitRunner runner(clusters);
        control().sdma_channels = width;
        control().sdma_query_rc = query_rc;
        std::vector<uint64_t> published;
        control().aicpu_payload = [&published](void *, void *args, size_t bytes, const std::string &name) {
            if (name == host::KernelNames::InitName) {
                EXPECT_EQ(bytes, sizeof(InitArgs));
                published.push_back(static_cast<const InitArgs *>(args)->dma_workspace_addr[DMA_WORKSPACE_SDMA]);
            }
            return control().loader_start_rc;
        };
        auto restore = RAIIScopeGuard([] {
            control().aicpu_payload = {};
        });
        ASSERT_EQ(
            simpler_init(
                &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(),
                aicore_executor.size(), &binary, 1, &env, nullptr, 0
            ),
            expected
        );
        EXPECT_EQ(runner.quarantine_rc, control().sdma_query_rc);
        ASSERT_NE(runner.dma_workspace_handle_, nullptr);
        EXPECT_EQ(runner.dma_workspace_owner() != nullptr, expected == 0);
        const auto address = runner.dma_workspace_addr_[DMA_WORKSPACE_SDMA];
        if (expected == 0) {
            EXPECT_NE(address, 0U);
            EXPECT_EQ(runner.sdma_channel_count_, width);
            EXPECT_EQ(published, std::vector<uint64_t>{address});
        } else {
            EXPECT_EQ(address, 0U);
            EXPECT_TRUE(published.empty());
        }
        EXPECT_EQ(finalize_device(&runner), 0);
        EXPECT_EQ(runner.terminal_reset_confirmed(), query_rc != 0);
        EXPECT_EQ(runner.dma_workspace_handle_, nullptr);
    }
}
#endif

TEST_F(NativeAdmissionTest, ProgramSizingRefusalPrecedesAllocationAndAllowsInitRetry) {
    ColdKernelRunner runner;
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    auto env = test_runtime_env();
    auto initialize = [&] {
        return simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, nullptr, 0
        );
    };
    env.ring_task_window[0] = uint64_t{1} << 30;
    if (std::string_view(SIMPLER_RUNTIME_NAME) == "tensormap_and_ringbuffer") {
        env.ring_task_window[1] = uint64_t{1} << 30;
    }
    ASSERT_NO_THROW(env.validate());
    const auto allocations = control().allocations;
    EXPECT_EQ(initialize(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.layout(), nullptr);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_EQ(control().stream_create_calls, 0u);
    EXPECT_EQ(runner.device_id(), -1);
    EXPECT_FALSE(runner.program_initialized());

    env = test_runtime_env();
    env.ring_task_window[0] = 8;
    ASSERT_EQ(initialize(), 0);
    const auto *layout = runner.layout();
    ASSERT_NE(layout, nullptr);
    env.ring_task_window[0] = 0;
    EXPECT_EQ(initialize(), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.layout(), layout);
    if (primary_entry_points() == nullptr) {
        EXPECT_EQ(runner.bank_region_size(0, 0), test_heap_capacity() * RUNTIME_ENV_RING_COUNT);
    } else {
        EXPECT_EQ(runner.bank_region_size(0, 0), 0u);
    }
    Attempt attempt(runner, 0, 94000);
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_EQ(runner.layout(), layout);
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, AdmissionAndStorageKeepThePreviousGrantOnFailure) {
    struct GrantRunner : Runner {
        GrantRunner() :
            Runner(true, AdmissionMode::FixedGrant) {}
        using Runner::auto_admission_;
        // The arch tables are the last ordinary resource built before admission.
        ArchRunResourceStaging build_arch_run_resources(size_t) override {
            refuse_host_allocation_after = fail_after;
            return {};
        }
        size_t fail_after{std::numeric_limits<size_t>::max()};
    } runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    runner.enable_automatic_admission();
    auto &admission = runner.auto_admission_;
    RunResourceCost cost;
    cost.heap_bytes = kUnit;
    admission.note_proven(1, cost);
    // Fail each admission allocation in turn, including the last one.
    for (size_t i = 0; i < 3; ++i) {
        runner.fail_after = i;
        const bool replaced = runner.set_run_resource_grant(3);
        refuse_host_allocation_after = std::numeric_limits<size_t>::max();
        ASSERT_FALSE(replaced);
        EXPECT_EQ(runner.run_resource_grant(), 2u);
        EXPECT_EQ(admission.slots(), 2u);
        EXPECT_EQ(admission.proven_cost(1).heap_bytes, kUnit);
    }
    runner.fail_after = std::numeric_limits<size_t>::max();
    ASSERT_TRUE(runner.set_run_resource_grant(3));
    EXPECT_EQ(admission.slots(), 3u);
    EXPECT_FALSE(admission.proven(1));
    auto run = std::make_shared<WorkspaceRun>();
    admission.begin_plan(2, run, AutoAdmissionState::Phase::Staging);
    EXPECT_FALSE(runner.set_run_resource_grant(1));
    EXPECT_EQ(admission.plan(2).run, run);
    admission.end_plan(2);
    ASSERT_TRUE(runner.set_run_resource_grant(1));
    EXPECT_EQ(admission.slots(), 1u);
    EXPECT_EQ(runner.run_resource_grant(), 1u);
}

TEST_F(NativeAdmissionTest, StagingPressureReclaimsASlotAddedAfterAdmission) {
    if (primary_entry_points() == nullptr) GTEST_SKIP() << "TMR commits its arena at initialization";
    ColdKernelRunner runner(AdmissionMode::FixedGrant);
    ASSERT_EQ(simpler_set_run_resource_grant_ctx(&runner, 2), 0);
    control().loader_start_rc = 0;
    const auto env = test_runtime_env();
    const uint8_t binary = 1;
    ASSERT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, nullptr, 0
        ),
        0
    );
    ASSERT_EQ(simpler_enable_automatic_admission_ctx(&runner), 0);
    ASSERT_EQ(simpler_set_run_resource_grant_ctx(&runner, 3), 0);
    runner.use_inout_argument();
    // Warm slot zero's per-slot metadata outside the staging budget.
    Attempt warm(runner, 0, 94000, kUnit);
    ASSERT_EQ(warm.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, warm.storage), 0);
    Attempt added(runner, 2, 94001, kUnit);
    ASSERT_EQ(added.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, added.storage), 0);
    EXPECT_TRUE(runner.admission_proven_cost(2).any());
    ASSERT_NE(runner.retained_temp_addr(2), 0u);
    ASSERT_EQ(runner.retained_temp_addr(0), 0u);

    // The larger allocation fits exactly after returning slot two's staging.
    control().ceiling = control().bytes + kUnit;
    Attempt next(runner, 0, 94002, 2 * kUnit);
    ASSERT_EQ(next.prepare(), 0);
    EXPECT_EQ(runner.retained_temp_addr(2), 0u);
    EXPECT_FALSE(runner.admission_proven_cost(2).any());
    EXPECT_NE(runner.retained_temp_addr(0), 0u);
}

TEST_F(NativeAdmissionTest, KernelSizingRefusalPrecedesAllocationAndAllowsInitRetry) {
    if (std::string_view(SIMPLER_RUNTIME_NAME) != "tensormap_and_ringbuffer") GTEST_SKIP();
    ColdKernelRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    auto env = test_runtime_env();
    auto initialize = [&] {
        return simpler_kernel_mode_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, 1
        );
    };

    // Each ring is legal, but the aggregate window exceeds the runtime's index range.
    env.ring_task_window[0] = env.ring_task_window[1] = uint64_t{1} << 30;
    ASSERT_NO_THROW(env.validate());
    const auto allocations = control().allocations;
    const auto uploads = control().uploads.size();
    EXPECT_EQ(initialize(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.layout(), nullptr);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_EQ(control().uploads.size(), uploads);
    EXPECT_EQ(runner.device_id(), -1);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::New);
    EXPECT_EQ(runner.reservations(), 0u);

    env = test_runtime_env();
    env.ring_heap[0] = 2 * kUnit;
    ASSERT_EQ(initialize(), 0);
    env.ring_heap[0] = 0;
    const auto *layout = runner.layout();
    ASSERT_NE(layout, nullptr);
    const auto *heap = find_pipeline_resource(runner.kernel_contract(), PTO_PIPELINE_GM_HEAP);
    ASSERT_NE(heap, nullptr);
    EXPECT_EQ(heap->bytes_per_copy, 5 * kUnit);
    EXPECT_EQ(runner.bank_region_size(0, 0), heap->bytes_per_copy);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    for (const bool caller_owned : {false, true}) {
        SCOPED_TRACE(caller_owned);
        Attempt attempt(runner, 0, 94001 + static_cast<uint64_t>(caller_owned));
        use_caller_preparation(attempt);
        attempt.caller_owned = caller_owned;
        ASSERT_EQ(attempt.prepare(), 0);
        EXPECT_EQ(runner.layout(), layout);
        EXPECT_EQ(runner.bank_region_size(0, 0), 5 * kUnit);
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        EXPECT_TRUE(attempt.empty());
    }
}

TEST_F(NativeAdmissionTest, KernelInitialSharedStateReservationPrecedesTheFirstActivePrepare) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 3), 0);
    Runtime empty_runtime;
    const size_t extent = sizeof(RuntimeSharedState);
    RecordProperty("runtime_device_extent", static_cast<int>(extent));
    RecordProperty(
        "runtime_initialized_prefix", static_cast<int>(runtime_device_initialized_prefix_size(empty_runtime))
    );
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const auto &args = runner.result_storage(slot).args;
        EXPECT_NE(args.shared_state, nullptr);
        EXPECT_EQ(args.runtime_upload_source, nullptr);
        EXPECT_EQ(args.runtime_upload_bytes, 0u);
        EXPECT_TRUE(args.workers_initialized);
        EXPECT_EQ(uploads_to(args.shared_state), 1u);
    }
    EXPECT_EQ(runner.result_storage(2).args.shared_state, nullptr);
    const auto initial_shared_state = runner.result_storage().args.shared_state;
    const auto initial_events = control().event_create_calls;
    const auto allocations = static_cast<size_t>(std::count_if(
        control().allocated_device_blocks.begin(), control().allocated_device_blocks.end(),
        [extent](const auto &block) {
            return block.second == extent;
        }
    ));
    const auto pinned_allocations = control().host_allocations;
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt attempt(runner, 0, 10100);
    use_caller_preparation(attempt);
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(attempt.prepare(), 0);
    auto &owner = runner.result_storage().args;
    EXPECT_EQ(owner.shared_state, initial_shared_state);
    EXPECT_EQ(
        static_cast<size_t>(std::count_if(
            control().allocated_device_blocks.begin(), control().allocated_device_blocks.end(),
            [extent](const auto &block) {
                return block.second == extent;
            }
        )),
        allocations
    );
    RecordProperty("first_prepare_metadata_bytes", static_cast<int>(owner.runtime_upload_bytes));
    if (owner.runtime_upload_bytes != 0) {
        EXPECT_NE(owner.runtime_upload_source, nullptr);
        // A device snapshot grows the prerequisite buffer to hold the image
        // body as well. Only the final pinned source may survive preparation.
        EXPECT_EQ(control().host_allocations, pinned_allocations + 1 + (owner.device_snapshot != nullptr));
        EXPECT_EQ(control().live_host_allocations, 1u);
    } else {
        EXPECT_EQ(owner.runtime_upload_source, nullptr);
        EXPECT_EQ(control().host_allocations, pinned_allocations);
    }
    EXPECT_TRUE(owner.workers_initialized);
    EXPECT_EQ(control().capture_mode_exchanges, 0u);
    EXPECT_EQ(uploads_to(owner.shared_state), 1u);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const std::weak_ptr<const PreparedRunResources> backing = state->prepared_execution->prepared_use->resources();
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    control().recording_active = false;
    EXPECT_EQ(control().event_create_calls, initial_events);
    EXPECT_FALSE(backing.expired());
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);

    EXPECT_TRUE(backing.expired());
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, ProgramReservesSharedStateButNeverAnExternalDescriptor) {
    ColdKernelRunner runner;
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    ASSERT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, nullptr, 0
        ),
        0
    );
    EXPECT_EQ(runner.result_storage().args.runtime_upload_source, nullptr);
    EXPECT_EQ(control().host_allocations, 0u);
    Attempt attempt(runner, 0, 10101);
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_NE(runner.result_storage().args.shared_state, nullptr);
    // A5 HBG may require a pinned calendar metadata source. It does not hold
    // a Runtime descriptor, and the descriptor itself is exclusively RTS-owned.
    ASSERT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
    const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    auto &helper = state->active_execution->prepared->kernel_args;
    const auto *header = static_cast<const KernelArgs *>(helper.launch_payload());
    ASSERT_NE(header, nullptr);
    EXPECT_EQ(header->runtime_section.descriptor_offset, LAUNCH_ENVELOPE_HEADER_BYTES);
    EXPECT_EQ(header->runtime_section.packet_bytes, helper.launch_payload_bytes());
    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*header), nullptr);
    if (std::string_view(SIMPLER_RUNTIME_NAME) == "tensormap_and_ringbuffer") {
        ASSERT_EQ(view.entry_args().tensor_count, 1u);
        ChipTensor tensor{};
        std::memcpy(
            &tensor, reinterpret_cast<const unsigned char *>(header) + view.entry_args().offset, sizeof(tensor)
        );
        EXPECT_EQ(tensor.address_space, AddressSpace::DEVICE);
        EXPECT_NE(tensor.buffer.addr, reinterpret_cast<uint64_t>(attempt.bytes.data()));
        EXPECT_NE(tensor.buffer.addr, 0u);
        EXPECT_EQ(tensor.buffer.size, attempt.bytes.size());
    }
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, ProgramEntryCountsComeFromBindingNotRegisteredSignature) {
    if (std::string_view(SIMPLER_RUNTIME_NAME) != "tensormap_and_ringbuffer") GTEST_SKIP();
    for (bool with_tensor : {false, true}) {
        SCOPED_TRACE(with_tensor);
        ColdKernelRunner runner;
        runner.set_test_signature(
            with_tensor ? std::vector<ArgDirection>{ArgDirection::IN} : std::vector<ArgDirection>{}
        );
        control().loader_start_rc = 0;
        const uint8_t binary = 1;
        const auto env = test_runtime_env();
        ASSERT_EQ(
            simpler_init(
                &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(),
                aicore_executor.size(), &binary, 1, &env, nullptr, 0
            ),
            0
        );
        Attempt attempt(runner, 0, 10102);
        if (!with_tensor) attempt.args.clear();
        const int scalars = with_tensor ? 10 : 14;
        for (int i = 0; i < scalars; ++i)
            attempt.args.add_scalar(100u + i);
        ASSERT_EQ(attempt.prepare(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, attempt.storage), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        auto &helper = state->active_execution->prepared->kernel_args;
        const auto *header = static_cast<const KernelArgs *>(helper.launch_payload());
        ASSERT_NE(header, nullptr);
        RuntimeLaunchView view;
        ASSERT_NE(view.bind(*header), nullptr);
        ASSERT_EQ(view.entry_args().tensor_count, with_tensor ? 1u : 0u);
        ASSERT_EQ(view.entry_args().scalar_count, static_cast<uint32_t>(scalars));
        auto *payload = reinterpret_cast<const unsigned char *>(header) + view.entry_args().offset;
        for (int i = 0; i < scalars; ++i) {
            uint64_t scalar{};
            std::memcpy(&scalar, payload + (with_tensor ? sizeof(ChipTensor) : 0) + i * sizeof(scalar), sizeof(scalar));
            EXPECT_EQ(scalar, 100u + i);
        }
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, KernelEmptySignatureStillRejectsUndeclaredScalars) {
    if (std::string_view(SIMPLER_RUNTIME_NAME) != "tensormap_and_ringbuffer") GTEST_SKIP();
    ColdKernelRunner runner;
    runner.set_test_signature({});
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 1), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt attempt(runner, 0, 10103);
    attempt.caller_owned = true;
    attempt.args.clear();
    attempt.args.add_scalar(100);
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    if (!attempt.empty()) EXPECT_TRUE(attempt.consume_release());
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, KernelRuntimeAllocationFailureRetainsEarlierGrantedBackingForCheckedClose) {
    ColdKernelRunner runner;
    constexpr uint32_t grant = 3;
    control().fail_allocation = 2;
    EXPECT_EQ(initialize_cold_kernel_runner(runner, grant), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.layout(), nullptr);
    EXPECT_EQ(runner.kernel_contract().resource_count, 0u);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    for (uint32_t slot = 0; slot < grant; ++slot) {
        EXPECT_EQ(runner.result_region(slot).device_ptr, nullptr);
        EXPECT_FALSE(runner.result_region(slot).initialized);
    }
    auto &owner = runner.result_storage(0).args;
    ASSERT_NE(owner.shared_state, nullptr);
    EXPECT_EQ(owner.runtime_upload_source, nullptr);
    EXPECT_EQ(runner.result_storage(1).args.shared_state, nullptr);
    EXPECT_EQ(runner.result_storage(2).args.shared_state, nullptr);
    RuntimeSharedState *retained = owner.shared_state;
    auto restore = RAIIScopeGuard([] {
        control().selected_free_rc = 0;
    });
    control().selected_free = retained;
    control().selected_free_rc = -761;
    EXPECT_EQ(runner.finalize(), -761);
    EXPECT_EQ(owner.shared_state, retained);
    EXPECT_GT(control().bytes, 0u);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_EQ(control().bytes, 0u);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, KernelMetadataAllocationFailurePreservesSharedStateForCheckedClose) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    auto &owner = runner.result_storage().args;
    RuntimeSharedState *retained = owner.shared_state;
    ASSERT_NE(retained, nullptr);
    auto restore = RAIIScopeGuard([] {
        control().host_alloc_rc = 0;
        control().selected_free_rc = 0;
    });
    control().host_alloc_rc = -762;
    EXPECT_EQ(runner.reserve_metadata(0, 128), -762);
    EXPECT_EQ(owner.shared_state, retained);
    EXPECT_EQ(owner.runtime_upload_source, nullptr);
    EXPECT_TRUE(owner.workers_initialized);
    control().host_alloc_rc = 0;
    control().selected_free = retained;
    control().selected_free_rc = -763;
    EXPECT_EQ(runner.finalize(), -763);
    EXPECT_EQ(owner.shared_state, retained);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, KernelPinnedMetadataFreeFailureRetainsTheSameSourceForCheckedRetry) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.reserve_metadata(0, 128), 0);
    auto &owner = runner.result_storage().args;
    void *retained = owner.runtime_upload_source;
    const auto bytes = owner.runtime_upload_bytes;
    ASSERT_NE(retained, nullptr);
    auto restore = RAIIScopeGuard([] {
        control().selected_host_free_rc = 0;
    });
    control().selected_host_free = retained;
    control().selected_host_free_rc = -764;
    EXPECT_EQ(runner.finalize(), -764);
    EXPECT_EQ(owner.runtime_upload_source, retained);
    EXPECT_EQ(owner.runtime_upload_bytes, bytes);
    EXPECT_EQ(control().live_host_allocations, 1u);
    control().selected_host_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().selected_host_free_attempts, 2u);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(NativeAdmissionTest, RetainedRuntimeGenerationKeepsItsRtsSnapshotThroughSlotReuse) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt first(runner, 0, 10102);
    use_caller_preparation(first);
    ASSERT_EQ(first.prepare(), 0);
    auto &old_args = runner.result_storage().args;
    RuntimeSharedState *old_runtime = old_args.shared_state;
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, first.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, first.storage, &caller), 0);
    control().recording_active = false;
    ASSERT_EQ(control().aicpu_argument_copies.size(), 1u);
    const auto &snapshot = control().aicpu_argument_copies.front();
    ASSERT_GT(snapshot.size(), sizeof(KernelArgs));
    const auto expected = snapshot;
    Attempt next(runner, 0, 10103);
    use_caller_preparation(next);
    ASSERT_EQ(next.prepare(), 0);
    auto next_cleanup = RAIIScopeGuard([&] {
        (void)simpler_finalize_run(&runner, next.storage);
    });
    EXPECT_NE(runner.result_storage().args.shared_state, old_runtime);
    EXPECT_EQ(snapshot, expected);
    EXPECT_EQ(old_args.shared_state, old_runtime);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
    next_cleanup.dismiss();
    EXPECT_EQ(snapshot, expected);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, FiveLiveCallerRunsKeepDistinctRtsSnapshotsUntilFinalization) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    const size_t downloads_before = control().d2h_calls;
    std::vector<std::unique_ptr<Attempt>> runs;
    std::vector<RuntimeSharedState *> runtimes;
    std::vector<std::vector<uint8_t>> snapshots;
    int caller;
    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        runs.clear();
    });
    // These are CPU transport leaves; ACTIVE here is not an SDK allocation proof.
    control().recording_active = true;
    for (uint64_t index = 0; index < 5; ++index) {
        const uint32_t slot = static_cast<uint32_t>(index % 2);
        // A different extent changes the actual serialized tensor descriptor,
        // not just a pointer or a constant prefix of the upload source.
        auto &attempt = *runs.emplace_back(std::make_unique<Attempt>(runner, slot, 10120 + index, 16 + index));
        attempt.bytes.front() = static_cast<uint8_t>(0x20 + index);
        use_caller_preparation(attempt);
        ASSERT_EQ(attempt.prepare(), 0) << index;
        EXPECT_EQ(control().capture_mode_exchanges, 0u) << index;
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        EXPECT_EQ(state->prepared_execution->kernel_args.args.run_result_data_base, 0u) << index;
        EXPECT_EQ(runner.outstanding_result_count(), 0u);
        auto &args = runner.result_storage(slot).args;
        EXPECT_EQ(std::count(runtimes.begin(), runtimes.end(), args.shared_state), 0);

        runtimes.push_back(args.shared_state);

        ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0) << index;
        ASSERT_EQ(control().aicpu_argument_copies.size(), index + 1);
        const auto &copy = control().aicpu_argument_copies.back();
        ASSERT_GT(copy.size(), sizeof(KernelArgs));
        snapshots.push_back(copy);
        for (size_t old = 0; old + 1 < snapshots.size(); ++old)
            EXPECT_NE(snapshots[old], snapshots.back()) << "distinct tensor descriptor " << index;
        EXPECT_EQ(control().aicpu_argument_copies, snapshots) << "after preparing generation " << index;
    }
    control().recording_active = false;
    for (auto &run : runs) {
        ASSERT_EQ(simpler_finalize_run(&runner, run->storage), 0);
    }
    runs.clear();
    EXPECT_EQ(control().d2h_calls, downloads_before);
    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
    cleanup.dismiss();
}

static size_t mandatory_kernel_bytes() {
    ColdKernelRunner sizing;
    EXPECT_EQ(initialize_cold_kernel_runner(sizing, 2), 0);
    const size_t bytes = control().bytes - sizing.spare_count() * sizeof(RuntimeSharedState);
    EXPECT_EQ(sizing.finalize(), 0);
    EXPECT_EQ(control().bytes, 0u);
    return bytes;
}

TEST_F(NativeAdmissionTest, PrivateWorkerInitializationFailureLeavesThePreparedPeerUsable) {
    ColdKernelRunner runner;
    // Limit initialization to the mandatory generations to exercise expansion.
    const auto limit = control().ceiling;
    control().ceiling = mandatory_kernel_bytes();
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.spare_count(), 0u);
    control().ceiling = limit;
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt old(runner, 1, 10130), peer(runner, 0, 10131), replacement(runner, 1, 10132);
    use_caller_preparation(old);
    use_caller_preparation(peer);
    use_caller_preparation(replacement);
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, old.storage);
        (void)simpler_finalize_run(&runner, peer.storage);
        (void)simpler_finalize_run(&runner, replacement.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(old.prepare(), 0);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, old.storage, &caller), 0);
    ASSERT_EQ(peer.prepare(), 0);
    control().stream_sync_rc = -872;
    ASSERT_EQ(replacement.prepare(), -872);
    ASSERT_TRUE(replacement.consume_release());
    control().stream_sync_rc = 0;
    EXPECT_EQ(control().capture_mode_exchanges, 0u);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, peer.storage, &caller), 0);
    control().recording_active = false;
    ASSERT_EQ(simpler_finalize_run(&runner, peer.storage), 0);

    ASSERT_EQ(simpler_finalize_run(&runner, old.storage), 0);

    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0u);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, SpareWorkerBatchRetainsPendingStorageOnPartialFailure) {
    ColdKernelRunner runner;
    control().fail_async_memset = 2;
    if constexpr (PLATFORM_BATCH_SPARE_WORKER_CLEARS) {
        ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), -872);
        EXPECT_EQ(control().async_memset_calls, 2u);
        control().stream_sync_rc = -873;
        EXPECT_NE(runner.finalize(), 0);
        EXPECT_GE(control().bytes, sizeof(RuntimeSharedState));
        control().stream_sync_rc = 0;
    } else {
        ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
        EXPECT_EQ(control().async_memset_calls, 0u);
    }
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, KernelInitPrioritizesMandatoryResourcesBeforeSpares) {
    const size_t mandatory_bytes = mandatory_kernel_bytes();
    ASSERT_GT(mandatory_bytes, 0u);
    control().ceiling = mandatory_bytes;
    control().allocation_failure_rc = 207001;
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 3), 0);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        EXPECT_NE(runner.result_storage(slot).args.shared_state, nullptr);
        EXPECT_EQ(runner.result_region(slot).device_ptr, nullptr);
    }
    EXPECT_EQ(control().bytes, mandatory_bytes);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, NativeDiagnosticPrepareBeforeBeginInitializesRotatedResult) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

    int caller;
    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
    });
    Attempt first(runner, 0, 10300);
    use_caller_preparation(first);
    ASSERT_EQ(first.prepare(), 0);
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, first.storage, &caller), 0);
    control().recording_active = false;
    const size_t allocations = control().allocations;
    Attempt next(runner, 0, 10301);
    use_caller_preparation(next);
    next.config.enable_pmu = 1;
    diagnostic_path = "requested-result";
    std::strcpy(next.config.output_prefix, diagnostic_path.c_str());
    const auto record_allocations = [] {
        return std::count_if(
            control().allocated_device_blocks.begin(), control().allocated_device_blocks.end(), [](const auto &entry) {
                return entry.second == sizeof(NativeInvocationResultStorage);
            }
        );
    };
    const auto records_before = record_allocations();
    const auto exchanges = control().capture_mode_exchanges;
    ASSERT_FALSE(control().recording_active);
    ASSERT_EQ(next.prepare(), 0);
    EXPECT_EQ(record_allocations(), records_before + 1);
    EXPECT_GE(control().allocations, allocations);
    EXPECT_EQ(control().capture_mode_exchanges, exchanges);
    ASSERT_EQ(simpler_finalize_run(&runner, next.storage), 0);
    std::array<DeviceRunnerBase::NativeRunReservationRow, 2> reservations{};
    EXPECT_EQ(runner.snapshot_native_run_reservations(reservations.data(), reservations.size()), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    EXPECT_EQ(runner.finalize(), 0);
    // The dedicated DFX reader switches its own mode and restores it when
    // joined. Preparation and teardown leave the caller's capture mode alone.
    EXPECT_EQ(control().capture_mode_exchanges, exchanges);
    EXPECT_EQ(control().reader_capture_mode_exchanges, 2u);
}

TEST_F(NativeAdmissionTest, FailedEagerResultAllocationCannotBecomeUsableBeforeCheckedFree) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

    int caller;
    auto cleanup = RAIIScopeGuard([&] {
        control().failed_allocation_bytes = 0;
        control().selected_free_rc = 0;
        control().recording_active = false;
    });
    Attempt old(runner, 0, 10310);
    use_caller_preparation(old);
    ASSERT_EQ(old.prepare(), 0);
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, old.storage, &caller), 0);
    control().recording_active = false;
    control().failed_allocation_bytes = sizeof(NativeInvocationResultStorage);
    control().allocation_failure_with_storage = true;
    control().allocation_failure_rc = -747;
    {
        Attempt failed(runner, 0, 10311);
        failed.args.tensor(0).address_space = AddressSpace::DEVICE;
        failed.args.tensor(0).transfer = TensorTransfer::NONE;
        failed.config.enable_pmu = 1;
        std::strcpy(failed.config.output_prefix, "requested-eager-result");
        ASSERT_EQ(failed.prepare(), -747);
        void *failed_address = runner.pending_failed_result_ptr();
        ASSERT_NE(failed_address, nullptr);
        EXPECT_EQ(uploads_to(failed_address), 0u);
        control().failed_allocation_bytes = 0;
        // The failed allocation is not a result; the next acquire performs the
        // checked free. The selected failure keeps it pending for that retry.
        control().selected_free = failed_address;
        control().selected_free_rc = -751;
        EXPECT_TRUE(failed.consume_release());
    }
    EXPECT_EQ(control().selected_free_attempts, 0u);
    {
        Attempt retry(runner, 0, 10312);
        retry.args.tensor(0).address_space = AddressSpace::DEVICE;
        retry.args.tensor(0).transfer = TensorTransfer::NONE;
        retry.config.enable_pmu = 1;
        std::strcpy(retry.config.output_prefix, "requested-eager-result");
        EXPECT_EQ(retry.prepare(), -751);
        EXPECT_EQ(control().selected_free_attempts, 1u);
        EXPECT_TRUE(retry.consume_release());
    }
    control().selected_free_rc = 0;
    {
        Attempt retry(runner, 0, 10313);
        retry.args.tensor(0).address_space = AddressSpace::DEVICE;
        retry.args.tensor(0).transfer = TensorTransfer::NONE;
        retry.config.enable_pmu = 1;
        std::strcpy(retry.config.output_prefix, "requested-eager-result");
        ASSERT_EQ(retry.prepare(), 0);
        EXPECT_TRUE(runner.result_region().initialized);
        EXPECT_EQ(control().selected_free_attempts, 2u);
        ASSERT_EQ(simpler_finalize_run(&runner, retry.storage), 0);
    }
    ASSERT_EQ(simpler_finalize_run(&runner, old.storage), 0);

    EXPECT_EQ(runner.finalize(), 0);
    cleanup.dismiss();
}

static void *fail_result_allocation(Runner &runner, uint64_t epoch = 1) {
    control().failed_allocation_bytes = sizeof(NativeInvocationResultStorage);
    control().allocation_failure_with_storage = true;
    control().allocation_failure_rc = -747;
    EXPECT_EQ(runner.prepare_result(0, epoch), PTO_RUNTIME_ERR_INTERNAL);
    control().failed_allocation_bytes = 0;
    return runner.result_region().device_ptr;
}

TEST_F(NativeAdmissionTest, AFailedResultFreeOnOneSlotDoesNotBlockAnotherSlot) {
    Runner runner;
    void *failed = fail_result_allocation(runner, 20001);
    ASSERT_NE(failed, nullptr);
    // Releasing the failed preparation moves its allocation to the pool's
    // checked-free list for slot 0.
    EXPECT_EQ(runner.close_result(0), 0);
    EXPECT_EQ(runner.pending_failed_result_ptr(), failed);
    control().selected_free = failed;
    control().selected_free_rc = -751;
    // A different slot must not inherit slot 0's failed free.
    ASSERT_EQ(runner.prepare_result(1, 20002), 0);
    EXPECT_EQ(control().selected_free_attempts, 0u);
    EXPECT_TRUE(runner.result_region(1).initialized);
    // Slot 0 retries its pending free and fails.
    EXPECT_EQ(runner.prepare_result(0, 20003), -751);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    control().selected_free_rc = 0;
    ASSERT_EQ(runner.prepare_result(0, 20004), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, RetryingTheSamePreparationFreesTheFailedAllocationBeforeInitialization) {
    Runner runner;
    auto cleanup = RAIIScopeGuard([&] {
        control().selected_free_rc = 0;
        control().failed_allocation_bytes = 0;
    });
    void *failed = fail_result_allocation(runner);
    ASSERT_NE(failed, nullptr);
    control().selected_free = failed;
    control().selected_free_rc = -751;
    EXPECT_EQ(runner.prepare_result(), -751);
    EXPECT_EQ(control().selected_free_attempts, 1u);
    EXPECT_EQ(uploads_to(failed), 0u);
    EXPECT_FALSE(runner.result_region().initialized);
    control().selected_free_rc = 0;
    ASSERT_EQ(runner.prepare_result(), 0);
    EXPECT_EQ(control().selected_free_attempts, 2u);
    EXPECT_TRUE(runner.result_region().initialized);
    EXPECT_EQ(runner.close_result(), 0);
}

TEST_F(NativeAdmissionTest, FailedDeferredFreeAllocationLeavesTheOriginalLeaseRetryable) {
    Runner runner;
    void *failed = fail_result_allocation(runner);
    ASSERT_NE(failed, nullptr);
    refuse_next_host_allocation = true;
    const int rc = runner.close_result();
    EXPECT_FALSE(std::exchange(refuse_next_host_allocation, false));
    EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.result_region().device_ptr, failed);
    EXPECT_EQ(runner.pending_failed_result_ptr(), nullptr);
    ASSERT_EQ(runner.close_result(), 0);
    EXPECT_FALSE(runner.result_region().found);
    EXPECT_EQ(runner.pending_failed_result_ptr(), failed);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, KernelInitWithoutDiagnosticsDoesNotAllocateResultStorage) {
    ColdKernelRunner runner;
    control().failed_allocation_bytes = sizeof(NativeInvocationResultStorage);
    control().allocation_failure_rc = -747;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        EXPECT_NE(runner.result_storage(slot).args.shared_state, nullptr);
        EXPECT_EQ(runner.result_region(slot).device_ptr, nullptr);
    }
    EXPECT_NE(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    control().failed_allocation_bytes = 0;
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ProgramKeepsItsRecordAndPreservesAllocationFailureContract) {
    FencedCompletionRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    control().failed_allocation_bytes = sizeof(NativeInvocationResultStorage);
    control().allocation_failure_rc = -752;
    {
        Attempt failed(runner, 0, 10320);
        EXPECT_EQ(failed.prepare(), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_TRUE(failed.consume_release());
        EXPECT_EQ(runner.result_region().device_ptr, nullptr);
    }
    control().failed_allocation_bytes = 0;
    {
        Attempt succeeding(runner, 0, 10321);
        ASSERT_EQ(succeeding.prepare(), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(succeeding.storage);
        EXPECT_NE(state->prepared_execution->kernel_args.args.run_result_data_base, 0u);
        EXPECT_EQ(simpler_finalize_run(&runner, succeeding.storage), 0);
    }
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ProgramResultCopyFailureKeepsItsRawCodeAndValidBackingForRetry) {
    class FailedCopyRunner : public FencedCompletionRunner {
    public:
        int prepare_execution(
            Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
            std::unique_ptr<PreparedExecution> *out
        ) override {
            control().copy_rc = std::exchange(copy_failure, 0);
            auto reset = RAIIScopeGuard([] {
                control().copy_rc = 0;
            });
            return FencedCompletionRunner::prepare_execution(runtime, config, slot, identity, out);
        }
        int copy_failure{-753};
    } runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    void *backing = nullptr;
    {
        Attempt failed(runner, 0, 10322);
        EXPECT_EQ(failed.prepare(), -753);
        backing = runner.idle_result_ptr();
        ASSERT_NE(backing, nullptr);
        EXPECT_FALSE(runner.idle_result_initialized());
        ASSERT_FALSE(control().uploads.empty());
        EXPECT_EQ(control().uploads.back().first, backing);
        EXPECT_TRUE(failed.consume_release());
    }
    EXPECT_EQ(runner.idle_result_ptr(), backing);
    {
        Attempt succeeding(runner, 0, 10323);
        ASSERT_EQ(succeeding.prepare(), 0);
        const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(succeeding.storage);
        EXPECT_EQ(
            state->prepared_execution->kernel_args.args.run_result_data_base, reinterpret_cast<uint64_t>(backing)
        );
        EXPECT_EQ(runner.result_region().device_ptr, backing);
        EXPECT_TRUE(runner.result_region().initialized);
        EXPECT_EQ(simpler_finalize_run(&runner, succeeding.storage), 0);
    }
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, DefaultAllocatorReturnsNullButTracksFailedNonNullOutput) {
    class CheckedRunner : public Runner {
    public:
        int checked_free(void *address) { return mem_alloc_.free(address); }
    } runner;
    control().failed_allocation_bytes = 64;
    control().allocation_failure_rc = -749;
    control().allocation_failure_with_storage = true;
    EXPECT_EQ(runner.allocate_tensor(64), nullptr);
    ASSERT_FALSE(control().allocated_device_blocks.empty());
    void *address = control().allocated_device_blocks.back().first;
    control().selected_free = address;
    control().selected_free_rc = -750;
    EXPECT_EQ(runner.checked_free(address), -750);
    EXPECT_EQ(control().bytes, 64u);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.checked_free(address), 0);
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, NoRecordKernelAcceptsZeroMetadataAndRejectsInvalidSlot) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    KernelArgsHelper args;
    const size_t allocations = control().allocations;
    EXPECT_EQ(runner.ensure_device_run_result_region(NativeRunIdentity{}, args, {}), 0);
    EXPECT_NE(runner.ensure_device_run_result_region(NativeRunIdentity{1, 1, 2}, args, {}), 0);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_EQ(runner.outstanding_result_count(), 0u);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, DiagnosticResultCopyFailureIsReportedOnlyWhenRequested) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    EXPECT_EQ(runner.result_region().device_ptr, nullptr);

    // Finish any first-use bootstrap before directing the fault at the
    // diagnostic result. These transfers can have the same size.
    Attempt warm(runner, 0, 10322);
    use_caller_preparation(warm);
    ASSERT_EQ(warm.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, warm.storage), 0);
    control().copy_rc = 207001;
    control().copy_error_bytes = sizeof(NativeInvocationResultStorage);
    Attempt attempt(runner, 0, 10323);
    use_caller_preparation(attempt);
    attempt.config.enable_pmu = 1;
    std::strcpy(attempt.config.output_prefix, "requested-result-copy");
    EXPECT_EQ(attempt.prepare(), 207001);
    EXPECT_NE(runner.idle_result_ptr(), nullptr);
    EXPECT_FALSE(runner.idle_result_initialized());
    EXPECT_TRUE(attempt.consume_release());
    control().copy_rc = 0;
    control().copy_error_bytes = 0;
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, NativeDiagnosticPrepareReusesResultBackingAndKeepsReplayEvidence) {
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 3), 0);
    EXPECT_EQ(runner.outstanding_result_count(), 0u);
    for (uint32_t slot = 0; slot < 3; ++slot)
        EXPECT_EQ(runner.result_region(slot).device_ptr, nullptr);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    diagnostic_path = "kernel-initial-result-history";
    ASSERT_TRUE(std::filesystem::create_directory(diagnostic_path));
    {
        Attempt setup(runner, 0, 10007);
        setup.args.tensor(0).address_space = AddressSpace::DEVICE;
        setup.args.tensor(0).transfer = TensorTransfer::NONE;
        setup.config.enable_pmu = 1;
        std::strcpy(setup.config.output_prefix, diagnostic_path.c_str());
        ASSERT_EQ(setup.prepare(), 0);
        ASSERT_NE(runner.result_region().device_ptr, nullptr);
        ASSERT_EQ(simpler_finalize_run(&runner, setup.storage), 0);
    }
    void *initial_result = runner.idle_result_ptr();
    ASSERT_NE(initial_result, nullptr);
    const size_t uploads_before = uploads_to(initial_result);
    if (initial_result != nullptr) {
        auto &evidence = static_cast<NativeInvocationResultStorage *>(initial_result)->evidence;
        const uint8_t payload[] = {0x5a, 0xa6};
        evidence.begin_after_exit();
        evidence.complete({DeviceRunVerdict::Error, -744, DeviceRunCodeSource::Header}, payload, sizeof(payload), true);
    }
    const size_t initial_events = control().event_create_calls;
    const size_t initial_binaries = control().binary_register_calls;
    Attempt attempt(runner, 0, 10008);
    use_caller_preparation(attempt);
    attempt.config.enable_pmu = 1;
    std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    ASSERT_FALSE(control().recording_active);
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_EQ(runner.outstanding_result_count(), 1u);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    EXPECT_EQ(
        state->prepared_execution->kernel_args.args.run_result_data_base, reinterpret_cast<uint64_t>(initial_result)
    );
    EXPECT_EQ(uploads_to(runner.result_region().device_ptr), uploads_before + 1);
    EXPECT_EQ(control().event_create_calls, initial_events);
    EXPECT_EQ(control().binary_register_calls, initial_binaries);
    if (initial_result != nullptr) {
        const auto evidence = static_cast<NativeInvocationResultStorage *>(initial_result)->evidence.read_after_exit();
        EXPECT_EQ(evidence.kind, NativeInvocationEvidence::Kind::Error);
        EXPECT_EQ(evidence.terminal.code, -744);
        EXPECT_EQ(evidence.fault_count, 1u);
    }
    int caller;
    const std::weak_ptr<const PreparedRunResources> backing = state->prepared_execution->prepared_use->resources();
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    control().recording_active = false;
    EXPECT_FALSE(backing.expired());
    EXPECT_EQ(state->active_execution->prepared->kernel_args.run_result->lease.device_ptr(), initial_result);
    EXPECT_EQ(uploads_to(initial_result), uploads_before + 1);
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);

    EXPECT_TRUE(backing.expired());
    EXPECT_EQ(runner.finalize(), 0);
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, KernelCapturePreparesColdSlotBeforeRecording) {
    ColdKernelRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(3));
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    ASSERT_EQ(
        simpler_kernel_mode_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, 1
        ),
        0
    );
    EXPECT_EQ(control().binary_register_calls, 1u);
    const size_t bootstrap_events = static_cast<size_t>(KernelEventKind::Count) + 5u * 2u;
    EXPECT_EQ(control().event_create_calls, bootstrap_events);
    EXPECT_TRUE(runner.set_run_resource_grant(3));
    EXPECT_FALSE(runner.set_run_resource_grant(2));
    EXPECT_EQ(control().event_create_calls, bootstrap_events);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt attempt(runner, 2, 9984);
    use_caller_preparation(attempt);
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_TRUE(runner.result_storage(2).args.workers_initialized);
    EXPECT_EQ(control().event_create_calls, bootstrap_events + 5u);
    const auto allocations = control().allocations;
    int caller;

    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    EXPECT_EQ(control().binary_register_calls, 1u);
    EXPECT_EQ(control().event_create_calls, bootstrap_events + 5u);
    EXPECT_EQ(control().allocations, allocations);
    control().recording_active = false;
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_events, 0u);
}

TEST_F(NativeAdmissionTest, FailedFixedResourceCreationKeepsHandlesThroughCheckedCloseRetry) {
    ColdKernelRunner runner;
    ASSERT_TRUE(runner.set_run_resource_grant(2));
    control().loader_start_rc = 0;
    control().fail_event_create = static_cast<size_t>(KernelEventKind::Count) + 3u;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    EXPECT_EQ(
        simpler_kernel_mode_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, 1
        ),
        -4210
    );
    const size_t held = control().live_events;
    EXPECT_EQ(held, static_cast<size_t>(KernelEventKind::Count) + 2u);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    control().event_destroy_rc = -4211;
    EXPECT_EQ(runner.finalize(), -4211);
    EXPECT_EQ(control().live_events, held);
    control().event_destroy_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_events, 0u);
    EXPECT_EQ(control().event_create_calls, static_cast<size_t>(KernelEventKind::Count) + 3u);
}

// Common CAPI/owner execution with actual architecture control helpers; only
// HAL, RTS and the device loader response are CPU leaves in this target.
class ContextControlRunner : public ColdKernelRunner {
public:
    void *observed_control_stream{nullptr};
    size_t prepare_arch_calls{0};
    uint64_t ctrl_table() const { return aicore_ctrl_reg_table_dev_; }
    bool ctrl_committed() const { return aicore_ctrl_reg_table_committed_; }
    void *hidden_control_stream() const { return kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu); }
    int warm_controls() {
        const rtStream_t stream =
            execution_mode_latch().is_kernel() ? static_cast<rtStream_t>(hidden_control_stream()) : stream_aicpu_;
        return prepare_kernel_arch_context(stream);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        const int rc = warm_controls();
        if (rc != 0) return rc;
        std::vector<int32_t> allowed;
        if (!selected(allowed)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        runtime.set_aicpu_thread_num(static_cast<int>(allowed.size()));
        for (size_t i = 0; i < allowed.size(); ++i)
            runtime.get_aicpu_allowed_cpus()[i] = allowed[i];
        runtime.set_aicpu_allowed_cpu_count(static_cast<int32_t>(allowed.size()));
        const int prepare_rc = FencedCompletionRunner::prepare_execution(runtime, config, slot, identity, out);
        if (prepare_rc != 0) return prepare_rc;
        (*out)->kernel_args.args.regs = ctrl_table();
#ifndef CONTEXT_ARCH_A5
        (*out)->kernel_args.args.ffts_base_addr = c2c_address;
#endif
        return 0;
    }
#ifdef CONTEXT_ARCH_A5
    void *scratch{nullptr};
    bool pending{false};
    simpler::a5::AicpuDeviceOccupancy occupancy{};
    simpler::a5::AicpuTopology topology{};
    bool selected(std::vector<int32_t> &allowed) const {
        simpler::a5::AicpuLaunchPlan plan;
        std::string error;
        if (!simpler::a5::build_aicpu_launch_plan(topology, plan, error)) return false;
        allowed = plan.allowed_cpus;
        return true;
    }
#else
    uint64_t c2c_address{0};
    bool c2c_valid{false};
    std::vector<simpler::a2a3::AicpuLogicalCpu> topology;
    bool selected(std::vector<int32_t> &allowed) const {
        const auto plan = simpler::a2a3::HbgThreadPlan::resolve(static_cast<int>(topology.size()), false);
        return plan.valid() && simpler::a2a3::compute_allowed_cpus(topology, plan.active_count, allowed);
    }
#endif
protected:
    int prepare_kernel_arch_context(rtStream_t stream) override {
        ++prepare_arch_calls;
        observed_control_stream = stream;
#ifdef CONTEXT_ARCH_A5
        int rc = simpler::a5::ensure_ctrl_table(
            mem_alloc_, device_id_, aicore_ctrl_reg_table_dev_, aicore_ctrl_reg_table_committed_
        );
        if (rc != 0 || occupancy.occupy_valid) return rc;
        rc = simpler::a5::query_device_aicpu_occupancy(mem_alloc_, load_aicpu_op_, stream, scratch, pending, occupancy);
        if (rc != 0) return rc;
        simpler::a5::detail::CpuTopologyData driver{};
        return simpler::a5::detail::build_aicpu_topology(occupancy, "CPU-control-fixture", false, driver, topology) ?
                   0 :
                   PTO_RUNTIME_ERR_INTERNAL;
#else
        int rc = simpler::a2a3::ensure_ctrl_table(
            mem_alloc_, device_id_, aicore_ctrl_reg_table_dev_, aicore_ctrl_reg_table_committed_
        );
        if (rc != 0) return rc;
        rc = simpler::a2a3::ensure_c2c_ctrl_address(c2c_address, c2c_valid);
        if (rc != 0) return rc;
        if (topology.empty() && !simpler::a2a3::probe_aicpu_topology(static_cast<uint32_t>(device_id_), topology))
            return PTO_RUNTIME_ERR_INTERNAL;
        return 0;
#endif
    }
    int release_arch_context_resources(bool abandon) override {
#ifdef CONTEXT_ARCH_A5
        if (abandon) {
            scratch = nullptr;
            pending = false;
            return 0;
        }
        return simpler::a5::release_aicpu_query_result(mem_alloc_, observed_control_stream, scratch, pending);
#else
        (void)abandon;
        return 0;
#endif
    }
};

namespace {
void install_topology_reply(int launch_rc = 0, int sync_rc = 0) {
    control().aicpu_payload = [launch_rc, sync_rc](void *, void *args, size_t bytes, const std::string &name) {
        if (name != "simpler_aicpu_query_topology") return 0;
#ifdef CONTEXT_ARCH_A5
        EXPECT_EQ(bytes, sizeof(AicpuTopologyQueryArgs));
        auto *query = static_cast<AicpuTopologyQueryArgs *>(args);
        auto *result = reinterpret_cast<AicpuTopologyQueryResult *>(query->result_addr);
        result->occupy_rc = result->pf_occupy_rc = result->os_sched_rc = 0;
        result->occupy = result->pf_occupy = result->os_sched = control().topology_mask;
#else
        (void)args;
        (void)bytes;
#endif
        control().stream_sync_rc = sync_rc;
        return launch_rc;
    };
}
}  // namespace

TEST_F(NativeAdmissionTest, KernelContextControlsPrecedeActivePrepareOnTheActualHiddenStream) {
    ContextControlRunner runner;
    control().topology_mask = 0xfu;
    install_topology_reply();
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    EXPECT_EQ(runner.prepare_arch_calls, 1u);
    EXPECT_TRUE(runner.ctrl_committed());
    EXPECT_NE(runner.ctrl_table(), 0u);
    EXPECT_NE(runner.observed_control_stream, nullptr);
    EXPECT_EQ(runner.observed_control_stream, runner.hidden_control_stream());
    const auto queries = control().ctrl_query_calls;
    const auto topology_queries = control().topology_query_calls;
    const auto c2c_queries = control().c2c_calls;
    const auto copies = control().uploads.size();
    const auto syncs = control().observed_streams.size();
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt attempt(runner, 0, 10020);
    use_caller_preparation(attempt);

    auto restore = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(attempt.prepare(), 0);
    auto *native = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    EXPECT_EQ(native->prepared_execution->kernel_args.args.regs, runner.ctrl_table());
    std::vector<int32_t> allowed;
    ASSERT_TRUE(runner.selected(allowed));
    ASSERT_EQ(allowed.size(), 4u);
    EXPECT_EQ(native->runtime->get_aicpu_thread_num(), 4);
    ASSERT_EQ(native->runtime->get_aicpu_allowed_cpu_count(), 4);
    for (size_t i = 0; i < allowed.size(); ++i)
        EXPECT_EQ(native->runtime->get_aicpu_allowed_cpus()[i], allowed[i]);
    EXPECT_EQ(control().ctrl_query_calls, queries);
    EXPECT_EQ(control().topology_query_calls, topology_queries);
    EXPECT_EQ(control().c2c_calls, c2c_queries);
    // Variable runtime uploads are separate from the fixed Ctrl image.
    EXPECT_EQ(uploads_to(reinterpret_cast<void *>(runner.ctrl_table())), 1u);
    EXPECT_GE(control().uploads.size(), copies);
    if (runner.result_storage().args.device_snapshot) {
        ASSERT_EQ(control().observed_streams.size(), syncs + 1);
        EXPECT_EQ(control().observed_streams.back(), runner.hidden_control_stream());
        ASSERT_EQ(control().private_upload_streams.size(), 1u);
        EXPECT_EQ(control().private_upload_streams.front(), runner.hidden_control_stream());
    } else {
        EXPECT_EQ(control().observed_streams.size(), syncs);
    }
    const auto prepared_syncs = control().observed_streams.size();
    int caller;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    EXPECT_EQ(control().observed_streams.size(), prepared_syncs);
    control().recording_active = false;
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, KernelContextControlFailurePoisonsAndRetainsTheExactFailedTable) {
    ContextControlRunner runner;
    install_topology_reply();
    auto restore = RAIIScopeGuard([&] {
        control().copy_rc = 0;
        control().free_rc = 0;
        control().selected_free_rc = 0;
        control().ctrl_query_hook = {};
    });
    control().ctrl_query_hook = [] {
        control().copy_rc = -812;
        control().free_rc = -813;
    };
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    const auto address = runner.ctrl_table();
    ASSERT_NE(address, 0u);
    EXPECT_FALSE(runner.ctrl_committed());
    control().ctrl_query_hook = {};
    control().copy_rc = control().free_rc = 0;
    control().selected_free = reinterpret_cast<void *>(address);
    control().selected_free_rc = -814;
    EXPECT_NE(runner.finalize(), 0);
    EXPECT_EQ(runner.ctrl_table(), address);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(runner.ctrl_table(), 0u);
}

TEST_F(NativeAdmissionTest, ProgramInitializationKeepsContextControlDiscoveryLazy) {
    ContextControlRunner runner;
    install_topology_reply();
    const uint8_t binary = 1;
    control().loader_start_rc = 0;
    ASSERT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, nullptr, nullptr, 0
        ),
        0
    );
    EXPECT_EQ(runner.prepare_arch_calls, 0u);
    EXPECT_EQ(control().ctrl_query_calls, 0u);
    EXPECT_EQ(control().topology_query_calls, 0u);
    EXPECT_EQ(control().c2c_calls, 0u);
    EXPECT_EQ(runner.warm_controls(), 0);
    EXPECT_TRUE(runner.ctrl_committed());
}

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, KernelTopologyUnknownWriterSurvivesUntilSameStreamProofAndCheckedFree) {
    ContextControlRunner runner;
    install_topology_reply(0, -817);
    auto restore = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        control().selected_free_rc = 0;
    });
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -817);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    void *address = runner.scratch;
    ASSERT_NE(address, nullptr);
    ASSERT_TRUE(runner.pending);
    control().selected_free = address;
    control().selected_free_rc = -818;
    const auto attempts = control().selected_free_attempts;
    EXPECT_EQ(runner.finalize(), -817);
    EXPECT_EQ(control().selected_free_attempts, attempts);
    EXPECT_EQ(runner.scratch, address);
    control().stream_sync_rc = 0;
    EXPECT_EQ(runner.finalize(), -818);
    EXPECT_FALSE(runner.pending);
    EXPECT_EQ(runner.scratch, address);
    EXPECT_EQ(control().observed_streams.back(), runner.observed_control_stream);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(runner.scratch, nullptr);
}

TEST_F(NativeAdmissionTest, KernelTopologyFailedEnqueueKeepsItsUnprovedWriterTarget) {
    ContextControlRunner runner;
    install_topology_reply(-819);
    auto restore = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
    });
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -819);
    ASSERT_TRUE(runner.pending);
    ASSERT_NE(runner.scratch, nullptr);
    control().stream_sync_rc = -820;
    EXPECT_EQ(runner.finalize(), -820);
    EXPECT_NE(runner.scratch, nullptr);
    control().stream_sync_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
}
#else
TEST_F(NativeAdmissionTest, KernelC2cSuccessHasAnExplicitValidityBitEvenForZero) {
    ContextControlRunner runner;
    control().c2c_address = 0;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    EXPECT_TRUE(runner.c2c_valid);
    EXPECT_EQ(runner.c2c_address, 0u);
    const auto calls = control().c2c_calls;
    ASSERT_EQ(runner.warm_controls(), 0);
    EXPECT_EQ(control().c2c_calls, calls);
}

TEST_F(NativeAdmissionTest, KernelC2cFailureDoesNotPublishAValidContextSnapshot) {
    ContextControlRunner runner;
    control().c2c_rc = -821;
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -821);
    EXPECT_FALSE(runner.c2c_valid);
    EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
    control().c2c_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
}
#endif

TEST_F(NativeAdmissionTest, KernelContextCtrlQueryAndAllocationFailuresDoNotCommitATable) {
    for (bool fail_query : {true, false}) {
        ContextControlRunner runner;
        install_topology_reply();
        auto restore = RAIIScopeGuard([&] {
            control().ctrl_query_rc = 0;
            control().fail_allocation = 0;
            control().ctrl_query_hook = {};
        });
        if (fail_query) control().ctrl_query_rc = -825;
        else
            control().ctrl_query_hook = [] {
                control().fail_allocation = control().allocations + 1;
            };
        EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), fail_query ? -825 : PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(runner.kernel_execution_state().phase(), KernelContextPhase::Poisoned);
        EXPECT_FALSE(runner.ctrl_committed());
        EXPECT_EQ(runner.ctrl_table(), 0u);
        control().ctrl_query_rc = 0;
        control().fail_allocation = 0;
        control().ctrl_query_hook = {};
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, KernelContextTopologyIsDiscoveredAgainAfterItsOwnerRetires) {
    const auto initial_queries = control().topology_query_calls;
    for (uint64_t mask : {0xfu, 0xfcu}) {
        ContextControlRunner runner;
        control().topology_mask = mask;
        control().c2c_address = mask;
        install_topology_reply();
        ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
        std::vector<int32_t> allowed;
        ASSERT_TRUE(runner.selected(allowed));
        EXPECT_EQ(allowed.size(), mask == 0xfu ? 4u : static_cast<size_t>(PLATFORM_DEFAULT_AICPU_THREAD_NUM));
        for (int32_t cpu : allowed)
            EXPECT_NE(mask & (1ULL << cpu), 0u);
#ifndef CONTEXT_ARCH_A5
        EXPECT_TRUE(runner.c2c_valid);
        EXPECT_EQ(runner.c2c_address, mask);
#endif
        ASSERT_EQ(runner.finalize(), 0);
    }
#ifndef CONTEXT_ARCH_A5
    EXPECT_EQ(control().topology_query_calls - initial_queries, 4u);
    EXPECT_EQ(control().c2c_calls, 2u);
#else
    (void)initial_queries;
#endif
}

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, KernelTopologyCompletedQueryRetainsItsFailedFreeForCheckedClose) {
    ContextControlRunner runner;
    install_topology_reply();
    auto reply = control().aicpu_payload;
    control().aicpu_payload = [reply](void *stream, void *args, size_t bytes, const std::string &name) {
        const int rc = reply(stream, args, bytes, name);
        if (name == "simpler_aicpu_query_topology") control().free_rc = -826;
        return rc;
    };
    auto restore = RAIIScopeGuard([&] {
        control().free_rc = 0;
        control().selected_free_rc = 0;
    });
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -826);
    ASSERT_NE(runner.scratch, nullptr);
    EXPECT_FALSE(runner.pending);
    EXPECT_FALSE(runner.occupancy.occupy_valid);
    void *address = runner.scratch;
    control().free_rc = 0;
    control().selected_free = address;
    control().selected_free_rc = -827;
    EXPECT_EQ(runner.finalize(), -827);
    EXPECT_EQ(runner.scratch, address);
    control().selected_free_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(runner.scratch, nullptr);
}

TEST_F(NativeAdmissionTest, KernelTopologyReadbackFailurePreservesThePrimaryErrorAndProvedScratch) {
    ContextControlRunner runner;
    install_topology_reply();
    auto reply = control().aicpu_payload;
    control().aicpu_payload = [reply](void *stream, void *args, size_t bytes, const std::string &name) {
        const int rc = reply(stream, args, bytes, name);
        if (name == "simpler_aicpu_query_topology") control().copy_rc = -828;
        return rc;
    };
    auto restore = RAIIScopeGuard([&] {
        control().copy_rc = 0;
    });
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -828);
    EXPECT_EQ(runner.kernel_execution_state().last_runtime_error(), -828);
    EXPECT_FALSE(runner.pending);
    ASSERT_NE(runner.scratch, nullptr);
    EXPECT_FALSE(runner.occupancy.occupy_valid);
    control().copy_rc = 0;
    EXPECT_EQ(runner.finalize(), 0);
}
#endif

}  // namespace native_admission_test

namespace native_admission_test {
namespace {
class SwimlaneCaptureRunner : public FencedCompletionRunner {
public:
    SwimlaneCaptureRunner() {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    ~SwimlaneCaptureRunner() override {
        chip_swimlane_collector_.finish_retained_runs();
        chip_swimlane_collector_.finalize(nullptr, [this](void *pointer) {
            return mem_alloc_.free(pointer);
        });
    }
    bool supports_caller_swimlane() const override { return supported; }
    bool supported{true};
    int prepare_collector_storage(const Runtime &, PreparedExecution &prepared) override {
        if (seed_host_records) seed_host_preparation();
        ++arm_calls;
        const int rc = chip_swimlane_collector_.initialize(
            1, 1, 0, prepared.dfx.chip_swimlane_level,
            [this](size_t bytes) {
                return mem_alloc_.alloc(bytes);
            },
            nullptr,
            [this](void *pointer) {
                return mem_alloc_.free(pointer);
            }
        );
        prepared.kernel_args.args.chip_swimlane_data_base =
            reinterpret_cast<uint64_t>(chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr());
        return rc;
    }
    bool seed_host_records{false};
    void seed_host_preparation() {
        auto &host = host_phase_runs_[0];
        host.host_orchestrated = true;
        auto *pool = host.records.arm(true);
        host_phase_pool_append(pool, HostPhaseKind::OrchSubmitTask, 300, 350, 8802, 1);
        host_phase_pool_append(pool, HostPhaseKind::BindArenaH2d, 200, 250, 128, 0);
        host_phase_pool_append(pool, HostPhaseKind::OrchSubmitTask, 100, 150, 8801, 0);
        host.records.finish(2, 9800);
    }
    bool flush(std::string *error) { return chip_swimlane_collector_.flush_retained_runs(5000, error); }
    bool window(uint64_t key) const { return chip_swimlane_collector_.recorded_window_open(key); }
    bool windows_idle() const { return chip_swimlane_collector_.retained_runs_idle(); }
    bool ordinary_retention() const { return chip_swimlane_collector_.retains_runs(); }
    void close_timeout(int milliseconds) { timeout_config_.stream_sync_timeout_ms = milliseconds; }
    void produce_one(const KernelArgs &args) {
        ASSERT_EQ(
            simpler::dfx::device_execution::begin(
                args.dfx_execution_control, args.dfx_recording_key, args.dfx_enabled_features
            ),
            0
        );
        void *shm = chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr();
        ::set_chip_swimlane_enabled(true);
        set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(shm));
        set_platform_chip_swimlane_aicore_rotation_table(0);
        set_platform_chip_swimlane_run_terminal_bank(0);
        chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::TASK_TIMING);
        chip_swimlane_aicpu_on_aicore_dispatch(0, 0, 1);
        auto *pool = get_aicore_buffer_state(shm, 0);
        auto *buffer = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(pool->head.current_buf_ptr);
        buffer->records[0].start_time = 100;
        buffer->records[0].end_time = 200;
        const int cores[] = {0};
        chip_swimlane_aicpu_flush(0, cores, 1);
        finish_dfx_execution_aicpu(0);
    }
    int arm_calls{0};
};
}  // namespace

TEST_F(NativeAdmissionTest, CallerSwimlaneWindowPublishesAtOriginalRunFinalization) {
    SwimlaneCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9800);
    use_caller_preparation(attempt);
    diagnostic_path = "native-swimlane-capture-lifetime";
    attempt.config.enable_chip_swimlane = 4;
    std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    runner.seed_host_records = true;
    ASSERT_EQ(attempt.prepare(), 0);
    const auto recording = recording_args(attempt);
    int caller;
    auto release = RAIIScopeGuard([&] {
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    EXPECT_EQ(runner.arm_calls, 1);
    EXPECT_FALSE(runner.ordinary_retention());
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    EXPECT_EQ(state->prepared_execution->kernel_args.args.chip_swimlane_run_terminal_bank, 0u);
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);

    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    control().stream_sync_rc = -996;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -996);
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    control().stream_sync_rc = 0;
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    release.dismiss();
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    const auto directory = std::filesystem::path(diagnostic_path) / "recording_0";
    EXPECT_FALSE(std::filesystem::exists(directory / "execution_1"));
    const auto path = directory / "host_preparation.json";
    std::ifstream artifact(path);
    ASSERT_TRUE(artifact.is_open());
    const std::string text{std::istreambuf_iterator<char>(artifact), std::istreambuf_iterator<char>()};
    EXPECT_NE(text.find("\"host_device_uploads\""), std::string::npos);
    EXPECT_NE(text.find("\"metadata_complete\": true"), std::string::npos);
    const auto first = text.find("\"task_id\": 8801");
    const auto second = text.find("\"task_id\": 8802");
    ASSERT_NE(first, std::string::npos);
    ASSERT_NE(second, std::string::npos);
    EXPECT_LT(first, second) << "the finished pool is copied directly in timestamp order";
}
}  // namespace native_admission_test

namespace native_admission_test {
#if defined(__linux__)
TEST_F(NativeAdmissionTest, SwimlaneReleaseRetriesPendingCutAfterEventRetirement) {
    SwimlaneCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9808);
    use_caller_preparation(attempt);
    diagnostic_path = "native-swimlane-cut-retry";
    attempt.config.enable_chip_swimlane = 1;
    std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());
    ASSERT_EQ(attempt.prepare(), 0);
    const auto recording = recording_args(attempt);
    int caller;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);

    SwimlaneRecordGate gate;
    swimlane_record_gate.store(&gate);
    auto cleanup = RAIIScopeGuard([&] {
        swimlane_record_gate.store(nullptr);
        gate.release();
        runner.close_timeout(5000);
    });
    runner.produce_one(recording);
    ASSERT_TRUE(gate.wait_entered()) << "the real producer record must reach collector allocation";
    runner.close_timeout(0);
    const int first_close = simpler_finalize_run(&runner, attempt.storage);
    ASSERT_EQ(first_close, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(runner.window(recording.dfx_recording_key));
    swimlane_record_gate.store(nullptr);
    gate.release();
    runner.close_timeout(5000);
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    cleanup.dismiss();
    std::string error;
    ASSERT_TRUE(runner.flush(&error)) << error;
    EXPECT_FALSE(runner.window(recording.dfx_recording_key));
}

#endif

TEST_F(NativeAdmissionTest, SwimlanePermanentPathRefusalDoesNotAdvertiseCapacity) {
    SwimlaneCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    Attempt attempt(runner, 0, 9809);
    use_caller_preparation(attempt);
    diagnostic_path = "native-swimlane-permanent-path";
    std::ofstream(diagnostic_path) << "not a directory";
    attempt.config.enable_chip_swimlane = 1;
    std::strcpy(attempt.config.output_prefix, diagnostic_path.c_str());
    EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(runner.windows_idle());
}

TEST_F(NativeAdmissionTest, UnsupportedSwimlaneCaptureRefusesBeforePoolMutation) {
    for (bool mixed : {false, true}) {
        SwimlaneCaptureRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9801);
        use_caller_preparation(attempt);
        attempt.config.enable_chip_swimlane = 1;
        attempt.config.enable_pmu = mixed ? 2 : 0;
        std::strcpy(attempt.config.output_prefix, "unused-swimlane-refusal");
        runner.supported = mixed;
        EXPECT_EQ(attempt.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.arm_calls, 0);
        EXPECT_EQ(runner.reservations(), 0u);
    }
}
}  // namespace native_admission_test

namespace native_admission_test {
namespace {
class CaptureDiagnosticGateRunner : public FencedCompletionRunner {
public:
    CaptureDiagnosticGateRunner() {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    bool supports_caller_scope_stats() const override { return true; }
    bool supports_caller_pmu() const override { return true; }
    bool supports_caller_args_dump() const override { return true; }
    bool supports_caller_swimlane() const override { return true; }
    int prepare_collector_storage(const Runtime &, PreparedExecution &) override {
        ++arm_calls;
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    int arm_calls{0};
};
}  // namespace

TEST_F(NativeAdmissionTest, CaptureDiagnosticsReachStorageOnlyForSupportedCombinations) {
    const bool args_dump_supported = args_dump_capture_supported_impl() != 0;
    unsigned checked = 0;
    for (unsigned selection = 1; selection < 32; ++selection) {
        if ((selection & (selection - 1)) == 0 && (selection & 16) == 0) continue;
        if (!args_dump_supported && (selection & 4) != 0) continue;
        ++checked;
        SCOPED_TRACE(selection);
        CaptureDiagnosticGateRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        Attempt attempt(runner, 0, 9900 + selection);
        use_caller_preparation(attempt);
        attempt.config.enable_scope_stats = (selection & 1) != 0;
        attempt.config.enable_pmu = (selection & 2) != 0 ? 2 : 0;
        attempt.config.enable_dump_args = (selection & 4) != 0 ? static_cast<int>(DumpArgsLevel::FULL) : 0;
        attempt.config.enable_chip_swimlane = (selection & 8) != 0 ? 4 : 0;
        attempt.config.enable_core_swimlane = (selection & 16) != 0;
        std::strcpy(attempt.config.output_prefix, "unused-mixed-diagnostic-refusal");
        const auto pmu_starts = control().pmu_start_calls;
        const bool scope_supported = std::string_view(SIMPLER_RUNTIME_NAME) == "tensormap_and_ringbuffer";
        const bool supported =
            !attempt.config.enable_core_swimlane && (!attempt.config.enable_scope_stats || scope_supported);
        // The storage stub returns an internal error on every admitted configuration.
        EXPECT_EQ(attempt.prepare(), supported ? PTO_RUNTIME_ERR_INTERNAL : PTO_RUNTIME_ERR_UNSUPPORTED);
        EXPECT_EQ(runner.arm_calls, supported ? 1 : 0);
        EXPECT_EQ(runner.reservations(), 0u);
        EXPECT_EQ(control().pmu_start_calls, pmu_starts);
    }
    RecordProperty("mixed_selections_checked", checked);
    EXPECT_EQ(checked, args_dump_supported ? 27u : 12u);
}
}  // namespace native_admission_test

namespace native_admission_test {
namespace {
class ArgsAndSwimlaneCaptureRunner : public SwimlaneCaptureRunner {
public:
    ~ArgsAndSwimlaneCaptureRunner() override {
        dump_collector_.finalize(nullptr, [this](void *pointer) {
            return mem_alloc_.free(pointer);
        });
    }
    bool supports_caller_args_dump() const override { return true; }
    int prepare_collector_storage(const Runtime &runtime, PreparedExecution &prepared) override {
        if (!prepared.dfx.dump_args_enabled())
            return SwimlaneCaptureRunner::prepare_collector_storage(runtime, prepared);
        const int rc = dump_collector_.initialize(
            1, 0, prepared.dfx.dump_args_level,
            [this](size_t bytes) {
                return mem_alloc_.alloc(bytes);
            },
            nullptr,
            [this](void *pointer) {
                return mem_alloc_.free(pointer);
            }
        );
        prepared.kernel_args.args.dump_data_base =
            reinterpret_cast<uint64_t>(dump_collector_.get_dump_shm_device_ptr());
        return rc;
    }
    bool args_window(uint64_t key) const { return dump_collector_.recorded_window_open(key); }
    bool flush_args(std::string *error) { return dump_collector_.flush_retained_runs(5000, error); }
};
}  // namespace

TEST_F(NativeAdmissionTest, SeparateCallerRunsKeepIndependentDiagnosticWindows) {
    if (args_dump_capture_supported_impl() == 0) GTEST_SKIP() << "runtime has no task-time argument producer";
    ArgsAndSwimlaneCaptureRunner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    diagnostic_path = "native-separate-diagnostic-models";
    Attempt swimlane(runner, 0, 9950), args(runner, 1, 9951);
    use_caller_preparation(swimlane);
    use_caller_preparation(args);
    swimlane.config.enable_chip_swimlane = 4;
    args.config.enable_dump_args = static_cast<int>(DumpArgsLevel::FULL);
    const auto swimlane_prefix = diagnostic_path + "/swimlane";
    const auto args_prefix = diagnostic_path + "/args";
    std::strncpy(swimlane.config.output_prefix, swimlane_prefix.c_str(), sizeof(swimlane.config.output_prefix) - 1);
    std::strncpy(args.config.output_prefix, args_prefix.c_str(), sizeof(args.config.output_prefix) - 1);
    int caller;
    auto cleanup = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, swimlane.storage);
        (void)simpler_finalize_run(&runner, args.storage);
    });
    ASSERT_EQ(swimlane.prepare(), 0);
    const auto chip_recording = recording_args(swimlane);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, swimlane.storage, &caller), 0);
    ASSERT_EQ(args.prepare(), 0);
    const auto dump_recording = recording_args(args);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, args.storage, &caller), 0);
    ASSERT_NE(chip_recording.dfx_recording_key, dump_recording.dfx_recording_key);
    replay_without_payload(dump_recording);
    replay_without_payload(chip_recording);
    ASSERT_TRUE(
        await_archive(std::filesystem::path(swimlane_prefix) / "recording_0/execution_2/chip_swimlane_records.json")
    );
    ASSERT_TRUE(await_archive(std::filesystem::path(args_prefix) / "recording_0/execution_1/args_dump/args_dump.json"));
    ASSERT_TRUE(runner.window(chip_recording.dfx_recording_key));
    ASSERT_TRUE(runner.args_window(dump_recording.dfx_recording_key));
    control().stream_sync_rc = -996;
    EXPECT_EQ(simpler_finalize_run(&runner, swimlane.storage), -996);
    EXPECT_TRUE(runner.window(chip_recording.dfx_recording_key));
    EXPECT_TRUE(runner.args_window(dump_recording.dfx_recording_key));
    control().stream_sync_rc = 0;
    ASSERT_EQ(simpler_finalize_run(&runner, swimlane.storage), 0);
    EXPECT_TRUE(runner.args_window(dump_recording.dfx_recording_key));
    std::string error;
    EXPECT_TRUE(runner.flush(&error)) << error;
    EXPECT_FALSE(runner.window(chip_recording.dfx_recording_key));
    ASSERT_EQ(simpler_finalize_run(&runner, args.storage), 0);
    EXPECT_TRUE(runner.flush_args(&error)) << error;
    EXPECT_FALSE(runner.args_window(dump_recording.dfx_recording_key));
    EXPECT_TRUE(
        std::filesystem::exists(
            std::filesystem::path(swimlane_prefix) / "recording_0/execution_2/chip_swimlane_records.json"
        )
    );
    EXPECT_TRUE(
        std::filesystem::exists(std::filesystem::path(args_prefix) / "recording_0/execution_1/args_dump/args_dump.json")
    );
    cleanup.dismiss();
}

namespace {
// Count copies anywhere in the allocation, including a partial initialization upload.
size_t arena_upload_count(Runner &runner) {
    const auto base = reinterpret_cast<uintptr_t>(runner.acquire_pooled_runtime_arena(0));
    const size_t bytes = runner.bank_region_size(0, 2);
    return std::count_if(control().uploads.begin(), control().uploads.end(), [=](const auto &upload) {
        const auto dst = reinterpret_cast<uintptr_t>(upload.first);
        if (dst < base || dst - base >= bytes) return false;
        EXPECT_NE(dst, base) << "unexpected full arena upload";
        return true;
    });
}

// CPU submission leaves over real Kernel init, prepare, ordering and retirement.
class JoinedKernelArenaRunner : public ColdKernelRunner {
public:
    using ColdKernelRunner::ColdKernelRunner;
    std::function<void()> at_submission;
    size_t cross_run_waits{0};
    NativeRunJoin last_join{};

    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        ++launch_calls;
        if (at_submission) at_submission();
        prepared.streams = borrowed_run_streams();
        if (prepared.caller_stream != nullptr) prepared.streams.aicpu = prepared.caller_stream;
        const int rc = arm_run_fence(prepared);
        if (rc != 0) return {rc, LaunchProgress::NotStarted, {}};
        return exact_launch_transaction(
            prepared.identity, std::move(permit),
            [&](LaunchProgressSink &sink) {
                if (prepared.join.predecessor_owner != nullptr) {
                    void *boundary = nullptr;
                    int wait_rc = open_cross_run_wait(prepared, &boundary);
                    if (wait_rc != 0) return wait_rc;
                    wait_rc = aclrtStreamWaitEvent(prepared.streams.aicpu, boundary);
                    sink.mark_submitted();
                    const int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::CrossRun, prepared);
                    if (wait_rc != 0) return wait_rc;
                    if (commit_rc != 0) return commit_rc;
                    wait_rc = record_cross_run_proof(prepared, prepared.streams.aicpu);
                    if (wait_rc != 0) return wait_rc;
                    ++cross_run_waits;
                    last_join = prepared.join;
                }
                const int entry_rc = queue_run_entry(prepared, sink);
                if (entry_rc != 0) return entry_rc;
                sink.mark_submitted();
                return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
            },
            [&](LaunchProgressSink &sink) {
                void *boundary = nullptr;
                int wait_rc = open_own_boundary_wait(prepared, &boundary);
                if (wait_rc != 0) return wait_rc;
                wait_rc = aclrtStreamWaitEvent(prepared.streams.aicpu, boundary);
                sink.mark_submitted();
                const int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::Own, prepared);
                if (wait_rc != 0) return wait_rc;
                if (commit_rc != 0) return commit_rc;
                const int boundary_rc = record_run_boundary(
                    prepared, RunCompletionFence::StreamRole::Aicpu, -1, prepared.joinable_boundary
                );
                if (boundary_rc != 0) return boundary_rc;
                return queue_caller_exit(prepared);
            }
        );
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, ProgramPreparationInitializesArenaWithoutManualOptIn) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    Runner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 1);
    ASSERT_EQ(first.prepare(), 0);
    const void *arena = runner.acquire_pooled_runtime_arena(0);
    ASSERT_NE(arena, nullptr);
    ASSERT_EQ(arena_upload_count(runner), 0u);
    ASSERT_EQ(runner.result_storage().args.staged_launch_metadata.size(), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);

    Attempt second(runner, 0, 2);
    ASSERT_EQ(second.prepare(), 0);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), arena);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    EXPECT_EQ(runner.result_storage().args.staged_launch_metadata.size(), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
}

TEST_F(NativeAdmissionTest, RetiredProgramRunWithLateSuccessKeepsArenaReuse) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    FencedCompletionRunner runner(false);
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 1);
    ASSERT_EQ(first.prepare(), 0);
    const void *arena = runner.acquire_pooled_runtime_arena(0);
    ASSERT_NE(arena, nullptr);
    ASSERT_EQ(arena_upload_count(runner), 0u);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(runner.native_run_claim_count(), 0u);

    Attempt second(runner, 0, 2);
    ASSERT_EQ(second.prepare(), 0);
    ASSERT_EQ(runner.acquire_pooled_runtime_arena(0), arena);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_launch_run(&runner, second.storage), 0);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
}

TEST_F(NativeAdmissionTest, LateErrorDoesNotOverwriteAnAlreadyPreparedSuccessor) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    FencedCompletionRunner runner(false);
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    Attempt first(runner, 0, 1);
    ASSERT_EQ(first.prepare(), 0);
    auto *arena = static_cast<uint8_t *>(runner.acquire_pooled_runtime_arena(0));
    ASSERT_NE(arena, nullptr);
    ASSERT_EQ(simpler_launch_run(&runner, first.storage), 0);
    ASSERT_EQ(simpler_poll_run(&runner, first.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    Attempt second(runner, 0, 2);
    ASSERT_EQ(second.prepare(), 0);
    ASSERT_EQ(runner.acquire_pooled_runtime_arena(0), arena);
    *arena = 0xA5;
    control().stream_sync_rc = -735;
    EXPECT_EQ(simpler_wait_run(&runner, first.storage), -735);
    control().stream_sync_rc = 0;
    ASSERT_TRUE(runner.accepts_new_run());
    ASSERT_EQ(simpler_launch_run(&runner, second.storage), 0);
    EXPECT_EQ(*arena, 0xA5);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), -735);
    ASSERT_EQ(simpler_finalize_run(&runner, second.storage), 0);
}

TEST_F(NativeAdmissionTest, WorkerCreatesTmrInstanceBeforeBindingAnyCallable) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    for (bool kernel : {false, true}) {
        ColdKernelRunner runner;
        control().instance_init_streams.clear();
        control().instance_sync_streams.clear();
        if (kernel) {
            ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
            ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
        } else {
            control().loader_start_rc = 0;
            const auto env = test_runtime_env();
            const uint8_t binary = 1;
            ASSERT_EQ(
                simpler_init(
                    &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(),
                    aicore_executor.size(), &binary, 1, &env, nullptr, 0
                ),
                0
            );
        }
        ASSERT_EQ(control().instance_init_streams.size(), 1u);
        ASSERT_NE(control().instance_init_streams.front(), nullptr);
        EXPECT_EQ(control().instance_sync_streams, control().instance_init_streams);
        if (kernel) {
            EXPECT_EQ(
                control().instance_init_streams.front(),
                runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicpu)
            );
        }
        const auto *arena = runner.acquire_pooled_runtime_arena(0);
        ASSERT_NE(arena, nullptr);
        Attempt attempt(runner, 0, 1);
        if (kernel) use_caller_preparation(attempt);
        ASSERT_EQ(attempt.prepare(), 0);
        EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), arena);
        EXPECT_EQ(control().instance_init_streams.size(), 1u);
        EXPECT_EQ(arena_upload_count(runner), 0u);
        ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, WorkerInitializationPropagatesInstanceLaunchFailure) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    ColdKernelRunner runner;
    control().instance_init_rc = -733;
    EXPECT_EQ(initialize_cold_kernel_runner(runner, 2), -733);
    EXPECT_FALSE(runner.kernel_execution_state().accepts_dispatch());
    EXPECT_TRUE(control().instance_init_streams.empty());
    EXPECT_EQ(arena_upload_count(runner), 0u);
}

TEST_F(NativeAdmissionTest, FailedInstanceCreationDoesNotPublishUnconstructedStorage) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    Runner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    ASSERT_EQ(runner.setup_static_arena(0, 1024, 1024, 1024), 0);
    const uint64_t args = 42;
    auto create = [&] {
        return runner.initialize_runtime_arena(0, &args, sizeof(args));
    };
    control().instance_init_rc = -42;
    EXPECT_EQ(create(), -42);
    control().instance_init_rc = 0;
    ASSERT_EQ(create(), 0);
    ASSERT_EQ(create(), 0);
    EXPECT_EQ(control().instance_init_streams.size(), 1u);
    ASSERT_EQ(runner.setup_static_arena(0, 2048, 1024, 1024), 0);
    ASSERT_EQ(create(), 0);
    EXPECT_EQ(control().instance_init_streams.size(), 2u);
    EXPECT_EQ(arena_upload_count(runner), 0u);
}

TEST_F(NativeAdmissionTest, UnconfirmedInstanceCreationQuarantinesTheDestination) {
    if (primary_entry_points() != nullptr) GTEST_SKIP() << "requires TMR device orchestration";
    ColdKernelRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    ASSERT_EQ(runner.setup_static_arena(1, 1024, 1024, 1024), 0);
    const uint64_t args = 42;
    control().stream_sync_rc = -734;
    EXPECT_EQ(runner.initialize_runtime_arena(1, &args, sizeof(args)), -734);
    EXPECT_FALSE(runner.accepts_new_run());
    EXPECT_EQ(runner.quarantine_rc, -734);
    control().stream_sync_rc = 0;
}

TEST_F(NativeAdmissionTest, WorkspacePressureCannotWaitForAnExternallyRetiredModel) {
    ColdKernelRunner runner(AdmissionMode::FixedGrant);
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 3), 0);
    ASSERT_EQ(simpler_enable_automatic_admission_ctx(&runner), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt model(runner, 0, 10310);
    use_caller_preparation(model);
    int caller;
    ASSERT_EQ(model.prepare(), 0);
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, model.storage, &caller), 0);
    ASSERT_TRUE(runner.holds(model.workspace));

    // A retained model can replay at any time. Draining the worker's FIFO
    // cannot finish it, so a new request must either fit or fail promptly.
    control().ceiling = control().bytes;
    EXPECT_EQ(staging(runner, 1, 40 * kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_TRUE(runner.plan(1).staging_snapshot.empty());
    runner.rollback_run_plan(1);
    EXPECT_TRUE(runner.holds(model.workspace));
    EXPECT_EQ(simpler_finalize_run(&runner, model.storage), 0);
    EXPECT_FALSE(runner.holds(model.workspace));
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, BorrowedAdmissionGrowsWithoutSynchronizingExecutingStreams) {
    // Settle the directory before enabling admission, as a worker does.
    JoinedKernelArenaRunner runner(AdmissionMode::FixedGrant);
    constexpr uint32_t directory = 168;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, directory), 0);
    EXPECT_EQ(runner.result_storage(2).args.shared_state, nullptr);
    ASSERT_EQ(simpler_enable_automatic_admission_ctx(&runner), 0);
    ASSERT_EQ(simpler_admissible_run_resource_sets_ctx(&runner), 1u);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

    Attempt first(runner, 0, 10300), second(runner, 1, 10301), third(runner, 2, 10302);
    int callers[3]{};
    Attempt *runs[] = {&first, &second, &third};
    control().events_complete = false;
    auto restore = RAIIScopeGuard([] {
        control().events_complete = true;
    });
    for (uint32_t i = 0; i < 3; ++i) {
        auto &run = *runs[i];
        run.args.tensor(0).address_space = AddressSpace::DEVICE;
        run.args.tensor(0).transfer = TensorTransfer::NONE;
        run.descriptor.joinable_boundary = 1;
        const auto syncs = control().observed_streams.size();
        ASSERT_EQ(run.prepare(), 0);
        EXPECT_TRUE(runner.result_storage(i).args.workers_initialized);
        EXPECT_EQ(simpler_admissible_run_resource_sets_ctx(&runner), i + 2);
        auto *predecessor = i == 0 ? nullptr : runs[i - 1]->storage;
        ASSERT_EQ(simpler_launch_run_on_stream(&runner, run.storage, &callers[i], predecessor), 0);
        if (i > 0) EXPECT_EQ(control().observed_streams.size(), syncs);
        EXPECT_EQ(runner.native_run_claim_count(), i + 1);
        EXPECT_EQ(runner.cross_run_waits, i);
    }
    control().events_complete = true;
    for (auto *run : runs) {
        ASSERT_EQ(simpler_wait_run(&runner, run->storage), 0);
        ASSERT_EQ(simpler_finalize_run(&runner, run->storage), 0);
    }
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.queued_boundary_wait_count(), 0u);
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_events, 0u);
}

TEST_F(NativeAdmissionTest, InitializedKernelSuccessorPreparesAndLaunchesBehindItsExactPredecessor) {
    if constexpr (std::string_view(SIMPLER_RUNTIME_NAME) != "tensormap_and_ringbuffer")
        GTEST_SKIP() << "TMR Kernel only";
    JoinedKernelArenaRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt pred(runner, 0, 10200), succ(runner, 1, 10201);
    for (Attempt *attempt : {&pred, &succ}) {
        attempt->args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt->args.tensor(0).transfer = TensorTransfer::NONE;
        attempt->descriptor.joinable_boundary = 1;
    }
    int pred_caller, succ_caller;
    ASSERT_EQ(pred.prepare(), 0);
    const auto *heap = runner.acquire_pooled_gm_heap(0, 0);
    const auto *sm = runner.acquire_pooled_gm_sm(0);
    const auto *arena = runner.acquire_pooled_runtime_arena(0);
    ASSERT_NE(arena, nullptr);
    ASSERT_EQ(arena_upload_count(runner), 0u);
    control().trace_stream_events = true;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, pred.storage, &pred_caller, nullptr), 0);
    auto *pred_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(pred.storage);
    const auto identity = pred_state->identity();
    const auto boundary = runner.boundary_events(identity)[0];
    ASSERT_NE(boundary, nullptr);
    ASSERT_TRUE(runner.has_whole_operator_boundary(identity));

    ASSERT_EQ(succ.prepare(), 0);
    EXPECT_EQ(runner.acquire_pooled_gm_heap(1, 0), heap);
    EXPECT_EQ(runner.acquire_pooled_gm_sm(0), sm);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), arena);
    const auto &args = runner.result_storage(1).args;
    EXPECT_EQ(args.staged_launch_metadata.size(), 0u);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    using Op = native_admission_transport::StreamEvent::Op;
    const auto &events = control().stream_events;
    const auto before_join = events.size();
    EXPECT_EQ(
        std::count_if(
            events.begin(), events.end(),
            [&](const auto &e) {
                return e.op == Op::Record && e.event == boundary && e.stream == &pred_caller;
            }
        ),
        1
    );
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, succ.storage, &succ_caller, pred.storage), 0);
    control().trace_stream_events = false;
    const auto waits_on_pred = [&](const auto &e) {
        return e.op == Op::Wait && e.event == boundary;
    };
    const auto first = events.begin() + before_join;
    EXPECT_EQ(std::count_if(first, events.end(), waits_on_pred), 1);
    const auto wait = std::find_if(first, events.end(), waits_on_pred);
    ASSERT_GE(std::distance(wait, events.end()), 4);
    EXPECT_EQ(wait->stream, &succ_caller);
    const auto &proof = wait[1];
    const auto &fork_record = wait[2];
    const auto &fork_wait = wait[3];
    EXPECT_EQ(proof.op, Op::Record);
    EXPECT_EQ(proof.stream, &succ_caller);
    EXPECT_NE(proof.event, nullptr);
    EXPECT_NE(proof.event, boundary);
    EXPECT_EQ(fork_record.op, Op::Record);
    EXPECT_EQ(fork_record.stream, &succ_caller);
    EXPECT_NE(fork_record.event, nullptr);
    EXPECT_NE(fork_record.event, boundary);
    EXPECT_NE(fork_record.event, proof.event);
    EXPECT_EQ(fork_wait.op, Op::Wait);
    EXPECT_EQ(fork_wait.stream, runner.kernel_execution_state().hidden_stream(KernelStreamKind::Aicore));
    EXPECT_EQ(fork_wait.event, fork_record.event);
    EXPECT_EQ(runner.launch_calls, 2);
    EXPECT_EQ(runner.cross_run_waits, 1u);
    EXPECT_EQ(runner.last_join.predecessor_owner, pred_state);
    EXPECT_TRUE(runner.last_join.predecessor_identity == identity);
    EXPECT_EQ(runner.native_run_claim_count(), 2u);
    EXPECT_EQ(arena_upload_count(runner), 0u);

    ASSERT_EQ(simpler_wait_run(&runner, pred.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, pred.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, succ.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, succ.storage), 0);
    EXPECT_TRUE(pred.empty());
    EXPECT_TRUE(succ.empty());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.queued_boundary_wait_count(), 0u);
}

TEST_F(NativeAdmissionTest, LateKernelErrorKeepsSuccessorOrderedAndDoesNotRepublish) {
    if constexpr (std::string_view(SIMPLER_RUNTIME_NAME) != "tensormap_and_ringbuffer")
        GTEST_SKIP() << "TMR Kernel only";
    JoinedKernelArenaRunner runner;
    ASSERT_EQ(initialize_cold_kernel_runner(runner, 3), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
    Attempt old(runner, 2, 10210), pred(runner, 0, 10211), succ(runner, 1, 10212);
    for (Attempt *attempt : {&old, &pred, &succ}) {
        attempt->args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt->args.tensor(0).transfer = TensorTransfer::NONE;
        attempt->descriptor.joinable_boundary = 1;
    }
    auto cleanup = RAIIScopeGuard([&] {
        control().stream_sync_rc = 0;
        for (Attempt *attempt : {&old, &succ, &pred})
            if (!attempt->empty()) (void)simpler_finalize_run(&runner, attempt->storage);
    });
    int caller;
    ASSERT_EQ(old.prepare(), 0);
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, old.storage, &caller, nullptr), 0);
    ASSERT_EQ(simpler_poll_run(&runner, old.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(runner.native_run_claim_count(), 0u);
    ASSERT_EQ(runner.reservations(), 0u);
    ASSERT_EQ(pred.prepare(), 0);
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, pred.storage, &caller, nullptr), 0);
    ASSERT_EQ(succ.prepare(), 0);
    ASSERT_EQ(runner.result_storage(1).args.staged_launch_metadata.size(), 0u);
    ASSERT_EQ(arena_upload_count(runner), 0u);
    const auto submissions = runner.launch_calls;

    // Observe a retired run's error while its newer predecessor is still Running.
    control().stream_sync_rc = -735;
    EXPECT_EQ(simpler_wait_run(&runner, old.storage), -735);
    control().stream_sync_rc = 0;
    ASSERT_TRUE(runner.accepts_new_run());
    ASSERT_TRUE(runner.kernel_execution_state().accepts_dispatch());
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, succ.storage, &caller, pred.storage), 0);
    EXPECT_EQ(runner.launch_calls, submissions + 1);
    EXPECT_EQ(runner.cross_run_waits, 1u);
    EXPECT_EQ(arena_upload_count(runner), 0u);
    EXPECT_EQ(simpler_finalize_run(&runner, old.storage), -735);
    ASSERT_EQ(simpler_finalize_run(&runner, pred.storage), 0);
    ASSERT_EQ(simpler_wait_run(&runner, succ.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, succ.storage), 0);
    EXPECT_FALSE(succ.consume_release());
    EXPECT_TRUE(succ.empty());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.queued_boundary_wait_count(), 0u);
    cleanup.dismiss();
}

namespace {
class BindFailingFencedRunner final : public FencedCompletionRunner {
public:
    int bind_calls{0};
    int fail_bind_on_call{0};
    int bind_error{0};

    int bind_current_thread(int device_id) override {
        ++bind_calls;
        if (fail_bind_on_call > 0 && bind_calls == fail_bind_on_call) return bind_error;
        return FencedCompletionRunner::bind_current_thread(device_id);
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, PolledHostOutputSurvivesWaitAndFinalizeBindRefusals) {
    BindFailingFencedRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    runner.use_inout_argument();
    Attempt call(runner, 0, 10);
    ASSERT_EQ(call.prepare(), 0);
    const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
        return item.second == call.bytes.data();
    });
    ASSERT_NE(upload, control().uploads.end());
    void *const backing = upload->first;
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    std::memset(backing, 0x42, call.bytes.size());
    ASSERT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);

    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;
    EXPECT_EQ(simpler_wait_run(&runner, call.storage), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
    EXPECT_EQ(runner.bind_calls, binds + 1);
    EXPECT_EQ(runner.drain_calls, 0);
    ASSERT_FALSE(call.empty());
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));

    runner.fail_bind_on_call = binds + 2;
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), runner.bind_error);
    EXPECT_EQ(runner.bind_calls, binds + 2);
    EXPECT_EQ(runner.drain_calls, 0);
    ASSERT_FALSE(call.empty());
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));

    runner.fail_bind_on_call = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_EQ(runner.bind_calls, binds + 3);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_TRUE(call.empty());
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));
}

static void check_lane_bind_refusal(bool fail_poll) {
    BindFailingFencedRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    runner.use_inout_argument();
    Attempt call(runner, 0, 1);
    ChipWorker worker;
    bind_program_lane(worker, runner);
    worker.validate_execution_context_fn_ = simpler_validate_execution_context;
    worker.destroy_device_context_fn_ = [](void *) {};
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);

    ChipRun run = worker.submit_chip_run(1, call.args, call.config, PipelineSlotLease{0, 0, 1}, 101, 201);
    const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
        return item.second == call.bytes.data();
    });
    ASSERT_NE(upload, control().uploads.end());
    void *const backing = upload->first;
    std::memset(backing, 0x42, call.bytes.size());

    if (!fail_poll) ASSERT_TRUE(run.done());
    runner.fail_bind_on_call = runner.bind_calls + 1;
    runner.bind_error = 107002;
    if (fail_poll) {
        ASSERT_TRUE(run.done());
        EXPECT_TRUE(run.lane_poisoned());
        EXPECT_EQ(program_lane_wait_results, std::vector<int>{0});
        EXPECT_EQ(program_lane_finalize_results, std::vector<int>{0});
        EXPECT_TRUE(worker.native_runs_.empty());
    }

    try {
        run.wait_until(ChipRun::Deadline::max());
        ADD_FAILURE() << "expected the lane to reject the result";
    } catch (const std::runtime_error &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(fail_poll ? "poll_native_run" : "native run wait incomplete"), std::string::npos);
        EXPECT_EQ(message.find("retry"), std::string::npos);
    }
    EXPECT_TRUE(run.lane_poisoned());
    EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    if (!fail_poll) {
        EXPECT_EQ(program_lane_wait_results, std::vector<int>{SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE});
        EXPECT_EQ(runner.drain_calls, 0);
    }

    EXPECT_NO_THROW(worker.finalize());
    if (!fail_poll) {
        EXPECT_EQ(program_lane_wait_results, (std::vector<int>{SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, 0}));
    }
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(std::count(control().downloads.begin(), control().downloads.end(), backing), 0);
    ASSERT_EQ(control().async_downloads.size(), 1u);
    const auto &copies = control().async_downloads;
    const auto completed_output = [backing](const auto &copy) {
        return copy.source == backing && copy.complete;
    };
    EXPECT_EQ(std::count_if(copies.begin(), copies.end(), completed_output), 1);
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, LanePollBindRefusalPreservesErrorDuringSuccessfulCleanup) {
    check_lane_bind_refusal(/*fail_poll=*/true);
}

TEST_F(NativeAdmissionTest, LaneWaitBindRefusalPreservesErrorThroughWorkerClose) {
    check_lane_bind_refusal(/*fail_poll=*/false);
}

TEST_F(NativeAdmissionTest, WorkerCloseDeliversToAcceptedHostArgumentAfterNativeHandleDrops) {
    FencedCompletionRunner runner;
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    runner.use_inout_argument();
    Attempt call(runner, 0, 1);
    std::vector<uint8_t> replacement(call.bytes.size(), 0x55);
    ChipWorker worker;
    bind_program_lane(worker, runner);
    worker.validate_execution_context_fn_ = simpler_validate_execution_context;
    worker.destroy_device_context_fn_ = [](void *) {};

    {
        auto run = worker.prepare_native_run(1, call.args, call.config, PipelineSlotLease{0, 0, 1}, 101, 201);
        call.args.tensor(0).buffer.addr = reinterpret_cast<uint64_t>(replacement.data());
        const auto upload = std::find_if(control().uploads.begin(), control().uploads.end(), [&](const auto &item) {
            return item.second == call.bytes.data();
        });
        ASSERT_NE(upload, control().uploads.end());
        void *const result = upload->first;
        worker.launch_native_run(run);
        std::memset(result, 0x42, call.bytes.size());
    }

    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x71));
    ASSERT_NO_THROW(worker.finalize());
    EXPECT_EQ(call.bytes, std::vector<uint8_t>(call.bytes.size(), 0x42));
    EXPECT_EQ(replacement, std::vector<uint8_t>(replacement.size(), 0x55));
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, WorkerFirstWaitBindRefusalRetriesBackendAndPreservesOutcome) {
    for (const int stream_error : {0, -4381}) {
        SCOPED_TRACE(stream_error);
        FencedCompletionRunner runner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        runner.use_inout_argument();
        ChipWorker worker;
        bind_program_lane(worker, runner);
        worker.validate_execution_context_fn_ = simpler_validate_execution_context;
        auto reset_worker = RAIIScopeGuard([&]() {
            control().attach_rc = 0;
            control().stream_sync_rc = 0;
            control().observed_streams.clear();
            worker.initialized_ = false;
            worker.device_ctx_ = nullptr;
        });

        std::vector<uint8_t> host_bytes(16, 0x71);
        ChipTensor tensor;
        const uint32_t shape[] = {static_cast<uint32_t>(host_bytes.size())};
        tensor.init_external(host_bytes.data(), host_bytes.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
        ChipStorageTaskArgs args;
        tensor.tag = TensorArgType::INOUT;
        args.add_tensor(tensor);
        CallConfig config{};

        const size_t upload_begin = control().uploads.size();
        const ChipWorkerNativeRun run =
            worker.prepare_native_run(1, args, config, PipelineSlotLease{0, 0, 1}, 101, 201);
        const auto upload = std::find_if(
            control().uploads.begin() + static_cast<std::ptrdiff_t>(upload_begin), control().uploads.end(),
            [&](const auto &item) {
                return item.second == host_bytes.data();
            }
        );
        ASSERT_NE(upload, control().uploads.end());
        void *const device_backing = upload->first;
        worker.launch_native_run(run);
        std::memset(device_backing, 0x42, host_bytes.size());

        control().observed_streams.clear();
        control().attach_rc = 107002;
        try {
            worker.wait_native_run(run);
            ADD_FAILURE() << "expected a retryable native wait failure";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("retry"), std::string::npos);
        }
        EXPECT_EQ(runner.drain_calls, 0);
        ASSERT_EQ(worker.native_runs_.size(), 1u);
        EXPECT_FALSE((*worker.native_runs_.begin())->result_observed);
        EXPECT_FALSE((*worker.native_runs_.begin())->pending_rc_set);
        EXPECT_EQ(host_bytes, std::vector<uint8_t>(host_bytes.size(), 0x71));
        EXPECT_TRUE(control().observed_streams.empty());
        ASSERT_EQ(program_lane_wait_results.size(), 1u);
        EXPECT_EQ(program_lane_wait_results.back(), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);

        control().attach_rc = 0;
        control().stream_sync_rc = stream_error;
        EXPECT_NO_THROW(worker.wait_native_run(run));
        EXPECT_EQ(runner.drain_calls, 1);
        EXPECT_FALSE(control().observed_streams.empty());
        ASSERT_EQ(program_lane_wait_results.size(), 2u);
        EXPECT_EQ(program_lane_wait_results.back(), stream_error);

        control().stream_sync_rc = 0;
        if (stream_error == 0) {
            EXPECT_NO_THROW(worker.finalize_native_run(run));
            EXPECT_EQ(host_bytes, std::vector<uint8_t>(host_bytes.size(), 0x42));
        } else {
            bool threw = false;
            try {
                worker.finalize_native_run(run);
            } catch (const std::runtime_error &error) {
                threw = true;
                const std::string message = error.what();
                EXPECT_NE(message.find("-4381"), std::string::npos);
                EXPECT_EQ(message.find("107002"), std::string::npos);
            }
            EXPECT_TRUE(threw);
        }
        EXPECT_TRUE(worker.native_runs_.empty());
        EXPECT_EQ(runner.reservations(), 0u);
    }
}

TEST_F(NativeAdmissionTest, CallerSubmitNotStartedRetrySucceedsWithoutDuplicateReferenceConflict) {
    Runner runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    void *buf = device_malloc_ctx(&runner, 256);
    ASSERT_NE(buf, nullptr);
    const CallerBufferSpan span{reinterpret_cast<uint64_t>(buf), 256};
    Attempt attempt(runner, 0, 9650);
    use_caller_preparation(attempt);
    ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, attempt.descriptor.pipeline_slot + 1), 0);
    ASSERT_EQ(attempt.prepare(), 0);

    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    int caller;
    runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    EXPECT_EQ(
        simpler_submit_run_on_stream(&runner, attempt.storage, &caller), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL
    );
    EXPECT_FALSE(state->caller_owns_submission);
    EXPECT_EQ(state->phase.load(std::memory_order_acquire), NativeRunPhase::Prepared);
    EXPECT_NE(device_free_caller_buffer_ctx(&runner, buf), 0);

    runner.launch_refusal_rc = 0;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    EXPECT_TRUE(state->caller_owns_submission);
    EXPECT_NE(device_free_caller_buffer_ctx(&runner, buf), 0);

    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
    EXPECT_TRUE(attempt.empty());
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, buf), 0);
}

TEST_F(NativeAdmissionTest, CallerSubmitNotStartedDirectFinalizePreservesErrorAndReleasesReference) {
    // Subcase A: non-retryable NotStarted launch failures keep their exact error across finalize and release ref.
    for (int refusal_rc : {-989, static_cast<int>(PTO_RUNTIME_ERR_INTERNAL)}) {
        SCOPED_TRACE(refusal_rc);
        Runner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        void *buf = device_malloc_ctx(&runner, 256);
        ASSERT_NE(buf, nullptr);
        const CallerBufferSpan span{reinterpret_cast<uint64_t>(buf), 256};
        Attempt attempt(runner, 0, 9651);
        use_caller_preparation(attempt);
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, attempt.descriptor.pipeline_slot + 1), 0);
        ASSERT_EQ(attempt.prepare(), 0);

        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        int caller;
        runner.launch_refusal_rc = refusal_rc;
        EXPECT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), refusal_rc);
        EXPECT_FALSE(state->caller_owns_submission);

        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), refusal_rc);
        EXPECT_TRUE(attempt.empty());
        EXPECT_EQ(device_free_caller_buffer_ctx(&runner, buf), 0);
    }

    // Subcase B: retryable NotStarted directly finalized (even after transient enter_run_thread refusal) returns 0.
    {
        struct TransientContextGate {
            int fail_on_call{0};
            int calls{0};
        } gate;
        Runner runner;
        ASSERT_EQ(runner.latch_test_kernel(), 0);
        KernelContextOps ops{
            &gate,
            fake_current_device,
            [](void *ctx, void **context) noexcept -> int {
                static int token;
                *context = &token;
                auto *g = static_cast<TransientContextGate *>(ctx);
                if (g != nullptr && g->fail_on_call > 0 && ++g->calls == g->fail_on_call) return -6261;
                return 0;
            },
            fake_create_hidden_stream,
            fake_destroy_hidden_stream,
            fake_create_event,
            fake_destroy_event
        };
        ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
        ASSERT_EQ(runner.warm_capture_result_caches(), 0);
        ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

        void *buf = device_malloc_ctx(&runner, 256);
        ASSERT_NE(buf, nullptr);
        const CallerBufferSpan span{reinterpret_cast<uint64_t>(buf), 256};
        Attempt attempt(runner, 0, 9652);
        use_caller_preparation(attempt);
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, attempt.descriptor.pipeline_slot + 1), 0);
        ASSERT_EQ(attempt.prepare(), 0);

        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        int caller;
        runner.launch_refusal_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        EXPECT_EQ(
            simpler_submit_run_on_stream(&runner, attempt.storage, &caller),
            SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL
        );
        EXPECT_FALSE(state->caller_owns_submission);

        gate.calls = 0;
        gate.fail_on_call = 2;
        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -6261);
        EXPECT_NE(device_free_caller_buffer_ctx(&runner, buf), 0);
        gate.fail_on_call = 0;

        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
        EXPECT_TRUE(attempt.consume_release());
        EXPECT_TRUE(attempt.empty());
        EXPECT_EQ(device_free_caller_buffer_ctx(&runner, buf), 0);
    }
}

TEST_F(NativeAdmissionTest, CallerSubmitPartialRetainsClaimUntilDualStreamSyncCompletes) {
    for (bool throws : {false, true}) {
        SCOPED_TRACE(throws);
        const int failure = throws ? PTO_RUNTIME_ERR_INTERNAL : -77;
        class CallerStreamRunner : public Runner {
        public:
            LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
                if (prepared.caller_stream != nullptr) prepared.streams.aicpu = prepared.caller_stream;
                return Runner::launch_execution_impl(prepared, std::move(permit));
            }
        };
        CallerStreamRunner runner;
        ASSERT_EQ(initialize_capture_runner(runner), 0);
        void *buf = device_malloc_ctx(&runner, 256);
        ASSERT_NE(buf, nullptr);
        const CallerBufferSpan span{reinterpret_cast<uint64_t>(buf), 256};
        Attempt attempt(runner, 0, 9653);
        use_caller_preparation(attempt);
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, attempt.descriptor.pipeline_slot + 1), 0);
        ASSERT_EQ(attempt.prepare(), 0);

        Attempt contender(runner, 1, 9654);
        use_caller_preparation(contender);
        ASSERT_EQ(contender.prepare(), 0);
        auto *contender_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(contender.storage);

        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        const auto hidden_aicpu = state->prepared_execution->streams.aicpu;
        const auto aicore_stream = state->prepared_execution->streams.aicore;
        ASSERT_NE(hidden_aicpu, nullptr);
        int caller;
        runner.launch_throws = throws;
        runner.partial_launch = !throws;
        runner.launch_refusal_rc = throws ? 0 : -77;
        EXPECT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), failure);
        EXPECT_TRUE(state->caller_owns_submission);
        EXPECT_TRUE(state->runner_claimed);
        EXPECT_TRUE(runner.native_run_active());
        ASSERT_NE(state->active_execution, nullptr);
        EXPECT_EQ(state->active_execution->progress, LaunchProgress::Partial);

        LaunchPermit contender_permit;
        EXPECT_FALSE(runner.try_acquire_native_run(contender.storage, contender_state->identity(), &contender_permit));

        control().stream_sync_hook = [&] {
            if (!control().observed_streams.empty() && control().observed_streams.back() == aicore_stream) {
                control().stream_sync_rc = -996;
            } else {
                control().stream_sync_rc = 0;
            }
        };
        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -996);
        EXPECT_FALSE(attempt.empty());
        EXPECT_TRUE(state->runner_claimed);
        EXPECT_FALSE(runner.try_acquire_native_run(contender.storage, contender_state->identity(), &contender_permit));
        EXPECT_NE(device_free_caller_buffer_ctx(&runner, buf), 0);

        control().stream_sync_hook = {};
        control().stream_sync_rc = 0;
        control().observed_streams.clear();
        EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), failure);
        EXPECT_TRUE(attempt.empty());
        EXPECT_FALSE(runner.native_run_active());
        EXPECT_NE(
            std::find(control().observed_streams.begin(), control().observed_streams.end(), &caller),
            control().observed_streams.end()
        );
        EXPECT_NE(
            std::find(control().observed_streams.begin(), control().observed_streams.end(), aicore_stream),
            control().observed_streams.end()
        );
        EXPECT_EQ(
            std::find(control().observed_streams.begin(), control().observed_streams.end(), hidden_aicpu),
            control().observed_streams.end()
        );

        EXPECT_TRUE(runner.try_acquire_native_run(contender.storage, contender_state->identity(), &contender_permit));
        runner.release_native_run(contender.storage);
        ASSERT_EQ(simpler_finalize_run(&runner, contender.storage), 0);
        EXPECT_EQ(device_free_caller_buffer_ctx(&runner, buf), 0);
    }
}

TEST_F(NativeAdmissionTest, OrdinaryCallerKeepPreventsTerminalFree) {
    for (bool managed : {false, true}) {
        ProgramCloseRunner runner(managed);
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        auto &c = control();
        void *ptr = device_malloc_ctx(&runner, 512);
        ASSERT_NE(ptr, nullptr);
        const CallerBufferSpan span{reinterpret_cast<uint64_t>(ptr), 512};
        constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, id), 0);
        device_release_caller_buffers_ctx(&runner, id, 1);
        c.selected_free = ptr;
        EXPECT_NE(device_free_caller_buffer_ctx(&runner, ptr), 0);
        EXPECT_EQ(finalize_device(&runner), 0);
        EXPECT_EQ(c.selected_free_attempts, 0U);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        EXPECT_EQ(runner.caller_buffer_count(), 0U);
        EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);

        const auto allocations = c.allocations;
        EXPECT_EQ(device_malloc_ctx(&runner, 512), nullptr);
        EXPECT_EQ(runner.attach_current_thread(0), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(runner.device_id(), -1);
        EXPECT_EQ(device_malloc_ctx(&runner, 512), nullptr);
        EXPECT_EQ(c.allocations, allocations);
        alignas(64) std::array<unsigned char, 512> storage{};
        auto release = [](void *, void *) {
            return 0;
        };
        EXPECT_NE(device_adopt_caller_buffer_ctx(&runner, storage.data(), 64, storage.size(), release, nullptr), 0);
        EXPECT_EQ(runner.caller_buffer_count(), 0U);
        EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
        EXPECT_EQ(finalize_device(&runner), 0);
    }
}

TEST_F(NativeAdmissionTest, OrdinaryBorrowedKeepRefusesCloseWithoutReset) {
    struct BorrowedRunner : Runner {
        void external_owner_reset() {
            native_admission_transport::release_provider_state();
            mem_alloc_.abandon_after_device_failure();
            caller_device_buffers_.retire_released_caller_allocations([&](void *base) {
                return mem_alloc_.tracks_allocation(base);
            });
        }
    } runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    const size_t before = committed_device_memory_ctx(&runner);
    void *ptr = device_malloc_ctx(&runner, 512);
    ASSERT_NE(ptr, nullptr);
    const CallerBufferSpan span{reinterpret_cast<uint64_t>(ptr), 512};
    constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
    ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, id), 0);
    device_release_caller_buffers_ctx(&runner, id, 1);
    control().selected_free = ptr;
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(control().selected_free_attempts, 0U);
    EXPECT_FALSE(runner.terminal_reset_confirmed());
    EXPECT_EQ(committed_device_memory_ctx(&runner), before + 512U);
    runner.external_owner_reset();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerStorageBlocksDestroyUntilClose) {
    struct OwnedRunner : Runner {
        explicit OwnedRunner(bool &destroyed) :
            destroyed_(destroyed) {}
        ~OwnedRunner() override { destroyed_ = true; }
        bool &destroyed_;
    };
    bool destroyed = false;
    auto *runner = new OwnedRunner(destroyed);
    ASSERT_NE(device_malloc_ctx(runner, 512), nullptr);
    destroy_device_context(runner);
    ASSERT_FALSE(destroyed);
    ASSERT_EQ(finalize_device(runner), 0);
    destroy_device_context(runner);
    EXPECT_TRUE(destroyed);
}

TEST_F(NativeAdmissionTest, OrdinaryUnboundCloseRetriesUnpublishedStorage) {
    ColdKernelRunner runner;
    auto &c = control();
    c.fail_allocation = c.allocations + 1;
    c.allocation_failure_rc = -44;
    c.allocation_failure_with_storage = true;
    ASSERT_EQ(device_malloc_ctx(&runner, 512), nullptr);
    ASSERT_EQ(committed_device_memory_ctx(&runner), 512U);
    c.selected_free = c.allocated_device_blocks.back().first;
    c.selected_free_rc = -32;
    EXPECT_EQ(finalize_device(&runner), -32);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 512U);
    c.selected_free_rc = 0;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(c.selected_free_attempts, 2U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
}

TEST_F(NativeAdmissionTest, OrdinaryUnboundBorrowSurvivesKernelSlotRetirement) {
    enum class Path { Prepared, Submitted, ExternalFirst };
    for (Path path : {Path::Prepared, Path::Submitted, Path::ExternalFirst}) {
        alignas(64) std::array<unsigned char, 512> storage{};
        int releases = 0;
        ColdKernelRunner runner;
        auto release = [](void *state, void *) {
            ++*static_cast<int *>(state);
            return 0;
        };
        ASSERT_EQ(device_adopt_caller_buffer_ctx(&runner, storage.data(), 64, storage.size(), release, &releases), 0);
        const CallerBufferSpan span{reinterpret_cast<uint64_t>(storage.data()), 64};
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, 1), 0);
        ASSERT_EQ(initialize_cold_kernel_runner(runner, 2), 0);
        Attempt attempt(runner, 0, 9871);
        use_caller_preparation(attempt);
        ASSERT_EQ(attempt.prepare(), 0);
        int caller;
        if (path == Path::ExternalFirst) {
            void *out = device_malloc_ctx(&runner, 64);
            ASSERT_NE(out, nullptr);
            const CallerDeviceBuffers::Span write{reinterpret_cast<uint64_t>(out), 64};
            ASSERT_TRUE(runner.declare_caller_buffer_writes(1, &write, 1));
            device_release_caller_buffers_ctx(&runner, 1, 0);
            EXPECT_TRUE(runner.caller_buffer_written_by_other_run(2, write.addr, write.bytes));
            ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
            EXPECT_FALSE(runner.caller_buffer_written_by_other_run(2, write.addr, write.bytes));
        } else {
            if (path == Path::Submitted) {
                ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
                EXPECT_TRUE(runner.external_buffer_borrows_live());
                EXPECT_EQ(runner.caller_buffer_borrow_count(), 1U);
            }
            ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
            EXPECT_TRUE(runner.external_buffer_borrows_live());
            const auto charge = committed_device_memory_ctx(&runner);
            EXPECT_EQ(device_free_caller_buffer_ctx(&runner, storage.data()), PTO_RUNTIME_ERR_INVALID_STATE);
            EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INVALID_STATE);
            EXPECT_EQ(committed_device_memory_ctx(&runner), charge);
            EXPECT_EQ(releases, 0);
            device_release_caller_buffers_ctx(&runner, 1, 0);
        }
        EXPECT_EQ(finalize_device(&runner), 0);
        EXPECT_EQ(releases, 1);
    }
}

TEST_F(NativeAdmissionTest, OrdinaryUnboundBorrowSurvivesProgramInitialization) {
    alignas(64) std::array<unsigned char, 512> storage{};
    int releases = 0;
    ColdKernelRunner runner;
    auto release = [](void *state, void *) {
        ++*static_cast<int *>(state);
        return 0;
    };
    ASSERT_EQ(device_adopt_caller_buffer_ctx(&runner, storage.data(), 64, storage.size(), release, &releases), 0);
    const CallerBufferSpan span{reinterpret_cast<uint64_t>(storage.data()), 64};
    ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, 1), 0);
    control().loader_start_rc = 0;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    ASSERT_EQ(
        simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, nullptr, 0
        ),
        0
    );
    const auto charged = committed_device_memory_ctx(&runner);
    EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(committed_device_memory_ctx(&runner), charged);
    EXPECT_EQ(releases, 0);
    device_release_caller_buffers_ctx(&runner, 1, 0);
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(releases, 1);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
}

TEST_F(NativeAdmissionTest, OrdinaryCallerPartialCloseRevokesOnlyReleasedStorage) {
    Runner runner;
    auto &c = control();
    void *a = device_malloc_ctx(&runner, 512);
    void *b = device_malloc_ctx(&runner, 512);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    void *released = nullptr;
    void *retained = nullptr;
    c.free_hook = [&](void *ptr) {
        if (ptr != a && ptr != b) return 0;
        if (released != nullptr) {
            retained = ptr;
            return -44;
        }
        released = ptr;
        return 0;
    };
    EXPECT_EQ(finalize_device(&runner), -44);
    ASSERT_NE(released, nullptr);
    ASSERT_NE(retained, nullptr);
    EXPECT_EQ(runner.caller_buffer_count(), 1U);
    const CallerBufferSpan stale{reinterpret_cast<uint64_t>(released), 512};
    const CallerBufferSpan live{reinterpret_cast<uint64_t>(retained), 512};
    constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
    EXPECT_NE(device_borrow_caller_buffers_ctx(&runner, &stale, 1, id), 0);
    EXPECT_EQ(device_borrow_caller_buffers_ctx(&runner, &live, 1, id), 0);
    device_release_caller_buffers_ctx(&runner, id, 0);
    c.free_hook = {};
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(runner.caller_buffer_count(), 0U);
    EXPECT_EQ(c.bytes, 0U);
}

TEST_F(NativeAdmissionTest, OrdinaryCallerReinitAcceptsCombinedAddressRange) {
    alignas(64) std::array<unsigned char, 1024> backing{};
    auto &c = control();
    c.loader_start_rc = 0;
    ColdKernelRunner runner;
    const uint8_t binary = 1;
    const auto env = test_runtime_env();
    auto initialize = [&] {
        return simpler_init(
            &runner, 0, aicpu_executor.data(), aicpu_executor.size(), aicore_executor.data(), aicore_executor.size(),
            &binary, 1, &env, nullptr, 0
        );
    };
    ASSERT_EQ(initialize(), 0);
    auto *base = backing.data();
    auto *second = base + 512;
    // The transport retires these ranges, while the test owns their shared backing.
    c.free_hook = [&](void *ptr) {
        if (ptr == base || ptr == second) c.reuse_once = {ptr, 0};
        return 0;
    };
    c.reuse_once = {base, 512};
    ASSERT_EQ(device_malloc_ctx(&runner, 512), base);
    c.reuse_once = {second, 512};
    ASSERT_EQ(device_malloc_ctx(&runner, 512), second);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
    ASSERT_EQ(initialize(), 0);
    c.reuse_once = {base, backing.size()};
    ASSERT_EQ(device_malloc_ctx(&runner, backing.size()), base);
    const CallerBufferSpan last{reinterpret_cast<uint64_t>(base) + backing.size() - 1, 1};
    const CallerBufferSpan over{last.addr, 2};
    constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
    EXPECT_NE(device_borrow_caller_buffers_ctx(&runner, &over, 1, id), 0);
    device_release_caller_buffers_ctx(&runner, id, 0);
    ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, &last, 1, id), 0);
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, base), PTO_RUNTIME_ERR_INVALID_STATE);
    device_release_caller_buffers_ctx(&runner, id, 0);
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, base), 0);
    EXPECT_EQ(finalize_device(&runner), 0);
    c.reuse_once = {};
    c.free_hook = {};
}

TEST_F(NativeAdmissionTest, OrdinaryCallerRecordsRetireAtClose) {
    for (bool managed : {false, true}) {
        Runner runner(managed);
        void *a = device_malloc_ctx(&runner, 512);
        void *b = device_malloc_ctx(&runner, 1024);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        ASSERT_EQ(finalize_device(&runner), 0);
        EXPECT_EQ(runner.caller_buffer_count(), 0U);
    }
}

#ifdef CONTEXT_ARCH_A5
TEST_F(NativeAdmissionTest, CallerFreeAfterLastUseDependsOnDeviceHealth) {
    for (bool poisoned : {false, true}) {
        SCOPED_TRACE(poisoned);
        GateRecoveryRunner runner;
        void *first = device_malloc_ctx(&runner, 512);
        void *second = device_malloc_ctx(&runner, 1024);
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        const CallerBufferSpan spans[] = {
            {reinterpret_cast<uint64_t>(first), 512}, {reinterpret_cast<uint64_t>(second), 1024}
        };
        constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
        ASSERT_EQ(device_borrow_caller_buffers_ctx(&runner, spans, 2, id), 0);
        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            if (ptr == first || ptr == second) ++free_calls;
            return 0;
        };
        EXPECT_EQ(device_free_caller_buffer_ctx(&runner, first), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(free_calls, 0U);

        device_release_caller_buffers_ctx(&runner, id, 0);
        EXPECT_EQ(runner.caller_buffer_borrow_count(), 0U);
        EXPECT_EQ(runner.caller_buffer_retained_count(), 0U);
        EXPECT_EQ(committed_device_memory_ctx(&runner), 1536U);
        if (poisoned) runner.recover_device_or_mark_unusable(507018);
        EXPECT_EQ(runner.can_accept_run(), !poisoned);
        for (void *buffer : {first, second}) {
            EXPECT_EQ(device_free_caller_buffer_ctx(&runner, buffer), poisoned ? PTO_RUNTIME_ERR_INTERNAL : 0);
        }
        EXPECT_EQ(free_calls, poisoned ? 0U : 2U);
        EXPECT_EQ(runner.caller_buffer_count(), poisoned ? 2U : 0U);
        EXPECT_EQ(committed_device_memory_ctx(&runner), poisoned ? 1536U : 0U);

        if (poisoned) {
            EXPECT_EQ(finalize_device(&runner), -992);
            EXPECT_FALSE(runner.terminal_reset_confirmed());
            EXPECT_EQ(runner.caller_buffer_count(), 2U);
            EXPECT_EQ(committed_device_memory_ctx(&runner), 1536U);
            EXPECT_EQ(free_calls, 0U);
            runner.reset_succeeds = true;
        }
        EXPECT_EQ(finalize_device(&runner), 0);
        if (poisoned) {
            EXPECT_TRUE(runner.terminal_reset_confirmed());
        }
        EXPECT_EQ(runner.caller_buffer_count(), 0U);
        EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
        EXPECT_EQ(free_calls, poisoned ? 0U : 2U);
        control().free_hook = {};
        native_admission_transport::release_provider_state();
    }
}

TEST_F(NativeAdmissionTest, OrdinaryCallerFatalFreeStopsAdmission) {
    GateRecoveryRunner runner;
    auto &c = control();
    void *a = device_malloc_ctx(&runner, 512);
    ASSERT_NE(a, nullptr);
    c.selected_free = a;
    c.selected_free_rc = 507899;
    ASSERT_EQ(device_free_caller_buffer_ctx(&runner, a), 507899);
    const bool available = runner.can_accept_run();
    void *b = device_malloc_ctx(&runner, 512);
    alignas(64) std::array<unsigned char, 512> external{};
    int releases = 0;
    auto release = [](void *state, void *) {
        ++*static_cast<int *>(state);
        return 0;
    };
    const int adopted =
        device_adopt_caller_buffer_ctx(&runner, external.data(), 64, external.size(), release, &releases);
    EXPECT_EQ(adopted, PTO_RUNTIME_ERR_INTERNAL);
    const CallerBufferSpan span{reinterpret_cast<uint64_t>(external.data()), 64};
    constexpr uint64_t id = CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID;
    EXPECT_EQ(device_borrow_caller_buffers_ctx(&runner, &span, 1, id), PTO_RUNTIME_ERR_INVALID_STATE);
    device_release_caller_buffers_ctx(&runner, id, 0);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 512U);
    EXPECT_EQ(releases, 0);
    c.selected_free_rc = 0;
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_FALSE(available);
    EXPECT_EQ(b, nullptr);
    EXPECT_EQ(releases, 0);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerFatalReleaseSerializesAdmission) {
    struct PausedRunner : GateRecoveryRunner {
        std::mutex mu;
        std::condition_variable cv;
        bool publishing{false};
        bool proceed{false};
        void mark_device_unusable(int rc) override {
            std::unique_lock lock(mu);
            publishing = true;
            cv.notify_all();
            cv.wait(lock, [&] {
                return proceed;
            });
            GateRecoveryRunner::mark_device_unusable(rc);
        }
        bool caller_memory_available() {
            std::unique_lock lock(caller_memory_mu_, std::try_to_lock);
            return lock.owns_lock();
        }
    } runner;
    auto &c = control();
    void *a = device_malloc_ctx(&runner, 512);
    void *b = device_malloc_ctx(&runner, 512);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    c.selected_free = a;
    c.selected_free_rc = 507899;
    const size_t allocation_calls = c.allocations;
    int first_rc = 0, second_rc = 0;
    void *next = nullptr;
    std::thread first([&] {
        first_rc = device_free_caller_buffer_ctx(&runner, a);
    });
    {
        std::unique_lock lock(runner.mu);
        const bool publishing = runner.cv.wait_for(lock, std::chrono::seconds(5), [&] {
            return runner.publishing;
        });
        EXPECT_TRUE(publishing);
        if (publishing) EXPECT_FALSE(runner.caller_memory_available());
    }
    std::thread second([&] {
        next = device_malloc_ctx(&runner, 512);
        second_rc = device_free_caller_buffer_ctx(&runner, b);
    });
    {
        std::lock_guard lock(runner.mu);
        runner.proceed = true;
    }
    runner.cv.notify_all();
    first.join();
    second.join();
    EXPECT_EQ(first_rc, 507899);
    EXPECT_EQ(second_rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(next, nullptr);
    EXPECT_EQ(c.allocations, allocation_calls);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 1024U);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerNeedsDeviceBindingWithoutExecutionTimeout) {
    struct AclOnlyRunner : Runner {
        AclOnlyRunner() { timeout_configuration_rc_ = PTO_RUNTIME_ERR_INVALID_STATE; }
    } runner;
    const auto before = control().attach_calls;
    void *ptr = device_malloc_ctx(&runner, 512);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, ptr), 0);
    EXPECT_EQ(control().attach_calls, before + 2);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
}

TEST_F(NativeAdmissionTest, OrdinaryCallerUsesItsOwnDeviceContext) {
    struct BoundRunner : GateRecoveryRunner {
        int current{1};
        int bind_current_thread(int device) override {
            const int rc = GateRecoveryRunner::bind_current_thread(device);
            if (rc == 0) current = device;
            return rc;
        }
    } runner;
    auto &c = control();
    const size_t allocations = c.allocations;
    c.next_attach_rc = -44;
    EXPECT_EQ(device_malloc_ctx(&runner, 512), nullptr);
    EXPECT_EQ(c.allocations, allocations);
    void *ptr = device_malloc_ctx(&runner, 512);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(runner.current, 0);
    runner.current = 1;
    c.selected_free = ptr;
    c.next_attach_rc = -44;
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, ptr), -44);
    EXPECT_EQ(c.selected_free_attempts, 0U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 512U);
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, ptr), 0);
    EXPECT_EQ(runner.current, 0);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
}

TEST_F(NativeAdmissionTest, CalendarSampleDrainFailureUsesProgramResetAndKeepsTheUnknownTransfer) {
    struct SampleRunner : GateRecoveryRunner {
        int finalize_impl() override {
            if (!can_accept_run()) return GateRecoveryRunner::finalize_impl();
            const int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
    } runner;
    auto &c = control();
    c.defer_downloads = true;
    c.pinned_available = 4096;
    c.stream_sync_rc = 507018;
    void *device{};
    std::shared_ptr<void> owner;
    ASSERT_EQ(runner.reserve_calendar_sample(0, 192, &device, owner), 0);
    runner.submit_calendar_sample(std::move(owner), [](const void *) {
        ADD_FAILURE();
    });
    EXPECT_EQ(finalize_device(&runner), 507018);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_FALSE(runner.terminal_reset_confirmed());
    EXPECT_GT(committed_device_memory_ctx(&runner), 0u);
    EXPECT_EQ(c.live_host_allocations, 1u);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0u);
    EXPECT_EQ(c.stream_destroy_calls, 0u);
    EXPECT_EQ(c.observed_streams.size(), 2u);
    // Simulate the provider reclaiming the quarantined pinned allocation.
    native_admission_transport::release_provider_state();
    ASSERT_EQ(c.budgeted_pinned.size(), 1u);
    std::free(c.budgeted_pinned.begin()->first);
}

TEST_F(NativeAdmissionTest, OrdinaryCallerCloseStopsAfterWorkspaceFatalError) {
    struct WorkspaceRunner : GateRecoveryRunner {
        using GateRecoveryRunner::workspace_;
        int finalize_impl() override {
            if (!can_accept_run()) return GateRecoveryRunner::finalize_impl();
            const int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
    } runner;
    void *w1 = runner.workspace_.acquire(WorkspaceManager::staging_region(20), {}, 512);
    void *w2 = runner.workspace_.acquire(WorkspaceManager::staging_region(21), {}, 512);
    void *caller = device_malloc_ctx(&runner, 512);
    ASSERT_NE(w1, nullptr);
    ASSERT_NE(w2, nullptr);
    ASSERT_NE(caller, nullptr);
    auto &c = control();
    size_t ws_calls = 0, caller_calls = 0;
    c.free_hook = [&](void *ptr) {
        if (ptr == caller) ++caller_calls;
        if (ptr == w1 || ptr == w2) return ++ws_calls == 1 ? 507899 : -44;
        return 0;
    };
    EXPECT_EQ(finalize_device(&runner), 507899);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(ws_calls, 1U);
    EXPECT_EQ(caller_calls, 0U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 1536U);
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(caller_calls, 0U);
    EXPECT_EQ(ws_calls, 1U);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_EQ(caller_calls, 0U);
    EXPECT_EQ(ws_calls, 1U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
    c.free_hook = {};
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerClosePreservesFirstErrorAndStopsAfterLaterFatal) {
    struct WorkspaceRunner : GateRecoveryRunner {
        using GateRecoveryRunner::workspace_;
    } runner;
    for (uint32_t slot : {20U, 21U, 22U}) {
        ASSERT_NE(runner.workspace_.acquire(WorkspaceManager::staging_region(slot), {}, 512), nullptr);
    }
    void *caller = device_malloc_ctx(&runner, 512);
    ASSERT_NE(caller, nullptr);
    auto &c = control();
    size_t releases = 0;
    c.free_hook = [&](void *ptr) {
        EXPECT_NE(ptr, caller);
        ++releases;
        return releases == 1 ? -44 : 507899;
    };
    EXPECT_EQ(finalize_device(&runner), -44);
    EXPECT_EQ(runner.quarantine_rc, 507899);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(releases, 2U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 2048U);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(runner.workspace_.report(&report));
    EXPECT_EQ(report.release_unconfirmed_blocks, 3U);
    EXPECT_NE(finalize_device(&runner), 0);
    EXPECT_EQ(releases, 2U);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_EQ(releases, 2U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
    c.free_hook = {};
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryCloseStopsOnFatalWorkspaceRetry) {
    struct WorkspaceRunner : GateRecoveryRunner {
        using GateRecoveryRunner::workspace_;
    } runner;
    void *w1 = runner.workspace_.acquire(WorkspaceManager::staging_region(20), {}, 512);
    void *w2 = runner.workspace_.acquire(WorkspaceManager::staging_region(21), {}, 512);
    ASSERT_NE(w1, nullptr);
    ASSERT_NE(w2, nullptr);
    size_t attempts = 0;
    auto &c = control();
    c.free_hook = [&](void *ptr) {
        if (ptr != w1 && ptr != w2) return 0;
        ++attempts;
        if (attempts <= 2) return -44;
        return attempts == 3 ? 507899 : -45;
    };
    EXPECT_EQ(finalize_device(&runner), -44);
    EXPECT_EQ(attempts, 3U);
    EXPECT_EQ(runner.quarantine_rc, 507899);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(device_malloc_ctx(&runner, 512), nullptr);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(runner.workspace_.report(&report));
    EXPECT_EQ(report.reserved_bytes + report.relinquished_bytes, 1024U);
    EXPECT_EQ(report.relinquished_bytes, 512U);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    EXPECT_EQ(attempts, 3U);
    c.free_hook = {};
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerSweepStopsBeforeRuntimeStorageOnFailure) {
    struct MixedRunner : Runner {
        using Runner::mem_alloc_;
    } runner;
    auto &c = control();
    void *ordinary = runner.mem_alloc_.alloc(1024);
    void *caller = device_malloc_ctx(&runner, 512);
    ASSERT_NE(ordinary, nullptr);
    ASSERT_NE(caller, nullptr);
    size_t runtime_releases = 0;
    c.free_hook = [&](void *ptr) {
        if (ptr == ordinary) ++runtime_releases;
        return ptr == caller ? -44 : 0;
    };
    EXPECT_EQ(finalize_device(&runner), -44);
    EXPECT_EQ(runtime_releases, 0U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 1536U);
    c.free_hook = {};
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
}

TEST_F(NativeAdmissionTest, OrdinaryCallerFatalAllocationRetainsUnpublishedStorage) {
    GateRecoveryRunner runner;
    auto &c = control();
    void *a = device_malloc_ctx(&runner, 512);
    ASSERT_NE(a, nullptr);
    c.fail_allocation = c.allocations + 1;
    c.allocation_failure_rc = 507899;
    c.allocation_failure_with_storage = true;
    EXPECT_EQ(device_malloc_ctx(&runner, 1024), nullptr);
    ASSERT_FALSE(runner.can_accept_run());
    EXPECT_EQ(committed_device_memory_ctx(&runner), 1536U);
    c.selected_free = a;
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, a), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(c.selected_free_attempts, 0U);
    runner.reset_succeeds = true;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(c.selected_free_attempts, 0U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
    native_admission_transport::release_provider_state();
}

TEST_F(NativeAdmissionTest, OrdinaryBorrowedCloseRetainsUnconfirmedFailure) {
    struct BorrowedClose : Runner {
        int finalize_impl() override {
            if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
            int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
        void external_owner_reset() {
            native_admission_transport::release_provider_state();
            mem_alloc_.abandon_after_device_failure();
            caller_device_buffers_.retire_released_caller_allocations([&](void *base) {
                return mem_alloc_.tracks_allocation(base);
            });
        }
    } runner;
    ASSERT_EQ(initialize_capture_runner(runner), 0);
    auto &c = control();
    void *p = device_malloc_ctx(&runner, 512);
    ASSERT_NE(p, nullptr);
    c.selected_free = p;
    c.selected_free_rc = 507899;
    const int first = finalize_device(&runner);
    EXPECT_EQ(first, 507899);
    const bool available = runner.can_accept_run();
    const size_t retained = committed_device_memory_ctx(&runner);
    c.selected_free_rc = 0;
    const int second = finalize_device(&runner);
    EXPECT_FALSE(available);
    EXPECT_NE(second, 0);
    EXPECT_NE(runner.teardown_proof(), TeardownProof::SweptClean);
    EXPECT_EQ(retained, 512U);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_FALSE(runner.terminal_reset_confirmed());
    runner.external_owner_reset();
}

TEST_F(NativeAdmissionTest, OrdinaryCallerRetryableCloseKeepsAccounting) {
    Runner runner;
    auto &c = control();
    void *p = device_malloc_ctx(&runner, 512);
    ASSERT_NE(p, nullptr);
    c.selected_free = p;
    c.selected_free_rc = -32;
    EXPECT_EQ(device_free_caller_buffer_ctx(&runner, p), -32);
    EXPECT_EQ(c.selected_free_attempts, 1U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 512U);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    c.selected_free_rc = -44;
    EXPECT_EQ(finalize_device(&runner), -44);
    EXPECT_EQ(c.selected_free_attempts, 2U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 512U);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 0);
    c.selected_free_rc = 0;
    EXPECT_EQ(finalize_device(&runner), 0);
    EXPECT_EQ(c.selected_free_attempts, 3U);
    EXPECT_EQ(committed_device_memory_ctx(&runner), 0U);
    EXPECT_EQ(simpler_execution_environment_releasable_ctx(&runner), 1);
    EXPECT_EQ(c.bytes, 0U);
    native_admission_transport::release_provider_state();
}
#endif

}  // namespace native_admission_test
