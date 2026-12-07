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

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <new>
#include <thread>
#include "fixture.h"
#include "acl/acl.h"
#include "aicpu_topology_probe.h"
#include "device_runner.h"
#include "kernel_platform_ops.h"
#include "aicore_scheduler_error.h"
#include "urma_queue_drain.h"
#include "state.h"
#include "../../a5/runtime/urma_fault_domain.h"
#define private public
#include "chip_worker.h"
#undef private
#include "chip_run_lane.h"

namespace {
thread_local bool g_fail_host_allocations = false;
}  // namespace

void *operator new(std::size_t bytes) {
    if (g_fail_host_allocations) throw std::bad_alloc();
    if (void *ptr = std::malloc(bytes == 0 ? 1 : bytes)) return ptr;
    throw std::bad_alloc();
}
void *operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void *ptr) noexcept { std::free(ptr); }
void operator delete[](void *ptr, std::size_t) noexcept { std::free(ptr); }

using simpler::test::FaultDomain;
using simpler::test::UrmaFault;

class CalendarFaultTestPeer {
public:
    static void bind(DeviceRunner &runner, DeviceRunner::PreparedExecution &prepared) {
        if (runner.stream_aicore_ == nullptr) ASSERT_EQ(rtStreamCreate(&runner.stream_aicore_, 0), 0);
        prepared.streams.aicore = runner.stream_aicore_;
        ASSERT_EQ(runner.arm_run_fence(prepared), 0);
        for (auto role : {RunCompletionFence::StreamRole::Aicpu, RunCompletionFence::StreamRole::Aicore}) {
            ASSERT_EQ(runner.record_run_boundary(prepared, role), 0);
        }
    }

    static void
    arm_for_observation(DeviceRunner &runner, DeviceRunner::PreparedExecution &prepared, DeviceFaultMonitor &monitor) {
        prepared.aicpu_fault_watch = true;
        runner.timeout_config_.stream_sync_timeout_ms = 0;
        ASSERT_TRUE(runner.arm_calendar_fault(prepared, monitor, {}));
    }

    static bool retire_watch(DeviceRunner &runner, const DeviceRunner::PreparedExecution &prepared) {
        const bool retired = runner.calendar_faults_.retire(prepared.identity.run_epoch, true);
        runner.calendar_faults_.stop();
        return retired;
    }

    static void abort_matched_run(DeviceRunner &runner, DeviceRunner::PreparedExecution &prepared, int sdk_error) {
        KernelArgsHelper args;
        DfxRunConfig dfx;
        dfx.scope_stats_enabled = true;
        ASSERT_EQ(runner.ensure_device_run_result_region(prepared.identity, args, dfx), 0);
        auto &result = reinterpret_cast<NativeInvocationResultStorage *>(args.args.run_result_data_base)->result;
        result.published = prepared.identity.run_epoch;
        result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
        result.completion_code = runtime_status_from_error_code(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        result.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
        ASSERT_EQ(
            runner.recover_calendar_fault({prepared.identity, prepared.streams.aicore, {}}, sdk_error),
            CalendarFaultRecovery::Outcome::Aborted
        );
    }
};

namespace {
struct QueueMemory {
    bool device_usable;
    template <typename T>
    static bool read(uint64_t address, T &value) {
        if (address == 0) return false;
        std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
        return true;
    }

    static bool read_owners(uint64_t address, UrmaRowOwner *owners, uint32_t count) {
        std::memcpy(owners, reinterpret_cast<const void *>(address), count * sizeof(*owners));
        return true;
    }

    template <typename T>
    static bool write(uint64_t address, T value) {
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
        return true;
    }

    UrmaScanState inspect_prefix(
        uint64_t address, uint32_t depth, uint32_t completed, uint32_t target, uint32_t /*sq_depth*/,
        uint32_t /*completed_bb*/, uint32_t /*target_bb*/
    ) const {
        return device_usable ?
                   simpler::urma::inspect_cq_entries<UrmaScanState>(*this, address, depth, completed, target) :
                   UrmaScanState::LAUNCH_BLOCKED;
    }
    UrmaScanState ring_doorbell(uint64_t address, uint32_t value) const {
        if (!device_usable) return UrmaScanState::LAUNCH_BLOCKED;
        return write(address, value) ? UrmaScanState::READY : UrmaScanState::FAILED;
    }
};
}  // namespace

// The simulator owns the domain and queue memory. The signed device status,
// Native Run carrier, worker slot and caller buffer registry are exercised together.
extern "C" int acquire_hbg_urma_run(void *handle, const uint64_t *scalars, int32_t count, UrmaRunLease *use) {
    auto &domain = *static_cast<FaultDomain *>(handle);
    if (count != 1) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (scalars[0] != domain.addr()) return 0;
    if (domain.queue_active) return COMM_DOMAIN_ADMISSION_STOPPED;
    ++domain.acquired;
    auto owner = std::shared_ptr<void>(&domain, [](void *value) {
        ++static_cast<FaultDomain *>(value)->released;
    });
    domain.queue_active = true;
    auto claim = std::shared_ptr<void>(&domain, [](void *value) {
        static_cast<FaultDomain *>(value)->queue_active = false;
    });
    use->domains.push_back(
        {domain.binding, std::move(owner), std::move(claim),
         [](void *value, UrmaQueueDrainProgress &progress, UrmaWait mode, const UrmaLaunchPermission &permission) {
             auto &domain = *static_cast<FaultDomain *>(value);
             ++domain.drain_checks;
             if (domain.block_first_check) {
                 const auto deadline_ticks = mode.deadline.time_since_epoch().count();
                 if (domain.drain_checks == 1) {
                     domain.first_drain_deadline_ticks = deadline_ticks;
                     return UrmaScanState::LAUNCH_BLOCKED;
                 }
                 EXPECT_EQ(deadline_ticks, domain.first_drain_deadline_ticks);
             }
             if (domain.check_allocation_failures != 0) {
                 --domain.check_allocation_failures;
                 throw std::bad_alloc();
             }
             const auto gate = permission.lock();
             if (domain.drain_checks == domain.complete_on_check) domain.set_cqe(domain.row, 0, true);
             return simpler::urma::check_urma_queues(
                 QueueMemory{gate && gate->open()}, domain.binding, &progress, mode
             );
         }}
    );
    return 0;
}

namespace simpler::a5 {
bool probe_aicpu_topology(uint32_t, const AicpuDeviceOccupancy &, AicpuTopology &) { return false; }
}  // namespace simpler::a5

std::shared_ptr<SchedulerNotificationStorage>
DeviceRunner::make_scheduler_notification_storage(void *, SchedulerNotificationPurpose) {
    return nullptr;
}

namespace native_admission_test {
thread_local bool refuse_next_host_allocation = false;
namespace {

int allocate_test_calendar_notifications(size_t count, SchedulerDoneNotifications *out) {
    struct alignas(32) Counter {
        uint32_t value{};
    };
    auto counters = std::make_shared<std::vector<Counter>>(count);
    out->owner = counters;
    for (auto &counter : *counters) {
        const auto address = reinterpret_cast<uint64_t>(&counter.value);
        out->addresses.push_back(address);
        out->add_addresses.push_back(address + 8);
    }
    return 0;
}

void configure_test_rings(CallConfig &config) {
    config.aicpu_thread_num = 2;
    for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
        config.runtime_env.ring_task_window[i] = 4;
        config.runtime_env.ring_heap[i] = test_heap_capacity();
        config.runtime_env.ring_dep_pool[i] = 4;
    }
}

class FaultRunner : public Runner {
public:
    using Runner::wait_run_fence;
    FaultRunner(FaultDomain &domain, bool put, UrmaFault fault) :
        domain_(domain),
        put_(put),
        fault_(fault) {
        callables_[1].signature = {put ? ArgDirection::IN : ArgDirection::OUT, ArgDirection::SCALAR};
    }
    void set_callable_signature(std::vector<ArgDirection> signature) { callables_[1].signature = std::move(signature); }

    void mark_device_unusable(int rc) override {
        revoke_urma_launches_and_mark([&] {
            Runner::mark_device_unusable(rc);
        });
    }
    void recover_device_or_mark_unusable(int rc) override {
        revoke_urma_launches_and_mark([&] {
            Runner::recover_device_or_mark_unusable(rc);
        });
    }
    uint64_t operand{};
    int status{};
    int output_copy_error{};
    int poll_calls{};
    int retire_busy_count{};
    bool chip_stops_after_post{};
    bool complete_cqe_on_drain{false};
    bool inject_bad_cqe_on_wait_proofs{false};
    bool stream_verdict_ready{true};
    bool use_base_nonblocking_query{false};
    bool use_stream_fence_drain{false};
    int nonblocking_error{0};
    bool block_drain{false};
    bool drain_blocked{false};
    UrmaWait::Clock::time_point chip_stopped_at{};
    std::mutex drain_gate_mu;
    std::condition_variable drain_gate_cv;
    int query_execution_error_nonblocking(const ActiveExecution &active) override {
        if (nonblocking_error != 0) return active.prepared->record_stream_verdict(nonblocking_error);
        if (use_base_nonblocking_query) return Runner::query_execution_error_nonblocking(active);
        if (!stream_verdict_ready) return 0;
        if (fault_ != UrmaFault::HostReceipt && status != 0) return active.prepared->record_stream_verdict(status);
        return Runner::query_execution_error_nonblocking(active);
    }
    void release_drain_gate() {
        std::lock_guard<std::mutex> lock(drain_gate_mu);
        block_drain = false;
        drain_gate_cv.notify_all();
    }
    int acquire_scheduler_notifications(
        uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override {
        if (purpose != SchedulerNotificationPurpose::CALENDAR_COUNTER)
            return Runner::acquire_scheduler_notifications(slot, purpose, count, out);
        return allocate_test_calendar_notifications(count, out);
    }

    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        auto launch = Runner::launch_execution_impl(prepared, std::move(permit));
        if (launch.rc != 0) return launch;
        prepared.resources_owned = true;
        domain_.run_kernel(operand, put_, fault_);
        if (chip_stops_after_post) prepared.physical_complete = true;
        status = runtime_status_from_error_code(aicore_scheduler_runtime_error_code(domain_.lane_error));
        return launch;
    }
    int prepare_result_cached(uint32_t slot, uint64_t epoch) {
        KernelArgsHelper kargs;
        DfxRunConfig kdfx;
        kdfx.scope_stats_enabled = true;
        note_result_epoch(slot, epoch);
        return ensure_device_run_result_region(NativeRunIdentity{epoch, epoch, epoch, slot}, kargs, kdfx);
    }
    int wait_execution_proofs(ActiveExecution &active) override {
        if (inject_bad_cqe_on_wait_proofs && active.prepared != nullptr) {
            active.prepared->physical_complete = true;
            domain_.set_cqe(domain_.row, 0, true, 1);
            return 0;
        }
        return Runner::wait_execution_proofs(active);
    }
    int poll_execution(const ActiveExecution &) override {
        ++poll_calls;
        if (on_poll_execution) on_poll_execution();
        return drain_calls ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    }
    std::function<void()> on_poll_execution;
    DrainOutcome drain_execution(ActiveExecution &active) override {
        {
            std::unique_lock<std::mutex> lock(drain_gate_mu);
            if (block_drain) {
                drain_blocked = true;
                drain_gate_cv.notify_all();
                drain_gate_cv.wait(lock, [&] {
                    return !block_drain;
                });
            }
        }
        ++drain_calls;
        if (use_stream_fence_drain) {
            const int rc = wait_run_fence(*active.prepared);
            if (complete_cqe_on_drain) domain_.set_cqe(domain_.row, 0, true);
            active.prepared->resources_owned = false;
            if (rc != 0) {
                recover_device_or_mark_unusable(rc);
                return DrainOutcome::device_error(rc, active.prepared->physical_complete);
            }
            return DrainOutcome::device_complete(0);
        }
        if (complete_cqe_on_drain) domain_.set_cqe(domain_.row, 0, true);
        const int wait_rc = discharge_boundary_waits(*active.prepared, true);
        if (wait_rc != 0) return DrainOutcome::device_error(wait_rc);
        active.prepared->resources_owned = false;
        active.prepared->physical_complete = true;
        chip_stopped_at = UrmaWait::Clock::now();
        if (output_copy_error) {
            control().copy_error_bytes = 16;
            control().copy_rc = output_copy_error;
        }
        return DrainOutcome::device_error(active.prepared->record_stream_verdict(status), true);
    }
    int retire_completed_execution(ActiveExecution &active) override {
        if (retire_busy_count > 0) {
            --retire_busy_count;
            return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        }
        active.prepared->resources_owned = false;
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }

private:
    FaultDomain &domain_;
    bool put_;
    UrmaFault fault_;
};

[[noreturn]] void exit_with_test_result() {
    const auto &result = *::testing::UnitTest::GetInstance()->current_test_info()->result();
    for (int index = 0; index < result.total_part_count(); ++index) {
        const auto &part = result.GetTestPartResult(index);
        if (part.failed()) std::fprintf(stderr, "%s:%d: %s\n", part.file_name(), part.line_number(), part.message());
    }
    std::_Exit(result.Failed() ? 1 : 0);
}

using OnboardNativeRunContext = NativeRunContext<DeviceRunnerBase>;

enum class SubmitMode {
    PipelineLease,
    Direct,
    CallerStream,
    FrameworkObserverStream,
};

struct HarnessOptions {
    bool chip_stops_after_post{false};
    bool kernel_caller_stream{false};
    bool host_output{false};
    SubmitMode submit_mode{SubmitMode::PipelineLease};
};

ChipWorker &configure_onboard_worker(ChipWorker &worker, DeviceRunnerBase &runner) {
    worker.initialized_ = true;
    worker.device_ctx_ = &runner;
    worker.destroy_device_context_fn_ = [](void *) {};
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 1, {}};
    worker.pipeline_generations_.resize(1);
    worker.runtime_bufs_.emplace_back(get_runtime_size(), get_runtime_alignment(), nullptr);
    worker.prepare_run_fn_ = simpler_prepare_run;
    worker.launch_run_fn_ = simpler_launch_run;
    worker.validate_execution_context_fn_ = simpler_validate_execution_context;
    worker.validate_caller_stream_fn_ = simpler_validate_caller_stream;
    worker.launch_run_on_stream_fn_ = simpler_launch_run_on_stream;
    worker.transfer_completed_run_fn_ = simpler_transfer_completed_kernel_run;
    worker.query_run_completion_fn_ = simpler_query_run_completion;
    worker.poll_run_fn_ = simpler_poll_run;
    worker.inspect_run_state_fn_ = simpler_inspect_run_state;
    worker.progress_run_observation_fn_ = simpler_progress_run_observation;
    worker.wait_run_fn_ = simpler_wait_run;
    worker.wait_run_completion_fn_ = simpler_wait_run_completion;
    worker.collect_run_verdict_fn_ = simpler_collect_run_verdict;
    worker.finalize_run_fn_ = simpler_finalize_run_with_delivery;
    worker.retry_finalize_run_fn_ = simpler_retry_finalize_run;
    worker.device_malloc_ctx_fn_ = device_malloc_ctx;
    worker.device_free_caller_buffer_ctx_fn_ = device_free_caller_buffer_ctx;
    worker.device_borrow_caller_buffers_ctx_fn_ = device_borrow_caller_buffers_ctx;
    worker.device_release_caller_buffers_ctx_fn_ = device_release_caller_buffers_ctx;
    worker.device_retain_caller_buffers_retryable_ctx_fn_ = device_retain_caller_buffers_retryable_ctx;
    worker.device_settle_retained_caller_buffers_ctx_fn_ = device_settle_retained_caller_buffers_ctx;
    return worker;
}

ChipRunLane &configure_host_receipt_worker(ChipWorker &worker, FaultRunner &runner, FaultDomain &domain) {
    runner.urma_comm_context()->handle = &domain;
    configure_onboard_worker(worker, runner);
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    return *worker.run_lane_;
}

struct HostReceiptHarness {
    FaultDomain domain;
    FaultRunner runner;
    int caller_stream_token{0};
    ChipWorker worker;
    ChipRunLane &lane;
    std::array<uint8_t, 4> host_sentinel{{0xAA, 0xBB, 0xCC, 0xDD}};
    ChipStorageTaskArgs args;
    CallConfig config{};
    ChipRun run;
    OnboardNativeRunContext *carrier{nullptr};
    NativeRunIdentity identity{};
    ChipWorkerNativeRun token{};
    int error{SIMPLER_ERROR_NONE};

    HostReceiptHarness(bool put, UrmaFault fault, HarnessOptions options = {}) :
        runner(domain, put, fault),
        lane(configure_host_receipt_worker(worker, runner, domain)) {
        init(fault, options);
    }

    void mark_chip_stopped() { carrier->active_execution->prepared->physical_complete = true; }

    void seed_host_output(uint8_t value) {
        ASSERT_NE(carrier->runtime, nullptr);
        for (const auto &lease : carrier->runtime->tensor_leases()) {
            if (lease.host_ptr == host_sentinel.data() && lease.needs_copy_back) {
                ASSERT_NE(lease.dev_ptr, nullptr);
                ASSERT_EQ(lease.size, host_sentinel.size());
                std::memset(lease.dev_ptr, value, lease.size);
                return;
            }
        }
        FAIL() << "missing Host output lease";
    }

    void observe_until_urma_timeout() {
        while (!carrier->urma_timeout_logged) {
            EXPECT_FALSE(run.progress_observation());
        }
    }

    void inject_sync_only_stream_error(int rc, int wait_budget_ms = 5) {
        runner.status = rc;
        runner.use_base_nonblocking_query = true;
        control().stream_sync_rc = rc;
        mark_chip_stopped();
        if (wait_budget_ms >= 0) runner.set_stream_wait_budget(wait_budget_ms);
    }

private:
    void init(UrmaFault fault, const HarnessOptions &options) {
        runner.chip_stops_after_post = options.chip_stops_after_post;
        if (options.kernel_caller_stream) {
            ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
            ASSERT_EQ(runner.kernel_execution_state().initialize(0, make_onboard_kernel_context_ops()), 0);
            ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);
        }

        runner.operand = worker.malloc(16);
        ChipTensor tensor;
        const uint32_t shape[]{16};
        tensor.init_external(
            reinterpret_cast<void *>(runner.operand), 16, shape, 1, DataType::UINT8, AddressSpace::DEVICE
        );
        args.add_tensor(tensor);
        if (options.host_output) {
            const uint32_t host_shape[]{4};
            ChipTensor host_tensor;
            host_tensor.init_external(
                host_sentinel.data(), host_sentinel.size(), host_shape, 1, DataType::UINT8, AddressSpace::HOST
            );
            runner.set_callable_signature({ArgDirection::OUT, ArgDirection::OUT, ArgDirection::SCALAR});
            args.add_tensor(host_tensor);
        }
        args.add_scalar(domain.addr());

        configure_test_rings(config);
        switch (options.submit_mode) {
        case SubmitMode::Direct:
            run = lane.submit(1, args, config);
            break;
        case SubmitMode::CallerStream:
            run = lane.submit(1, args, config, nullptr, 0, &caller_stream_token);
            break;
        case SubmitMode::FrameworkObserverStream:
            run = lane.submit(
                1, args, config, nullptr, 0, &caller_stream_token, nullptr, ChipRunOwner::FrameworkObserver
            );
            break;
        case SubmitMode::PipelineLease:
            run = lane.submit(1, args, config, PipelineSlotLease{0, 0, 1}, 1, 1);
            break;
        }
        ASSERT_TRUE(run.launched());
        ASSERT_EQ(domain.posted_operand, runner.operand);
        error = fault == UrmaFault::HostReceipt ? SIMPLER_ERROR_NONE :
                fault == UrmaFault::Finish      ? SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED :
                fault == UrmaFault::BadCqe      ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID :
                                                  SIMPLER_ERROR_SCHEDULER_TIMEOUT;
        ASSERT_EQ(runner.status, runtime_status_from_error_code(error));
        ASSERT_EQ(domain.sq_head[domain.row], 1u);
        ASSERT_EQ(domain.sq[domain.row].submittedWqeCount, 1u);
        ASSERT_EQ(worker.native_runs_.size(), 1u);
        auto &entry = *worker.native_runs_.begin()->second;
        carrier = static_cast<OnboardNativeRunContext *>(entry.storage.data());
        identity = carrier->identity();
        token = ChipWorkerNativeRun{identity.pipeline_slot, identity.generation, identity.run_epoch, 1, 1};

        EXPECT_EQ(
            simpler_query_run_completion(&runner, carrier),
            options.chip_stops_after_post ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY
        );
        EXPECT_EQ(domain.drain_checks, 0);
    }
};

template <typename Fn>
void expect_harness_exit(bool put, UrmaFault fault, HarnessOptions options, Fn &&fn, const char *expected_log = "") {
    EXPECT_EXIT(
        ([&] {
            HostReceiptHarness h(put, fault, options);
            if (h.carrier != nullptr) fn(h);
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), expected_log
    );
}

template <typename Fn>
void expect_harness_exit(bool put, UrmaFault fault, Fn &&fn) {
    expect_harness_exit(put, fault, HarnessOptions{}, std::forward<Fn>(fn));
}

template <typename Fn>
void expect_throws_runtime_error(
    Fn &&fn, const std::string &expected_substr, bool forbid_wait_incomplete = false,
    const std::string &forbidden_substr = ""
) {
    try {
        fn();
        ADD_FAILURE() << "expected std::runtime_error containing '" << expected_substr << "'";
    } catch (const NativeRunWaitIncomplete &err) {
        if (forbid_wait_incomplete) {
            ADD_FAILURE() << "error was masked behind NativeRunWaitIncomplete";
            return;
        }
        EXPECT_NE(std::string(err.what()).find(expected_substr), std::string::npos) << err.what();
        if (!forbidden_substr.empty()) {
            EXPECT_EQ(std::string(err.what()).find(forbidden_substr), std::string::npos) << err.what();
        }
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find(expected_substr), std::string::npos) << err.what();
        if (!forbidden_substr.empty()) {
            EXPECT_EQ(std::string(err.what()).find(forbidden_substr), std::string::npos) << err.what();
        }
    }
}

void expect_clean_host_receipt_completion(HostReceiptHarness &h, int expected_drain_calls = 1) {
    EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
    EXPECT_FALSE(h.lane.poisoned());
    EXPECT_EQ(h.runner.drain_calls, expected_drain_calls);
    EXPECT_FALSE(h.domain.queue_active);
    EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
    EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
    EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
    EXPECT_EQ(h.domain.released, 1);
    EXPECT_NO_THROW(h.worker.free(h.runner.operand));
}

void expect_stopped_verdict_probe_pending(HostReceiptHarness &h) {
    h.mark_chip_stopped();
    ASSERT_FALSE(h.run.progress_observation_nonblocking());
    ASSERT_TRUE(h.carrier->urma_observation_deadline.has_value());
    EXPECT_FALSE(h.run.verdict_probe_pending());
    h.carrier->urma_observation_deadline = UrmaWait::Clock::time_point::min();
    ASSERT_FALSE(h.run.progress_observation_nonblocking());
    ASSERT_TRUE(h.run.verdict_probe_pending());
    EXPECT_TRUE(h.carrier->urma_timeout_logged);
    EXPECT_FALSE(h.carrier->execution_retired);
    EXPECT_EQ(h.domain.cq_tail[h.domain.row], 0u);
}

void expect_stopped_verdict_released_after_cqe(HostReceiptHarness &h, int rc) {
    ASSERT_TRUE(h.run.error_finish_deferred());
    EXPECT_TRUE(h.run.progress_observation_nonblocking());
    EXPECT_FALSE(h.run.verdict_probe_pending());
    EXPECT_FALSE(h.run.execution_ended());
    EXPECT_EQ(h.carrier->verdict.code, rc);
    expect_throws_runtime_error(
        [&] {
            h.run.raise_if_failed();
        },
        std::to_string(rc), true
    );
    EXPECT_EQ(h.runner.drain_calls, 0);
    EXPECT_EQ(h.domain.released, 0);
    EXPECT_TRUE(h.domain.queue_active);
    EXPECT_EQ(h.domain.cq_tail[h.domain.row], 0u);
    ASSERT_EQ(h.worker.native_runs_.size(), 1u);
    EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);

    h.domain.set_cqe(h.domain.row, 0, true);
    expect_throws_runtime_error(
        [&] {
            h.lane.close();
        },
        std::to_string(rc), true
    );
    expect_throws_runtime_error(
        [&] {
            h.run.raise_if_failed();
        },
        std::to_string(rc), true
    );
    EXPECT_EQ(h.domain.acquired, 1);
    EXPECT_EQ(h.domain.released, 1);
    EXPECT_FALSE(h.domain.queue_active);
    EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
    EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
    EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
    EXPECT_TRUE(h.worker.native_runs_.empty());
    EXPECT_EQ(h.runner.reservations(), 0u);
    EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
    EXPECT_NO_THROW(h.worker.free(h.runner.operand));
}

void expect_bad_cqe_specific_error_retained(HostReceiptHarness &h) {
    for (int retry = 0; retry < 2; ++retry) {
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            std::to_string(h.runner.status), false, "-1000"
        );
    }
    EXPECT_EQ(h.runner.drain_calls, 1);
    EXPECT_EQ(h.domain.released, 0);
    EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);
    EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
}

void expect_late_cqe_error_finalizer_reclaimed(HostReceiptHarness &h, std::function<void()> check_after_drain = {}) {
    h.mark_chip_stopped();
    h.runner.set_stream_wait_budget(5);
    h.runner.complete_cqe_on_drain = true;
    while (!h.run.progress_observation()) {}
    EXPECT_TRUE(h.run.done());
    EXPECT_TRUE(h.lane.poisoned());
    EXPECT_EQ(h.runner.drain_calls, 1);
    EXPECT_EQ(h.domain.done_count, 0u);
    EXPECT_EQ(h.domain.released, 1);
    EXPECT_FALSE(h.domain.queue_active);
    EXPECT_TRUE(h.worker.native_runs_.empty());
    EXPECT_EQ(h.runner.reservations(), 0u);
    EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
    if (check_after_drain) check_after_drain();
    auto &transport = control();
    transport.selected_free_rc = 0;
    transport.selected_free_attempts = 0;
    transport.selected_free = reinterpret_cast<void *>(h.runner.operand);
    EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    EXPECT_EQ(transport.selected_free_attempts, 1u);
    EXPECT_EQ(h.runner.caller_buffer_count(), 0u);
    for (int retry = 0; retry < 2; ++retry) {
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            std::to_string(h.runner.status)
        );
    }
}

void expect_observer_failure(bool put, UrmaFault fault, bool late_completion) {
    expect_harness_exit(put, fault, [&](HostReceiptHarness &h) {
        h.worker.wait_native_run(h.token);
        ASSERT_TRUE(h.carrier->execution_drain_finished);
        for (int retry = 0; retry < 2; ++retry) {
            EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), h.runner.status);
            const auto poll =
                fault == UrmaFault::BadCqe ? SIMPLER_NATIVE_RUN_POLL_ERROR : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
            EXPECT_EQ(simpler_query_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            EXPECT_EQ(simpler_poll_run(&h.runner, h.carrier), poll);
            EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), h.runner.status);
            EXPECT_FALSE(h.carrier->last_use_proved);
            EXPECT_FALSE(h.carrier->execution_retired);
            EXPECT_EQ(h.carrier->host_api.urma.domains.size(), 1u);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_EQ(h.domain.done_count, 0u);
            EXPECT_EQ(h.domain.cq_tail[h.domain.row], 0u);
            EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 0u);
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], 0u);
            EXPECT_EQ(h.runner.reservations(), 1u);
            EXPECT_EQ(h.runner.caller_buffer_borrow_count(), 1u);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_THROW(h.worker.require_comm_reclamation_safe(), std::runtime_error);
            UrmaRunLease other;
            const uint64_t ctx = h.domain.addr();
            EXPECT_EQ(acquire_hbg_urma_run(&h.domain, &ctx, 1, &other), COMM_DOMAIN_ADMISSION_STOPPED);
        }

        const auto pending_checks = h.domain.drain_checks;
        EXPECT_GT(pending_checks, 0);
        if (late_completion) {
            h.domain.set_cqe(h.domain.row, 0, true);
            ASSERT_EQ(h.domain.cq_tail[h.domain.row], 0u);
            ASSERT_EQ(h.domain.cq_doorbell[h.domain.row], 0u);
            ASSERT_EQ(h.domain.sq_tail[h.domain.row], 0u);
            EXPECT_EQ(simpler_query_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            EXPECT_EQ(simpler_query_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 0u);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_EQ(h.domain.drain_checks, pending_checks);
        }
        for (int retry = 0; retry < 2; ++retry) {
            try {
                (void)h.run.wait_until(ChipRun::Deadline::max());
                ADD_FAILURE() << "the failed transfer returned success";
            } catch (const std::runtime_error &failure) {
                EXPECT_NE(std::string(failure.what()).find(std::to_string(h.runner.status)), std::string::npos)
                    << failure.what();
            }
        }
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.domain.done_count, 0u);
        EXPECT_EQ(h.domain.acquired, 1);
        EXPECT_EQ(h.domain.released, late_completion ? 1 : 0);
        EXPECT_EQ(h.worker.native_runs_.size(), late_completion ? 0u : 1u);
        EXPECT_EQ(h.runner.reservations(), late_completion ? 0u : 1u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), late_completion ? 0u : 1u);
        if (late_completion) {
            EXPECT_EQ(h.domain.drain_checks, pending_checks + 1);
            auto &transport = control();
            transport.selected_free = reinterpret_cast<void *>(h.runner.operand);
            h.worker.free(h.runner.operand);
            EXPECT_EQ(transport.selected_free_attempts, 1u);
            EXPECT_EQ(h.runner.caller_buffer_count(), 0u);
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], h.domain.sq_head[h.domain.row]);
            EXPECT_EQ(h.domain.cq_tail[h.domain.row], h.domain.sq[h.domain.row].submittedWqeCount);
        } else {
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_THROW(h.worker.require_comm_reclamation_safe(), std::runtime_error);
            EXPECT_EQ(h.runner.caller_buffer_count(), 1u);
        }
        // An unproved queue stays live until process exit. Never inject a cleanup proof.
    });
}

int one_shot(FaultRunner &runner, FaultDomain &domain, uint64_t epoch) {
    Attempt call(runner, 0, epoch);
    runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
    call.args.add_scalar(domain.addr());
    runner.note_result_epoch(0, epoch);
    return simpler_run(&runner, call.storage, 1, &call.args, &call.config, &call.descriptor);
}

class ProductionA5TestRunner : public ::DeviceRunner {
public:
    ProductionA5TestRunner() {
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        if (timeout_config_.stream_sync_timeout_ms <= 0) timeout_config_.stream_sync_timeout_ms = 1000;
        max_block_dim_ = block_dim_ = 1;
        EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        EXPECT_EQ(install_staged_workspace(), 0);
        EXPECT_TRUE(set_run_resource_grant(6));
        enable_automatic_admission();
        CallableState callable;
        callable.hash = 1;
        callable.chip_buffer_hash = 1;
        callable.signature = {ArgDirection::IN};
        callable.host_orch_func_ptr = primary_entry_points();
        callables_[1] = std::move(callable);
        chip_callable_buffers_[1] = ChipCallableBuffer{};
    }
    int acquire_scheduler_notifications(
        uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override {
        if (purpose != SchedulerNotificationPurpose::CALENDAR_COUNTER)
            return ::DeviceRunner::acquire_scheduler_notifications(slot, purpose, count, out);
        return allocate_test_calendar_notifications(count, out);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        *out = std::make_unique<PreparedExecution>(identity, runtime, config, slot);
        return 0;
    }
    int prepare_execution_streams(PreparedExecution &prepared, std::shared_ptr<const void> *lease) override {
        static int streams[2];
        prepared.streams = {&streams[0], &streams[1]};
        lease->reset();
        return 0;
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        run_progress_.claim(prepared.identity);
        (void)run_progress_.publish(prepared.identity, RunProgressState::Submitted);
        EXPECT_EQ(run_progress_.state_of(prepared.identity), RunProgressState::Submitted);
        prepared.resources_owned = true;
        return exact_launch_transaction(
            prepared.identity, std::move(permit),
            [](LaunchProgressSink &sink) {
                sink.mark_submitted();
                return 0;
            },
            [](LaunchProgressSink &sink) {
                sink.mark_submitted();
                return 0;
            }
        );
    }
    bool poll_complete{false};
    bool poll_boundaries{false};
    int diagnostic_error{0};
    int poll_calls{0};
    int poll_execution(const ActiveExecution &active) override {
        ++poll_calls;
        if (poll_boundaries) return DeviceRunner::poll_execution(active);
        return poll_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    }
    int retire_completed_execution(ActiveExecution &active) override {
        const int rc = DeviceRunner::retire_completed_execution(active);
        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE && diagnostic_error != 0)
            active.prepared->retirement_diagnostics_rc = diagnostic_error;
        return rc;
    }
};

struct A5CallStorage {
    explicit A5CallStorage(ProductionA5TestRunner &r, uint32_t slot = 0, uint64_t epoch = 1) :
        runner(r),
        bytes(16, 0x71) {
        storage = ::operator new(get_runtime_size(), std::align_val_t(get_runtime_alignment()));
        std::memset(storage, 0, get_runtime_size());
        descriptor.run_epoch = epoch;
        descriptor.generation = epoch;
        descriptor.dispatch_id = epoch;
        descriptor.pipeline_slot = slot;
        descriptor.arena_bank = arena_bank(slot);
        configure_test_rings(config);
        ChipTensor tensor;
        uint32_t shape[] = {static_cast<uint32_t>(bytes.size())};
        tensor.init_external(bytes.data(), bytes.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
        args.add_tensor(tensor);
    }
    ~A5CallStorage() { ::operator delete(storage, std::align_val_t(get_runtime_alignment())); }
    void prepare_and_launch() {
        ASSERT_EQ(simpler_prepare_run(&runner, storage, 1, &args, &config, &descriptor), 0);
        ASSERT_EQ(simpler_launch_run(&runner, storage), 0);
    }

    OnboardNativeRunContext *carrier() const { return static_cast<OnboardNativeRunContext *>(storage); }

    ProductionA5TestRunner &runner;
    void *storage;
    std::vector<uint8_t> bytes;
    ChipStorageTaskArgs args;
    CallConfig config{};
    NativeRunDescriptor descriptor{};
};

template <typename Fn>
void expect_production_runner_exit(Fn &&fn, uint64_t epoch = 1) {
    EXPECT_EXIT(
        ([&] {
            control() = native_admission_transport::Control{};
            {
                ProductionA5TestRunner runner;
                A5CallStorage call(runner, 0, epoch);
                ASSERT_NO_FATAL_FAILURE(call.prepare_and_launch());
                fn(runner, call, call.carrier());
            }
            control() = native_admission_transport::Control{};
            native_admission_transport::release_provider_state();
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

template <typename Fn>
void expect_a5_lane_run(Fn &&fn, bool dump_args = false) {
    EXPECT_EXIT(
        ([&] {
            control() = native_admission_transport::Control{};
            ProductionA5TestRunner runner;
            ChipWorker worker;
            ChipRunLane lane(configure_onboard_worker(worker, runner));
            A5CallStorage call(runner);
            char output_dir[] = "/tmp/simpler-verdict-XXXXXX";
            if (dump_args) {
                ASSERT_NE(::mkdtemp(output_dir), nullptr);
                std::strcpy(call.config.output_prefix, output_dir);
                call.config.enable_dump_args = static_cast<int>(DumpArgsLevel::FULL);
            }
            auto run = lane.submit(1, call.args, call.config, PipelineSlotLease{0, 0, 1}, 1, 1);
            ASSERT_TRUE(run.launched());
            ASSERT_EQ(worker.native_runs_.size(), 1u);
            auto *carrier = static_cast<OnboardNativeRunContext *>(worker.native_runs_.begin()->second->storage.data());
            fn(runner, lane, run, *carrier);
            if (dump_args) std::filesystem::remove_all(output_dir);
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

}  // namespace
}  // namespace native_admission_test
