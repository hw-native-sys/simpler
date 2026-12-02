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

    UrmaScanState inspect_prefix(uint64_t address, uint32_t depth, uint32_t completed, uint32_t target) const {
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
             if (domain.expire_first_check && domain.drain_checks == 1) std::this_thread::sleep_until(mode.deadline);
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
    std::mutex drain_gate_mu;
    std::condition_variable drain_gate_cv;
    int query_execution_error_nonblocking(const ActiveExecution &active) override {
        if (nonblocking_error != 0) return nonblocking_error;
        if (use_base_nonblocking_query) return Runner::query_execution_error_nonblocking(active);
        if (!stream_verdict_ready) return 0;
        if (fault_ != UrmaFault::HostReceipt && status != 0) return status;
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
            int rc = wait_run_fence(*active.prepared);
            if (rc == 0 && active.prepared->observed_stream_verdict != 0) rc = active.prepared->observed_stream_verdict;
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
        if (output_copy_error) {
            control().copy_error_bytes = 16;
            control().copy_rc = output_copy_error;
        }
        return DrainOutcome::device_error(status, true);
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
    worker.progress_run_observation_fn_ = simpler_progress_run_observation;
    worker.wait_run_fn_ = simpler_wait_run;
    worker.wait_run_completion_fn_ = simpler_wait_run_completion;
    worker.collect_run_verdict_fn_ = simpler_collect_run_verdict;
    worker.finalize_run_fn_ = simpler_finalize_run_with_delivery;
    worker.device_malloc_ctx_fn_ = device_malloc_ctx;
    worker.device_free_caller_buffer_ctx_fn_ = device_free_caller_buffer_ctx;
    worker.device_borrow_caller_buffers_ctx_fn_ = device_borrow_caller_buffers_ctx;
    worker.device_release_caller_buffers_ctx_fn_ = device_release_caller_buffers_ctx;
    worker.device_retain_caller_buffers_retryable_ctx_fn_ = device_retain_caller_buffers_retryable_ctx;
    worker.device_settle_retained_caller_buffers_ctx_fn_ = device_settle_retained_caller_buffers_ctx;
    return worker;
}

ChipWorker &configure_host_receipt_worker(ChipWorker &worker, FaultRunner &runner, FaultDomain &domain) {
    runner.urma_comm_context()->handle = &domain;
    return configure_onboard_worker(worker, runner);
}

struct HostReceiptHarness {
    FaultDomain domain;
    FaultRunner runner;
    int caller_stream_token{0};
    ChipWorker worker;
    ChipRunLane lane;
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

        EXPECT_EQ(simpler_query_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_EQ(domain.drain_checks, options.chip_stops_after_post ? 1 : 0);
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
    EXPECT_EQ(h.carrier->completion_rc, rc);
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
        ASSERT_TRUE(h.carrier->result_observed);
        for (int retry = 0; retry < 2; ++retry) {
            EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), h.runner.status);
            const auto poll =
                fault == UrmaFault::BadCqe ? SIMPLER_NATIVE_RUN_POLL_ERROR : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
            EXPECT_EQ(simpler_query_run_completion(&h.runner, h.carrier), poll);
            EXPECT_EQ(simpler_poll_run(&h.runner, h.carrier), poll);
            EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), h.runner.status);
            EXPECT_FALSE(h.carrier->physical_complete);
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
            EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_EQ(h.domain.drain_checks, pending_checks + 1);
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

TEST(HbgUrmaNativeRun, StoppedScanRejectsRowsOutsideItsBoundStorage) {
    FaultDomain domain;
    UrmaQueueDrainProgress progress;
    auto &owner = domain.row_owners[FaultDomain::row];
    owner.value = UrmaRowOwner::inspecting;
    const auto check = [&](const UrmaRunBinding &binding) {
        return simpler::urma::check_urma_queues(QueueMemory{true}, binding, &progress, UrmaWait::poll());
    };

    auto short_binding = domain.binding;
    --short_binding.rows_per_peer;
    EXPECT_EQ(check(short_binding), UrmaScanState::FAILED);
    EXPECT_EQ(owner.value, UrmaRowOwner::inspecting);

    const auto cq_address = domain.info.scqPtr;
    domain.info.scqPtr = domain.binding.workspace + domain.binding.workspace_bytes;
    EXPECT_EQ(check(domain.binding), UrmaScanState::FAILED);
    EXPECT_EQ(owner.value, UrmaRowOwner::inspecting);

    domain.info.scqPtr = cq_address;
    EXPECT_EQ(check(domain.binding), UrmaScanState::READY);
    EXPECT_EQ(owner.value, 0U);
}

TEST(HbgUrmaNativeRun, ShortWaitResumesAtTheFirstPendingDomain) {
    struct Domain {
        UrmaScanState state;
        int checks = 0;
    };
    const auto first = std::make_shared<Domain>(Domain{UrmaScanState::READY});
    const auto second = std::make_shared<Domain>(Domain{UrmaScanState::PENDING});
    UrmaRunLease run;
    for (const auto &domain : {first, second})
        run.domains.push_back(
            {{}, domain, domain, [](void *value, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
                 auto &domain = *static_cast<Domain *>(value);
                 ++domain.checks;
                 return domain.state;
             }}
        );
    EXPECT_EQ(run.check_stopped_queues_once(UrmaWait::for_ms(40)), UrmaScanState::PENDING);
    second->state = UrmaScanState::READY;
    EXPECT_EQ(run.check_stopped_queues_once(UrmaWait::for_ms(40)), UrmaScanState::READY);
    EXPECT_EQ(first->checks, 1);
    EXPECT_EQ(second->checks, 2);
}

TEST(HbgUrmaNativeRun, CompletionQueryUsesChipProofWithoutRetiringTheRun) {
    FaultDomain domain;
    FaultRunner runner(domain, false, UrmaFault::HostReceipt);
    runner.urma_comm_context()->handle = &domain;
    Attempt call(runner, 0, 1);
    runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
    call.args.add_scalar(domain.addr());
    ASSERT_EQ(call.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, call.storage), 0);
    auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(call.storage);
    auto &prepared = *state.active_execution->prepared;
    ASSERT_TRUE(prepared.resources_owned);
    ASSERT_FALSE(prepared.physical_complete);
    const auto query = [&] {
        return simpler_query_run_completion(&runner, call.storage);
    };

    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(runner.poll_calls, 1);
    EXPECT_EQ(domain.drain_checks, 0);

    prepared.physical_complete = true;
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(domain.drain_checks, 1);
    domain.set_cqe(domain.row, 0, true, 1);
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_EQ(domain.drain_checks, 2);
    domain.set_cqe(domain.row, 0, true);
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(query(), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(runner.poll_calls, 1);
    EXPECT_EQ(domain.drain_checks, 3);
    EXPECT_EQ(runner.drain_calls, 0);
    EXPECT_FALSE(state.execution_retired);
    EXPECT_TRUE(prepared.resources_owned);
    EXPECT_TRUE(domain.queue_active);
    EXPECT_EQ(domain.released, 0);

    EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    EXPECT_FALSE(domain.queue_active);
    EXPECT_EQ(domain.released, 1);
}

TEST(HbgUrmaNativeRun, CompletionQueryKeepsBorrowedStreamAndNonUrmaPolls) {
    for (const bool bind_urma : {false, true}) {
        SCOPED_TRACE(bind_urma);
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.urma_comm_context()->handle = &domain;
        int caller_stream = 0;
        Attempt call(runner, 0, 1);
        runner.operand = reinterpret_cast<uint64_t>(call.bytes.data());
        call.args.add_scalar(bind_urma ? domain.addr() : 0);
        ASSERT_EQ(call.prepare(), 0);
        const int rc = bind_urma ? simpler_launch_run_on_stream(&runner, call.storage, &caller_stream, nullptr) :
                                   simpler_launch_run(&runner, call.storage);
        ASSERT_EQ(rc, 0);
        auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(call.storage);
        auto &prepared = *state.active_execution->prepared;
        ASSERT_FALSE(state.caller_owns_submission);
        ASSERT_EQ(prepared.caller_stream != nullptr, bind_urma);
        ASSERT_EQ(!state.host_api.urma.domains.empty(), bind_urma);
        ASSERT_TRUE(prepared.resources_owned);
        prepared.physical_complete = true;
        domain.set_cqe(domain.row, 0, true);

        EXPECT_EQ(simpler_query_run_completion(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_EQ(runner.poll_calls, 1);
        EXPECT_EQ(domain.drain_checks, 0);
        EXPECT_FALSE(state.execution_retired);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    }
}

TEST(HbgUrmaNativeRun, OneShotWaitsOrFinalizesLateCompletion) {
    for (const int check : {1, 2, 3, 5}) {
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.set_stream_wait_budget(250);
        runner.urma_comm_context()->handle = &domain;
        domain.complete_on_check = check;
        EXPECT_EQ(one_shot(runner, domain, 1), 0);
        EXPECT_EQ(domain.drain_checks, check);
        EXPECT_EQ(domain.released, 1);
        EXPECT_FALSE(domain.queue_active);
    }
    for (int copy_rc : {0, 207001}) {
        FaultDomain domain;
        FaultRunner runner(domain, false, UrmaFault::HostReceipt);
        runner.urma_comm_context()->handle = &domain;
        runner.set_stream_wait_budget(25);
        domain.expire_first_check = true;
        domain.complete_on_check = 2;
        runner.output_copy_error = copy_rc;
        EXPECT_EQ(one_shot(runner, domain, 1), copy_rc);
        control().copy_rc = 0;
        control().copy_error_bytes = 0;
        EXPECT_EQ(domain.drain_checks, 2);
        EXPECT_EQ(domain.released, 1);
        EXPECT_FALSE(domain.queue_active);
    }
}

TEST(HbgUrmaNativeRun, StoppedPublisherReleasesRowForNextGetAndPut) {
    for (auto fault : {UrmaFault::StopAfterCqTail, UrmaFault::StopBeforeUnlock}) {
        for (bool put : {false, true}) {
            FaultDomain domain;
            {
                FaultRunner runner(domain, !put, fault);
                runner.urma_comm_context()->handle = &domain;
                EXPECT_EQ(one_shot(runner, domain, 1), runtime_status_from_error_code(SIMPLER_ERROR_SCHEDULER_TIMEOUT));
            }
            EXPECT_EQ(domain.done_count, 0u);
            EXPECT_EQ(domain.row_owners[domain.row].value, 0u);
            EXPECT_EQ(domain.cq_doorbell[domain.row], 1u);
            EXPECT_EQ(domain.sq_tail[domain.row], 1u);
            EXPECT_EQ(domain.released, 1);
            FaultRunner successor(domain, put, UrmaFault::Complete);
            successor.urma_comm_context()->handle = &domain;
            EXPECT_EQ(one_shot(successor, domain, 2), 0);
            EXPECT_EQ(domain.done_count, 1u);
            EXPECT_EQ(domain.sq_tail[domain.row], 2u);
            EXPECT_EQ(domain.cq_tail[domain.row], 2u);
            EXPECT_EQ(domain.cq_doorbell[domain.row], 2u);
            EXPECT_EQ(domain.released, 2);
        }
    }
}

TEST(HbgUrmaNativeRun, CommunicatorLookupIsPerContextAndDetachesBeforeDestroy) {
    FaultDomain first, second;
    FaultRunner left(first, false, UrmaFault::HostReceipt), right(second, false, UrmaFault::HostReceipt);
    first.complete_on_check = second.complete_on_check = 1;
    left.urma_comm_context()->handle = &first;
    right.urma_comm_context()->handle = &second;
    {
        Attempt foreign(left, 0, 1);
        foreign.args.add_scalar(second.addr());
        ASSERT_EQ(foreign.prepare(), 0);
        const auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(foreign.storage);
        EXPECT_TRUE(state->host_api.urma.domains.empty());
        EXPECT_EQ(simpler_finalize_run(&left, foreign.storage), 0);
    }
    EXPECT_EQ(second.acquired, 0);
    EXPECT_EQ(one_shot(right, second, 2), 0);
    left.urma_comm_context()->handle = nullptr;
    left.urma_comm_context()->handle = &first;
    EXPECT_EQ(one_shot(left, first, 3), 0);
    EXPECT_EQ(first.released, 1);
    EXPECT_EQ(second.released, 1);
}

TEST(HbgUrmaNativeRun, SuccessfulChipWaitRetriesThePendingGet) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.set_stream_wait_budget(3);
        h.domain.check_allocation_failures = 2;
        const auto trace_start = h.carrier->runner_trace_start_ns;
        ASSERT_NE(trace_start, 0u);
        for (int retry = 0; retry < 2; ++retry) {
            const auto start = UrmaWait::Clock::now();
            EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            EXPECT_GE(UrmaWait::Clock::now() - start, std::chrono::milliseconds(3));
            EXPECT_EQ(h.carrier->runner_trace_start_ns, trace_start);
            EXPECT_FALSE(h.carrier->physical_complete);
            EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
            EXPECT_EQ(h.domain.check_allocation_failures, 0);
            EXPECT_EQ(simpler_poll_run(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
            EXPECT_EQ(h.carrier->completion_rc, 0);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        }
        h.runner.set_stream_wait_budget(250);
        h.domain.complete_on_check = h.domain.drain_checks + 3;
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 0);
        EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
        EXPECT_TRUE(h.carrier->physical_complete);
        EXPECT_EQ(h.carrier->runner_trace_start_ns, 0u);
        expect_clean_host_receipt_completion(h);
    });
}

TEST(HbgUrmaNativeRun, PhysicalWaitLateGetAndTimeoutRetry) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        // The mock chip has stopped, and its GET is still in flight.
        h.mark_chip_stopped();
        h.domain.complete_on_check = 3;
        expect_clean_host_receipt_completion(h);
        EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        // The mock chip has stopped, and its GET is still in flight.
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(3);
        EXPECT_EQ(simpler_wait_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
        EXPECT_EQ(simpler_query_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
        EXPECT_THROW(h.run.wait_until(ChipRun::Deadline::max()), NativeRunWaitIncomplete);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_GT(h.domain.drain_checks, 0);
        EXPECT_EQ(h.carrier->completion_rc, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        expect_clean_host_receipt_completion(h, 0);
        EXPECT_FALSE(control().observed_streams.empty());
    });
}

TEST(HbgUrmaNativeRun, SingleWaitAdmitsTheNextSubmissionAfterLateGet) {
    HarnessOptions options;
    options.chip_stops_after_post = true;
    options.submit_mode = SubmitMode::Direct;
    expect_harness_exit(false, UrmaFault::HostReceipt, options, [](HostReceiptHarness &h) {
        h.runner.set_stream_wait_budget(300);
        h.domain.complete_on_check = 512;
        // This lane has one slot. Submitting its next GET waits for the first
        // GET's late CQE and reuses the same queue without another observer.
        EXPECT_NO_THROW({
            auto next = h.lane.submit(1, h.args, h.config);
            EXPECT_TRUE(next.launched());
            EXPECT_EQ(h.domain.drain_checks, h.domain.complete_on_check);
            EXPECT_EQ(h.domain.acquired, 2);
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
            EXPECT_EQ(h.domain.sq[h.domain.row].submittedWqeCount, 2u);
            h.domain.set_cqe(h.domain.row, 1, true);
            EXPECT_TRUE(next.wait_until(ChipRun::Deadline::max()));
            EXPECT_TRUE(h.run.done());
            EXPECT_EQ(h.domain.sq_tail[h.domain.row], 2u);
            EXPECT_FALSE(h.domain.queue_active);
            // The first run has retired its queue. Waiting on its handle also releases the result storage.
            EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
            EXPECT_EQ(h.domain.released, 2);
            EXPECT_FALSE(h.lane.poisoned());
            h.worker.free(h.runner.operand);
        });
    });
}

TEST(HbgUrmaNativeRun, ObserverFailureRetainsOrReleasesByCompletion) {
    struct Case {
        bool put;
        UrmaFault fault;
        bool late_completion;
    };
    for (const auto &c : {
             Case{false, UrmaFault::Finish, true},
             Case{true, UrmaFault::BadCqe, false},
             Case{false, UrmaFault::Timeout, false},
             Case{true, UrmaFault::Timeout, true},
         }) {
        SCOPED_TRACE(static_cast<int>(c.fault));
        expect_observer_failure(c.put, c.fault, c.late_completion);
    }
}

TEST(HbgUrmaNativeRun, CooperativeTimeoutSurfacesStreamErrorAndRetainsDomain) {
    expect_harness_exit(false, UrmaFault::Timeout, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        while (!h.run.progress_observation()) {}
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_TRUE(h.carrier->urma_timeout_logged);
        const auto snap = h.carrier->host_api.urma.last_pending_snapshot();
        EXPECT_TRUE(
            snap.has_value() && snap->valid && snap->domain_index == 0 && snap->row == h.domain.row &&
            snap->sq_head == 1 && snap->sq_tail == 0 && snap->submitted_cqe == 1 && snap->cq_tail == 0
        );
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            std::to_string(h.runner.status), false, "wait incomplete"
        );
    });
}

TEST(HbgUrmaNativeRun, CooperativeObservationLateCqeAndBusyStreamLifecycle) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(250);
        h.domain.complete_on_check = 4;
        EXPECT_FALSE(h.run.progress_observation());
        while (!h.run.progress_observation()) {}
        EXPECT_EQ(h.domain.drain_checks, 4);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        h.runner.complete_cqe_on_drain = true;
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->result_observed);
        EXPECT_EQ(simpler_wait_run(&h.runner, h.carrier), 0);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_TRUE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(0);
        h.runner.retire_busy_count = 4;
        h.domain.complete_on_check = 1;
        int complete = 0;
        for (int i = 0; i < 4; ++i) {
            ASSERT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
            EXPECT_EQ(complete, 0);
            EXPECT_FALSE(h.carrier->urma_observation_deadline.has_value());
        }
        ASSERT_EQ(simpler_progress_run_observation(&h.runner, h.carrier, &complete), 0);
        EXPECT_EQ(complete, 1);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.stream_verdict_ready = false;
        h.runner.set_stream_wait_budget(5);
        h.observe_until_urma_timeout();
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.carrier->result_observed);
        h.runner.stream_verdict_ready = true;
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.progress_observation());
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, CooperativeTimeoutSecondWaitThenRecoverAndNextRun) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->result_observed);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        EXPECT_THROW((void)h.run.wait_until(ChipRun::Deadline::max()), NativeRunWaitIncomplete);
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.carrier->result_observed);
        EXPECT_EQ(h.carrier->completion_rc, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_TRUE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(control().observed_streams.empty());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_FALSE(h.domain.queue_active);
        EXPECT_EQ(h.domain.sq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_tail[h.domain.row], 1u);
        EXPECT_EQ(h.domain.cq_doorbell[h.domain.row], 1u);
        auto next = h.lane.submit(1, h.args, h.config, PipelineSlotLease{0, 0, 2}, 2, 2);
        EXPECT_TRUE(next.launched());
        EXPECT_EQ(h.worker.native_runs_.size(), 1u);
        auto &next_storage = h.worker.native_runs_.begin()->second->storage;
        auto *next_carrier = static_cast<OnboardNativeRunContext *>(next_storage.data());
        next_carrier->active_execution->prepared->physical_complete = true;
        h.domain.set_cqe(h.domain.row, 1, true);
        EXPECT_TRUE(next.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 2);
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, SyncOnlyStreamErrorWithPendingCqeSurfacesAcrossEntries) {
    for (const UrmaFault fault : {UrmaFault::Finish, UrmaFault::Timeout}) {
        SCOPED_TRACE(static_cast<int>(fault));
        expect_harness_exit(false, fault, [&](HostReceiptHarness &h) {
            h.inject_sync_only_stream_error(fault == UrmaFault::Finish ? 507018 : h.runner.status);
            for (int retry = 0; retry < 2; ++retry) {
                EXPECT_EQ(simpler_wait_run_completion(&h.runner, h.carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
                EXPECT_FALSE(h.carrier->physical_complete);
                EXPECT_EQ(h.domain.released, 0);
                EXPECT_TRUE(h.domain.queue_active);
                EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            }
            for (int retry = 0; retry < 2; ++retry) {
                EXPECT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, -1), h.runner.status);
                EXPECT_FALSE(h.carrier->physical_complete);
                EXPECT_EQ(h.domain.released, 0);
                EXPECT_TRUE(h.domain.queue_active);
            }
            for (int retry = 0; retry < 2; ++retry) {
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.wait_until(ChipRun::Deadline::max());
                    },
                    std::to_string(h.runner.status), true
                );
            }
            EXPECT_FALSE(h.carrier->physical_complete);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        });
    }
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        h.observe_until_urma_timeout();
        EXPECT_FALSE(h.run.done());
        EXPECT_TRUE(h.run.verdict_probe_pending());
        EXPECT_TRUE(h.run.probe_stopped_verdict());
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_TRUE(h.domain.queue_active);
        EXPECT_TRUE(h.carrier->urma_timeout_logged);
        for (int retry = 0; retry < 2; ++retry) {
            expect_throws_runtime_error(
                [&] {
                    (void)h.run.wait_until(ChipRun::Deadline::max());
                },
                "507018", true
            );
        }
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(50));
            },
            "507018"
        );
        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_FALSE(control().observed_streams.empty());
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                h.lane.close(true);
            },
            "507018", true
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
    });
}

TEST(HbgUrmaNativeRun, StoppedVerdictPublishesSdkErrorBeforeDiagnosticRead) {
    using namespace std::chrono_literals;
    expect_harness_exit(
        false, UrmaFault::HostReceipt, {.host_output = true},
        [](HostReceiptHarness &h) {
            const auto sentinel = h.host_sentinel;
            h.inject_sync_only_stream_error(507018, 5000);
            ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
            const auto storage = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
            ASSERT_NE(storage.device_ptr, nullptr);
            auto &result = static_cast<NativeInvocationResultStorage *>(storage.device_ptr)->result;
            result.published = h.identity.run_epoch;
            result.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
            result.completion_code = runtime_status_from_error_code(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
            result.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
            ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_probe_pending(h));

            std::atomic<int> reads{0};
            std::promise<void> read_entered, allow_read;
            auto entered = read_entered.get_future();
            auto release = allow_read.get_future().share();
            std::future<bool> probe;
            std::future<void> cleanup;
            auto unblock = RAIIScopeGuard([&] {
                allow_read.set_value();
                native_admission_transport::set_d2h_hook({});
            });
            native_admission_transport::set_d2h_hook([&](const void *src, uint64_t) {
                if (src == storage.device_ptr) {
                    if (++reads == 1) read_entered.set_value();
                    release.wait();
                }
                return 0;
            });
            probe = std::async(std::launch::async, [&] {
                return h.run.probe_stopped_verdict();
            });
            ASSERT_EQ(probe.wait_for(2s), std::future_status::ready) << "diagnostic D2H blocked SDK error publication";
            ASSERT_TRUE(probe.get());
            expect_throws_runtime_error(
                [&] {
                    h.run.raise_if_failed();
                },
                "507018", true
            );
            EXPECT_EQ(reads.load(), 0);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_TRUE(h.domain.queue_active);
            EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
            EXPECT_EQ(h.host_sentinel, sentinel);

            h.domain.set_cqe(h.domain.row, 0, true);
            cleanup = std::async(std::launch::async, [&] {
                expect_throws_runtime_error(
                    [&] {
                        h.lane.close();
                    },
                    "507018", true
                );
            });
            ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_EQ(h.host_sentinel, sentinel);
            allow_read.set_value();
            cleanup.get();
            unblock.dismiss();
            native_admission_transport::set_d2h_hook({});
            EXPECT_EQ(reads.load(), 1);
            EXPECT_EQ(h.domain.released, 1);
            EXPECT_TRUE(h.worker.native_runs_.empty());
            EXPECT_NO_THROW(h.worker.free(h.runner.operand));
            EXPECT_EQ(h.host_sentinel, sentinel);
        },
        "Observed runtime status: -103"
    );
}

TEST(HbgUrmaNativeRun, StoppedVerdictPublishesRuntimeStreamTimeoutBeforeLateCqe) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        constexpr int stream_budget_ms = 25;
        h.runner.set_stream_wait_budget(stream_budget_ms);
        h.runner.use_base_nonblocking_query = true;
        control().stream_query_rc = 0;
        control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
        control().stream_sync_timeouts.clear();

        ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_probe_pending(h));
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        ASSERT_TRUE(h.run.probe_stopped_verdict());
        EXPECT_EQ(control().stream_sync_timeouts, (std::vector<int32_t>{stream_budget_ms}));
        ASSERT_NO_FATAL_FAILURE(expect_stopped_verdict_released_after_cqe(h, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT));
    });
}

TEST(HbgUrmaNativeRun, CooperativeNonblockingObservationDefersDrainAndRetainsOwner) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.nonblocking_error = 507018;
        h.runner.status = 507018;
        {
            std::lock_guard<std::mutex> lock(h.runner.drain_gate_mu);
            h.runner.block_drain = true;
        }
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        while (!h.run.progress_observation_nonblocking()) {}
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_TRUE(h.run.done());
        EXPECT_TRUE(h.run.lane_poisoned());
        EXPECT_TRUE(h.run.owner_recovery_required());
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        expect_throws_runtime_error(
            [&] {
                h.run.raise_if_failed();
            },
            "507018"
        );
        h.runner.release_drain_gate();
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
    });
}

TEST(HbgUrmaNativeRun, BadCqeSurfacesSpecificErrorAcrossEntries) {
    for (const bool nonblocking : {false, true}) {
        SCOPED_TRACE(nonblocking);
        expect_harness_exit(true, UrmaFault::BadCqe, [&](HostReceiptHarness &h) {
            h.mark_chip_stopped();
            h.runner.stream_verdict_ready = nonblocking;
            h.domain.set_cqe(h.domain.row, 0, true, 1);
            EXPECT_TRUE(h.run.progress_observation());
            expect_bad_cqe_specific_error_retained(h);
        });
    }
    for (const auto mode : {SubmitMode::CallerStream, SubmitMode::FrameworkObserverStream}) {
        HarnessOptions options;
        options.kernel_caller_stream = true;
        options.submit_mode = mode;
        expect_harness_exit(true, UrmaFault::BadCqe, options, [mode](HostReceiptHarness &h) {
            EXPECT_TRUE(h.carrier->framework_transfer_eligible);
            EXPECT_FALSE(h.run.done());
            h.runner.stream_verdict_ready = false;
            h.runner.inject_bad_cqe_on_wait_proofs = true;
            if (mode == SubmitMode::FrameworkObserverStream) {
                EXPECT_THROW(
                    (void)h.run.retire_framework(true, ChipRun::Deadline::max()), NativeRunObservationPollError
                );
                EXPECT_EQ(h.runner.drain_calls, 0);
                EXPECT_TRUE(h.lane.poisoned());
            }
            expect_bad_cqe_specific_error_retained(h);
        });
    }
}

TEST(HbgUrmaNativeRun, LateCqeDuringOrAfterErrorFinalizerReclaimsCallerBufferOnce) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        expect_late_cqe_error_finalizer_reclaimed(h);
    });
    HarnessOptions options;
    options.host_output = true;
    expect_harness_exit(false, UrmaFault::Finish, options, [](HostReceiptHarness &h) {
        EXPECT_EQ(h.runner.prepare_result_cached(0, 99), 0);
        EXPECT_EQ(h.runner.prepare_result_cached(0, h.identity.run_epoch), 0);
        EXPECT_EQ(h.runner.release_device_run_result(0, 99, true), 0);
        void *const result_ptr = h.runner.result_region(0, h.identity.run_epoch).device_ptr;
        EXPECT_NE(result_ptr, nullptr);
        EXPECT_NE(h.runner.idle_result_ptr(), nullptr);
        control().selected_free = result_ptr;
        control().selected_free_rc = -77;
        expect_late_cqe_error_finalizer_reclaimed(h, [&] {
            EXPECT_EQ(control().selected_free_attempts, 1u);
            const auto result_snap = h.runner.result_region(0, h.identity.run_epoch);
            EXPECT_TRUE(result_snap.found);
            EXPECT_EQ(result_snap.device_ptr, result_ptr);
            EXPECT_EQ(result_snap.release_error, -77);
            EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{{0xAA, 0xBB, 0xCC, 0xDD}}));
        });
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.worker.native_runs_.size(), 1u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
        h.domain.set_cqe(h.domain.row, 0, true);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
        auto &transport = control();
        transport.selected_free_attempts = 0;
        transport.selected_free = reinterpret_cast<void *>(h.runner.operand);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
        EXPECT_EQ(transport.selected_free_attempts, 1u);
    });
}

TEST(HbgUrmaNativeRun, FullLaneSubmitDefersVerdictProbeAndFinalization) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        control().observed_streams.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config, PipelineSlotLease{0, 0, 2}, 2, 2), RunPreparationRefused);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
    });
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.use_base_nonblocking_query = true;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config), RunPreparationRefused);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.lane.poisoned());

        h.runner.status = 507018;
        control().stream_query_rc = 507018;
        control().stream_sync_rc = 507018;
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        control().observed_streams.clear();
        control().d2h_calls = 0;
        EXPECT_THROW((void)h.lane.submit(1, h.args, h.config), RunPreparationRefused);
        EXPECT_EQ(h.runner.drain_calls, 0);

        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
    });
}

TEST(HbgUrmaNativeRun, ScannerFailureBeforeStreamErrorPreservesExecutionError) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018, -1);
        h.carrier->host_api.urma.last_lease_error_ = -42;
        struct FailingScan final : UrmaStoppedQueueScan {
            UrmaScanState
            check_once(const std::vector<UrmaDomainLease> &, UrmaWait, const UrmaLaunchPermission &) override {
                return UrmaScanState::FAILED;
            }
            int last_error() const noexcept override { return -42; }
            void retire() override {}
        };
        h.carrier->host_api.urma.stopped_scan = std::make_shared<FailingScan>();
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018", false, "-42"
        );
        EXPECT_EQ(h.runner.drain_calls, 1);
    });
}

TEST(HbgUrmaNativeRun, StreamVerdictRecoveryPersistsAcrossSecondZeroSync) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.use_stream_fence_drain = true;
        h.runner.use_base_nonblocking_query = true;
        h.runner.status = 0;
        h.mark_chip_stopped();
        int sync_calls = 0;
        control().stream_sync_rc = 507018;
        control().stream_sync_hook = [&] {
            ++sync_calls;
            control().stream_sync_rc = (sync_calls == 1) ? 507018 : 0;
        };
        EXPECT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, -1), 507018);
        EXPECT_EQ(h.runner.recovery_calls, 0);
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_EQ(simpler_finalize_run(&h.runner, h.carrier), 507018);
        EXPECT_EQ(h.runner.drain_calls, 1);
        EXPECT_EQ(h.runner.recovery_calls, 1);
        EXPECT_EQ(h.runner.recovery_rc, 507018);
        control().stream_sync_hook = nullptr;
        control().stream_sync_rc = 0;
    });
}

TEST(HbgUrmaNativeRun, ZeroBudgetFiniteWaitSkipsD2HAndSync) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018, 5000);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        EXPECT_EQ(simpler_collect_run_verdict(&h.runner, h.carrier, 0), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_FALSE(h.run.wait_until(ChipRun::Clock::now()));
        EXPECT_EQ(control().d2h_calls, 0u);
        EXPECT_TRUE(control().observed_streams.empty());
        EXPECT_TRUE(control().stream_sync_timeouts.empty());
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
    });
}

TEST(HbgUrmaNativeRun, ShortFiniteWaitUsesCallerBudgetWithoutPoisoning) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.status = 0;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        control().observed_streams.clear();
        control().stream_sync_timeouts.clear();
        control().d2h_calls = 0;
        control().stream_sync_rc = ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;

        std::promise<void> sync_entered;
        auto sync_entered_future = sync_entered.get_future();
        std::promise<void> release_sync;
        auto release_sync_future = release_sync.get_future().share();
        bool entered_signaled = false;
        control().stream_sync_hook = [&] {
            if (!entered_signaled) {
                entered_signaled = true;
                sync_entered.set_value();
                release_sync_future.wait();
            }
        };
        std::atomic<bool> wait_result{true};
        std::thread waiter([&] {
            wait_result.store(h.run.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(30)));
        });
        sync_entered_future.wait();
        // Proves lane_->mu is unlocked while aclrtSynchronizeStreamWithTimeout blocks,
        // and a second short waiter returns within its own budget WHILE the latch stays closed.
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.run.error_finish_deferred());
        EXPECT_FALSE(h.run.done());
        EXPECT_EQ(control().d2h_calls, 0u);
        ChipRun second_handle = h.run;
        std::atomic<bool> second_result{true};
        std::thread second_waiter([&] {
            second_result.store(second_handle.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(20)));
        });
        second_waiter.join();
        EXPECT_FALSE(second_result.load());
        EXPECT_EQ(control().d2h_calls, 0u);
        release_sync.set_value();
        waiter.join();

        EXPECT_FALSE(wait_result.load());
        EXPECT_EQ(control().d2h_calls, 0u);
        ASSERT_FALSE(control().stream_sync_timeouts.empty());
        for (const int32_t timeout : control().stream_sync_timeouts) {
            EXPECT_GT(timeout, 0);
            EXPECT_LE(timeout, 35);
        }
        EXPECT_EQ(h.runner.drain_calls, 0);
        EXPECT_FALSE(h.run.done());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_EQ(h.carrier->active_execution->prepared->observed_stream_verdict, 0);

        control().stream_sync_hook = {};
        control().stream_sync_rc = 0;
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2)));
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, LateCqeRetirementKeepsTheFiniteStreamWaitRetryable) {
    using namespace std::chrono_literals;
    for (const int final_sdk_rc : {0, 507018}) {
        SCOPED_TRACE(final_sdk_rc);
        expect_harness_exit(false, UrmaFault::HostReceipt, {.host_output = true}, [&](HostReceiptHarness &h) {
            const auto sentinel = h.host_sentinel;
            ASSERT_NO_FATAL_FAILURE(h.seed_host_output(0x22));
            ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
            const auto storage = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
            ASSERT_NE(storage.device_ptr, nullptr);
            h.mark_chip_stopped();
            h.runner.set_stream_wait_budget(5000);
            std::promise<void> allow_sync;
            auto gate = allow_sync.get_future().share();
            auto &sdk = control();
            sdk.downloads.clear();
            sdk.stream_sync_timeouts.clear();
            sdk.stream_sync_hook = [&] {
                const auto budget = std::chrono::milliseconds(sdk.stream_sync_timeouts.back());
                sdk.stream_sync_rc = gate.wait_for(budget) == std::future_status::ready ?
                                         final_sdk_rc :
                                         ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
            };
            ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 40ms));
            h.domain.set_cqe(h.domain.row, 0, true);
            ASSERT_TRUE(h.run.progress_observation());
            ASSERT_TRUE(h.carrier->execution_retired);
            const auto syncs_before_retry = sdk.stream_sync_timeouts.size();
            ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 40ms));
            ASSERT_GT(sdk.stream_sync_timeouts.size(), syncs_before_retry);
            for (const auto budget : sdk.stream_sync_timeouts) {
                EXPECT_GT(budget, 0);
                EXPECT_LE(budget, 40);
            }
            EXPECT_EQ(h.host_sentinel, sentinel);
            EXPECT_FALSE(h.lane.poisoned());
            EXPECT_EQ(h.domain.released, 0);
            EXPECT_EQ(std::count(sdk.downloads.begin(), sdk.downloads.end(), storage.device_ptr), 0);

            allow_sync.set_value();
            if (final_sdk_rc == 0) {
                EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
                EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{0x22, 0x22, 0x22, 0x22}));
            } else {
                expect_throws_runtime_error(
                    [&] {
                        (void)h.run.wait_until(ChipRun::Clock::now() + 2s);
                    },
                    "507018", true
                );
                expect_throws_runtime_error(
                    [&] {
                        h.lane.close();
                    },
                    "507018", true
                );
                EXPECT_EQ(h.host_sentinel, sentinel);
            }
            EXPECT_EQ(
                std::count(sdk.downloads.begin(), sdk.downloads.end(), storage.device_ptr), final_sdk_rc == 0 ? 0 : 1
            );
            EXPECT_EQ(h.domain.released, 1);
            EXPECT_TRUE(h.worker.native_runs_.empty());
        });
    }
}

TEST(HbgUrmaNativeRun, FiniteWaitChargesDeviceBindingToCallerDeadline) {
    using namespace std::chrono_literals;
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        auto &sdk = control();
        sdk.stream_sync_timeouts.clear();
        sdk.observed_streams.clear();
        constexpr auto budget = 30ms;
        std::promise<void> bind_entered, resume_bind;
        auto entered = bind_entered.get_future();
        auto gate = resume_bind.get_future();
        sdk.attach_hook = [&] {
            bind_entered.set_value();
            gate.wait();
        };
        auto verdict = std::async(std::launch::async, [&] {
            return simpler_collect_run_verdict(&h.runner, h.carrier, budget.count());
        });
        auto unblock = RAIIScopeGuard([&] {
            resume_bind.set_value();
        });
        ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
        const auto expired = ChipRun::Clock::now() + budget;
        std::this_thread::sleep_until(expired);
        EXPECT_GE(ChipRun::Clock::now(), expired);
        resume_bind.set_value();
        unblock.dismiss();
        EXPECT_EQ(verdict.get(), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        sdk.attach_hook = {};
        EXPECT_TRUE(sdk.observed_streams.empty());
        EXPECT_TRUE(sdk.stream_sync_timeouts.empty());
        EXPECT_FALSE(h.carrier->verdict_probe_succeeded);
        EXPECT_FALSE(h.carrier->result_observed);
        EXPECT_EQ(h.carrier->completion_rc, 0);
        EXPECT_EQ(h.domain.released, 0);

        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
        EXPECT_EQ(sdk.stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, StreamWaitBudgetsApplyPerSdkCall) {
    using namespace std::chrono_literals;
    struct Case {
        const char *name;
        int runtime_ms;
        int caller_ms;
        std::chrono::milliseconds pause;
        int second_sdk_rc;
        int expected_rc;
        bool second_call;
        bool clipped;
    };
    for (const auto &c : {
             Case{"runtime", 25, -1, 50ms, 507018, 507018, true, false},
             Case{"caller expired", 500, 30, 50ms, 0, SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, false, false},
             Case{
                 "caller clips second", 2000, 2100, 160ms, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT,
                 SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, true, true
             },
             Case{
                 "runtime expires", 100, 3000, 0ms, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT, ACL_ERROR_RT_STREAM_SYNC_TIMEOUT,
                 true, false
             },
         }) {
        SCOPED_TRACE(c.name);
        expect_harness_exit(false, UrmaFault::HostReceipt, [&](HostReceiptHarness &h) {
            h.mark_chip_stopped();
            h.runner.set_stream_wait_budget(c.runtime_ms);
            const auto &streams = h.carrier->active_execution->prepared->streams;
            auto &sdk = control();
            sdk.stream_sync_timeouts.clear();
            sdk.observed_streams.clear();
            std::promise<void> cpu_entered, resume;
            auto entered = cpu_entered.get_future();
            auto gate = resume.get_future();
            sdk.stream_sync_hook = [&] {
                if (sdk.stream_sync_timeouts.size() == 1) {
                    cpu_entered.set_value();
                    gate.wait();
                } else {
                    sdk.stream_sync_rc = c.second_sdk_rc;
                }
            };
            auto probe = std::async(std::launch::async, [&] {
                return simpler_collect_run_verdict(&h.runner, h.carrier, c.caller_ms);
            });
            auto unblock = RAIIScopeGuard([&] {
                resume.set_value();
            });
            ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
            const auto resume_after = ChipRun::Clock::now() + c.pause;
            std::this_thread::sleep_until(resume_after);
            EXPECT_GE(ChipRun::Clock::now(), resume_after);
            resume.set_value();
            unblock.dismiss();
            EXPECT_EQ(probe.get(), c.expected_rc);
            ASSERT_EQ(sdk.stream_sync_timeouts.size(), c.second_call ? 2u : 1u);
            EXPECT_EQ(sdk.observed_streams.front(), streams.aicpu);
            EXPECT_GT(sdk.stream_sync_timeouts[0], 0);
            if (c.caller_ms < 0 || c.caller_ms >= c.runtime_ms) EXPECT_EQ(sdk.stream_sync_timeouts[0], c.runtime_ms);
            else EXPECT_LE(sdk.stream_sync_timeouts[0], c.caller_ms);
            if (c.second_call) {
                EXPECT_EQ(sdk.observed_streams.back(), streams.aicore);
                EXPECT_GT(sdk.stream_sync_timeouts[1], 0);
                if (c.clipped) EXPECT_LE(sdk.stream_sync_timeouts[1], c.caller_ms - c.pause.count());
                else EXPECT_EQ(sdk.stream_sync_timeouts[1], c.runtime_ms);
            }
            sdk.stream_sync_hook = {};
            if (c.expected_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
                EXPECT_EQ(h.carrier->completion_rc, 0);
                EXPECT_EQ(h.domain.released, 0);
                h.domain.set_cqe(h.domain.row, 0, true);
                sdk.stream_sync_rc = 0;
                ASSERT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
                EXPECT_EQ(h.domain.released, 1);
            }
        });
    }
}

TEST(HbgUrmaNativeRun, DirectFiniteWaitCatchesPostStopStreamFault) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.runner.status = 507018;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.carrier->active_execution->prepared->physical_complete = false;
        h.runner.set_stream_wait_budget(5000);
        control().stream_sync_rc = 507018;
        int polls_seen = 0;
        h.runner.on_poll_execution = [&] {
            if (++polls_seen >= 3) {
                h.mark_chip_stopped();
            }
        };
        try {
            (void)h.run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2));
            ADD_FAILURE() << "expected direct finite wait to surface 507018 once chip stops";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("507018"), std::string::npos);
        }
        EXPECT_GE(polls_seen, 3);
        EXPECT_TRUE(h.run.error_finish_deferred());
        EXPECT_EQ(h.domain.released, 0);
        h.runner.on_poll_execution = nullptr;
        h.domain.set_cqe(h.domain.row, 0, true);
        control().stream_sync_rc = 0;
        EXPECT_THROW(h.lane.close(), std::runtime_error);
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, ConcurrentRetirementDuringUnlockedVerdictProbe) {
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.runner.status = 0;
        h.runner.use_base_nonblocking_query = true;
        h.runner.complete_cqe_on_drain = false;
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        control().stream_sync_rc = 0;

        std::promise<void> probe_entered;
        auto probe_entered_future = probe_entered.get_future();
        std::promise<void> release_probe;
        auto release_probe_future = release_probe.get_future().share();
        bool hooked_once = false;
        h.lane.set_verdict_probe_hook_for_test([&] {
            if (!hooked_once) {
                hooked_once = true;
                probe_entered.set_value();
                release_probe_future.wait();
            }
        });

        ChipRun probing_handle = h.run;
        std::atomic<bool> probe_threw{false};
        std::atomic<bool> probe_completed{false};
        std::thread prober([&] {
            try {
                probe_completed.store(probing_handle.wait_until(ChipRun::Clock::now() + std::chrono::seconds(5)));
            } catch (...) {
                probe_threw.store(true);
            }
        });

        probe_entered_future.wait();
        h.domain.set_cqe(h.domain.row, 0, true);
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        release_probe.set_value();
        prober.join();

        h.lane.set_verdict_probe_hook_for_test(nullptr);
        EXPECT_FALSE(probe_threw.load());
        EXPECT_TRUE(probe_completed.load());
        EXPECT_FALSE(h.lane.poisoned());
        EXPECT_FALSE(h.lane.has_unproven_poison());
        EXPECT_EQ(h.domain.released, 1);
    });
}

TEST(HbgUrmaNativeRun, AbandonUnprovenNativeRunStorageSurvivesLowMemory) {
    expect_harness_exit(false, UrmaFault::Finish, [](HostReceiptHarness &h) {
        h.inject_sync_only_stream_error(507018);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            "507018"
        );
        ASSERT_EQ(h.worker.native_runs_.size(), 1u);
        ASSERT_NE(h.worker.native_runs_.begin()->second->attached_borrow_id, 0u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);

        g_fail_host_allocations = true;
        const size_t abandoned = h.worker.abandon_unproven_native_run_storage();
        g_fail_host_allocations = false;
        EXPECT_EQ(abandoned, 1u);
        EXPECT_EQ(h.worker.native_runs_.begin()->second->attached_borrow_id, 0u);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 1u);
        EXPECT_THROW(h.worker.free(h.runner.operand), std::runtime_error);
    });
}

TEST(HbgUrmaNativeRun, CallerDeviceBuffersRetentionAndOomFloorInvariants) {
    EXPECT_EXIT(
        ([] {
            {
                CallerDeviceBuffers table;
                void *const buf_a = reinterpret_cast<void *>(0x10000);
                void *const buf_b = reinterpret_cast<void *>(0x20000);
                void *const buf_c = reinterpret_cast<void *>(0x30000);
                table.record(buf_a, 64);
                table.record(buf_b, 64);
                table.record(buf_c, 64);
                const CallerDeviceBuffers::Span span_a{reinterpret_cast<uint64_t>(buf_a), 64};
                const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};
                const CallerDeviceBuffers::Span span_c{reinterpret_cast<uint64_t>(buf_c), 64};

                // Permanent keep=true cannot be cleared by a later keep=false.
                ASSERT_TRUE(table.borrow(1, &span_a, 1));
                table.release(1, true);
                table.release(1, false);
                EXPECT_TRUE(table.borrowed(buf_a));

                // Epoch-scoped retryable retention ignores duplicates, survives slot reuse, and frees once proven.
                ASSERT_TRUE(table.borrow(2, &span_c, 1));
                table.retain_retryable(2, /*epoch=*/101);
                table.retain_retryable(2, /*epoch=*/101);
                EXPECT_TRUE(table.borrowed(buf_c));

                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                EXPECT_FALSE(table.borrowed(buf_c));
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
                table.release(2, false);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                // Unproven settlement permanently quarantines even if settled true afterwards.
                ASSERT_TRUE(table.borrow(3, &span_b, 1));
                table.retain_retryable(3, /*epoch=*/202);
                table.settle_retryable(3, /*epoch=*/202, /*proven_done=*/false);
                table.settle_retryable(3, /*epoch=*/202, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_b));
                table.release(3, false);
            }

            {
                CallerDeviceBuffers table;
                void *const buf_b = reinterpret_cast<void *>(0x40000);
                table.record(buf_b, 64);
                const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};

                // Settle empty epoch under OOM so floor blocks stale replay while concurrent admission fails cleanly.
                bool borrow_threw_bad_alloc = false;
                bool empty_borrow_threw_bad_alloc = false;
                g_fail_host_allocations = true;
                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                table.settle_retryable(3, /*epoch=*/150, /*proven_done=*/true);
                try {
                    (void)table.borrow(4, &span_b, 1);
                } catch (const std::bad_alloc &) {
                    borrow_threw_bad_alloc = true;
                }
                try {
                    (void)table.borrow(5, nullptr, 0);
                } catch (const std::bad_alloc &) {
                    empty_borrow_threw_bad_alloc = true;
                }
                const bool writes_declared_under_oom = table.declare_writes(4, &span_b, 1);
                const bool empty_writes_declared_under_oom = table.declare_writes(5, nullptr, 0);
                g_fail_host_allocations = false;

                EXPECT_TRUE(borrow_threw_bad_alloc);
                EXPECT_TRUE(empty_borrow_threw_bad_alloc);
                EXPECT_FALSE(writes_declared_under_oom);
                EXPECT_FALSE(empty_writes_declared_under_oom);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                ASSERT_TRUE(table.borrow(2, &span_b, 1));
                ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                table.retain_retryable(2, /*epoch=*/101);
                table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                table.retain_retryable(2, /*epoch=*/150);
                table.settle_retryable(2, /*epoch=*/150, /*proven_done=*/true);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

                table.retain_retryable(2, /*epoch=*/151);
                EXPECT_TRUE(table.borrowed(buf_b));
                EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
                table.settle_retryable(2, /*epoch=*/151, /*proven_done=*/true);
                EXPECT_FALSE(table.borrowed(buf_b));
                EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            }
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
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
    int poll_execution(const ActiveExecution &) override {
        return poll_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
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

TEST(HbgUrmaNativeRun, A5DeviceRunnerRetainsStreamVerdictAcrossRetirement) {
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        auto &active = *carrier->active_execution;
        active.prepared->physical_complete = true;

        // One-shot rtStreamQuery fault during query_execution_error_nonblocking / collect_run_verdict,
        // then healthy stream sync (0) during DeviceRunner::drain_execution inside finalize.
        control().stream_query_rc = 507018;
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, 0), 507018);
        EXPECT_EQ(active.prepared->observed_stream_verdict, 507018);

        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
        control().device_sync_calls = 0;
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 507018);
        EXPECT_EQ(control().device_sync_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
    });
    expect_production_runner_exit([](ProductionA5TestRunner &runner, A5CallStorage &call,
                                     OnboardNativeRunContext *carrier) {
        ASSERT_TRUE(carrier->host_api.urma.domains.empty());
        ASSERT_FALSE(carrier->execution_retired);
        carrier->active_execution->prepared->physical_complete = true;

        control().stream_query_rc = 0;
        control().stream_sync_rc = 0;
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, -1), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
        EXPECT_TRUE(carrier->verdict_probe_succeeded);
        EXPECT_FALSE(carrier->result_observed);
        EXPECT_FALSE(carrier->execution_retired);

        runner.poll_complete = true;
        EXPECT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_TRUE(carrier->execution_retired);
        EXPECT_TRUE(carrier->result_observed);
        EXPECT_EQ(simpler_collect_run_verdict(&runner, call.storage, 0), 0);
        EXPECT_EQ(simpler_finalize_run(&runner, call.storage), 0);
    });
}

TEST(HbgUrmaNativeRun, CheckedUrmaBindingsLayoutRejectsEveryOverflowBoundary) {
    using simpler::percounter::checked_urma_bindings_layout;
    constexpr uint64_t kAlign = alignof(UrmaRunBinding);
    constexpr uint64_t kMask = kAlign - 1;
    constexpr uint64_t kElemSize = sizeof(UrmaRunBinding);

    uint64_t bindings_offset = 123;
    uint64_t calendar_end = 456;
    EXPECT_EQ(checked_urma_bindings_layout(0, 1, nullptr, &calendar_end), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(checked_urma_bindings_layout(0, 1, &bindings_offset, nullptr), PTO_RUNTIME_ERR_INVALID_ARGUMENT);

    EXPECT_EQ(checked_urma_bindings_layout(77, 0, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, 0u);
    EXPECT_EQ(calendar_end, 77u);
    EXPECT_EQ(checked_urma_bindings_layout(SIZE_MAX, 0, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, 0u);
    EXPECT_EQ(calendar_end, static_cast<uint64_t>(SIZE_MAX));

    EXPECT_EQ(checked_urma_bindings_layout(1, 2, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, kAlign);
    EXPECT_EQ(calendar_end, kAlign + 2 * kElemSize);

    EXPECT_EQ(checked_urma_bindings_layout(kAlign, 1, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, kAlign);
    EXPECT_EQ(calendar_end, kAlign + kElemSize);

    // Alignment rounding overflow (`calendar_end > SIZE_MAX - mask`).
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX) - kMask + 1, 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX), 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );

    // Domain count overflow (`domain_count > UINT32_MAX`).
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        EXPECT_EQ(
            checked_urma_bindings_layout(0, static_cast<size_t>(UINT32_MAX) + 1, &bindings_offset, &calendar_end),
            PTO_RUNTIME_ERR_INTERNAL
        );
        EXPECT_EQ(checked_urma_bindings_layout(0, static_cast<size_t>(UINT32_MAX), &bindings_offset, &calendar_end), 0);
        EXPECT_EQ(bindings_offset, 0u);
        EXPECT_EQ(calendar_end, static_cast<uint64_t>(UINT32_MAX) * kElemSize);
    }

    // Binding array size overflow (`domain_count > (SIZE_MAX - bindings_offset) / sizeof(UrmaRunBinding)`).
    EXPECT_EQ(
        checked_urma_bindings_layout(static_cast<uint64_t>(SIZE_MAX) - kMask, 1, &bindings_offset, &calendar_end),
        PTO_RUNTIME_ERR_INTERNAL
    );
    const uint64_t max_one_offset = (static_cast<uint64_t>(SIZE_MAX) - kElemSize) & ~kMask;
    EXPECT_EQ(checked_urma_bindings_layout(max_one_offset, 1, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, max_one_offset);
    EXPECT_EQ(calendar_end, max_one_offset + kElemSize);
    EXPECT_EQ(
        checked_urma_bindings_layout(max_one_offset, 2, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(max_one_offset + 1, 1, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );

    const uint64_t max_two_offset = (static_cast<uint64_t>(SIZE_MAX) - 2 * kElemSize) & ~kMask;
    EXPECT_EQ(checked_urma_bindings_layout(max_two_offset, 2, &bindings_offset, &calendar_end), 0);
    EXPECT_EQ(bindings_offset, max_two_offset);
    EXPECT_EQ(calendar_end, max_two_offset + 2 * kElemSize);
    EXPECT_EQ(
        checked_urma_bindings_layout(max_two_offset, 3, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        checked_urma_bindings_layout(max_two_offset + 1, 2, &bindings_offset, &calendar_end), PTO_RUNTIME_ERR_INTERNAL
    );
}

TEST(HbgUrmaNativeRun, CallerDeviceBuffersOomFloorBlocksStaleEmptyEpochReplay) {
    EXPECT_EXIT(
        ([] {
            CallerDeviceBuffers table;
            void *const buf_b = reinterpret_cast<void *>(0x40000);
            table.record(buf_b, 64);
            const CallerDeviceBuffers::Span span_b{reinterpret_cast<uint64_t>(buf_b), 64};

            // Settle empty epoch A under OOM so inserting into last_retained_epoch_ fails,
            // and verify concurrent admission under OOM (including zero-span pre-allocation of
            // last_retained_epoch_) fails cleanly without committing.
            bool borrow_threw_bad_alloc = false;
            bool empty_borrow_threw_bad_alloc = false;
            g_fail_host_allocations = true;
            table.retain_retryable(2, /*epoch=*/101);
            table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
            table.settle_retryable(3, /*epoch=*/150, /*proven_done=*/true);
            try {
                (void)table.borrow(4, &span_b, 1);
            } catch (const std::bad_alloc &) {
                borrow_threw_bad_alloc = true;
            }
            try {
                (void)table.borrow(5, nullptr, 0);
            } catch (const std::bad_alloc &) {
                empty_borrow_threw_bad_alloc = true;
            }
            const bool writes_declared_under_oom = table.declare_writes(4, &span_b, 1);
            const bool empty_writes_declared_under_oom = table.declare_writes(5, nullptr, 0);
            g_fail_host_allocations = false;

            EXPECT_TRUE(borrow_threw_bad_alloc);
            EXPECT_TRUE(empty_borrow_threw_bad_alloc);
            EXPECT_FALSE(writes_declared_under_oom);
            EXPECT_FALSE(empty_writes_declared_under_oom);
            EXPECT_FALSE(table.borrowed(buf_b));
            EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            // After OOM ends, successor B acquires borrows and write declarations on slot 2.
            ASSERT_TRUE(table.borrow(2, &span_b, 1));
            ASSERT_TRUE(table.declare_writes(2, &span_b, 1));
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            // Replaying empty epoch A (or any epoch <= the OOM floor) must not steal or release B.
            table.retain_retryable(2, /*epoch=*/101);
            table.settle_retryable(2, /*epoch=*/101, /*proven_done=*/true);
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            table.retain_retryable(2, /*epoch=*/150);
            table.settle_retryable(2, /*epoch=*/150, /*proven_done=*/true);
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));

            // B's own higher epoch still retains and settles cleanly.
            table.retain_retryable(2, /*epoch=*/151);
            EXPECT_TRUE(table.borrowed(buf_b));
            EXPECT_TRUE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            table.settle_retryable(2, /*epoch=*/151, /*proven_done=*/true);
            EXPECT_FALSE(table.borrowed(buf_b));
            EXPECT_FALSE(table.written_by_other_run(99, span_b.addr, span_b.bytes));
            exit_with_test_result();
        })(),
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(HbgUrmaNativeRun, LateCqeDeliversHostOutputUsingTheEarlierStreamVerdict) {
    using namespace std::chrono_literals;
    expect_harness_exit(false, UrmaFault::HostReceipt, {.host_output = true}, [](HostReceiptHarness &h) {
        const auto sentinel = h.host_sentinel;
        ASSERT_NO_FATAL_FAILURE(h.seed_host_output(0x22));
        h.mark_chip_stopped();
        h.runner.set_stream_wait_budget(5000);
        ASSERT_EQ(h.runner.prepare_result_cached(h.identity.pipeline_slot, h.identity.run_epoch), 0);
        const auto result = h.runner.result_region(h.identity.pipeline_slot, h.identity.run_epoch);
        ASSERT_NE(result.device_ptr, nullptr);
        control().stream_sync_timeouts.clear();
        control().downloads.clear();
        native_admission_transport::set_d2h_hook([&](const void *src, uint64_t) {
            return src == result.device_ptr ? 207001 : 0;
        });
        auto clear_hook = RAIIScopeGuard([] {
            native_admission_transport::set_d2h_hook({});
        });

        ASSERT_FALSE(h.run.wait_until(ChipRun::Clock::now() + 50ms));
        EXPECT_TRUE(h.carrier->verdict_probe_succeeded);
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(h.domain.released, 0);
        EXPECT_EQ(h.host_sentinel, sentinel);

        h.domain.set_cqe(h.domain.row, 0, true);
        ASSERT_TRUE(h.run.wait_until(ChipRun::Clock::now() + 2s));
        EXPECT_EQ(control().stream_sync_timeouts.size(), 2u);
        EXPECT_EQ(std::count(control().downloads.begin(), control().downloads.end(), result.device_ptr), 0);
        EXPECT_EQ(h.host_sentinel, (std::array<uint8_t, 4>{0x22, 0x22, 0x22, 0x22}));
        EXPECT_TRUE(h.run.wait_until(ChipRun::Deadline::max()));
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_TRUE(h.worker.native_runs_.empty());
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}

TEST(HbgUrmaNativeRun, OnboardFinalizeEmitsProvedLastUseReceiptWhenZero) {
    constexpr uint64_t kEpoch = 17;
    expect_production_runner_exit(
        [](ProductionA5TestRunner &runner, A5CallStorage &call, OnboardNativeRunContext *carrier) {
            carrier->active_execution->prepared->physical_complete = true;
            runner.poll_complete = true;
            ASSERT_EQ(simpler_poll_run(&runner, call.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
            ASSERT_EQ(simpler_finalize_run(&runner, call.storage), 0);

            uint64_t tag = 1;
            std::memcpy(&tag, call.storage, sizeof(tag));
            EXPECT_EQ(tag, 0u);
            EXPECT_TRUE(consume_proved_last_use(call.storage, get_runtime_size(), kEpoch));
            EXPECT_FALSE(consume_proved_last_use(call.storage, get_runtime_size(), kEpoch));
        },
        kEpoch
    );

    // End-to-end lane verification: a prior observation error followed by a zero-rc finalization
    // still carries the proved-last-use receipt, releasing caller buffers and clearing unproven poison.
    expect_harness_exit(false, UrmaFault::HostReceipt, [](HostReceiptHarness &h) {
        h.mark_chip_stopped();
        h.domain.set_cqe(h.domain.row, 0, true, 1);
        while (!h.run.progress_observation_nonblocking()) {}
        ASSERT_TRUE(h.lane.poisoned());
        ASSERT_TRUE(h.lane.has_unproven_poison());
        ASSERT_EQ(h.carrier->completion_rc, 0);
        ASSERT_EQ(h.domain.released, 0);

        h.domain.set_cqe(h.domain.row, 0, true);
        expect_throws_runtime_error(
            [&] {
                (void)h.run.wait_until(ChipRun::Deadline::max());
            },
            ""
        );

        EXPECT_TRUE(h.lane.poisoned());
        EXPECT_FALSE(h.lane.has_unproven_poison());
        EXPECT_EQ(h.domain.released, 1);
        EXPECT_EQ(h.runner.caller_buffer_retained_count(), 0u);
        EXPECT_NO_THROW(h.worker.free(h.runner.operand));
    });
}
}  // namespace
}  // namespace native_admission_test
