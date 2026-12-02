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

#include <cstdio>
#include <cstring>
#include <thread>
#include "fixture.h"
#include "aicore_scheduler_error.h"
#include "urma_queue_drain.h"
#include "../../a5/runtime/urma_fault_domain.h"
#define private public
#include "chip_worker.h"
#undef private
#include "chip_run_lane.h"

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

namespace native_admission_test {
thread_local bool refuse_next_host_allocation = false;
namespace {

class FaultRunner : public Runner {
public:
    FaultRunner(FaultDomain &domain, bool put, UrmaFault fault) :
        domain_(domain),
        put_(put),
        fault_(fault) {
        callables_[1].signature = {put ? ArgDirection::IN : ArgDirection::OUT, ArgDirection::SCALAR};
    }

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
    bool chip_stops_after_post{};
    int acquire_scheduler_notifications(
        uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override {
        if (purpose != SchedulerNotificationPurpose::CALENDAR_COUNTER)
            return Runner::acquire_scheduler_notifications(slot, purpose, count, out);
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

    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        auto launch = Runner::launch_execution_impl(prepared, std::move(permit));
        if (launch.rc != 0) return launch;
        prepared.resources_owned = true;
        domain_.run_kernel(operand, put_, fault_);
        if (chip_stops_after_post) prepared.physical_complete = true;
        status = runtime_status_from_error_code(aicore_scheduler_runtime_error_code(domain_.lane_error));
        return launch;
    }
    int poll_execution(const ActiveExecution &) override {
        ++poll_calls;
        return drain_calls ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    }
    DrainOutcome drain_execution(ActiveExecution &active) override {
        ++drain_calls;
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

enum class HostReceiptWait { Observer, Physical, AfterTimeout, NextSubmission };

void exercise_failure(
    bool put, UrmaFault fault, bool late_completion, HostReceiptWait wait = HostReceiptWait::Observer
) {
    FaultDomain domain;
    FaultRunner runner(domain, put, fault);
    runner.chip_stops_after_post = wait == HostReceiptWait::NextSubmission;
    ChipWorker worker;
    worker.initialized_ = true;
    worker.device_ctx_ = &runner;
    runner.urma_comm_context()->handle = &domain;
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 1, {}};
    worker.pipeline_generations_.resize(1);
    worker.runtime_bufs_.emplace_back(get_runtime_size(), get_runtime_alignment(), nullptr);
    worker.prepare_run_fn_ = simpler_prepare_run;
    worker.launch_run_fn_ = simpler_launch_run;
    worker.query_run_completion_fn_ = simpler_query_run_completion;
    worker.poll_run_fn_ = simpler_poll_run;
    worker.wait_run_fn_ = simpler_wait_run;
    worker.wait_run_completion_fn_ = simpler_wait_run_completion;
    worker.finalize_run_fn_ = simpler_finalize_run_with_delivery;
    worker.device_malloc_ctx_fn_ = device_malloc_ctx;
    worker.device_free_caller_buffer_ctx_fn_ = device_free_caller_buffer_ctx;
    worker.device_borrow_caller_buffers_ctx_fn_ = device_borrow_caller_buffers_ctx;
    worker.device_release_caller_buffers_ctx_fn_ = device_release_caller_buffers_ctx;

    ChipRunLane lane(worker);
    runner.operand = worker.malloc(16);
    ChipTensor tensor;
    const uint32_t shape[]{16};
    tensor.init_external(reinterpret_cast<void *>(runner.operand), 16, shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    args.add_scalar(domain.addr());
    CallConfig config{};
    config.aicpu_thread_num = 2;
    for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
        config.runtime_env.ring_task_window[i] = 4;
        config.runtime_env.ring_heap[i] = test_heap_capacity();
        config.runtime_env.ring_dep_pool[i] = 4;
    }
    auto run = wait == HostReceiptWait::NextSubmission ? lane.submit(1, args, config) :
                                                         lane.submit(1, args, config, PipelineSlotLease{0, 0, 1}, 1, 1);
    ASSERT_TRUE(run.launched());
    ASSERT_EQ(domain.posted_operand, runner.operand);
    const int error = fault == UrmaFault::HostReceipt ? SIMPLER_ERROR_NONE :
                      fault == UrmaFault::Finish      ? SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED :
                      fault == UrmaFault::BadCqe      ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID :
                                                        SIMPLER_ERROR_SCHEDULER_TIMEOUT;
    ASSERT_EQ(runner.status, runtime_status_from_error_code(error));
    ASSERT_EQ(domain.sq_head[domain.row], 1u);
    ASSERT_EQ(domain.sq[domain.row].submittedWqeCount, 1u);
    ASSERT_EQ(worker.native_runs_.size(), 1u);
    auto &entry = *worker.native_runs_.begin()->second;
    auto *carrier = static_cast<NativeRunContext<DeviceRunnerBase> *>(entry.storage.data());
    const auto identity = carrier->identity();
    ChipWorkerNativeRun token{identity.pipeline_slot, identity.generation, identity.run_epoch, 1, 1};

    EXPECT_EQ(simpler_query_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(domain.drain_checks, wait == HostReceiptWait::NextSubmission ? 1 : 0);
    if (fault == UrmaFault::HostReceipt) {
        if (wait == HostReceiptWait::NextSubmission) {
            runner.set_stream_wait_budget(300);
            domain.complete_on_check = 512;
            // This lane has one slot. Submitting its next GET waits for the first
            // GET's late CQE and reuses the same queue without another observer.
            EXPECT_NO_THROW({
                auto next = lane.submit(1, args, config);
                EXPECT_TRUE(next.launched());
                EXPECT_EQ(domain.drain_checks, domain.complete_on_check);
                EXPECT_EQ(domain.acquired, 2);
                EXPECT_EQ(domain.sq_tail[domain.row], 1u);
                EXPECT_EQ(domain.sq[domain.row].submittedWqeCount, 2u);
                domain.set_cqe(domain.row, 1, true);
                EXPECT_TRUE(next.wait_until(ChipRun::Deadline::max()));
                EXPECT_TRUE(run.done());
                EXPECT_EQ(domain.sq_tail[domain.row], 2u);
                EXPECT_FALSE(domain.queue_active);
                // The first run has retired its queue. Waiting on its handle also releases the result storage.
                EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
                EXPECT_EQ(domain.released, 2);
                EXPECT_FALSE(lane.poisoned());
                worker.free(runner.operand);
            });
            exit_with_test_result();
        }
        if (wait != HostReceiptWait::Observer) {
            // The mock chip has stopped, and its GET is still in flight.
            carrier->active_execution->prepared->physical_complete = true;
            if (wait == HostReceiptWait::AfterTimeout) {
                runner.set_stream_wait_budget(3);
                EXPECT_EQ(simpler_wait_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
                EXPECT_EQ(simpler_query_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
                EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), NativeRunWaitIncomplete);
                EXPECT_FALSE(lane.poisoned());
                EXPECT_GT(domain.drain_checks, 0);
                EXPECT_EQ(carrier->completion_rc, 0);
                EXPECT_EQ(domain.released, 0);
                EXPECT_TRUE(domain.queue_active);
                EXPECT_THROW(worker.free(runner.operand), std::runtime_error);
                domain.set_cqe(domain.row, 0, true);
            } else {
                domain.complete_on_check = 3;
            }
        } else {
            runner.set_stream_wait_budget(3);
            domain.check_allocation_failures = 2;
            const auto trace_start = carrier->runner_trace_start_ns;
            ASSERT_NE(trace_start, 0u);
            for (int retry = 0; retry < 2; ++retry) {
                const auto start = UrmaWait::Clock::now();
                EXPECT_EQ(simpler_wait_run(&runner, carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
                EXPECT_GE(UrmaWait::Clock::now() - start, std::chrono::milliseconds(3));
                EXPECT_EQ(carrier->runner_trace_start_ns, trace_start);
                EXPECT_FALSE(carrier->physical_complete);
                EXPECT_EQ(simpler_finalize_run(&runner, carrier), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
                EXPECT_EQ(domain.check_allocation_failures, 0);
                EXPECT_EQ(simpler_poll_run(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
                EXPECT_EQ(carrier->completion_rc, 0);
                EXPECT_TRUE(domain.queue_active);
                EXPECT_THROW(worker.free(runner.operand), std::runtime_error);
            }
            runner.set_stream_wait_budget(250);
            domain.complete_on_check = domain.drain_checks + 3;
            EXPECT_EQ(simpler_wait_run(&runner, carrier), 0);
            EXPECT_EQ(domain.drain_checks, domain.complete_on_check);
            EXPECT_TRUE(carrier->physical_complete);
            EXPECT_EQ(carrier->runner_trace_start_ns, 0u);
        }
        EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
        if (wait == HostReceiptWait::Physical) EXPECT_EQ(domain.drain_checks, domain.complete_on_check);
        EXPECT_FALSE(lane.poisoned());
        EXPECT_EQ(runner.drain_calls, 1);
        EXPECT_FALSE(domain.queue_active);
        EXPECT_EQ(domain.sq_tail[domain.row], 1u);
        EXPECT_EQ(domain.cq_tail[domain.row], 1u);
        EXPECT_EQ(domain.cq_doorbell[domain.row], 1u);
        EXPECT_EQ(domain.released, 1);
        EXPECT_NO_THROW(worker.free(runner.operand));
        exit_with_test_result();
    }
    worker.wait_native_run(token);
    ASSERT_TRUE(carrier->result_observed);
    for (int retry = 0; retry < 2; ++retry) {
        EXPECT_EQ(simpler_wait_run(&runner, carrier), runner.status);
        const auto poll =
            fault == UrmaFault::BadCqe ? SIMPLER_NATIVE_RUN_POLL_ERROR : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        EXPECT_EQ(simpler_query_run_completion(&runner, carrier), poll);
        EXPECT_EQ(simpler_poll_run(&runner, carrier), poll);
        EXPECT_EQ(simpler_finalize_run(&runner, carrier), runner.status);
        EXPECT_FALSE(carrier->physical_complete);
        EXPECT_FALSE(carrier->execution_retired);
        EXPECT_EQ(carrier->host_api.urma.domains.size(), 1u);
        EXPECT_EQ(domain.released, 0);
        EXPECT_EQ(domain.done_count, 0u);
        EXPECT_EQ(domain.cq_tail[domain.row], 0u);
        EXPECT_EQ(domain.cq_doorbell[domain.row], 0u);
        EXPECT_EQ(domain.sq_tail[domain.row], 0u);
        EXPECT_EQ(runner.reservations(), 1u);
        EXPECT_EQ(runner.caller_buffer_borrow_count(), 1u);
        EXPECT_THROW(worker.free(runner.operand), std::runtime_error);
        EXPECT_THROW(worker.require_comm_reclamation_safe(), std::runtime_error);
        UrmaRunLease other;
        const uint64_t ctx = domain.addr();
        EXPECT_EQ(acquire_hbg_urma_run(&domain, &ctx, 1, &other), COMM_DOMAIN_ADMISSION_STOPPED);
    }

    const auto pending_checks = domain.drain_checks;
    EXPECT_GT(pending_checks, 0);
    if (late_completion) {
        domain.set_cqe(domain.row, 0, true);
        ASSERT_EQ(domain.cq_tail[domain.row], 0u);
        ASSERT_EQ(domain.cq_doorbell[domain.row], 0u);
        ASSERT_EQ(domain.sq_tail[domain.row], 0u);
        EXPECT_EQ(simpler_query_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_EQ(simpler_query_run_completion(&runner, carrier), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
        EXPECT_TRUE(domain.queue_active);
        EXPECT_EQ(domain.cq_doorbell[domain.row], 1u);
        EXPECT_EQ(domain.released, 0);
        EXPECT_THROW(worker.free(runner.operand), std::runtime_error);
        EXPECT_EQ(domain.drain_checks, pending_checks + 1);
    }
    for (int retry = 0; retry < 2; ++retry) {
        try {
            (void)run.wait_until(ChipRun::Deadline::max());
            ADD_FAILURE() << "the failed transfer returned success";
        } catch (const std::runtime_error &failure) {
            EXPECT_NE(std::string(failure.what()).find(std::to_string(runner.status)), std::string::npos)
                << failure.what();
        }
    }
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(domain.done_count, 0u);
    EXPECT_EQ(domain.acquired, 1);
    EXPECT_EQ(domain.released, late_completion ? 1 : 0);
    EXPECT_EQ(worker.native_runs_.size(), late_completion ? 0u : 1u);
    EXPECT_EQ(runner.reservations(), late_completion ? 0u : 1u);
    EXPECT_EQ(runner.caller_buffer_retained_count(), late_completion ? 0u : 1u);
    if (late_completion) {
        EXPECT_EQ(domain.drain_checks, pending_checks + 1);
        auto &transport = control();
        transport.selected_free = reinterpret_cast<void *>(runner.operand);
        worker.free(runner.operand);
        EXPECT_EQ(transport.selected_free_attempts, 1u);
        EXPECT_EQ(runner.caller_buffer_count(), 0u);
        EXPECT_EQ(domain.sq_tail[domain.row], domain.sq_head[domain.row]);
        EXPECT_EQ(domain.cq_tail[domain.row], domain.sq[domain.row].submittedWqeCount);
    } else {
        EXPECT_THROW(worker.free(runner.operand), std::runtime_error);
        EXPECT_THROW(worker.require_comm_reclamation_safe(), std::runtime_error);
        EXPECT_EQ(runner.caller_buffer_count(), 1u);
    }
    // An unproved queue stays live until process exit. Never inject a cleanup proof.
    exit_with_test_result();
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

TEST(HbgUrmaNativeRun, OneShotWaitsForLateCompletionWithinBudget) {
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
}

TEST(HbgUrmaNativeRun, OneShotReturnsFinalizeResultWhenCompletionArrivesAfterWaitTimesOut) {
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
    EXPECT_EXIT(exercise_failure(false, UrmaFault::HostReceipt, true), ::testing::ExitedWithCode(0), "");
}
TEST(HbgUrmaNativeRun, PhysicalWaitCompletesTheLateGetWithoutPoisoningTheLane) {
    EXPECT_EXIT(
        exercise_failure(false, UrmaFault::HostReceipt, true, HostReceiptWait::Physical), ::testing::ExitedWithCode(0),
        ""
    );
}
TEST(HbgUrmaNativeRun, PhysicalWaitTimeoutKeepsTheGetForAnotherWait) {
    EXPECT_EXIT(
        exercise_failure(false, UrmaFault::HostReceipt, true, HostReceiptWait::AfterTimeout),
        ::testing::ExitedWithCode(0), ""
    );
}
TEST(HbgUrmaNativeRun, SingleWaitAdmitsTheNextSubmissionAfterLateGet) {
    EXPECT_EXIT(
        exercise_failure(false, UrmaFault::HostReceipt, true, HostReceiptWait::NextSubmission),
        ::testing::ExitedWithCode(0), ""
    );
}
TEST(HbgUrmaNativeRun, FailedFinishReleasesOnceAfterReceiptedGet) {
    EXPECT_EXIT(exercise_failure(false, UrmaFault::Finish, true), ::testing::ExitedWithCode(0), "");
}
TEST(HbgUrmaNativeRun, ErrorCqeKeepsPutInputAndDomain) {
    EXPECT_EXIT(exercise_failure(true, UrmaFault::BadCqe, false), ::testing::ExitedWithCode(0), "");
}
TEST(HbgUrmaNativeRun, PendingTimeoutKeepsGetOutputAndDomain) {
    EXPECT_EXIT(exercise_failure(false, UrmaFault::Timeout, false), ::testing::ExitedWithCode(0), "");
}
TEST(HbgUrmaNativeRun, LateCqeAfterTimeoutReleasesPutInputOnce) {
    EXPECT_EXIT(exercise_failure(true, UrmaFault::Timeout, true), ::testing::ExitedWithCode(0), "");
}
}  // namespace
}  // namespace native_admission_test
