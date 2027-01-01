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
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <future>
#include <functional>
#include <stdexcept>
#include <utility>
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include "device_runner_base.h"
#include "host/kernel_pipeline_contract.h"
#include "native_run_context.h"
#include "runtime_c_api.h"
#include "pipeline_contract.h"
#include "task_args.h"
#include "transport.h"
#include "support/calendar_notification_lease.h"
#include "utils/retained_temp_bump.h"

namespace native_admission_test {
// The real prepare path needs runtime-specific orchestration entry points and
// arena-bank selection. These helpers configure its inputs; tests assert the
// resulting behavior directly in their own source files.
void *primary_entry_points();
void *alternate_entry_points();
uint32_t arena_bank(uint32_t slot);

using native_admission_transport::control;
using Fact = WorkspaceManager::RunFact;
constexpr size_t kUnit = 1024;
inline uint64_t test_heap_capacity() {
    const auto *heap = find_pipeline_resource(*get_pipeline_contract(), PTO_PIPELINE_GM_HEAP);
    return heap->resource_class == PTO_PIPELINE_POOLED_SCRATCH ? 4096 : 1024;
}
inline RuntimeEnv test_runtime_env() {
    RuntimeEnv env{};
    const bool tmr = find_pipeline_resource(*get_pipeline_contract(), PTO_PIPELINE_GM_SM) != nullptr;
    for (int ring = 0; ring < (tmr ? RUNTIME_ENV_RING_COUNT : 1); ++ring) {
        env.ring_task_window[ring] = 4;
        env.ring_heap[ring] = test_heap_capacity();
        if (tmr) env.ring_dep_pool[ring] = 4;
    }
    return env;
}
inline int callbacks = 0;
inline std::optional<uint64_t> outer_calendar_hash = 0;
inline bool refuse_after_callback = false;
inline std::function<void()> callback_hook;
extern thread_local bool refuse_next_host_allocation;
extern thread_local size_t refuse_host_allocation_after;
extern thread_local size_t refused_host_allocation_bytes;
extern thread_local size_t refused_host_allocation_count;

enum class AdmissionMode { Automatic, FixedGrant };

class Runner : public DeviceRunnerBase {
public:
    explicit Runner(bool managed_workspace = true, AdmissionMode mode = AdmissionMode::Automatic) {
        EXPECT_EQ(resolve_worker_layout_impl(test_runtime_env(), worker_layout_, &kernel_contract_), 0);
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        max_block_dim_ = block_dim_ = 1;
        if (managed_workspace) EXPECT_EQ(install_staged_workspace(), 0);
        EXPECT_TRUE(set_run_resource_grant(6));
        if (mode == AdmissionMode::Automatic) enable_automatic_admission();
        CallableState callable;
        callable.hash = 1;
        callable.chip_buffer_hash = 1;
        callable.signature = {ArgDirection::IN};
        callable.host_orch_func_ptr = primary_entry_points();
        callables_[1] = std::move(callable);
        chip_callable_buffers_[1] = ChipCallableBuffer{};
    }
    int latch_test_kernel() { return execution_mode_latch().latch(SIMPLER_MODE_KERNEL); }
    void set_max_block_dim(int limit) { max_block_dim_ = limit; }
    TensorArgType argument_tag{TensorArgType::INPUT};
    void use_argument(TensorArgType tag) {
        argument_tag = tag;
        callables_.at(1).signature = {tensor_arg_direction(tag)};
    }
    void use_inout_argument() { use_argument(TensorArgType::INOUT); }
    size_t scheduler_capacity(uint32_t slot) const { return run_resource_cost(slot).scheduler_bytes; }
    using DeviceRunnerBase::ensure_device_run_result_region;
    int prepare_result(uint32_t slot = 0, uint64_t epoch = 1) {
        KernelArgsHelper args;
        // This low-level evidence fixture explicitly requests the native record.
        DfxRunConfig dfx;
        dfx.scope_stats_enabled = true;
        args.run_result = results_[slot];
        const int rc = ensure_device_run_result_region(NativeRunIdentity{epoch, epoch, slot}, args, dfx);
        results_[slot] = args.run_result;
        if (rc == 0) set_result_retain_evidence(args.run_result);
        return rc;
    }
    int warm_capture_result_caches() {
        static int registered_binary;
        aicore_bin_handle_ = &registered_binary;
        // Fake context initialization omits real Kernel init's optional warm-up.
        // Requested-capture tests still need actual initialized result backing.
        DfxRunConfig dfx;
        dfx.scope_stats_enabled = true;
        for (uint32_t slot = 0; slot < submission_storage_.size(); ++slot) {
            const uint64_t epoch = std::numeric_limits<uint64_t>::max() - slot;
            KernelArgsHelper args;
            const int rc = ensure_device_run_result_region(NativeRunIdentity{epoch, epoch, slot}, args, dfx);
            if (rc != 0) return rc;
            release_device_run_result(args.run_result, true);
        }
        return 0;
    }
    PreparedSubmissionStorage &result_storage(uint32_t slot = 0) { return *submission_storage_[slot]; }
    using ResultRegionSnapshot = DeviceRunnerBase::ResultRegionSnapshot;
    ResultRegionSnapshot result_region(uint32_t slot = 0) const { return result_region_snapshot(results_[slot]); }
    OnboardRunResultHandle take_result(uint32_t slot) { return std::move(results_[slot]); }
    size_t outstanding_result_count() const {
        std::lock_guard<std::mutex> lock(run_result_mu_);
        return outstanding_results_.size();
    }
    void *idle_result_ptr() const { return DeviceRunnerBase::idle_result_device_ptr(); }
    bool idle_result_initialized() const { return DeviceRunnerBase::idle_result_initialized(); }
    void *pending_failed_result_ptr() const { return DeviceRunnerBase::pending_failed_result_device_ptr(); }
    const ResultRegionSnapshot &last_observed_result_region() const {
        return DeviceRunnerBase::last_observed_result_region();
    }
    void note_result(uint32_t slot, const OnboardRunResultHandle &result) { results_[slot] = result; }
    int close_result(uint32_t slot = 0) { return release_device_run_result(results_[slot], true); }
    void use_other_entry() { callables_[1].host_orch_func_ptr = alternate_entry_points(); }
    void allocate_callable() {
        void *allocation = mem_alloc_.alloc(64);
        ASSERT_NE(allocation, nullptr);
        chip_callable_buffers_[1] = ChipCallableBuffer{reinterpret_cast<uint64_t>(allocation), allocation, 64, 1};
    }
    int callable_refcount() const { return chip_callable_buffers_.at(1).refcount; }
    void note_device_suspicion() { device_health_.note_own_device_fault(1); }
    ~Runner() override { EXPECT_EQ(finalize(), 0); }
    bool can_accept_run() const override { return !admission_poisoned.load(std::memory_order_acquire); }
    void mark_device_unusable(int rc) override {
        admission_poisoned.store(true, std::memory_order_release);
        quarantine_rc = rc;
        ++quarantine_calls;
        if (quarantine_throws) throw std::runtime_error("quarantine bookkeeping failed");
    }
    void recover_device_or_mark_unusable(int rc) override {
        ++recovery_calls;
        recovery_rc = rc;
        admission_poisoned.store(true, std::memory_order_release);
        if (recovery_throws) throw std::runtime_error("recovery failed");
    }
    bool ready_to_join_launch() const override { return true; }
    int acquire_scheduler_notifications(
        uint32_t, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) override {
        return scheduler_test::acquire_notifications(purpose, count, out);
    }
    int prepare_execution_streams(PreparedExecution &prepared, std::shared_ptr<const void> *lease) override {
        if (execution_mode_latch().is_kernel()) return DeviceRunnerBase::prepare_execution_streams(prepared, lease);
        // This fixture replaces device submission; its stream identities are
        // borrowed test tokens, with no RTS resource to destroy.
        static int streams[2];
        prepared.streams = {&streams[0], &streams[1]};
        lease->reset();
        return 0;
    }

    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        *out = std::make_unique<PreparedExecution>(identity, runtime, config, slot);
        return 0;
    }
    int launch_refusal_rc{0};
    bool partial_launch{false};
    bool launch_throws{false};
    bool launch_throws_after_submission{false};
    bool forbid_post_submit_allocation{false};
    std::atomic<bool> admission_poisoned{false};
    bool recovery_throws{false};
    int recovery_calls{0};
    int recovery_rc{0};
    int launch_calls{0};
    int drain_calls{0};
    int quarantine_calls{0};
    int quarantine_rc{0};
    bool quarantine_throws{false};
    bool drain_throws{false};
    DrainOutcome drain_result = DrainOutcome::device_complete(0);
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
        ++launch_calls;
        if (launch_throws) throw std::runtime_error("unknown launch progress");
        if (launch_refusal_rc != 0 && !partial_launch) {
            return LaunchTransactionResult{launch_refusal_rc, LaunchProgress::NotStarted, LaunchReceipt{}};
        }
        auto transaction = exact_launch_transaction(
            prepared.identity, std::move(permit),
            [&](LaunchProgressSink &sink) {
                sink.mark_submitted();
                return partial_launch ? launch_refusal_rc : 0;
            },
            [](LaunchProgressSink &sink) {
                sink.mark_submitted();
                return 0;
            }
        );
        if (launch_throws_after_submission) throw std::bad_alloc();
        if (forbid_post_submit_allocation) refuse_next_host_allocation = true;
        return transaction;
    }
    void abandon_prepared_execution(PreparedExecution &) noexcept override {}
    int poll_execution(const ActiveExecution &) override { return SIMPLER_NATIVE_RUN_POLL_NOT_READY; }
    DrainOutcome drain_execution(ActiveExecution &active) override {
        ++drain_calls;
        if (drain_throws) throw std::runtime_error("completion not observed");
        if (drain_result.device_rc == 0 && active.prepared) {
            const int rc = discharge_boundary_waits(*active.prepared, true);
            if (rc != 0) return DrainOutcome::device_error(rc);
        }
        return drain_result;
    }
    int finalize_impl() override {
        if (can_accept_run()) return finalize_common();
        // Mock Runner has no real device reset; restore admission flag for mock
        // teardown so ~Runner() preserves baseline quarantine/cleanup semantics.
        admission_poisoned.store(false, std::memory_order_release);
        return finalize_common();
    }
    AutoAdmissionState::SlotPlan plan(uint32_t slot) const { return auto_admission_.plan(slot); }
    RunResourceCost admission_proven_cost(uint32_t slot) const { return auto_admission_.proven_cost(slot); }
    size_t spare_count() const { return spare_submission_storage_.size(); }
    size_t charged() const { return workspace_.reserved_bytes(); }
    bool set_workspace_limit(uint64_t limit) { return workspace_.set_limit(limit); }
    size_t bank_region_size(uint32_t bank, size_t region) const {
        const auto &b = *arena_banks_[bank];
        switch (region) {
        case 0:
            return b.gm_heap->arena.total_size();
        case 1:
            return b.gm_sm->arena.total_size();
        default:
            return b.runtime_pool->arena.total_size();
        }
    }
    bool holds(const WorkspaceManager::Run &run) const { return workspace_.holds_references(run); }

    // Low-level staging and arena tests prepare directly without a native context.
    WorkspaceManager::Run begin_workspace(uint32_t slot) {
        return direct_runs[slot] = adopt_run_plan_attempt(slot, false);
    }
    std::array<WorkspaceManager::Run, 16> direct_runs{};
    bool arena_referenced(uint32_t bank, size_t region) const {
        void *backing = arena_region_backing(bank, region);
        return backing != nullptr && workspace_.block_state(backing) == WorkspaceManager::BlockState::Referenced;
    }
    void *pooled_heap(uint32_t /*pipeline_slot*/) { return pooled_heap_base(); }
    const simpler::dfx::HostPhaseRecordStore &phases(uint32_t slot) const { return host_phase_runs_[slot].records; }
    size_t reservations() const {
        size_t n = 0;
        for (const auto &r : native_run_reservations_)
            n += r.owner != nullptr;
        return n;
    }
    void retire(uint32_t slot) {
        for (auto fact :
             {Fact::DrainAttempted, Fact::DrainProvedComplete, Fact::BindingsReleased, Fact::ContextDestroyed})
            note_workspace_run_fact(direct_runs[slot], fact);
    }
    void stop_serving() { workspace_.enter_closed(); }

private:
    std::array<OnboardRunResultHandle, 16> results_{};
};

struct Attempt {
    explicit Attempt(Runner &r, uint32_t slot, uint64_t epoch, size_t payload = 16) :
        runner(r),
        bytes(payload, 0x71) {
        storage = ::operator new(get_runtime_size(), std::align_val_t(get_runtime_alignment()));
        std::memset(storage, 0, get_runtime_size());
        descriptor.generation = epoch;
        descriptor.dispatch_id = epoch;
        descriptor.pipeline_slot = slot;
        descriptor.arena_bank = arena_bank(slot);
        ChipTensor tensor;
        uint32_t shape[] = {static_cast<uint32_t>(bytes.size())};
        tensor.init_external(bytes.data(), bytes.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
        tensor.tag = runner.argument_tag;
        args.add_tensor(tensor);
    }
    ~Attempt() {
        uint64_t magic = 0;
        std::memcpy(&magic, storage, sizeof(magic));
        if (magic == kNativeRunPrepareReleasedMagic) EXPECT_TRUE(consume_release());
        else if (magic != 0) EXPECT_EQ(simpler_finalize_run(&runner, storage), 0);
        ::operator delete(storage, std::align_val_t(get_runtime_alignment()));
    }
    int prepare(NativeRunDescriptor *attempt = nullptr) {
        auto prepare_run = caller_owned ? simpler_prepare_caller_run : simpler_prepare_run;
        if (attempt) {
            *attempt = descriptor;
            attempt->wait_owner = attempt;
        }
        const int rc = prepare_run(&runner, storage, 1, &args, &config, attempt ? attempt : &descriptor);
        if (rc == 0) {
            const auto *state = static_cast<const NativeRunContext<DeviceRunnerBase> *>(storage);
            workspace = state->workspace;
            runner.note_result(descriptor.pipeline_slot, state->prepared_execution->kernel_args.run_result);
        }
        return rc;
    }
    bool consume_release() { return consume_released_preparation(storage, get_runtime_size(), &runner); }
    bool empty() const {
        uint64_t magic;
        std::memcpy(&magic, storage, sizeof(magic));
        return magic == 0;
    }
    Runner &runner;
    WorkspaceManager::Run workspace;
    bool caller_owned{false};
    void *storage;
    std::vector<uint8_t> bytes;
    ChipStorageTaskArgs args;
    CallConfig config{};
    NativeRunDescriptor descriptor{};
};

std::unique_ptr<Runner> make_fenced_completion_runner(int aicpu_submission_error);

class NativeAdmissionTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_EQ(control().bytes, 0u);
        control() = {};
        callbacks = 0;
        outer_calendar_hash = 0;
        refuse_after_callback = false;
        callback_hook = {};
        refuse_next_host_allocation = false;
        refuse_host_allocation_after = std::numeric_limits<size_t>::max();
    }
    void TearDown() override {
        EXPECT_EQ(control().bytes, 0u);
        if (!diagnostic_path.empty()) std::filesystem::remove_all(diagnostic_path);
    }
    void diagnostics(Attempt &attempt) {
        const std::string path =
            std::string("native-admission-") + ::testing::UnitTest::GetInstance()->current_test_info()->name();
        ASSERT_TRUE(std::filesystem::create_directory(path));
        diagnostic_path = path;
        attempt.config.enable_dep_gen = 1;
        attempt.config.enable_chip_swimlane = static_cast<int>(ChipSwimlaneLevel::ORCH_PHASES);
        std::strncpy(attempt.config.output_prefix, diagnostic_path.c_str(), sizeof(attempt.config.output_prefix) - 1);
    }
    std::string diagnostic_path;
    static int staging(Runner &r, uint32_t slot, size_t bytes) {
        DeviceRunnerBase::PrepareWorkspaceScope plan(slot, r.begin_workspace(slot));
        void *ptr = nullptr;
        size_t capacity = 0;
        return r.acquire_retained_temp(slot, bytes, &ptr, &capacity);
    }
    static void launched(Runner &r, uint32_t slot) {
        r.note_run_resources_proven(slot);
        r.note_workspace_run_fact(r.direct_runs[slot], Fact::Launched);
    }
};

}  // namespace native_admission_test
