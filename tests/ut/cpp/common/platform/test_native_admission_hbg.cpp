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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <functional>
#include <atomic>
#include <future>
#include <thread>
#if __has_include("aicpu_launch_state_cache.h")
#define SIMPLER_TEST_HAS_A5_AICPU_CACHE 1
#include "aicpu_launch_state_cache.h"
#endif
#include "aicpu/hbg_execution_image.h"
#include "aicpu/runtime_launch_view.h"
#include "host/platform_compile_info.h"
#include "fixture.h"
#include "kernel_platform_ops.h"
#include "host/raii_scope_guard.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "platform_comm/comm.h"
#include "utils/retained_temp_transfer.h"

extern "C" int args_dump_capture_supported_impl(void);
extern "C" int publish_run_image_impl(Runtime *, const HostApi *);
extern "C" const std::function<void(const HostApi &)> *runtime_completion_feedback_impl(const Runtime *)
    __attribute__((weak));

#if defined(SIMPLER_TEST_LINKER_WRAP)
extern "C" void set_binding_release_result(void *, int);
extern "C" void set_publication_result(void *, int);
extern "C" int publication_call_count();
extern "C" int binding_release_call_count();
extern "C" int actual_publication_rc();
extern "C" int actual_binding_release_rc();
#endif

namespace {
struct UrmaAcquireProbe {
    int backend_rc;
    int calls = 0;
    uint64_t bound_context = 0;
    int accepted = 0;
    uint64_t report_address = 0;
};
}  // namespace

extern "C" int
acquire_hbg_urma_run(void *handle, const uint64_t *scalars, int32_t count, UrmaRunLease *lease, bool allow_acquire) {
    auto &probe = *static_cast<UrmaAcquireProbe *>(handle);
    EXPECT_EQ(count, 1);
    EXPECT_NE(scalars, nullptr);
    ++probe.calls;
    if (count == 1 && scalars != nullptr && probe.bound_context != 0 && scalars[0] == probe.bound_context) {
        if (!allow_acquire) return PTO_RUNTIME_ERR_UNSUPPORTED;
        ++probe.accepted;
        if (probe.report_address != 0) lease->domains.push_back({{}, {}, {}, probe.report_address});
    }
    return probe.backend_rc;
}

namespace native_admission_test {
TEST_F(NativeAdmissionTest, ExternalImageIsCopiedAfterOwnedPacketStaging) {
    Runner runner;
    unsigned char external[64]{};
    unsigned char target[64]{};
    HostMetadataRegion region{target, external, sizeof(external), true};
    auto &metadata = runner.result_storage().args.staged_launch_metadata;
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_NE(metadata.execution_image().host_source, external);

    void *owned = nullptr;
    ASSERT_EQ(runner.acquire_run_image_staging(0, 64, 64, &owned, 1), 0);
    region.host_source = owned;
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_EQ(metadata.execution_image().host_source, owned);
    EXPECT_NE(metadata.execution_image_owner(), nullptr);

    std::memset(external, 0x39, sizeof(external));
    region.host_source = external;
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_EQ(metadata.execution_image_owner(), nullptr);
    EXPECT_NE(metadata.execution_image().host_source, external);
    std::memset(external, 0x76, sizeof(external));
    const auto *snapshot = static_cast<const unsigned char *>(metadata.execution_image().host_source);
    for (size_t i = 0; i < sizeof(external); ++i)
        EXPECT_EQ(snapshot[i], 0x39);
    ASSERT_EQ(runner.stage_launch_metadata(0, nullptr, 0), 0);
    EXPECT_FALSE(metadata.has_execution_image());
    EXPECT_EQ(runner.stage_launch_metadata(0, nullptr, 1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
}

TEST_F(NativeAdmissionTest, ZeroReferenceAlignedImageStagesInPlaceAndDetachesWhenRetained) {
    struct InPlaceUploadRunner : public Runner {
        int prepare_upload(Runtime &runtime, KernelArgsHelper &helper, uint32_t slot = 0) {
            return helper.prepare_runtime_args(runtime, mem_alloc_, slot_persistent_args(slot));
        }
    };
    InPlaceUploadRunner runner;
    alignas(128) unsigned char target[128]{};
    RuntimeImagePacketLayout layout{};
    ASSERT_TRUE(RuntimeImagePacketLayout::make(RUNTIME_LAUNCH_DESCRIPTOR_BYTES, 0, 128, 0, layout));
    // Exercise nonzero padding even when the launch descriptor size changes.
    ASSERT_GT(layout.data_offset, 0U);
    size_t alignment = 128;
    while (layout.data_offset % alignment == 0) {
        ASSERT_LE(alignment, SIZE_MAX / 2);
        alignment *= 2;
    }

    void *owned = nullptr;
    ASSERT_EQ(runner.acquire_run_image_staging(0, 128, alignment, &owned, 0), 0);
    ASSERT_NE(owned, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(owned) % alignment, 0U);
    std::memset(owned, 0x6b, 128);

    HostMetadataRegion region{target, owned, 128, true};
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    auto &metadata = runner.result_storage().args.staged_launch_metadata;
    EXPECT_EQ(metadata.execution_image().host_source, owned);
    auto owner = metadata.execution_image_owner();
    ASSERT_NE(owner, nullptr);

    EXPECT_NE(owner->packet_base, owner->storage.get());
    EXPECT_TRUE(owner->holds_packet(layout, owned, 128));

    void *next = nullptr;
    ASSERT_EQ(runner.acquire_run_image_staging(0, 128, alignment, &next, 0), 0);
    ASSERT_NE(next, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(next) % alignment, 0U);
    EXPECT_NE(next, owned);
    std::memset(next, 0x2c, 128);
    const auto *snapshot = static_cast<const unsigned char *>(metadata.execution_image().host_source);
    for (size_t i = 0; i < 128; ++i)
        EXPECT_EQ(snapshot[i], 0x6b);

    auto runtime = std::make_unique<Runtime>();
    KernelArgsHelper helper;
    ASSERT_EQ(runner.prepare_upload(*runtime, helper, 0), 0);
    int caller = 0;
    LaunchProgressSink sink;
    ASSERT_EQ(publish_for_launch(helper, &caller, sink), 0);
    EXPECT_EQ(helper.launch_payload(), static_cast<const void *>(owner->packet_base));
    EXPECT_EQ(helper.launch_payload_bytes(), layout.packet_bytes);

    RuntimeLaunchView view;
    ASSERT_NE(view.bind(*static_cast<const KernelArgs *>(helper.launch_payload())), nullptr);
    ASSERT_NE(view.execution_image(), nullptr);
    const auto *image_bytes = static_cast<const unsigned char *>(view.execution_image()) + sizeof(HbgExecutionImage);
    for (size_t i = 0; i < 128; ++i)
        EXPECT_EQ(image_bytes[i], 0x6b);
    helper.release_run_view();
}

TEST_F(NativeAdmissionTest, RetainedImageIsCopiedAfterSlotAcquiresAnotherPacket) {
    Runner runner;
    unsigned char target[64]{};
    void *source = nullptr;
    ASSERT_EQ(runner.acquire_run_image_staging(0, 64, 64, &source, 1), 0);
    std::memset(source, 0x49, 64);
    HostMetadataRegion region{target, source, 64, true};
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    auto &metadata = runner.result_storage().args.staged_launch_metadata;
    auto retained = metadata.execution_image_owner();

    void *next = nullptr;
    ASSERT_EQ(runner.acquire_run_image_staging(0, 64, 64, &next, 1), 0);
    ASSERT_NE(next, source);
    std::memset(next, 0x76, 64);
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_EQ(metadata.execution_image_owner(), nullptr);
    EXPECT_NE(metadata.execution_image().host_source, source);
    retained.reset();
    const auto *snapshot = static_cast<const unsigned char *>(metadata.execution_image().host_source);
    for (size_t i = 0; i < 64; ++i)
        EXPECT_EQ(snapshot[i], 0x49);

    region.host_source = static_cast<unsigned char *>(next) + 8;
    region.bytes = 32;
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_EQ(metadata.execution_image_owner(), nullptr);
    EXPECT_NE(metadata.execution_image().host_source, region.host_source);
}

namespace {
void *prepared_heap_base(const Attempt &attempt) {
    const auto &state = *static_cast<const NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto &prepared = state.active_execution ? state.active_execution->prepared : state.prepared_execution;
    return prepared->prepared_use->resources()->heap_base();
}

class HeapLeaseRunner : public Runner {
public:
    explicit HeapLeaseRunner(AdmissionMode mode) :
        Runner(true, mode) {}
    size_t heap_leases() const { return heap_pool_->live_leases(); }
    size_t heap_allocations() const { return heap_pool_->current_base() != nullptr ? 1u : 0u; }
    void mark_program_initialized() { program_initialized_ = true; }
    void clear_program_initialized() { program_initialized_ = false; }
    bool fail_preparation{false};
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        if (fail_preparation) return -4311;
        return Runner::prepare_execution(runtime, config, slot, identity, out);
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, PreCommitHeapSizingAndProbeFollowPoolLockInvariant) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    runner.mark_program_initialized();
    runner.use_other_entry();
    EXPECT_EQ(runner.pooled_heap_base(), nullptr);

    // Pre-commit sizing accepts valid non-power-of-two capacities and rejects invalid ones.
    EXPECT_EQ(runner.set_heap_capacity(0), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.set_heap_capacity(512), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.set_heap_capacity(3 * kUnit), 0);
    EXPECT_EQ(runner.set_heap_capacity(12 * kUnit), 0);
    EXPECT_EQ(runner.pooled_heap_base(), nullptr);

    // Probing before the first run does not allocate or commit the heap pool.
    ChipStorageTaskArgs probe_args;
    const uint32_t shape[] = {static_cast<uint32_t>(8 * kUnit)};
    probe_args.add_tensor(
        make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
    );
    SimplerHeapProbeReport pre_report{};
    ASSERT_EQ(runner.probe_heap_bytes(1, &probe_args, &pre_report), 0);
    EXPECT_EQ(pre_report.schema, HEAP_PROBE_REPORT_SCHEMA);
    EXPECT_EQ(pre_report.configured_heap_bytes, 12 * kUnit);
    EXPECT_EQ(pre_report.committed_heap_bytes, 0u);
    EXPECT_GE(pre_report.required_heap_bytes, 8 * kUnit);
    EXPECT_EQ(runner.pooled_heap_base(), nullptr);
    EXPECT_EQ(runner.heap_allocations(), 0u);

    // Preparing an 8 KiB graph now succeeds against the 12 KiB sized pool (would have failed at 4 KiB).
    Attempt active(runner, 0, 1, 8 * kUnit);
    ASSERT_EQ(active.prepare(), 0);
    EXPECT_NE(runner.pooled_heap_base(), nullptr);
    EXPECT_EQ(runner.heap_allocations(), 1u);

    // While a run is prepared/active, both probe and resize are refused.
    SimplerHeapProbeReport busy_report{};
    EXPECT_EQ(runner.probe_heap_bytes(1, &probe_args, &busy_report), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.set_heap_capacity(16 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);

    ASSERT_EQ(simpler_finalize_run(&runner, active.storage), 0);
    // After retirement, out-of-range capacities still return INVALID_ARGUMENT while valid resizes
    // report INVALID_STATE (locked), and probing reports the committed pool size.
    EXPECT_EQ(runner.set_heap_capacity(0), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.set_heap_capacity(512), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.set_heap_capacity(16 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);
    SimplerHeapProbeReport post_report{};
    ASSERT_EQ(runner.probe_heap_bytes(1, &probe_args, &post_report), 0);
    EXPECT_EQ(post_report.committed_heap_bytes, 12 * kUnit);
    EXPECT_EQ(post_report.configured_heap_bytes, 12 * kUnit);
}

TEST_F(NativeAdmissionTest, HeapProbeAndSizingRefuseParkedPlanAndUnhealthyContext) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    runner.mark_program_initialized();
    runner.use_other_entry();

    ChipStorageTaskArgs probe_args;
    const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
    probe_args.add_tensor(
        make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
    );

    // Park a prepare plan before any heap commits: resize and probe must be refused.
    runner.set_prepare_plan(0, std::make_shared<int>(42));
    SimplerHeapProbeReport report{};
    EXPECT_EQ(runner.set_heap_capacity(8 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.probe_heap_bytes(1, &probe_args, &report), PTO_RUNTIME_ERR_INVALID_STATE);
    runner.rollback_run_plan(0);

    // Once the parked plan is discarded and context is idle, resize and probe succeed.
    EXPECT_EQ(runner.set_heap_capacity(8 * kUnit), 0);
    EXPECT_EQ(runner.probe_heap_bytes(1, &probe_args, &report), 0);
    EXPECT_EQ(report.configured_heap_bytes, 8 * kUnit);

    // Poisoning kernel execution state rejects both resize and probe.
    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
    runner.kernel_execution_state().poison(PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.set_heap_capacity(12 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.probe_heap_bytes(1, &probe_args, &report), PTO_RUNTIME_ERR_INVALID_STATE);
}

TEST_F(NativeAdmissionTest, KernelModeHeapProbeAndSizingEnforceBorrowedContextAndArgs) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    runner.use_other_entry();

    int borrowed_ctx_tag = 1;
    int foreign_ctx_tag = 2;
    struct BorrowedOpsState {
        int current_device{0};
        void *current_context{nullptr};
        int next_stream{1};
    } ops_state;
    ops_state.current_context = &borrowed_ctx_tag;

    KernelContextOps ops{};
    ops.context = &ops_state;
    ops.get_current_device = [](void *ctx, int *out) noexcept {
        *out = static_cast<BorrowedOpsState *>(ctx)->current_device;
        return 0;
    };
    ops.get_current_context = [](void *ctx, void **out) noexcept {
        *out = static_cast<BorrowedOpsState *>(ctx)->current_context;
        return 0;
    };
    ops.create_hidden_stream = [](void *ctx, void **out) noexcept {
        auto *s = static_cast<BorrowedOpsState *>(ctx);
        *out = reinterpret_cast<void *>(static_cast<uintptr_t>(0x1000 + (s->next_stream++)));
        return 0;
    };
    ops.destroy_hidden_stream = [](void *, void *) noexcept {
        return 0;
    };
    ops.create_event = [](void *ctx, void **out) noexcept {
        auto *s = static_cast<BorrowedOpsState *>(ctx);
        *out = reinterpret_cast<void *>(static_cast<uintptr_t>(0x2000 + (s->next_stream++)));
        return 0;
    };
    ops.destroy_event = [](void *, void *) noexcept {
        return 0;
    };

    ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
    ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
    ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

    const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
    ChipStorageTaskArgs dev_args;
    dev_args.add_tensor(
        make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
    );
    uint8_t host_buf[16] = {};
    const uint32_t h_shape[] = {16};
    ChipStorageTaskArgs h2d_args;
    h2d_args.add_tensor(
        make_tensor_external(host_buf, h_shape, 1, DataType::UINT8, AddressSpace::HOST, TensorTransfer::H2D)
    );

    // Matching borrowed context: HOST/H2D is rejected while DEVICE/NONE succeeds.
    SimplerHeapProbeReport report{};
    EXPECT_EQ(runner.probe_heap_bytes(1, &h2d_args, &report), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.probe_heap_bytes(1, &dev_args, &report), 0);
    EXPECT_EQ(runner.set_heap_capacity(12 * kUnit), 0);

    // Foreign borrowed context: both probe and resize are refused before touching state.
    ops_state.current_context = &foreign_ctx_tag;
    EXPECT_EQ(runner.probe_heap_bytes(1, &dev_args, &report), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.set_heap_capacity(16 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);

    // Restore matching context: once Kernel execution state is poisoned, idle/health state
    // must be checked before Kernel-mode argument validation (returning INVALID_STATE even for H2D).
    ops_state.current_context = &borrowed_ctx_tag;
    runner.kernel_execution_state().poison(PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runner.probe_heap_bytes(1, &h2d_args, &report), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.probe_heap_bytes(1, &dev_args, &report), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(runner.set_heap_capacity(16 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);

    // Verify same-thread prepare reentrancy refusal.
    HeapLeaseRunner peer_runner(AdmissionMode::FixedGrant);
    peer_runner.mark_program_initialized();
    peer_runner.use_other_entry();

    HeapLeaseRunner host_runner(AdmissionMode::FixedGrant);
    host_runner.mark_program_initialized();
    host_runner.use_other_entry();
    ASSERT_EQ(host_runner.set_heap_capacity(12 * kUnit), 0);

    bool callback_entered = false;
    int nested_probe_rc = 0;
    int nested_resize_rc = 0;
    callback_hook = [&] {
        callback_entered = true;
        SimplerHeapProbeReport nested_report{};
        nested_probe_rc =
            simpler_probe_heap_bytes_ctx(&peer_runner, 1, &dev_args, &nested_report, sizeof(SimplerHeapProbeReport));
        nested_resize_rc = simpler_set_heap_capacity_ctx(&peer_runner, 12 * kUnit);
    };
    auto clear_hook = RAIIScopeGuard([&] {
        callback_hook = {};
    });
    Attempt active(host_runner, 0, 1, 4 * kUnit);
    ASSERT_EQ(active.prepare(), 0);
    EXPECT_TRUE(callback_entered);
    EXPECT_EQ(nested_probe_rc, PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(nested_resize_rc, PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_EQ(simpler_finalize_run(&host_runner, active.storage), 0);
}

TEST_F(NativeAdmissionTest, HeapCapacityAndProbeSerializeWithUnregisterAndFinalize) {
    // Part 1: Deterministic proof that both set_heap_capacity and probe_heap_bytes
    // acquire callable_registration_mutex() before mutating/inspecting runner state,
    // serializing with unregister_callable and finalize_device (synchronized via
    // KernelContextOps::get_current_context right before the lock, with no wall-clock sleep).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        runner.mark_program_initialized();
        runner.use_other_entry();

        int ctx_tag = 0;
        struct PreLockObs {
            int current_device{0};
            void *current_context{nullptr};
            int next_stream{1};
            std::mutex mu;
            std::condition_variable cv;
            int context_checks{0};
        } obs;
        obs.current_context = &ctx_tag;

        KernelContextOps ops{};
        ops.context = &obs;
        ops.get_current_device = [](void *ctx, int *out) noexcept {
            *out = static_cast<PreLockObs *>(ctx)->current_device;
            return 0;
        };
        ops.get_current_context = [](void *ctx, void **out) noexcept {
            auto *s = static_cast<PreLockObs *>(ctx);
            *out = s->current_context;
            {
                std::lock_guard<std::mutex> lk(s->mu);
                ++s->context_checks;
            }
            s->cv.notify_all();
            return 0;
        };
        ops.create_hidden_stream = [](void *ctx, void **out) noexcept {
            auto *s = static_cast<PreLockObs *>(ctx);
            *out = reinterpret_cast<void *>(static_cast<uintptr_t>(0x3000 + (s->next_stream++)));
            return 0;
        };
        ops.destroy_hidden_stream = [](void *, void *) noexcept {
            return 0;
        };
        ops.create_event = [](void *ctx, void **out) noexcept {
            auto *s = static_cast<PreLockObs *>(ctx);
            *out = reinterpret_cast<void *>(static_cast<uintptr_t>(0x4000 + (s->next_stream++)));
            return 0;
        };
        ops.destroy_event = [](void *, void *) noexcept {
            return 0;
        };
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
        ASSERT_EQ(runner.kernel_execution_state().initialize(0, ops), 0);
        ASSERT_EQ(runner.kernel_execution_state().mark_ready_enqueued(), 0);

        ChipStorageTaskArgs probe_args;
        const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
        probe_args.add_tensor(
            make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
        );

        {
            std::atomic<bool> resize_done{false};
            std::atomic<int> resize_rc{-1};
            int baseline_checks = 0;
            {
                std::lock_guard<std::mutex> lk(obs.mu);
                baseline_checks = obs.context_checks;
            }
            std::unique_lock<std::mutex> reg_lk(runner.callable_registration_mutex());
            std::thread t_resize([&] {
                resize_rc.store(runner.set_heap_capacity(8 * kUnit), std::memory_order_release);
                resize_done.store(true, std::memory_order_release);
            });
            auto cleanup_resize = RAIIScopeGuard([&] {
                if (reg_lk.owns_lock()) reg_lk.unlock();
                if (t_resize.joinable()) t_resize.join();
            });
            {
                std::unique_lock<std::mutex> lk(obs.mu);
                obs.cv.wait(lk, [&] {
                    return obs.context_checks > baseline_checks;
                });
            }
            EXPECT_FALSE(resize_done.load(std::memory_order_acquire));
            reg_lk.unlock();
            t_resize.join();
            EXPECT_EQ(resize_rc.load(std::memory_order_acquire), 0);
        }

        {
            std::atomic<bool> probe_done{false};
            std::atomic<int> probe_rc{-1};
            SimplerHeapProbeReport report{};
            int baseline_checks = 0;
            {
                std::lock_guard<std::mutex> lk(obs.mu);
                baseline_checks = obs.context_checks;
            }
            std::unique_lock<std::mutex> reg_lk(runner.callable_registration_mutex());
            std::thread t_probe([&] {
                probe_rc.store(runner.probe_heap_bytes(1, &probe_args, &report), std::memory_order_release);
                probe_done.store(true, std::memory_order_release);
            });
            auto cleanup_probe = RAIIScopeGuard([&] {
                if (reg_lk.owns_lock()) reg_lk.unlock();
                if (t_probe.joinable()) t_probe.join();
            });
            {
                std::unique_lock<std::mutex> lk(obs.mu);
                obs.cv.wait(lk, [&] {
                    return obs.context_checks > baseline_checks;
                });
            }
            EXPECT_FALSE(probe_done.load(std::memory_order_acquire));
            reg_lk.unlock();
            t_probe.join();
            EXPECT_EQ(probe_rc.load(std::memory_order_acquire), 0);
            EXPECT_EQ(report.configured_heap_bytes, 8 * kUnit);
        }
    }

    // Part 2: Deterministic mid-probe barrier proving that while probe_active_ is held
    // (after probe_heap_bytes releases callable_registration_mu_), set_heap_capacity,
    // a concurrent probe_heap_bytes, simpler_unregister_callable, and guarded finalize
    // all observe native_runs_outstanding() == true and refuse mutation cleanly.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        runner.mark_program_initialized();
        runner.use_other_entry();

        ChipStorageTaskArgs probe_args;
        const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
        probe_args.add_tensor(
            make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
        );

        std::promise<void> entered_probe;
        auto entered_future = entered_probe.get_future();
        std::promise<void> release_probe;
        auto release_future = release_probe.get_future().share();
        bool released = false;
        callback_hook = [&] {
            entered_probe.set_value();
            release_future.wait();
        };

        std::atomic<int> probe_rc{-1};
        SimplerHeapProbeReport active_report{};
        std::thread probe_thread([&] {
            probe_rc.store(
                simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &active_report, sizeof(SimplerHeapProbeReport)),
                std::memory_order_release
            );
        });
        auto join_probe = RAIIScopeGuard([&] {
            if (!released) {
                released = true;
                release_probe.set_value();
            }
            if (probe_thread.joinable()) probe_thread.join();
            callback_hook = {};
        });

        ASSERT_EQ(entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(runner.probe_active());
        EXPECT_TRUE(runner.native_runs_outstanding());
        EXPECT_EQ(simpler_set_heap_capacity_ctx(&runner, 12 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);
        SimplerHeapProbeReport concurrent_report{};
        EXPECT_EQ(
            simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &concurrent_report, sizeof(SimplerHeapProbeReport)),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(simpler_unregister_callable(&runner, 1), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(runner.unregister_callable(1), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(runner.finalize(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_TRUE(runner.program_initialized());

        released = true;
        release_probe.set_value();
        probe_thread.join();
        callback_hook = {};
        EXPECT_EQ(probe_rc.load(std::memory_order_acquire), 0);
        EXPECT_FALSE(runner.probe_active());
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_TRUE(runner.program_initialized());
        EXPECT_EQ(simpler_set_heap_capacity_ctx(&runner, 12 * kUnit), 0);
        SimplerHeapProbeReport post_report{};
        EXPECT_EQ(
            simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &post_report, sizeof(SimplerHeapProbeReport)), 0
        );
        EXPECT_EQ(post_report.configured_heap_bytes, 12 * kUnit);
        EXPECT_EQ(simpler_unregister_callable(&runner, 999), 0);
        EXPECT_EQ(finalize_device(&runner), 0);
    }

    // Part 2b: Even when a Program-mode context becomes unusable while a probe is
    // executing, finalize_device and runner.finalize must refuse teardown instead of
    // taking the terminal-reset abandon path and unloading callables under the probe.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        runner.mark_program_initialized();
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        runner.use_other_entry();

        ChipStorageTaskArgs probe_args;
        const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
        probe_args.add_tensor(
            make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
        );

        std::promise<void> entered_probe;
        auto entered_future = entered_probe.get_future();
        std::promise<void> release_probe;
        auto release_future = release_probe.get_future().share();
        bool released = false;
        callback_hook = [&] {
            entered_probe.set_value();
            release_future.wait();
        };

        std::atomic<int> probe_rc{-1};
        SimplerHeapProbeReport active_report{};
        std::thread probe_thread([&] {
            probe_rc.store(
                simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &active_report, sizeof(SimplerHeapProbeReport)),
                std::memory_order_release
            );
        });
        auto join_probe = RAIIScopeGuard([&] {
            if (!released) {
                released = true;
                release_probe.set_value();
            }
            if (probe_thread.joinable()) probe_thread.join();
            callback_hook = {};
        });

        ASSERT_EQ(entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        runner.mark_device_unusable(-507018);
        ASSERT_FALSE(runner.can_accept_run());
        EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(runner.finalize(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_TRUE(runner.probe_active());
        EXPECT_TRUE(runner.program_initialized());

        released = true;
        release_probe.set_value();
        probe_thread.join();
        callback_hook = {};
        EXPECT_EQ(probe_rc.load(std::memory_order_acquire), 0);
        EXPECT_FALSE(runner.probe_active());
        EXPECT_EQ(finalize_device(&runner), 0);
    }

    // Part 3: Concurrent stress between set_heap_capacity / probe_heap_bytes and the
    // real C API unregister / finalize_device entry points.
    for (int iter = 0; iter < 16; ++iter) {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        runner.mark_program_initialized();
        runner.use_other_entry();

        ChipStorageTaskArgs probe_args;
        const uint32_t shape[] = {static_cast<uint32_t>(4 * kUnit)};
        probe_args.add_tensor(
            make_tensor_external(nullptr, shape, 1, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE)
        );

        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::atomic<bool> unexpected_rc{false};

        std::thread worker([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int step = 0; step < 32 && !stop.load(std::memory_order_acquire); ++step) {
                const int rc_set =
                    simpler_set_heap_capacity_ctx(&runner, static_cast<uint64_t>((8 + (step % 4)) * kUnit));
                if (rc_set != 0 && rc_set != PTO_RUNTIME_ERR_INVALID_STATE) {
                    unexpected_rc.store(true, std::memory_order_release);
                }
                SimplerHeapProbeReport rep{};
                const int rc_probe =
                    simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &rep, sizeof(SimplerHeapProbeReport));
                if (rc_probe != 0 && rc_probe != PTO_RUNTIME_ERR_INVALID_STATE &&
                    rc_probe != PTO_RUNTIME_ERR_INVALID_ARGUMENT) {
                    unexpected_rc.store(true, std::memory_order_release);
                }
            }
        });

        auto join_worker = RAIIScopeGuard([&] {
            stop.store(true, std::memory_order_release);
            if (worker.joinable()) worker.join();
        });

        go.store(true, std::memory_order_release);
        std::this_thread::yield();
        const int unreg_rc = simpler_unregister_callable(&runner, 999);
        EXPECT_TRUE(unreg_rc == 0 || unreg_rc == PTO_RUNTIME_ERR_INTERNAL);

        // Retry finalize_device directly until no probe is active.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (;;) {
            const int fin_rc = finalize_device(&runner);
            if (fin_rc == 0) break;
            ASSERT_EQ(fin_rc, PTO_RUNTIME_ERR_INVALID_STATE);
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::yield();
        }
        stop.store(true, std::memory_order_release);
        worker.join();

        EXPECT_FALSE(unexpected_rc.load(std::memory_order_acquire));
        SimplerHeapProbeReport post{};
        EXPECT_EQ(simpler_set_heap_capacity_ctx(&runner, 8 * kUnit), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(
            simpler_probe_heap_bytes_ctx(&runner, 1, &probe_args, &post, sizeof(SimplerHeapProbeReport)),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
    }
}

TEST_F(NativeAdmissionTest, OversizeGraphFailsBeforeHeapAllocationAndNextPrepareRecovers) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    runner.use_other_entry();
    // The alternate graph allocates an output matching its input size.
    Attempt oversized(runner, 0, 10, 2 * test_heap_capacity());
    EXPECT_EQ(oversized.prepare(), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(runner.pooled_heap_base(), nullptr);
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_TRUE(oversized.consume_release());
    Attempt valid(runner, 0, 11);
    ASSERT_EQ(valid.prepare(), 0);
    EXPECT_NE(prepared_heap_base(valid), nullptr);
    EXPECT_EQ(simpler_finalize_run(&runner, valid.storage), 0);
}

TEST_F(NativeAdmissionTest, ManualSharedHeapQuotaRefusalReportsResourceUnavailable) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(64 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        EXPECT_EQ(
            runner.setup_static_arena(0, {0, 0, 0}, true, 128 * kUnit, 0, kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_EQ(runner.heap_allocations(), 0u);
    EXPECT_EQ(runner.charged(), 0u);
    runner.rollback_run_plan(0);
}

TEST_F(NativeAdmissionTest, FixedHeapCapacityChangePreservesLivePeer) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *old = runner.pooled_heap_base();
    std::memset(old, 0x5a, 64 * kUnit);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
    const auto charged = runner.charged();
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    EXPECT_EQ(runner.pooled_heap_base(), old);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_EQ(runner.charged(), charged);
    const std::vector<unsigned char> expected(64 * kUnit, 0x5a);
    EXPECT_EQ(std::memcmp(old, expected.data(), expected.size()), 0);
    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.retire(0);
}

TEST_F(NativeAdmissionTest, IdleSharedHeapCannotBeResizedOnAnotherSlot) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);
    ASSERT_GT(runner.charged(), 64 * kUnit);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_LE(runner.charged(), 160 * kUnit);
    runner.rollback_run_plan(1);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, IdleFixedHeapSurvivesTemporaryAllocationPressure) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *base = runner.pooled_heap_base();
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        void *temporary = nullptr;
        size_t capacity = 0;
        EXPECT_NE(runner.acquire_retained_temp(1, 128 * kUnit, &temporary, &capacity), 0);
    }
    EXPECT_EQ(runner.pooled_heap_base(), base);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, FixedCapacityPersistsAfterLastPeerRetires) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *old = runner.pooled_heap_base();
    std::memset(old, 0x5a, 64 * kUnit);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_NE(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
    }
    EXPECT_EQ(runner.pooled_heap_base(), old);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    const std::vector<unsigned char> expected(64 * kUnit, 0x5a);
    EXPECT_EQ(std::memcmp(old, expected.data(), expected.size()), 0);
    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.retire(0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(1);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, FailedPrepareReturnsHeapLeaseBesideLivePeer) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    Attempt peer(runner, 0, 10);
    ASSERT_EQ(peer.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, peer.storage), 0);
    ASSERT_EQ(runner.heap_leases(), 1u);
    runner.fail_preparation = true;
    for (uint64_t epoch : {20u, 21u}) {
        Attempt failed(runner, 1, epoch);
        EXPECT_EQ(failed.prepare(), -4311);
        EXPECT_TRUE(failed.consume_release());
        EXPECT_EQ(runner.heap_leases(), 1u);
    }
    ASSERT_EQ(simpler_finalize_run(&runner, peer.storage), 0);
    EXPECT_EQ(runner.heap_leases(), 0u);
    ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, test_heap_capacity(), 0, 4096), 0);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(1);
    EXPECT_EQ(runner.heap_leases(), 0u);
}

TEST_F(NativeAdmissionTest, LateAbortCannotReleaseANewUnpublishedHeapLease) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    Attempt peer(runner, 0, 10);
    ASSERT_EQ(peer.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, peer.storage), 0);
    const void *peer_heap = prepared_heap_base(peer);
    ASSERT_NE(peer_heap, nullptr);
    ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, test_heap_capacity(), 0, 4096), 0);
    ASSERT_EQ(runner.pooled_heap_base(), peer_heap);
    EXPECT_EQ(prepared_heap_base(peer), peer_heap);
    DeviceRunnerBase::NativeRunReservationRow reservation;
    ASSERT_EQ(runner.snapshot_native_run_reservations(&reservation, 1), 1u);
    EXPECT_EQ(reservation.owner, peer.storage);
    EXPECT_EQ(reservation.prepared_heap_base, peer_heap);
    runner.enable_automatic_admission();
    ASSERT_EQ(runner.plan(1).phase, AutoAdmissionState::Phase::None);
    const NativeRunDescriptor previous{};
    ASSERT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &previous), 0);
    EXPECT_EQ(runner.heap_leases(), 2u);
    runner.release_heap_lease(1);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(prepared_heap_base(peer), peer_heap);
    ASSERT_EQ(simpler_finalize_run(&runner, peer.storage), 0);
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_EQ(runner.snapshot_native_run_reservations(&reservation, 1), 0u);
}

TEST_F(NativeAdmissionTest, ReplacingSlotHeapLeaseKeepsFixedAllocation) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 4096, 0, 4096), 0);
    ASSERT_EQ(runner.heap_leases(), 1u);
    ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 4096, 0, 4096), 0);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(0);
    EXPECT_EQ(runner.heap_leases(), 0u);
}

TEST_F(NativeAdmissionTest, CallbackRejectsAnotherContextBeforeChangingItsRunState) {
    Runner outer_runner;
    Runner inner_runner;
    inner_runner.use_other_entry();
    Attempt outer(outer_runner, 1, 20);
    Attempt inner(inner_runner, 2, 30);
    volatile int32_t accepted = 73;
    inner.descriptor.accepted_state = &accepted;
    inner.descriptor.accepted_value = 1;
    const std::vector<uint8_t> untouched(get_runtime_size(), 0);
    bool entered = false;
    callback_hook = [&] {
        entered = true;
        const auto allocations = control().allocations;
        EXPECT_EQ(inner.prepare(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(simpler_prepare_run(nullptr, nullptr, 0, nullptr, nullptr, nullptr), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(std::memcmp(inner.storage, untouched.data(), untouched.size()), 0);
        EXPECT_EQ(accepted, 73);
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_EQ(inner_runner.reservations(), 0u);
        EXPECT_EQ(inner_runner.charged(), 0u);
        EXPECT_EQ(inner_runner.plan(2).wait_owner, nullptr);
        EXPECT_EQ(inner_runner.plan(2).phase, AutoAdmissionState::Phase::None);
        EXPECT_EQ(inner_runner.get_prepare_plan(2), nullptr);
        EXPECT_EQ(outer_runner.reservations(), 1u);
        EXPECT_NE(outer_runner.plan(1).run, nullptr);
        EXPECT_TRUE(outer_runner.holds(outer_runner.plan(1).run));
    };
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(entered);
    EXPECT_EQ(callbacks, 1);
    EXPECT_NE(outer_runner.pooled_heap(1), nullptr);
    EXPECT_TRUE(outer_runner.arena_referenced(outer.descriptor.arena_bank, 2));
    EXPECT_TRUE(outer_runner.holds(outer.workspace));
    EXPECT_EQ(outer_runner.workspace_live_consumers(), 1u);
    ASSERT_EQ(simpler_finalize_run(&outer_runner, outer.storage), 0);
    EXPECT_FALSE(outer_runner.holds(outer.workspace));
    // The same request remains usable after the outer prepare has returned.
    ASSERT_EQ(inner.prepare(), 0);
    EXPECT_EQ(callbacks, 2);
    EXPECT_TRUE(inner_runner.holds(inner.workspace));
    ASSERT_EQ(simpler_finalize_run(&inner_runner, inner.storage), 0);
    EXPECT_FALSE(inner_runner.holds(inner.workspace));
    EXPECT_EQ(accepted, 73);  // neither request launched
}

TEST_F(NativeAdmissionTest, CallbackRejectsSameContextBeforeConstructingAnotherRun) {
    Runner runner;
    Attempt outer(runner, 1, 20);
    Attempt inner(runner, 2, 30);
    const std::vector<uint8_t> untouched(get_runtime_size(), 0);
    bool entered = false;
    callback_hook = [&] {
        entered = true;
        EXPECT_EQ(
            simpler_run(&runner, inner.storage, 1, &inner.args, &inner.config, &inner.descriptor),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(std::memcmp(inner.storage, untouched.data(), untouched.size()), 0);
        EXPECT_EQ(runner.reservations(), 1u);
        EXPECT_EQ(runner.plan(2).phase, AutoAdmissionState::Phase::None);
        EXPECT_NE(runner.plan(1).run, nullptr);
    };
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(entered);
    EXPECT_EQ(callbacks, 1);
    EXPECT_TRUE(runner.arena_referenced(outer.descriptor.arena_bank, 2));
}

TEST_F(NativeAdmissionTest, CallbackExceptionUnwindsOuterOwnershipAndAllowsTheNextPrepare) {
    Runner outer_runner;
    Runner inner_runner;
    inner_runner.use_other_entry();
    Attempt outer(outer_runner, 1, 20);
    Attempt inner(inner_runner, 2, 30);
    callback_hook = [&] {
        EXPECT_EQ(inner.prepare(), PTO_RUNTIME_ERR_INVALID_STATE);
        throw std::runtime_error("host callback failed after nested prepare refusal");
    };
    EXPECT_EQ(outer.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(outer.consume_release());
    EXPECT_TRUE(outer.empty());
    EXPECT_TRUE(inner.empty());
    EXPECT_EQ(outer_runner.reservations(), 0u);
    EXPECT_EQ(inner_runner.reservations(), 0u);
    EXPECT_EQ(outer_runner.workspace_live_consumers(), 0u);
    EXPECT_FALSE(outer_runner.plan(1).holds_token);
    EXPECT_EQ(outer_runner.get_prepare_plan(1), nullptr);
    ASSERT_EQ(inner.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&inner_runner, inner.storage), 0);
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(outer_runner.holds(outer.workspace));
    EXPECT_EQ(outer_runner.workspace_live_consumers(), 1u);
}

TEST_F(NativeAdmissionTest, ReservedPrepareExcludesAWarmConsumerAcrossStagingPressure) {
    Runner runner;
    runner.use_inout_argument();
    Attempt warmup(runner, 2, 10);
    ASSERT_EQ(warmup.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, warmup.storage), 0);
    void *const idle_heap = runner.pooled_heap(2);
    void *const idle_image = runner.arena_region_backing(warmup.descriptor.arena_bank, 2);
    ASSERT_NE(idle_heap, nullptr);
    ASSERT_NE(idle_image, nullptr);
    // Keep the smaller slot-two block available to the competing warm prepare.
    Attempt outer(runner, 1, 20, 2 * kUnit);
    Attempt warm_consumer(runner, 2, 30);
    bool entered = false;
    const auto warm_staging = runner.retained_temp_addr(2);
    ASSERT_NE(warm_staging, 0u);
    callback_hook = [&] {
        entered = true;
        const auto allocations = control().allocations;
        const auto charged = runner.charged();
        auto contender = std::async(std::launch::async, [&] {
            return warm_consumer.prepare();
        });
        const int rc = contender.get();
        // A different thread passes the reentry guard; the unclaimed native
        // reservation must still exclude even a non-growing bank consumer.
        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_TRUE(warm_consumer.empty());
        EXPECT_EQ(control().allocations, allocations);
        EXPECT_EQ(runner.charged(), charged);
        EXPECT_EQ(runner.reservations(), 1u);
        EXPECT_EQ(runner.pooled_heap(2), idle_heap);
        EXPECT_EQ(runner.arena_region_backing(warmup.descriptor.arena_bank, 2), idle_image);
        if (rc == 0) EXPECT_EQ(simpler_finalize_run(&runner, warm_consumer.storage), 0);
        EXPECT_EQ(runner.retained_temp_addr(2), warm_staging);
    };
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(entered);
    EXPECT_EQ(runner.arena_region_backing(2, 0), nullptr);
    EXPECT_EQ(runner.arena_region_backing(outer.descriptor.arena_bank, 2), idle_image);
    EXPECT_EQ(runner.retained_temp_addr(2), warm_staging);
    EXPECT_TRUE(runner.arena_referenced(outer.descriptor.arena_bank, 2));
    ASSERT_EQ(simpler_finalize_run(&runner, outer.storage), 0);

    // Force a staging refusal to withdraw the rejected contender's
    // cached address. The next prepare on that slot must bind fresh storage.
    Attempt larger(runner, 3, 40, 4 * kUnit);
    control().fail_allocation = control().allocations + 1;
    ASSERT_EQ(larger.prepare(), 0);
    EXPECT_GT(control().allocations, control().fail_allocation);
    EXPECT_EQ(runner.retained_temp_addr(2), 0u);
    EXPECT_EQ(runner.pooled_heap(2), idle_heap);
    EXPECT_EQ(runner.arena_region_backing(larger.descriptor.arena_bank, 2), idle_image);
    ASSERT_EQ(simpler_finalize_run(&runner, larger.storage), 0);
    ASSERT_EQ(warm_consumer.prepare(), 0);
    EXPECT_NE(runner.retained_temp_addr(2), 0u);
    EXPECT_TRUE(runner.arena_referenced(warm_consumer.descriptor.arena_bank, 2));
    EXPECT_TRUE(runner.holds(warm_consumer.workspace));
}

TEST_F(NativeAdmissionTest, AnotherThreadCanPrepareADifferentContextWhileTheCallbackWaits) {
    Runner outer_runner;
    Runner other_runner;
    other_runner.use_other_entry();
    Attempt outer(outer_runner, 1, 20);
    bool entered = false;
    callback_hook = [&] {
        entered = true;
        auto other = std::async(std::launch::async, [&] {
            Attempt attempt(other_runner, 2, 30);
            const int rc = attempt.prepare();
            if (rc == 0) {
                EXPECT_TRUE(other_runner.holds(attempt.workspace));
                EXPECT_EQ(simpler_finalize_run(&other_runner, attempt.storage), 0);
            }
            return rc;
        });
        EXPECT_EQ(other.get(), 0);
        EXPECT_NE(outer_runner.plan(1).run, nullptr);
    };
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(entered);
    EXPECT_EQ(callbacks, 2);
    EXPECT_TRUE(outer_runner.arena_referenced(outer.descriptor.arena_bank, 2));
    EXPECT_EQ(other_runner.workspace_live_consumers(), 0u);
}

TEST_F(NativeAdmissionTest, RealHbgCallbackAndOwnedInputsSurviveNativeParkExactlyOnce) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    refuse_after_callback = true;
    Attempt candidate(runner, 1, 20);
    diagnostics(candidate);
    ASSERT_EQ(candidate.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    ASSERT_EQ(callbacks, 1);
    ASSERT_TRUE(candidate.empty());
    const auto records_before = runner.phases(1).total_records();
    const auto dropped_before = runner.phases(1).dropped_records();
    ASSERT_TRUE(runner.phases(1).finished());
    EXPECT_GT(records_before, 0u);
    EXPECT_FALSE(std::filesystem::exists(diagnostic_path + "/deps.json"));
    std::weak_ptr<void> saved = runner.get_prepare_plan(1);
    ASSERT_FALSE(saved.expired());
    const auto address = runner.retained_temp_addr(1);
    ASSERT_NE(address, 0u);
    const auto *owned = reinterpret_cast<const uint8_t *>(RetainedTempBump::align_up(address));
    const std::vector<uint8_t> original(owned, owned + candidate.bytes.size());
    EXPECT_EQ(original, candidate.bytes);
    std::fill(candidate.bytes.begin(), candidate.bytes.end(), 0x42);
    runner.retire(0);
    control().ceiling = std::numeric_limits<size_t>::max();
    auto resumed = std::async(std::launch::async, [&] {
        return candidate.prepare();
    });
    ASSERT_EQ(resumed.get(), 0);
    EXPECT_EQ(callbacks, 1);
    EXPECT_EQ(runner.retained_temp_addr(1), address);
    EXPECT_EQ(std::vector<uint8_t>(owned, owned + original.size()), original);
    EXPECT_TRUE(saved.expired());
    EXPECT_GE(runner.phases(1).total_records(), records_before);
    EXPECT_GE(runner.phases(1).dropped_records(), dropped_before);
    EXPECT_TRUE(runner.phases(1).finished());
    EXPECT_EQ(
        runner.phases(1).invocation_id(),
        static_cast<NativeRunContext<DeviceRunnerBase> *>(candidate.storage)->trace_inv
    );
    EXPECT_TRUE(std::filesystem::exists(diagnostic_path + "/deps.json"));
    ASSERT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
    EXPECT_TRUE(candidate.empty());
}

TEST_F(NativeAdmissionTest, UrmaAcquireRefusalsUseHostPrepareCodesAndReleaseCarrier) {
    struct Case {
        int backend_rc;
        bool overlap;
        int prepare_rc;
    };
    for (const auto &c : {
             Case{COMM_DOMAIN_ADMISSION_STOPPED, false, PTO_RUNTIME_ERR_INVALID_STATE},
             Case{COMM_DOMAIN_ADMISSION_STOPPED, true, PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE},
             Case{COMM_DOMAIN_URMA_CONFIG_INVALID, false, PTO_RUNTIME_ERR_INTERNAL},
         }) {
        SCOPED_TRACE(c.prepare_rc);
        Runner runner;
        UrmaAcquireProbe probe{c.backend_rc};
        runner.urma_comm_context()->handle.store(&probe);
        Attempt predecessor(runner, 0, 20);
        if (c.overlap) {
            ASSERT_EQ(predecessor.prepare(), 0);
            ASSERT_EQ(simpler_launch_run(&runner, predecessor.storage), 0);
            ASSERT_TRUE(runner.native_run_active());
        }

        Attempt refused(runner, 1, 21);
        refused.args.tensor(0).address_space = AddressSpace::DEVICE;
        refused.args.tensor(0).transfer = TensorTransfer::NONE;
        refused.args.add_scalar(uint64_t{0x10000});
        EXPECT_EQ(refused.prepare(), c.prepare_rc);
        EXPECT_EQ(probe.calls, 1);
        EXPECT_TRUE(refused.consume_release());

        if (c.overlap) {
            EXPECT_EQ(simpler_wait_run(&runner, predecessor.storage), 0);
            EXPECT_EQ(simpler_finalize_run(&runner, predecessor.storage), 0);
        }
    }
}

TEST_F(NativeAdmissionTest, UrmaReportPreparationReclaimsIdlePinnedTransferStorage) {
    if (std::strcmp(get_platform(), "a5sim") != 0) GTEST_SKIP() << "A5 URMA drain report";
    UrmaDrainReport report{};
    UrmaAcquireProbe probe{0};
    probe.bound_context = 0x10000;
    probe.report_address = reinterpret_cast<uint64_t>(&report);
    Runner runner;
    runner.urma_comm_context()->handle.store(&probe);
    Attempt warm(runner, 0, 20);
    warm.args.add_scalar(probe.bound_context);
    ASSERT_EQ(warm.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, warm.storage), 0);

    // Retain an idle output-sized slice that leaves too little pinned memory for the report.
    constexpr size_t budget = 100 * kUnit;
    auto &transport = control();
    transport.pinned_available = budget;
    void *idle = nullptr;
    ASSERT_EQ(runner.acquire_host_transfer_staging(0, 99 * kUnit, kUnit, &idle), 0);
    runner.release_host_transfer_staging(0);
    ASSERT_LT(transport.pinned_available, sizeof(report));

    Attempt run(runner, 0, 21);
    run.args.add_scalar(probe.bound_context);
    ASSERT_EQ(run.prepare(), 0);
    const auto &state = *static_cast<const NativeRunContext<DeviceRunnerBase> *>(run.storage);
    EXPECT_EQ(probe.accepted, 2);
    // Optional scheduler staging can also hit the limit before the report.
    const auto &refusals = transport.pinned_refusals;
    EXPECT_EQ(std::count(refusals.begin(), refusals.end(), sizeof(report)), 1);
    EXPECT_EQ(state.prepared_execution->urma_report_source, probe.report_address);
    ASSERT_NE(state.prepared_execution->urma_report_target, nullptr);
    EXPECT_EQ(state.prepared_execution->urma_report_target, state.host_api.urma.host_report.get());
    EXPECT_EQ(transport.pinned_available, budget - sizeof(report));
    ASSERT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_EQ(transport.pinned_available, budget);
}

TEST_F(NativeAdmissionTest, LiveOrdinaryRunStillQueriesTheChipBoundary) {
    Runner runner;
    Attempt run(runner, 0, 20);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    auto &prepared = *state.active_execution->prepared;
    ASSERT_TRUE(state.host_api.urma.domains.empty());
    prepared.resources_owned = true;
    prepared.physical_complete = true;
    EXPECT_EQ(simpler_query_run_completion(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
}

namespace {

struct UrmaReportFixture {
    std::shared_ptr<UrmaDrainReport> report = std::make_shared<UrmaDrainReport>();
    std::weak_ptr<void> owner;
    std::weak_ptr<void> queue;

    void install(Attempt &run) {
        auto &lease = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->host_api.urma;
        auto domain = std::make_shared<int>(1);
        auto claim = std::make_shared<int>(2);
        owner = domain;
        queue = claim;
        lease.domains.push_back({{}, std::move(domain), std::move(claim)});
        lease.domains.front().report_address = reinterpret_cast<uint64_t>(report.get());
        report->published = 1;
        report->state = UrmaDrainState::READY;
        lease.host_report = report;
    }
};

class ReportRunner final : public Runner {
public:
    bool chip_stopped{false};
    bool poll_error{false};
    int stream_error{0};
    int fail_bind_on_call{0};
    int bind_error{0};
    int bind_calls{0};
    int drain_calls{0};

    int initialize_kernel() {
        static int binary;
        aicore_bin_handle_ = &binary;
        control().loader_start_rc = 0;
        int rc = latch_test_kernel();
        if (rc == 0) rc = kernel_execution_state().initialize(0, make_onboard_kernel_context_ops());
        return rc == 0 ? kernel_execution_state().mark_ready_enqueued() : rc;
    }

    int bind_current_thread(int device_id) override {
        ++bind_calls;
        if (fail_bind_on_call > 0 && bind_calls == fail_bind_on_call) return bind_error;
        return Runner::bind_current_thread(device_id);
    }

    int poll_execution(const ActiveExecution &) override {
        if (poll_error) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        return chip_stopped ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    }

    DrainOutcome drain_execution(ActiveExecution &active) override {
        ++drain_calls;
        const auto outcome = Runner::drain_execution(active);
        if (!outcome.physical_complete) return outcome;
        active.prepared->physical_complete = true;
        return DrainOutcome::device_error(stream_error, true);
    }

    int complete_prepared_stop(PreparedExecution &prepared) {
        const int rc = discharge_boundary_waits(prepared, true);
        if (rc == 0) prepared.physical_complete = true;
        return rc;
    }
};

}  // namespace

TEST_F(NativeAdmissionTest, UrmaReportRetiresQueuesOnlyAfterPhysicalProof) {
    ReportRunner runner;
    Attempt run(runner, 0, 20);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    const auto reads = control().d2h_calls;
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    auto &prepared = *carrier.active_execution->prepared;

    EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    runner.chip_stopped = true;
    prepared.resources_owned = true;
    EXPECT_EQ(simpler_query_run_completion(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    prepared.resources_owned = false;
    EXPECT_FALSE(receipt.queue.expired());
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), 0);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_FALSE(receipt.owner.expired());
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.empty());
    EXPECT_TRUE(receipt.owner.expired());
}

TEST_F(NativeAdmissionTest, InvalidUrmaProofKeepsTheRunAndFirstError) {
    struct Case {
        UrmaDrainState state;
        uint64_t published;
        int error;
    };
    for (const auto scenario : {
             Case{UrmaDrainState::READY, 0, 0},
             Case{UrmaDrainState::READY, 2, 0},
             Case{UrmaDrainState::UNPROVEN, 1, 0},
             Case{UrmaDrainState::FAILED, 1, -4371},
             Case{UrmaDrainState::CORES_NOT_RETIRED, 1, 0},
         }) {
        SCOPED_TRACE(static_cast<unsigned>(scenario.state));
        // The absence of proof deliberately makes normal destruction illegal.
        EXPECT_EXIT(
            {
                ReportRunner runner;
                Attempt run(runner, 0, 24);
                if (run.prepare() != 0 || simpler_launch_run(&runner, run.storage) != 0) std::_Exit(2);
                UrmaReportFixture receipt;
                receipt.install(run);
                receipt.report->state = scenario.state;
                receipt.report->published = scenario.published;
                runner.chip_stopped = true;
                runner.stream_error = scenario.error;
                const auto reads = control().d2h_calls;
                EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_ERROR);
                EXPECT_EQ(control().d2h_calls, reads);

                const int expected = scenario.error == 0 ? SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED : scenario.error;
                EXPECT_EQ(simpler_wait_run(&runner, run.storage), expected);
                EXPECT_EQ(simpler_finalize_run(&runner, run.storage), expected);
                uint64_t retained_magic = 0;
                std::memcpy(&retained_magic, run.storage, sizeof(retained_magic));
                EXPECT_EQ(retained_magic, kNativeRunContextRetainedMagic);
                EXPECT_FALSE(run.empty());
                EXPECT_FALSE(receipt.queue.expired());
                EXPECT_FALSE(receipt.owner.expired());

                receipt.report->state = UrmaDrainState::READY;
                receipt.report->published = 1;
                EXPECT_EQ(simpler_finalize_run(&runner, run.storage), expected);
                EXPECT_FALSE(receipt.queue.expired());
                std::_Exit(::testing::Test::HasFailure() ? 3 : 0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, SimplerRunDoesNotWaitAgainWithoutAChipStopProof) {
    Runner runner;
    Attempt run(runner, 0, 124);
    runner.drain_result = DrainOutcome::device_error(SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE, false);
    EXPECT_EQ(
        simpler_run(&runner, run.storage, 1, &run.args, &run.config, &run.descriptor),
        SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE
    );
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_FALSE(run.empty());
    runner.drain_result = DrainOutcome::device_complete(0);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, FinalizingPreparedUrmaRunReturnsItsQueueClaim) {
    Runner runner;
    Attempt run(runner, 0, 30);
    ASSERT_EQ(run.prepare(), 0);
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    ASSERT_FALSE(carrier.launch_not_started_proven);
    auto owner = std::make_shared<int>(1);
    auto claim = std::make_shared<int>(2);
    const std::weak_ptr<void> held = owner;
    const std::weak_ptr<void> queue_held = claim;
    carrier.host_api.urma.domains.push_back({{}, std::move(owner), std::move(claim)});
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(held.expired());
    EXPECT_TRUE(queue_held.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, SimplerWaitRunIsIdempotentWhenLaunchNotStartedWithUrmaDomains) {
    Runner runner;
    Attempt run(runner, 0, 30);
    ASSERT_EQ(run.prepare(), 0);
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    carrier.phase.store(NativeRunPhase::Running, std::memory_order_release);
    carrier.launch_not_started_proven = true;
    carrier.completion_rc = 0;
    auto owner = std::make_shared<int>(1);
    carrier.host_api.urma.domains.push_back({{}, owner, owner});
    ASSERT_TRUE(carrier.host_api.urma.needs_drain());

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), 0);
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.consume_release());
    EXPECT_FALSE(run.consume_release());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, PollRejectsUnownedUnprovenRunWithoutReleasingQueueClaim) {
    ReportRunner runner;
    Attempt run(runner, 0, 31);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    runner.poll_error = true;

    EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_FALSE(receipt.queue.expired());
    EXPECT_FALSE(carrier.host_api.urma.verification_failed());
    EXPECT_FALSE(run.empty());

    runner.poll_error = false;
    runner.chip_stopped = true;
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), 0);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, WaitRecoversUrmaReportViaSyncFallbackWhenAicpuStreamAbortedCopy) {
    ReportRunner runner;
    Attempt run(runner, 0, 32);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    UrmaDrainReport device_report{};
    device_report.published = 1;
    device_report.state = UrmaDrainState::READY;
    *receipt.report = UrmaDrainReport{};
    auto &lease = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->host_api.urma;
    lease.domains.front().report_address = reinterpret_cast<uint64_t>(&device_report);
    runner.stream_error = -4381;
    const auto reads = control().d2h_calls;

    runner.chip_stopped = true;
    EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_FALSE(receipt.queue.expired());
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(control().d2h_calls, reads + 1u);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, WaitAndFinalizeBindRefusalsKeepUrmaRunRetryable) {
    ReportRunner runner;
    Attempt run(runner, 0, 34);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    UrmaDrainReport device_report{};
    device_report.published = 1;
    device_report.state = UrmaDrainState::READY;
    *receipt.report = UrmaDrainReport{};
    auto &lease = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->host_api.urma;
    lease.domains.front().report_address = reinterpret_cast<uint64_t>(&device_report);
    runner.stream_error = -4381;
    runner.chip_stopped = true;
    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
    EXPECT_EQ(runner.bind_calls, binds + 1);
    EXPECT_EQ(runner.drain_calls, 0);
    ASSERT_FALSE(run.empty());
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_FALSE(receipt.queue.expired());

    runner.fail_bind_on_call = binds + 2;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), runner.bind_error);
    EXPECT_EQ(runner.bind_calls, binds + 2);
    EXPECT_EQ(runner.drain_calls, 0);
    ASSERT_FALSE(run.empty());
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_FALSE(receipt.queue.expired());
    EXPECT_FALSE(receipt.owner.expired());
    uint64_t magic = 0;
    std::memcpy(&magic, run.storage, sizeof(magic));
    EXPECT_EQ(magic, kNativeRunContextMagic);

    runner.fail_bind_on_call = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.bind_calls, binds + 3);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, CachedWaitSkipsContextBindWithoutUrma) {
    ReportRunner runner;
    Attempt run(runner, 0, 35);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    runner.stream_error = -4381;
    runner.chip_stopped = true;

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.bind_calls, binds);

    runner.fail_bind_on_call = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, CachedWaitSkipsContextBindAfterUrmaReady) {
    ReportRunner runner;
    Attempt run(runner, 0, 36);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    runner.stream_error = -4381;
    runner.chip_stopped = true;

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_TRUE(receipt.queue.expired());
    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.bind_calls, binds);

    runner.fail_bind_on_call = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, CachedWaitSkipsContextBindAfterUrmaVerificationFailure) {
    for (const int stream_error : {-4371, 0}) {
        SCOPED_TRACE(stream_error);
        EXPECT_EXIT(
            {
                ReportRunner runner;
                Attempt run(runner, 0, 37);
                if (run.prepare() != 0 || simpler_launch_run(&runner, run.storage) != 0) std::_Exit(2);
                UrmaReportFixture receipt;
                receipt.install(run);
                receipt.report->state = UrmaDrainState::FAILED;
                runner.stream_error = stream_error;
                runner.chip_stopped = true;
                auto &lease = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->host_api.urma;

                const int expected = stream_error == 0 ? SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED : stream_error;
                EXPECT_EQ(simpler_wait_run(&runner, run.storage), expected);
                EXPECT_TRUE(lease.verification_failed());
                const int binds = runner.bind_calls;
                runner.fail_bind_on_call = binds + 1;
                runner.bind_error = 107002;
                EXPECT_EQ(simpler_wait_run(&runner, run.storage), expected);
                EXPECT_EQ(runner.bind_calls, binds);
                EXPECT_FALSE(receipt.queue.expired());
                EXPECT_FALSE(receipt.owner.expired());
                std::_Exit(::testing::Test::HasFailure() ? 3 : 0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST_F(NativeAdmissionTest, FirstWaitBindRefusalRemainsRetryable) {
    ReportRunner runner;
    Attempt run(runner, 0, 38);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    runner.stream_error = -4381;
    runner.chip_stopped = true;
    auto &lease = static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage)->host_api.urma;
    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
    EXPECT_EQ(runner.bind_calls, binds + 1);
    EXPECT_EQ(runner.drain_calls, 0);
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_FALSE(receipt.queue.expired());

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, RepeatWaitWithUnprovenUrmaBindsAndRecovers) {
    ReportRunner runner;
    Attempt run(runner, 0, 39);
    ASSERT_EQ(run.prepare(), 0);
    ASSERT_EQ(simpler_launch_run(&runner, run.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    UrmaDrainReport device_report{};
    device_report.published = 1;
    device_report.state = UrmaDrainState::READY;
    *receipt.report = UrmaDrainReport{};
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    auto &lease = carrier.host_api.urma;
    lease.domains.front().report_address = reinterpret_cast<uint64_t>(&device_report);

    const auto reads = control().d2h_calls;
    runner.drain_result = DrainOutcome::device_error(-4381, false);
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_TRUE(carrier.result_observed);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_TRUE(lease.needs_drain());
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_FALSE(receipt.queue.expired());

    ASSERT_EQ(runner.complete_prepared_stop(*carrier.active_execution->prepared), 0);
    const int binds = runner.bind_calls;
    runner.fail_bind_on_call = binds + 1;
    runner.bind_error = 107002;
    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.bind_calls, binds + 1);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(control().d2h_calls, reads);
    EXPECT_FALSE(lease.verification_failed());
    EXPECT_FALSE(receipt.queue.expired());

    EXPECT_EQ(simpler_wait_run(&runner, run.storage), -4381);
    EXPECT_EQ(runner.drain_calls, 1);
    EXPECT_EQ(control().d2h_calls, reads + 1u);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4381);
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, RealHbgCallbackSurvivesNativeParkAndAicpuSubmissionFailureExactlyOnce) {
    auto owned_runner = make_fenced_completion_runner(-88);
    Runner &runner = *owned_runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    refuse_after_callback = true;
    Attempt candidate(runner, 1, 20);
    diagnostics(candidate);
    ASSERT_EQ(candidate.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(callbacks, 1);
    EXPECT_TRUE(candidate.empty());
    ASSERT_NE(runner.get_prepare_plan(1), nullptr);
    std::weak_ptr<void> saved = runner.get_prepare_plan(1);
    const auto staging_address = runner.retained_temp_addr(1);
    EXPECT_TRUE(runner.plan(1).plan_stamped);
    EXPECT_EQ(runner.reservations(), 0u);
    runner.retire(0);
    control().ceiling = std::numeric_limits<size_t>::max();
    ASSERT_EQ(candidate.prepare(), 0);
    EXPECT_EQ(simpler_launch_run(&runner, candidate.storage), -88);
    EXPECT_EQ(simpler_finalize_run(&runner, candidate.storage), -88);
    EXPECT_TRUE(std::filesystem::exists(diagnostic_path + "/deps.json"));
    simpler::dfx::host_graph::HostGraphExport graph;
    EXPECT_EQ(dep_gen_host_graph_take(&graph), static_cast<int>(simpler::dfx::host_graph::TakeOutcome::NotCaptured));
    EXPECT_EQ(callbacks, 1);
    EXPECT_EQ(runner.retained_temp_addr(1), staging_address);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(runner.get_prepare_plan(1), nullptr);
    EXPECT_TRUE(saved.expired());
    EXPECT_FALSE(runner.plan(1).holds_token);
    EXPECT_EQ(runner.reservations(), 0u);
}

TEST_F(NativeAdmissionTest, ParkedProgramInputIsCopiedOnceBeforeResumeOrCancel) {
    for (bool cancel : {true, false}) {
        SCOPED_TRACE(cancel);
        auto owner = make_fenced_completion_runner(0);
        Runner &runner = *owner;
        ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
        launched(runner, 0);
        refuse_after_callback = true;
        const int previous_callbacks = callbacks;
        control().uploads.clear();
        Attempt candidate(runner, 1, 20);
        std::shared_ptr<void> snapshot;
        ASSERT_EQ(simpler_allocate_program_input(&runner, candidate.bytes.size(), 64, &snapshot), 0);
        std::memset(snapshot.get(), 7, candidate.bytes.size());
        const void *inputs[] = {snapshot.get()};
        candidate.descriptor.program_inputs = inputs;
        NativeRunDescriptor parked{};
        ASSERT_EQ(candidate.prepare(&parked), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        ASSERT_EQ(callbacks, previous_callbacks + 1);
        ASSERT_TRUE(runner.plan(1).plan_stamped);
        const auto snapshot_copies = [&] {
            return std::count_if(control().uploads.begin(), control().uploads.end(), [&](const auto &copy) {
                return copy.second == snapshot.get();
            });
        };
        EXPECT_EQ(snapshot_copies(), 1);
        runner.retire(0);
        control().ceiling = std::numeric_limits<size_t>::max();
        std::fill(candidate.bytes.begin(), candidate.bytes.end(), 9);
        if (cancel) {
            ASSERT_EQ(simpler_abort_run_plan_ctx(&runner, 1, &parked), 0);
            candidate.descriptor.program_inputs = nullptr;
            refuse_after_callback = false;
        }
        ASSERT_EQ(candidate.prepare(), 0);
        EXPECT_EQ(callbacks, previous_callbacks + (cancel ? 2 : 1));
        const auto &runtime = *static_cast<NativeRunContext<DeviceRunnerBase> *>(candidate.storage)->runtime;
        const auto *dst = runtime.get_orch_args().tensor(0).data_as<uint8_t>();
        ASSERT_EQ(simpler_launch_run(&runner, candidate.storage), 0);
        EXPECT_EQ(*dst, cancel ? 9 : 7);
        EXPECT_EQ(snapshot_copies(), 1);
        ASSERT_EQ(simpler_finalize_run(&runner, candidate.storage), 0);
    }
}

TEST_F(NativeAdmissionTest, CloseOwnsTheSavedGraphAfterItsCallback) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    refuse_after_callback = true;
    Attempt candidate(runner, 1, 20);
    ASSERT_EQ(candidate.prepare(), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    std::weak_ptr<void> owner = runner.get_prepare_plan(1);
    ASSERT_FALSE(owner.expired());
    EXPECT_EQ(callbacks, 1);
    runner.retire(0);
    ASSERT_EQ(finalize_device(&runner), 0);
    EXPECT_TRUE(owner.expired());
    EXPECT_EQ(runner.charged(), 0u);
}

TEST_F(NativeAdmissionTest, UnsupportedArgsDumpReleasesExactAttemptBeforeValidRunFlushClose) {
    if (args_dump_capture_supported_impl() != 0) GTEST_SKIP() << "This runtime supports ArgsDump";
    Runner runner;
    Attempt rejected(runner, 0, 10);
    rejected.config.enable_dump_args = 1;
    const auto allocations = control().allocations;
    ASSERT_EQ(rejected.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(callbacks, 0);
    EXPECT_EQ(control().allocations, allocations);
    EXPECT_EQ(runner.reservations(), 0u);
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    EXPECT_EQ(runner.plan(0).phase, AutoAdmissionState::Phase::None);
    Runner other;
    EXPECT_FALSE(consume_released_preparation(rejected.storage, get_runtime_size(), &other));
    ASSERT_TRUE(rejected.consume_release());
    EXPECT_FALSE(rejected.consume_release());
    EXPECT_TRUE(rejected.empty());
    Attempt next(runner, 0, 20);
    ASSERT_EQ(simpler_run(&runner, next.storage, 1, &next.args, &next.config, &next.descriptor), 0);
    EXPECT_EQ(callbacks, 1);
    EXPECT_TRUE(next.empty());
    EXPECT_EQ(runner.workspace_live_consumers(), 0u);
    char error[256]{};
    EXPECT_EQ(simpler_flush_diagnostics_ctx(&runner, 1000, error, sizeof(error)), 0) << error;
    EXPECT_EQ(finalize_device(&runner), 0);
}

TEST_F(NativeAdmissionTest, UnsupportedArgsDumpCannotReplaceLiveCarrierOrItsEpoch) {
    if (args_dump_capture_supported_impl() != 0) GTEST_SKIP() << "This runtime supports ArgsDump";
    Runner runner;
    Attempt live(runner, 0, 10);
    ASSERT_EQ(live.prepare(), 0);
    std::vector<unsigned char> before(get_runtime_size());
    std::memcpy(before.data(), live.storage, before.size());
    live.config.enable_dump_args = 1;
    EXPECT_EQ(live.prepare(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(std::memcmp(before.data(), live.storage, before.size()), 0);
    EXPECT_FALSE(live.consume_release());
    EXPECT_TRUE(runner.holds(live.workspace));
    EXPECT_EQ(runner.workspace_live_consumers(), 1u);
    EXPECT_EQ(runner.reservations(), 1u);
    EXPECT_EQ(simpler_finalize_run(&runner, live.storage), 0);
}

TEST_F(NativeAdmissionTest, RecursiveUnsupportedArgsDumpDoesNotAcquireOrCertifyAnAttempt) {
    if (args_dump_capture_supported_impl() != 0) GTEST_SKIP() << "This runtime supports ArgsDump";
    Runner runner;
    Attempt outer(runner, 0, 10);
    Attempt inner(runner, 1, 20);
    inner.config.enable_dump_args = 1;
    bool entered = false;
    callback_hook = [&] {
        entered = true;
        EXPECT_EQ(inner.prepare(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_TRUE(inner.empty());
        EXPECT_FALSE(inner.consume_release());
        EXPECT_EQ(runner.reservations(), 1u);
        EXPECT_EQ(runner.workspace_live_consumers(), 1u);
    };
    ASSERT_EQ(outer.prepare(), 0);
    EXPECT_TRUE(entered);
    EXPECT_EQ(simpler_finalize_run(&runner, outer.storage), 0);
}

namespace {
class HbgImageCaptureRunner : public Runner {
public:
    std::shared_ptr<const void> shared_resource;
    HostMetadataRegion staged_image{};
    size_t heap_leases() const { return heap_pool_->live_leases(); }
    size_t heap_allocations() const { return heap_pool_->current_base() != nullptr ? 1u : 0u; }
    void trim_heap() { (void)reclaim_workspace_obsolete(); }
    HbgImageCaptureRunner() {
        static int binary;
        aicore_bin_handle_ = &binary;
    }
    int initialize_kernel() {
        control().loader_start_rc = 0;
        int rc = latch_test_kernel();
        if (rc == 0) rc = kernel_execution_state().initialize(0, make_onboard_kernel_context_ops());
        return rc == 0 ? kernel_execution_state().mark_ready_enqueued() : rc;
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        int rc = Runner::prepare_execution(runtime, config, slot, identity, out);
        if (rc != 0) return rc;
        staged_image = slot_persistent_args(slot).staged_launch_metadata.execution_image();
        if (shared_resource) {
            Runtime::RunImagePublication publication{};
            publication.resources = runtime.prepared_shared_resources();
            publication.on_execution_complete = runtime.completion_feedback();
            publication.resources.push_back(std::move(shared_resource));
            runtime.retain_prepared_publication(std::move(publication));
        }
        rc = ensure_device_run_result_region(identity, (*out)->kernel_args, (*out)->dfx);
        return rc == 0 ? init_runtime_args_with_metadata(runtime, (*out)->kernel_args, slot_persistent_args(slot)) : rc;
    }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) override {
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
                    host::KernelNames::RunName, 1, args.launch_relocations()
                );
                if (launch_rc != 0) return launch_rc;
                sink.mark_submitted();
                const int boundary_rc = record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu);
                return boundary_rc != 0 ? boundary_rc : queue_caller_exit(prepared);
            }
        );
    }
    int prepare_upload(Runtime &runtime, KernelArgsHelper &helper) {
        return helper.prepare_runtime_args(runtime, mem_alloc_, slot_persistent_args(0));
    }
};
}  // namespace

TEST_F(NativeAdmissionTest, CallerOwnedUrmaIsRefusedBeforeAcquisitionAndEagerCanUseTheDomain) {
    HbgImageCaptureRunner capture_runner;
    ASSERT_EQ(capture_runner.initialize_kernel(), 0);
    UrmaAcquireProbe probe{0};
    probe.bound_context = 0x10000;
    capture_runner.urma_comm_context()->handle.store(&probe);

    Attempt captured(capture_runner, 0, 32);
    captured.caller_owned = true;
    captured.args.tensor(0).address_space = AddressSpace::DEVICE;
    captured.args.tensor(0).transfer = TensorTransfer::NONE;
    captured.args.add_scalar(probe.bound_context);
    ASSERT_EQ(captured.prepare(), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(probe.calls, 1);
    EXPECT_EQ(probe.accepted, 0);
    EXPECT_EQ(capture_runner.native_run_claim_count(), 0u);
    EXPECT_TRUE(captured.consume_release());

    ReportRunner eager_runner;
    eager_runner.urma_comm_context()->handle.store(&probe);
    Attempt eager(eager_runner, 0, 33);
    eager.args.add_scalar(probe.bound_context);
    ASSERT_EQ(eager.prepare(), 0);
    EXPECT_EQ(probe.calls, 2);
    EXPECT_EQ(probe.accepted, 1);
    ASSERT_EQ(simpler_launch_run(&eager_runner, eager.storage), 0);
    UrmaReportFixture receipt;
    receipt.install(eager);
    eager_runner.chip_stopped = true;
    EXPECT_EQ(simpler_wait_run(&eager_runner, eager.storage), 0);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_EQ(simpler_finalize_run(&eager_runner, eager.storage), 0);
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(eager.empty());
}

TEST_F(NativeAdmissionTest, BackgroundCalendarFeedbackDoesNotRetainUrmaDomainLease) {
    if (runtime_completion_feedback_impl == nullptr) GTEST_SKIP() << "A5 completion feedback";
    ReportRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt run(runner, 0, 34);
    run.args.tensor(0).address_space = AddressSpace::DEVICE;
    run.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(run.prepare(), 0);
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    ASSERT_EQ(carrier.host_api.calendar_feedback_mode(), CalendarFeedbackMode::Background);
    ASSERT_NE(carrier.runtime, nullptr);

    std::promise<void> entered;
    std::promise<void> release;
    bool released = false;
    auto gate = release.get_future().share();
    auto release_gate = RAIIScopeGuard([&] {
        if (!released) {
            release.set_value();
            released = true;
        }
    });
    Runtime::RunImagePublication publication{};
    publication.resources = carrier.runtime->prepared_shared_resources();
    publication.on_execution_complete = [&entered, gate](const HostApi &) {
        entered.set_value();
        gate.wait();
    };
    carrier.runtime->retain_prepared_publication(std::move(publication));

    int caller_stream = 0;
    ASSERT_EQ(simpler_launch_run_on_stream(&runner, run.storage, &caller_stream, nullptr), 0);
    UrmaReportFixture receipt;
    receipt.install(run);
    runner.chip_stopped = true;
    EXPECT_EQ(simpler_poll_run(&runner, run.storage), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(receipt.queue.expired());
    EXPECT_TRUE(receipt.owner.expired());
    EXPECT_TRUE(run.empty());
    release.set_value();
    released = true;
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, KernelModeLaunchOnStreamRejectsRecordingStreamWhenUrmaBound) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt run(runner, 0, 33);
    run.args.tensor(0).address_space = AddressSpace::DEVICE;
    run.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(run.prepare(), 0);
    auto &carrier = *static_cast<NativeRunContext<DeviceRunnerBase> *>(run.storage);
    auto owner = std::make_shared<int>(1);
    auto claim = std::make_shared<int>(2);
    carrier.host_api.urma.domains.push_back({{}, std::move(owner), std::move(claim)});

    int caller_stream = 0;
    control().recording_active = true;
    auto reset_recording = RAIIScopeGuard([] {
        control().recording_active = false;
    });
    EXPECT_EQ(simpler_launch_run_on_stream(&runner, run.storage, &caller_stream, nullptr), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.empty());
}

TEST_F(NativeAdmissionTest, RetainedRunSharesDeviceWorkspaceAcrossSlots) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    auto capture_args = [](Attempt &attempt) {
        attempt.caller_owned = true;
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    };
    Attempt warm(runner, 0, 10030);
    capture_args(warm);
    ASSERT_EQ(warm.prepare(), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, warm.storage), 0);
    void *heap0 = runner.pooled_heap_base();
    void *image0 = runner.arena_region_backing(0, 2);
    ASSERT_NE(heap0, nullptr);
    ASSERT_NE(image0, nullptr);
    Attempt captured(runner, 1, 10031);
    capture_args(captured);
    ASSERT_EQ(captured.prepare(), 0);
    EXPECT_EQ(prepared_heap_base(captured), heap0);
    const auto first = runner.staged_image;
    ASSERT_NE(first.device_target, nullptr);
    ASSERT_NE(first.host_source, nullptr);

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, captured.storage);
    });
    int caller;
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, captured.storage, &caller), 0);
    control().recording_active = false;
    ASSERT_TRUE(runner.set_workspace_limit(runner.charged()));
    Attempt reuse(runner, 0, 10032);
    capture_args(reuse);
    ASSERT_EQ(reuse.prepare(), 0);
    EXPECT_EQ(prepared_heap_base(reuse), heap0);
    EXPECT_EQ(runner.arena_region_backing(0, 2), image0);
    EXPECT_EQ(prepared_heap_base(captured), heap0);
    const auto second = runner.staged_image;
    ASSERT_NE(second.host_source, nullptr);
    EXPECT_EQ(first.device_target, second.device_target);
    EXPECT_NE(first.host_source, second.host_source);
    ASSERT_EQ(simpler_finalize_run(&runner, reuse.storage), 0);
    ASSERT_EQ(simpler_finalize_run(&runner, captured.storage), 0);
}

TEST_F(NativeAdmissionTest, CallerOwnedOrdinaryRunsReuseOneSlotBeforeEitherFinalize) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt first(runner, 0, 101810), second(runner, 0, 101811);
    void *buffers[] = {runner.allocate_caller_buffer(64), runner.allocate_caller_buffer(64)};
    int caller;
    size_t index = 0;
    for (Attempt *run : {&first, &second}) {
        run->caller_owned = true;
        run->args.tensor(0).address_space = AddressSpace::DEVICE;
        run->args.tensor(0).transfer = TensorTransfer::NONE;
        ASSERT_NE(buffers[index], nullptr);
        const CallerDeviceBuffers::Span span{reinterpret_cast<uint64_t>(buffers[index++]), 64};
        ASSERT_TRUE(runner.borrow_caller_buffers(1, &span, 1));
        ASSERT_EQ(run->prepare(), 0);
        ASSERT_EQ(simpler_submit_run_on_stream(&runner, run->storage, &caller), 0);
        EXPECT_EQ(runner.native_run_claim_count(), 0u);
    }
    auto *first_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(first.storage);
    auto *second_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(second.storage);
    std::weak_ptr<const PreparedRunResources> first_backing =
        first_state->active_execution->prepared->prepared_use->resources();
    std::weak_ptr<const PreparedRunResources> second_backing =
        second_state->active_execution->prepared->prepared_use->resources();
    control().stream_sync_rc = -4870;
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), -4870);
    EXPECT_FALSE(first_backing.expired());
    EXPECT_EQ(runner.free_caller_buffer(buffers[0]), PTO_RUNTIME_ERR_INVALID_STATE);
    control().stream_sync_rc = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
    EXPECT_TRUE(first_backing.expired());
    EXPECT_EQ(runner.free_caller_buffer(buffers[0]), 0);
    EXPECT_EQ(runner.free_caller_buffer(buffers[1]), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(second_backing.expired());
    EXPECT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    EXPECT_TRUE(second_backing.expired());
    EXPECT_EQ(runner.free_caller_buffer(buffers[1]), 0);
}

TEST_F(NativeAdmissionTest, CallerOwnedHbgWithoutUrmaFinalizesWithoutReplay) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt run(runner, 0, 101813);
    run.caller_owned = true;
    run.args.tensor(0).address_space = AddressSpace::DEVICE;
    run.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(run.prepare(), 0);
    auto reset_recording = RAIIScopeGuard([] {
        control().recording_active = false;
    });
    int caller;
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, run.storage, &caller), 0);
    control().recording_active = false;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), 0);
    EXPECT_TRUE(run.empty());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
}

TEST_F(NativeAdmissionTest, CallerOwnedPartialSubmissionRetainsItsClaimUntilBothStreamsDrain) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt run(runner, 0, 101812);
    run.caller_owned = true;
    run.args.tensor(0).address_space = AddressSpace::DEVICE;
    run.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(run.prepare(), 0);
    control().aicpu_payload = [](void *, void *, size_t, const std::string &) {
        return -4871;
    };
    int caller;
    EXPECT_EQ(simpler_submit_run_on_stream(&runner, run.storage, &caller), -4871);
    EXPECT_EQ(runner.native_run_claim_count(), 1u);
    control().stream_sync_rc = -4872;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4872);
    EXPECT_EQ(runner.native_run_claim_count(), 1u);
    control().stream_sync_rc = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, run.storage), -4871);
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
}

TEST_F(NativeAdmissionTest, CallerPreparationReportsSnapshotFailureBeforeAnySubmissionAndDrainsOnReuse) {
    struct SnapshotRunner : HbgImageCaptureRunner {
        alignas(HBG_SNAPSHOT_HEADER_BYTES) uint8_t target[2 * HBG_SNAPSHOT_HEADER_BYTES]{};
        int prepare_execution(
            Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
            std::unique_ptr<PreparedExecution> *out
        ) override {
            if (std::strcmp(get_platform(), "a5sim") == 0) {
                // The A5 Graph packet has no prerequisites. Stage a full-reset image whose body needs a snapshot.
                uint8_t source[sizeof(target)]{};
                HostMetadataRegion image{target, source, sizeof(source), true};
                if (int rc = stage_launch_metadata(slot, &image, 1); rc != 0) return rc;
            }
            return HbgImageCaptureRunner::prepare_execution(runtime, config, slot, identity, out);
        }
    } runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    auto &c = control();
    auto reset = RAIIScopeGuard([&] {
        c.private_upload_rc = c.stream_sync_rc = 0;
    });
    auto prepare = [](Attempt &attempt) {
        attempt.caller_owned = true;
        attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
        attempt.args.tensor(0).transfer = TensorTransfer::NONE;
        return attempt.prepare();
    };
    Attempt first(runner, 0, 9987);
    c.private_upload_rc = -73;
    if constexpr (!PLATFORM_SUPPORTS_HBG_DEVICE_SNAPSHOT) {
        ASSERT_EQ(prepare(first), 0);
        EXPECT_TRUE(c.private_upload_streams.empty());
        EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
        return;
    }
    ASSERT_EQ(prepare(first), -73);
    EXPECT_TRUE(first.consume_release());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    const auto &slot = runner.result_storage().args;
    ASSERT_TRUE(slot.private_initialization_pending);
    c.selected_host_free = slot.runtime_upload_source;
    c.selected_free = slot.device_snapshot;
    ASSERT_NE(c.selected_host_free, nullptr);
    ASSERT_NE(c.selected_free, nullptr);
    c.private_upload_rc = 0;
    c.stream_sync_rc = -74;
    Attempt blocked(runner, 0, 9988);
    ASSERT_EQ(prepare(blocked), -74);
    EXPECT_TRUE(blocked.consume_release());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
    EXPECT_EQ(c.private_upload_streams.size(), 1u);
    EXPECT_EQ(c.selected_host_free_attempts, 0u);
    EXPECT_EQ(c.selected_free_attempts, 0u);
    c.stream_sync_rc = 0;
    Attempt recovered(runner, 0, 9989);
    ASSERT_EQ(prepare(recovered), 0);
    EXPECT_EQ(c.private_upload_streams.size(), 2u);
    EXPECT_FALSE(runner.result_storage().args.private_initialization_pending);
    EXPECT_EQ(simpler_finalize_run(&runner, recovered.storage), 0);
    EXPECT_TRUE(c.aicpu_argument_copies.empty());
    EXPECT_EQ(runner.native_run_claim_count(), 0u);
}

TEST_F(NativeAdmissionTest, CapturedHbgImageRestoresThePreparedBytesThroughRepeatedReplay) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    runner.shared_resource = std::make_shared<int>(0);
    const std::weak_ptr<const void> shared_resource = runner.shared_resource;
    Attempt attempt(runner, 0, 9990);
    attempt.caller_owned = true;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    auto reset_recording = RAIIScopeGuard([] {
        control().recording_active = false;
    });
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const auto staged = runner.staged_image;
    ASSERT_NE(staged.host_source, nullptr);
    ASSERT_GT(staged.bytes, 0u);
    void *const working_arena = staged.device_target;
    ASSERT_NE(working_arena, nullptr);
    const auto synchronous_images = std::count_if(control().uploads.begin(), control().uploads.end(), [&](auto &copy) {
        return copy.first == working_arena;
    });
    EXPECT_EQ(synchronous_images, 0) << "the image must be staged without a synchronous device copy";
    const auto *source = static_cast<const uint8_t *>(staged.host_source);
    const std::vector<uint8_t> expected(source, source + staged.bytes);
    // The packet and any device copies must outlive this preparation.
    int caller;

    control().recording_active = true;
    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    const std::weak_ptr<const PreparedRunResources> backing = state->prepared_execution->prepared_use->resources();
    control().defer_async_copies = true;
    const auto waits = control().observed_streams.size();
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), 0);
    EXPECT_EQ(control().observed_streams.size(), waits);
    control().defer_async_copies = false;
    EXPECT_FALSE(std::any_of(control().deferred_copies.begin(), control().deferred_copies.end(), [&](auto &copy) {
        return copy.destination == working_arena;
    })) << "RTS owns at least the image header";
    ASSERT_EQ(control().aicpu_argument_copies.size(), 1u);
    const auto packet = control().aicpu_argument_copies.front();
    ASSERT_GE(packet.size(), sizeof(KernelArgs));
    KernelArgs header{};
    std::memcpy(&header, packet.data(), sizeof(header));
    ASSERT_EQ(header.runtime_section.packet_bytes, packet.size());
    DeviceRuntimeLaunchDesc desc{};
    ASSERT_EQ(header.runtime_section.descriptor_offset, LAUNCH_ENVELOPE_HEADER_BYTES);
    ASSERT_GE(packet.size(), header.runtime_section.descriptor_offset + sizeof(desc));
    std::memcpy(&desc, packet.data() + header.runtime_section.descriptor_offset, sizeof(desc));
    const auto offset = desc.image_section.offset;
    ASSERT_LE(offset, packet.size());
    ASSERT_LE(desc.image_section.bytes, packet.size() - offset);
    EXPECT_EQ((offset + sizeof(HbgExecutionImage)) % 64, 0u);
    const auto payload = expected.size();
    ASSERT_GE(desc.image_section.bytes, sizeof(HbgExecutionImage) + payload);
    HbgExecutionImage image{};
    std::memcpy(&image, packet.data() + offset, sizeof(image));
    ASSERT_EQ(image.working_address, reinterpret_cast<uint64_t>(working_arena));
    ASSERT_EQ(image.bytes, payload);
    ASSERT_EQ(image.reference_count, 1u);
    if constexpr (PLATFORM_SUPPORTS_HBG_DEVICE_SNAPSHOT) {
        ASSERT_EQ(image.mutable_prefix_bytes, HBG_SNAPSHOT_HEADER_BYTES);
        ASSERT_GT(payload, image.mutable_prefix_bytes);
        if (std::strcmp(get_platform(), "a5sim") == 0) {
            EXPECT_GE(desc.scheduler_bootstrap.packet_calendar_offset, image.mutable_prefix_bytes);
            EXPECT_LT(desc.scheduler_bootstrap.packet_calendar_offset, payload);
            EXPECT_TRUE(control().private_upload_streams.empty());
            EXPECT_EQ(runner.result_storage().args.device_snapshot, nullptr);
            EXPECT_TRUE(control().deferred_copies.empty());
        } else {
            ASSERT_FALSE(control().deferred_copies.empty());
            for (const auto &copy : control().deferred_copies) {
                EXPECT_EQ(copy.stream, &caller);
                EXPECT_EQ(copy.kind, RT_MEMCPY_DEVICE_TO_DEVICE);
            }
        }
    }
    control().recording_active = false;
    EXPECT_FALSE(backing.expired());
    EXPECT_FALSE(shared_resource.expired());
    // A later preparation on the same slot must neither replace the recorded
    // image nor overwrite a retained source.
    Attempt successor(runner, 0, 9991);
    successor.caller_owned = true;
    successor.args.tensor(0).address_space = AddressSpace::DEVICE;
    successor.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(successor.prepare(), 0);
    ASSERT_NE(runner.staged_image.host_source, nullptr);
    if (image.reference_count != 0) {
        EXPECT_NE(runner.staged_image.host_source, source);
        EXPECT_EQ(std::memcmp(source, expected.data(), expected.size()), 0);
    }
    ASSERT_EQ(simpler_finalize_run(&runner, successor.storage), 0);
    // The transport stub records raw bytes in a vector. Replay from an aligned RTS allocation.
    struct alignas(64) CacheLine {
        unsigned char data[64];
    };
    std::vector<CacheLine> replay_storage((packet.size() + 63) / 64);
    std::memcpy(replay_storage.data(), packet.data(), packet.size());
    const auto *image_packet = reinterpret_cast<const unsigned char *>(replay_storage.data()) + offset;
    const auto *image_data = image_packet + sizeof(image);
    ASSERT_LE(image.mutable_prefix_bytes, expected.size());
    ASSERT_EQ(std::memcmp(image_data, expected.data(), payload), 0);
    const auto restored = image.mutable_prefix_bytes;
    for (int replay = 0; replay < 2; ++replay) {
        std::memset(working_arena, 0xa5, restored);
        for (const auto &copy : control().deferred_copies)
            std::memcpy(copy.destination, copy.source, copy.bytes);
        ASSERT_EQ(
            restore_hbg_execution_image(
                image_packet, desc.image_section.bytes, [](const void *, size_t) {}, [](const void *, size_t) {}
            ),
            0
        );
        for (uint64_t i = 0; i < image.reference_count; ++i) {
            HbgImageReference ref{};
            std::memcpy(&ref, image_data + image.bytes + i * sizeof(ref), sizeof(ref));
            EXPECT_EQ(
                *reinterpret_cast<const uint64_t *>(ref.device_field_address),
                reinterpret_cast<uint64_t>(image_data + ref.image_offset)
            );
        }
        EXPECT_EQ(std::memcmp(image_data, expected.data(), payload), 0);
    }
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);

    EXPECT_TRUE(backing.expired());
    EXPECT_TRUE(shared_resource.expired());
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, SchedulerScratchIsSharedAndProfilingStorageIsPrivate) {
    Runner runner;
    DfxRunConfig profiled;
    profiled.chip_swimlane_level = ChipSwimlaneLevel::SCHED_PHASES;
    void *targets[4]{};
    void *sources[4]{};
    void *reports[2]{};
    // Ordinary, profiled, profiled, ordinary. Keep all four preparations alive.
    for (uint32_t slot = 0; slot < 4; ++slot) {
        runner.begin_host_phase_run(slot, slot == 1 || slot == 2 ? profiled : DfxRunConfig{});
        ASSERT_EQ(
            runner.acquire_scheduler_state_storage(
                slot, 256, 64, &targets[slot], &sources[slot], SchedulerStorageKind::Execution
            ),
            0
        );
        std::memset(sources[slot], static_cast<int>(slot + 1), 256);
        if (slot == 1 || slot == 2) {
            void *report_source = nullptr;
            ASSERT_EQ(
                runner.acquire_scheduler_state_storage(
                    slot, 128, 64, &reports[slot - 1], &report_source, SchedulerStorageKind::Profiling
                ),
                0
            );
            std::memset(reports[slot - 1], static_cast<int>(slot), 128);
        }
    }
    EXPECT_EQ(targets[0], targets[3]);
    EXPECT_EQ(targets[0], targets[1]);
    EXPECT_EQ(targets[0], targets[2]);
    EXPECT_NE(targets[0], reports[0]);
    EXPECT_NE(targets[0], reports[1]);
    EXPECT_NE(reports[0], reports[1]);
    std::memset(targets[3], 0xff, 256);
    EXPECT_EQ(static_cast<unsigned char *>(reports[0])[127], 1);
    EXPECT_EQ(static_cast<unsigned char *>(reports[1])[127], 2);
    for (uint32_t slot = 0; slot < 4; ++slot)
        EXPECT_EQ(static_cast<unsigned char *>(sources[slot])[255], slot + 1);
}

TEST_F(NativeAdmissionTest, CapturePreparationAcquiresHeapAndSchedulerStorage) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt attempt(runner, 0, 7003);
    attempt.caller_owned = true;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(attempt.prepare(), 0);
    EXPECT_NE(prepared_heap_base(attempt), nullptr);
    EXPECT_EQ(runner.heap_leases(), 1u);
    if (std::strcmp(get_platform(), "a5sim") == 0) EXPECT_GT(runner.scheduler_capacity(0), 0u);
    ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
}

TEST_F(NativeAdmissionTest, TwoColdCallerNodesRetainOneSchedulerAddress) {
    if (std::strcmp(get_platform(), "a5sim") != 0) GTEST_SKIP() << "A5 calendar scheduler";
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt first(runner, 0, 7004, 16);
    Attempt second(runner, 1, 7005, 32);
    int stream;
    uint64_t scheduler_address = 0;
    for (auto *node : {&first, &second}) {
        node->caller_owned = true;
        node->args.tensor(0).address_space = AddressSpace::DEVICE;
        node->args.tensor(0).transfer = TensorTransfer::NONE;
        ASSERT_EQ(node->prepare(), 0);
        const auto &state = *static_cast<NativeRunContext<DeviceRunnerBase> *>(node->storage);
        EXPECT_EQ(state.host_api.calendar_feedback_mode(), CalendarFeedbackMode::Disabled);
        const auto &rt = *state.runtime;
        ASSERT_NE(rt.dev.scheduler_bootstrap.worker_context_base, 0u);
        if (node == &first) scheduler_address = rt.dev.scheduler_bootstrap.worker_context_base;
        EXPECT_EQ(rt.dev.scheduler_bootstrap.worker_context_base, scheduler_address);
        EXPECT_FALSE(rt.completion_feedback());
        ASSERT_EQ(simpler_submit_run_on_stream(&runner, node->storage, &stream), 0);
    }
    EXPECT_EQ(simpler_finalize_run(&runner, second.storage), 0);
    EXPECT_EQ(simpler_finalize_run(&runner, first.storage), 0);
}

TEST_F(NativeAdmissionTest, RetainedCaptureHeapSurvivesEagerPrepareTrimAndFailedRelease) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt capture(runner, 0, 7010);
    capture.caller_owned = true;
    capture.args.tensor(0).address_space = AddressSpace::DEVICE;
    capture.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(capture.prepare(), 0);
    void *heap = prepared_heap_base(capture);
    ASSERT_NE(heap, nullptr);
    std::memset(heap, 0x5a, 16);
    const std::array<unsigned char, 16> expected{0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a,
                                                 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a};
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, capture.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, capture.storage, &caller), 0);
    control().recording_active = false;
    ASSERT_EQ(runner.heap_leases(), 1u);
    runner.trim_heap();
    EXPECT_EQ(runner.pooled_heap_base(), heap);

    Attempt successor(runner, 0, 7012);
    successor.caller_owned = true;
    successor.args.tensor(0).address_space = AddressSpace::DEVICE;
    successor.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(successor.prepare(), 0);
    EXPECT_EQ(prepared_heap_base(successor), heap);
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, successor.storage, &caller), 0);
    control().recording_active = false;
    EXPECT_EQ(runner.heap_leases(), 2u);

    Attempt eager(runner, 0, 7013);
    eager.args.tensor(0).address_space = AddressSpace::DEVICE;
    eager.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(eager.prepare(), 0);
    EXPECT_EQ(prepared_heap_base(eager), heap);
    EXPECT_EQ(runner.heap_leases(), 3u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_EQ(std::memcmp(heap, expected.data(), expected.size()), 0)
        << "preparation must not overwrite another execution's shared scratch";
    ASSERT_EQ(simpler_finalize_run(&runner, eager.storage), 0);
    EXPECT_EQ(runner.heap_leases(), 2u);

    control().stream_sync_rc = -4312;
    EXPECT_EQ(simpler_finalize_run(&runner, capture.storage), -4312);
    runner.trim_heap();
    EXPECT_EQ(runner.heap_leases(), 2u);
    EXPECT_EQ(runner.pooled_heap_base(), heap);
    control().stream_sync_rc = 0;
    ASSERT_EQ(simpler_finalize_run(&runner, capture.storage), 0);

    EXPECT_EQ(runner.heap_leases(), 1u);
    runner.trim_heap();
    EXPECT_EQ(runner.pooled_heap_base(), heap);
    ASSERT_EQ(simpler_finalize_run(&runner, successor.storage), 0);

    EXPECT_EQ(runner.heap_leases(), 0u);
    runner.trim_heap();
    EXPECT_EQ(runner.heap_allocations(), 1u);
}

TEST_F(NativeAdmissionTest, RetainedRunSharesWritableDeviceStorageWithSameSlotSuccessor) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt capture(runner, 0, 7004);
    capture.caller_owned = true;
    capture.args.tensor(0).address_space = AddressSpace::DEVICE;
    capture.args.tensor(0).transfer = TensorTransfer::NONE;
    auto reset_recording = RAIIScopeGuard([] {
        control().recording_active = false;
    });
    ASSERT_EQ(capture.prepare(), 0);
    auto *capture_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(capture.storage);
    void *const capture_target = runner.staged_image.device_target;
    ASSERT_NE(capture_target, nullptr);
    const uint64_t capture_state_base = capture_state->runtime->dev.scheduler_bootstrap.worker_context_base;
    int caller;

    auto release = RAIIScopeGuard([&] {
        control().recording_active = false;
    });
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, capture.storage, &caller), 0);
    control().recording_active = false;

    // Preparing the successor must leave the previous device contents intact.
    unsigned char sentinel = 0xa5;
    std::memcpy(capture_target, &sentinel, sizeof(sentinel));
    Attempt successor(runner, 0, 7005);
    successor.args.tensor(0).address_space = AddressSpace::DEVICE;
    successor.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(successor.prepare(), 0);
    auto *successor_state = static_cast<NativeRunContext<DeviceRunnerBase> *>(successor.storage);
    EXPECT_EQ(runner.staged_image.device_target, capture_target);
    EXPECT_EQ(*static_cast<const unsigned char *>(capture_target), sentinel);
    if (std::strcmp(get_platform(), "a5sim") == 0)
        EXPECT_EQ(successor_state->runtime->dev.scheduler_bootstrap.worker_context_base, capture_state_base);
    ASSERT_EQ(simpler_finalize_run(&runner, successor.storage), 0);
}

TEST_F(NativeAdmissionTest, HbgPrerequisitesAndRtsImageAreDeliveredFromOwnedSnapshots) {
    HbgImageCaptureRunner runner;
    auto runtime = std::make_unique<Runtime>();
    std::array<uint8_t, 4> first_source{1, 2, 3, 4}, second_source{5, 6, 7, 8}, image_source{9, 10, 11, 12};
    std::array<uint8_t, 4> first_target{}, second_target{}, image_target{};
    const auto expected_first = first_source, expected_second = second_source, expected_image = image_source;
    runtime->add_pending_metadata(
        first_target.data(), first_source.data(), first_source.size(), HostPhaseKind::BindArenaH2d, {}
    );
    runtime->add_pending_metadata(
        second_target.data(), second_source.data(), second_source.size(), HostPhaseKind::BindArenaH2d, {}
    );
    runtime->set_pending_publication(image_target.data(), image_source.data(), image_source.size(), 0, 0, 0);
    HostApiOps ops{};
    ops.stage_launch_metadata = [](void *context, uint32_t slot, const HostMetadataRegion *regions, size_t count) {
        return static_cast<HbgImageCaptureRunner *>(context)->stage_launch_metadata(slot, regions, count);
    };
    ops.copy_to_device = [](void *, void *, const void *, size_t) {
        ADD_FAILURE() << "unexpected synchronous image copy";
        return -4291;
    };
    HostApi api(&runner, 0, 0, &ops);
    ASSERT_EQ(publish_run_image_impl(runtime.get(), &api), 0);
    first_source.fill(0xe1);
    second_source.fill(0xe2);
    image_source.fill(0xe3);
    KernelArgsHelper helper;
    ASSERT_EQ(runner.prepare_upload(*runtime, helper), 0);
    int caller;
    LaunchProgressSink sink;
    control().defer_async_copies = true;
    ASSERT_EQ(publish_for_launch(helper, &caller, sink), 0);
    ASSERT_EQ(control().deferred_copies.size(), 2u);
    EXPECT_EQ(control().deferred_copies[0].destination, first_target.data());
    EXPECT_EQ(control().deferred_copies[1].destination, second_target.data());
    EXPECT_EQ(first_target, (std::array<uint8_t, 4>{}));
    EXPECT_EQ(second_target, (std::array<uint8_t, 4>{}));
    EXPECT_EQ(image_target, (std::array<uint8_t, 4>{}));
    for (const auto &copy : control().deferred_copies)
        std::memcpy(copy.destination, copy.source, copy.bytes);
    EXPECT_EQ(first_target, expected_first);
    EXPECT_EQ(second_target, expected_second);
    const auto *packet = static_cast<const unsigned char *>(helper.launch_payload());
    ASSERT_NE(packet, nullptr);
    DeviceRuntimeLaunchDesc desc{};
    std::memcpy(&desc, packet + helper.args.runtime_section.descriptor_offset, sizeof(desc));
    const auto section = desc.image_section;
    ASSERT_LE(section.offset, helper.launch_payload_bytes());
    ASSERT_LE(section.bytes, helper.launch_payload_bytes() - section.offset);
    const auto *image = packet + section.offset;
    EXPECT_EQ(image_target, (std::array<uint8_t, 4>{}));
    ASSERT_EQ(
        restore_hbg_execution_image(image, section.bytes, [](const void *, size_t) {}, [](const void *, size_t) {}), 0
    );
    EXPECT_EQ(image_target, expected_image);
}

TEST_F(NativeAdmissionTest, SynchronousHbgBackendKeepsPrerequisiteAndImagePublicationOrder) {
    auto runtime = std::make_unique<Runtime>();
    uint32_t first = 1, second = 2, image = 3;
    uint32_t first_target = 0, second_target = 0, image_target = 0;
    runtime->add_pending_metadata(&first_target, &first, sizeof(first), HostPhaseKind::BindArenaH2d, {});
    runtime->add_pending_metadata(&second_target, &second, sizeof(second), HostPhaseKind::BindArenaH2d, {});
    runtime->set_pending_publication(&image_target, &image, sizeof(image), 0, 0, 0);
    HostApiOps ops{};
    ops.copy_to_device = [](void *, void *target, const void *source, size_t bytes) {
        return rtMemcpy(target, bytes, source, bytes, RT_MEMCPY_HOST_TO_DEVICE);
    };
    HostApi api(nullptr, 0, 0, &ops);
    ASSERT_EQ(publish_run_image_impl(runtime.get(), &api), 0);
    ASSERT_EQ(control().uploads.size(), 3u);
    EXPECT_EQ(control().uploads[0].first, &first_target);
    EXPECT_EQ(control().uploads[1].first, &second_target);
    EXPECT_EQ(control().uploads[2].first, &image_target);
    EXPECT_EQ(first_target, first);
    EXPECT_EQ(second_target, second);
    EXPECT_EQ(image_target, image);
}

TEST_F(NativeAdmissionTest, FailedCapturedHbgRtsSubmissionPreservesBackingThroughCheckedRelease) {
    HbgImageCaptureRunner runner;
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt attempt(runner, 0, 9991);
    attempt.caller_owned = true;
    attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
    attempt.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(attempt.prepare(), 0);
    auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
    const void *const target = runner.staged_image.device_target;
    ASSERT_NE(target, nullptr);
    const std::weak_ptr<const PreparedRunResources> backing = state->prepared_execution->prepared_use->resources();
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        control().stream_sync_rc = 0;
        (void)simpler_finalize_run(&runner, attempt.storage);
    });
    control().recording_active = true;
    control().defer_async_copies = true;
    control().aicpu_payload = [](void *, void *, size_t, const std::string &) {
        return -4288;
    };
    EXPECT_EQ(simpler_submit_run_on_stream(&runner, attempt.storage, &caller), -4288);
    ASSERT_EQ(control().aicpu_argument_copies.size(), 1u);
    EXPECT_FALSE(std::any_of(control().deferred_copies.begin(), control().deferred_copies.end(), [&](auto &copy) {
        return copy.destination == target;
    }));
    control().recording_active = false;
    EXPECT_FALSE(backing.expired());
    control().stream_sync_rc = -4290;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -4290);
    EXPECT_FALSE(backing.expired());
    control().stream_sync_rc = 0;
    EXPECT_EQ(simpler_finalize_run(&runner, attempt.storage), -4288);

    EXPECT_TRUE(backing.expired());
    cleanup.dismiss();
}

TEST_F(NativeAdmissionTest, PoisonedPrepareWithholdsCleanReleaseReceiptAndStopsAdmission) {
    ASSERT_EXIT(
        {
            struct PoisoningPrepareRunner : public Runner {
                bool fail_with_unproven_dma{false};
                int prepare_execution(
                    Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
                    std::unique_ptr<PreparedExecution> *out
                ) override {
                    if (fail_with_unproven_dma) {
                        recover_device_or_mark_unusable(-4333);
                        return -4333;
                    }
                    return Runner::prepare_execution(runtime, config, slot, identity, out);
                }
            };

            auto check_poisoned_prepare = [] {
                PoisoningPrepareRunner runner;
                Attempt attempt(runner, 0, 9995);
                attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
                attempt.args.tensor(0).transfer = TensorTransfer::NONE;
                ASSERT_EQ(attempt.prepare(), 0);
                ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);

                runner.fail_with_unproven_dma = true;
                EXPECT_EQ(attempt.prepare(), -4333);
                EXPECT_EQ(runner.recovery_calls, 1);
                EXPECT_FALSE(runner.can_accept_run());
                // Unproven pre-launch H2D failure must not publish a clean NoDeviceSubmission release receipt.
                EXPECT_FALSE(attempt.consume_release());
            };
            check_poisoned_prepare();
            // Quarantined workspace backing remains retained rather than recycled without a drain proof.
            EXPECT_GT(control().bytes, 0u);
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

#if defined(SIMPLER_TEST_LINKER_WRAP)
TEST_F(NativeAdmissionTest, FailedHbgPublicationPreservesTheUnprovenBindingReleaseVerdict) {
    ASSERT_EXIT(
        {
            auto check_failed_prepare = [] {
                Runner runner;
                auto reset_faults = RAIIScopeGuard([] {
                    control().copy_rc = 0;
                    set_publication_result(nullptr, 0);
                    set_binding_release_result(nullptr, 0);
                });
                Attempt attempt(runner, 0, 9992);
                attempt.args.tensor(0).address_space = AddressSpace::DEVICE;
                attempt.args.tensor(0).transfer = TensorTransfer::NONE;
                ASSERT_EQ(attempt.prepare(), 0);
                ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
                const size_t uploads = control().uploads.size();
                control().copy_rc = -4321;
                ASSERT_EQ(attempt.prepare(), 0);
                EXPECT_EQ(control().uploads.size(), uploads);
                control().copy_rc = 0;
                ASSERT_EQ(simpler_finalize_run(&runner, attempt.storage), 0);
                set_binding_release_result(nullptr, -4324);
                set_publication_result(nullptr, -4321);
                EXPECT_EQ(attempt.prepare(), -4324);
                EXPECT_EQ(publication_call_count(), 1);
                EXPECT_EQ(actual_publication_rc(), 0);
                EXPECT_EQ(binding_release_call_count(), 1);
                EXPECT_EQ(actual_binding_release_rc(), 0);
                const std::vector<uint8_t> empty_receipt(8, 0);
                EXPECT_EQ(std::memcmp(attempt.storage, empty_receipt.data(), empty_receipt.size()), 0);
                EXPECT_FALSE(runner.native_run_active());
            };
            check_failed_prepare();
            EXPECT_GT(control().bytes, 0u);
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}
#endif

namespace {
class PinnedSchedulerRunner : public Runner {
public:
    int prepare_upload(Runtime &runtime, KernelArgsHelper &helper, uint32_t slot = 0) {
        return helper.prepare_runtime_args(runtime, mem_alloc_, slot_persistent_args(slot));
    }
    int reclaim_prepared() { return reclaim_prepared_storage(); }
    std::shared_ptr<AlignedImageStorage> slot_exec_host(uint32_t slot) const {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return scheduler_state_storage_[slot].execution.host;
    }
    size_t retired_pinned_count() const {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return retired_pinned_host_storage_.size();
    }
    size_t retired_pinned_capacity() const {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return retired_pinned_host_storage_.capacity();
    }
    void shrink_retired_pinned() {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        retired_pinned_host_storage_.shrink_to_fit();
    }
    std::shared_ptr<AlignedImageStorage> slot_transfer_staging(uint32_t slot) const {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return host_transfer_staging_[slot].storage;
    }
    void latch_kernel_mode() { (void)execution_mode_latch_.latch(SIMPLER_MODE_KERNEL); }
    bool storage_in_use() const { return prepared_storage_in_use(); }
    void simulate_confirmed_fatal_reset() {
        (void)execution_mode_latch_.latch(SIMPLER_MODE_PROGRAM);
        begin_fatal_close();
        device_health_.retire_generation();
    }
    void abandon_scheduler_storage() { abandon_scheduler_state_storage(); }
    int finalize_abandoning() { return finalize_common_impl(/*abandon_device_resources=*/true); }
};
}  // namespace

TEST_F(NativeAdmissionTest, PinnedSchedulerHostLifecycleDirectDmaDetachAndGrantGuard) {
    PinnedSchedulerRunner runner;
    void *dev0 = nullptr;
    void *host0 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), 0);
    ASSERT_NE(dev0, nullptr);
    ASSERT_NE(host0, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(host0) % 128U, 0U);
    EXPECT_EQ(control().live_host_allocations, 1U);
    ASSERT_NE(runner.slot_exec_host(0), nullptr);
    EXPECT_TRUE(runner.slot_exec_host(0)->is_pinned());

    // Replacing the run-resource grant must be refused while pinned scheduler storage is live.
    EXPECT_FALSE(runner.set_run_resource_grant(8));

    std::memset(host0, 0x5c, 256);
    HostMetadataRegion region{dev0, host0, 256, false};
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);
    EXPECT_EQ(runner.slot_exec_host(0).use_count(), 3);  // slot + staged_launch_metadata + temporary return value

    // Acquiring again while staged metadata retains host0 must detach to a new pinned generation.
    void *dev1 = nullptr;
    void *host1 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev1, &host1, SchedulerStorageKind::Execution), 0);
    EXPECT_NE(host1, host0);
    EXPECT_EQ(control().live_host_allocations, 2U);
    EXPECT_EQ(runner.retired_pinned_count(), 1U);
    std::memset(host1, 0xa1, 256);

    auto runtime = std::make_unique<Runtime>();
    KernelArgsHelper helper;
    ASSERT_EQ(runner.prepare_upload(*runtime, helper, 0), 0);
    EXPECT_EQ(runner.result_storage(0).args.runtime_upload_bytes, 0U);

    int caller = 0;
    LaunchProgressSink sink;
    control().defer_async_copies = true;
    ASSERT_EQ(publish_for_launch(helper, &caller, sink), 0);
    ASSERT_EQ(control().deferred_copies.size(), 1U);
    EXPECT_EQ(control().deferred_copies[0].destination, dev0);
    EXPECT_EQ(control().deferred_copies[0].source, host0);
    EXPECT_EQ(control().deferred_copies[0].bytes, 256U);
    for (size_t i = 0; i < 256; ++i)
        EXPECT_EQ(static_cast<const unsigned char *>(control().deferred_copies[0].source)[i], 0x5c);

    // Releasing the run view allows the retired pinned generation to be reclaimed cleanly.
    helper.release_run_view();
    ASSERT_EQ(runner.reclaim_prepared(), 0);
    EXPECT_EQ(runner.retired_pinned_count(), 0U);
    EXPECT_EQ(control().live_host_allocations, 1U);

    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0U);
}

TEST_F(NativeAdmissionTest, PinnedSchedulerHostAllocationFailureFallbackAndInvalidArgsPreservePinned) {
    PinnedSchedulerRunner runner;
    auto reset_faults = RAIIScopeGuard([] {
        control().host_alloc_rc = 0;
    });

    // rtMallocHost failure on initial acquire falls back cleanly to regular host memory.
    control().host_alloc_rc = -4401;
    void *dev0 = nullptr;
    void *host0 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), 0);
    ASSERT_NE(host0, nullptr);
    ASSERT_NE(runner.slot_exec_host(0), nullptr);
    EXPECT_FALSE(runner.slot_exec_host(0)->is_pinned());
    EXPECT_EQ(control().live_host_allocations, 0U);

    // Acquire a healthy pinned buffer on slot 1.
    control().host_alloc_rc = 0;
    void *dev1 = nullptr;
    void *host1 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(1, 256, 128, &dev1, &host1, SchedulerStorageKind::Execution), 0);
    ASSERT_NE(runner.slot_exec_host(1), nullptr);
    ASSERT_TRUE(runner.slot_exec_host(1)->is_pinned());
    void *healthy_pinned_raw = runner.slot_exec_host(1)->pinned_storage;
    EXPECT_EQ(control().live_host_allocations, 1U);

    // Invalid arguments must fail upfront without evicting or retiring healthy pinned storage.
    void *bad_dev = nullptr;
    void *bad_host = nullptr;
    EXPECT_EQ(
        runner.acquire_scheduler_state_storage(1, 0, 128, &bad_dev, &bad_host, SchedulerStorageKind::Execution),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        runner.acquire_scheduler_state_storage(1, 256, 3, &bad_dev, &bad_host, SchedulerStorageKind::Execution),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        runner.acquire_scheduler_state_storage(
            1, std::numeric_limits<size_t>::max(), 64, &bad_dev, &bad_host, SchedulerStorageKind::Execution
        ),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    ASSERT_TRUE(runner.slot_exec_host(1)->is_pinned());
    EXPECT_EQ(runner.slot_exec_host(1)->pinned_storage, healthy_pinned_raw);
    EXPECT_EQ(runner.retired_pinned_count(), 0U);
    EXPECT_EQ(control().live_host_allocations, 1U);

    // Growth failure under rtMallocHost fault retires the smaller pinned buffer and falls back to regular host memory.
    control().host_alloc_rc = -4402;
    void *dev1_grown = nullptr;
    void *host1_grown = nullptr;
    ASSERT_EQ(
        runner.acquire_scheduler_state_storage(
            1, 1024, 128, &dev1_grown, &host1_grown, SchedulerStorageKind::Execution
        ),
        0
    );
    ASSERT_NE(host1_grown, nullptr);
    ASSERT_NE(runner.slot_exec_host(1), nullptr);
    EXPECT_FALSE(runner.slot_exec_host(1)->is_pinned());
    EXPECT_EQ(runner.retired_pinned_count(), 1U);
    EXPECT_EQ(control().live_host_allocations, 1U);

    // Reclaim frees the retired pinned generation cleanly.
    control().host_alloc_rc = 0;
    ASSERT_EQ(runner.reclaim_prepared(), 0);
    EXPECT_EQ(runner.retired_pinned_count(), 0U);
    EXPECT_EQ(control().live_host_allocations, 0U);
    ASSERT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, PinnedSchedulerHostFreeFailureRetainsForRetryAcrossFinalize) {
    PinnedSchedulerRunner runner;
    auto reset_faults = RAIIScopeGuard([] {
        control().selected_host_free = nullptr;
        control().selected_host_free_rc = 0;
    });

    // Create both a retired pinned buffer and a live active-slot pinned buffer.
    void *dev0 = nullptr;
    void *host0 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), 0);
    void *retired_raw = runner.slot_exec_host(0)->pinned_storage;
    HostMetadataRegion region{dev0, host0, 256, false};
    ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);

    void *dev1 = nullptr;
    void *host1 = nullptr;
    ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev1, &host1, SchedulerStorageKind::Execution), 0);
    void *active_raw = runner.slot_exec_host(0)->pinned_storage;
    ASSERT_NE(retired_raw, active_raw);
    ASSERT_EQ(runner.stage_launch_metadata(0, nullptr, 0), 0);
    EXPECT_EQ(control().live_host_allocations, 2U);
    EXPECT_EQ(runner.retired_pinned_count(), 1U);

    // Inject rtFreeHost failure on the retired pinned buffer: retained across reclaim and finalize retry.
    control().selected_host_free = retired_raw;
    control().selected_host_free_rc = -4403;
    EXPECT_EQ(runner.reclaim_prepared(), -4403);
    EXPECT_EQ(runner.retired_pinned_count(), 1U);
    EXPECT_EQ(control().live_host_allocations, 2U);
    EXPECT_EQ(runner.finalize(), -4403);
    EXPECT_EQ(control().live_host_allocations, 2U);

    // Unblock retired_raw but fail active_raw: retired_raw frees, active_raw stays retained for retry.
    control().selected_host_free = active_raw;
    control().selected_host_free_rc = -4404;
    EXPECT_EQ(runner.finalize(), -4404);
    EXPECT_EQ(runner.retired_pinned_count(), 0U);
    EXPECT_EQ(control().live_host_allocations, 1U);

    // Unblock active_raw: final retry succeeds and leaves zero live pinned allocations.
    control().selected_host_free = nullptr;
    control().selected_host_free_rc = 0;
    ASSERT_EQ(runner.finalize(), 0);
    EXPECT_EQ(control().live_host_allocations, 0U);
}

TEST_F(NativeAdmissionTest, PinnedSchedulerHostUnpublishedFinalizeZeroAllocAndExternalRefGuard) {
    // Part 1: Never-rotated pinned buffer borrowed by unpublished staged_launch_metadata
    // finalizes cleanly with ZERO heap allocations (no growth of retired_pinned_host_storage_).
    {
        PinnedSchedulerRunner runner;
        void *dev = nullptr;
        void *host = nullptr;
        ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev, &host, SchedulerStorageKind::Execution), 0);
        ASSERT_EQ(runner.retired_pinned_count(), 0U);
        ASSERT_GE(runner.retired_pinned_capacity(), 2U);
        runner.shrink_retired_pinned();
        ASSERT_EQ(runner.retired_pinned_capacity(), 0U);
        ASSERT_EQ(control().live_host_allocations, 1U);

        HostMetadataRegion region{dev, host, 256, false};
        ASSERT_EQ(runner.stage_launch_metadata(0, &region, 1), 0);

        refuse_next_host_allocation = true;
        const int fin_rc = runner.finalize();
        const bool zero_heap_allocs = std::exchange(refuse_next_host_allocation, false);
        EXPECT_EQ(fin_rc, 0);
        EXPECT_TRUE(zero_heap_allocs);
        EXPECT_EQ(runner.retired_pinned_capacity(), 0U);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // Part 2: An external reference keeping a pinned owner alive causes healthy finalize()
    // to return PTO_RUNTIME_ERR_INVALID_STATE rather than leaking past device reset.
    {
        PinnedSchedulerRunner runner;
        void *dev = nullptr;
        void *host = nullptr;
        ASSERT_EQ(runner.acquire_scheduler_state_storage(0, 256, 128, &dev, &host, SchedulerStorageKind::Execution), 0);
        auto external_ref = runner.slot_exec_host(0);
        ASSERT_NE(external_ref, nullptr);
        ASSERT_TRUE(external_ref->is_pinned());
        EXPECT_EQ(control().live_host_allocations, 1U);

        EXPECT_EQ(runner.finalize(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(control().live_host_allocations, 1U);

        external_ref.reset();
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }
}

TEST_F(NativeAdmissionTest, PinnedSchedulerHostAllocAndFreeDoubleFaultRetainsForFinalizeRetry) {
    auto reset_faults = RAIIScopeGuard([] {
        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        control().host_free_rc = 0;
    });

    // Part 1: Initial acquire hits rtMallocHost failure returning non-null + rtFreeHost failure.
    // Must not fall back to regular host memory; retains candidate for reclaim/finalize retry.
    {
        PinnedSchedulerRunner runner;
        control().host_alloc_rc = -4405;
        control().host_alloc_failure_with_storage = true;
        control().host_free_rc = -4406;

        void *dev0 = nullptr;
        void *host0 = nullptr;
        EXPECT_EQ(
            runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), -4406
        );
        EXPECT_EQ(dev0, nullptr);
        EXPECT_EQ(host0, nullptr);
        EXPECT_EQ(runner.slot_exec_host(0), nullptr);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        EXPECT_EQ(runner.reclaim_prepared(), -4406);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);
        EXPECT_EQ(control().live_host_allocations, 1U);
        EXPECT_EQ(runner.finalize(), -4406);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_free_rc = 0;
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // Part 2: Growth over an existing healthy pinned slot hits alloc + free double fault.
    // Must keep the healthy slot untouched and retain the failed candidate for finalize retry.
    {
        PinnedSchedulerRunner runner;
        void *dev0 = nullptr;
        void *host0 = nullptr;
        ASSERT_EQ(
            runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), 0
        );
        ASSERT_NE(runner.slot_exec_host(0), nullptr);
        ASSERT_TRUE(runner.slot_exec_host(0)->is_pinned());
        void *healthy_raw = runner.slot_exec_host(0)->pinned_storage;
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_alloc_rc = -4407;
        control().host_alloc_failure_with_storage = true;
        control().host_free_rc = -4408;

        void *dev1 = nullptr;
        void *host1 = nullptr;
        EXPECT_EQ(
            runner.acquire_scheduler_state_storage(0, 1024, 128, &dev1, &host1, SchedulerStorageKind::Execution), -4408
        );
        EXPECT_EQ(dev1, nullptr);
        EXPECT_EQ(host1, nullptr);
        ASSERT_NE(runner.slot_exec_host(0), nullptr);
        ASSERT_TRUE(runner.slot_exec_host(0)->is_pinned());
        EXPECT_EQ(runner.slot_exec_host(0)->pinned_storage, healthy_raw);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);
        EXPECT_EQ(control().live_host_allocations, 2U);

        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        EXPECT_EQ(runner.finalize(), -4408);
        EXPECT_EQ(control().live_host_allocations, 2U);

        control().host_free_rc = 0;
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }
}

TEST_F(NativeAdmissionTest, PinnedUpgradeRollbackPreservesUnpinnedHostOnSampleDeviceFailure) {
    const auto cleanup_guard = RAIIScopeGuard([] {
        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        control().host_free_rc = 0;
        control().fail_allocation = 0;
    });

    // Sub-case 1: Sample device failure frees the newly upgraded pinned buffer and restores unpinned host_base.
    // Sub-case 2: Sample device failure + rtFreeHost failure retains the pinned buffer for finalize retry while
    //             still restoring the original unpinned host_base without use-after-free.
    for (const int rollback_free_rc : {0, -4411}) {
        PinnedSchedulerRunner runner;
        // Call 1: rtMallocHost transiently fails cleanly -> falls back to unpinned host memory.
        control().host_alloc_rc = -4410;
        void *dev0 = nullptr;
        void *host0 = nullptr;
        ASSERT_EQ(
            runner.acquire_scheduler_state_storage(0, 256, 128, &dev0, &host0, SchedulerStorageKind::Execution), 0
        );
        ASSERT_NE(dev0, nullptr);
        ASSERT_NE(host0, nullptr);
        auto unpinned_before = runner.slot_exec_host(0);
        ASSERT_NE(unpinned_before, nullptr);
        ASSERT_FALSE(unpinned_before->is_pinned());
        ASSERT_TRUE(unpinned_before->holds_region(host0, 256));
        std::memset(host0, 0x5A, 256);
        const auto *unpinned_raw = unpinned_before.get();
        unpinned_before.reset();  // Drop test ref so use_count() == 1 just like state.h.

        // Call 2: Optional calendar sample storage sees rtMallocHost succeed, but device allocation fails.
        control().host_alloc_rc = 0;
        control().host_free_rc = rollback_free_rc;
        control().fail_allocation = control().allocations + 1;
        void *sample_dev = nullptr;
        void *sample_host = nullptr;
        std::shared_ptr<void> sample_owner;
        EXPECT_EQ(
            runner.acquire_scheduler_state_storage(
                0, 256, 128, &sample_dev, &sample_host, SchedulerStorageKind::Execution, &sample_owner
            ),
            -1
        );
        EXPECT_EQ(sample_dev, nullptr);
        EXPECT_EQ(sample_host, nullptr);
        EXPECT_EQ(sample_owner, nullptr);

        // Original unpinned slot buffer and host0 payload must remain intact and live.
        auto restored = runner.slot_exec_host(0);
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored.get(), unpinned_raw);
        EXPECT_FALSE(restored->is_pinned());
        EXPECT_TRUE(restored->holds_region(host0, 256));
        const auto *bytes = static_cast<const unsigned char *>(host0);
        for (size_t i = 0; i < 256; ++i)
            EXPECT_EQ(bytes[i], 0x5AU);
        restored.reset();

        if (rollback_free_rc == 0) {
            EXPECT_EQ(runner.retired_pinned_count(), 0U);
            EXPECT_EQ(control().live_host_allocations, 0U);
            ASSERT_EQ(runner.finalize(), 0);
        } else {
            EXPECT_EQ(runner.retired_pinned_count(), 1U);
            EXPECT_EQ(control().live_host_allocations, 1U);
            EXPECT_EQ(runner.finalize(), rollback_free_rc);
            control().host_free_rc = 0;
            ASSERT_EQ(runner.finalize(), 0);
            EXPECT_EQ(runner.retired_pinned_count(), 0U);
            EXPECT_EQ(control().live_host_allocations, 0U);
        }
        control().fail_allocation = 0;
    }
}

TEST_F(NativeAdmissionTest, HostTransferStagingReusesGrowsRetriesCleanupAndAbandonsCleanly) {
    const auto cleanup_guard = RAIIScopeGuard([] {
        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        control().host_free_rc = 0;
        control().selected_host_free = nullptr;
        control().selected_host_free_rc = 0;
    });

    // 1. Reuse, growth, invalid argument rejection, alignment cap, grant-change guard,
    //    and zero-alloc healthy finalize.
    {
        PinnedSchedulerRunner runner;
        void *h0 = nullptr;
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 0, 64, &h0), -1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 16u * 1024u * 1024u + 1u, 64, &h0), -1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 128, 3, &h0), -1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 128, 8192, &h0), -1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(99, 128, 64, &h0), -1);
        EXPECT_EQ(control().live_host_allocations, 0U);

        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &h0), 0);
        ASSERT_NE(h0, nullptr);
        EXPECT_EQ(control().live_host_allocations, 1U);
        EXPECT_FALSE(runner.set_run_resource_grant(8));

        // Same-slot overlapping acquire (even requesting growth) must be refused without
        // freeing or overwriting the checked-out pinned buffer; finalize must also refuse.
        void *h_busy = reinterpret_cast<void *>(0x1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 16384, alignof(std::max_align_t), &h_busy), -1);
        EXPECT_EQ(h_busy, nullptr);
        EXPECT_EQ(control().live_host_allocations, 1U);
        EXPECT_TRUE(runner.storage_in_use());
        EXPECT_EQ(runner.finalize(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(control().live_host_allocations, 1U);
        runner.release_host_transfer_staging(0);
        EXPECT_FALSE(runner.storage_in_use());

        // Smaller/equal request reuses the same pinned buffer with no new rtMallocHost.
        void *h1 = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 2048, alignof(std::max_align_t), &h1), 0);
        EXPECT_EQ(h1, h0);
        EXPECT_EQ(control().live_host_allocations, 1U);
        runner.release_host_transfer_staging(0);

        // Larger request grows cleanly and frees the previous pinned buffer.
        void *h2 = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 16384, alignof(std::max_align_t), &h2), 0);
        ASSERT_NE(h2, nullptr);
        EXPECT_EQ(control().live_host_allocations, 1U);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        runner.release_host_transfer_staging(0);

        // Healthy finalize frees the live slot pinned buffer without growing retired_pinned_host_storage_.
        runner.shrink_retired_pinned();
        EXPECT_EQ(runner.retired_pinned_capacity(), 0U);
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(runner.retired_pinned_capacity(), 0U);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // 2. Kernel mode must refuse pinned host transfer staging (borrowed ACL context).
    {
        PinnedSchedulerRunner runner;
        runner.latch_kernel_mode();
        void *h = reinterpret_cast<void *>(0x1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &h), -1);
        EXPECT_EQ(h, nullptr);
        EXPECT_EQ(control().live_host_allocations, 0U);
        ASSERT_EQ(runner.finalize(), 0);
    }

    // 3. Deterministic two-thread contention on shared slot 0: while Thread A holds
    //    the checkout, Thread B's growing acquire returns busy without rtFreeHost.
    {
        PinnedSchedulerRunner runner;
        std::promise<void> slot_acquired;
        auto slot_acquired_fut = slot_acquired.get_future();
        std::promise<void> allow_release;
        auto allow_release_fut = allow_release.get_future();

        void *thread_a_ptr = nullptr;
        int thread_a_rc = -1;
        bool release_signaled = false;
        std::thread holder([&]() {
            thread_a_rc = runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &thread_a_ptr);
            slot_acquired.set_value();
            if (thread_a_rc == 0) {
                std::memset(thread_a_ptr, 0x5A, 4096);
                allow_release_fut.wait();
                runner.release_host_transfer_staging(0);
            }
        });
        const auto join_holder = RAIIScopeGuard([&] {
            if (!release_signaled) {
                release_signaled = true;
                allow_release.set_value();
            }
            if (holder.joinable()) holder.join();
        });

        ASSERT_EQ(slot_acquired_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        ASSERT_EQ(thread_a_rc, 0);
        ASSERT_NE(thread_a_ptr, nullptr);
        void *contended_ptr = reinterpret_cast<void *>(0x1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 32768, alignof(std::max_align_t), &contended_ptr), -1);
        EXPECT_EQ(contended_ptr, nullptr);
        EXPECT_EQ(control().live_host_allocations, 1U);

        release_signaled = true;
        allow_release.set_value();
        holder.join();

        void *grown_ptr = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 32768, alignof(std::max_align_t), &grown_ptr), 0);
        ASSERT_NE(grown_ptr, nullptr);
        EXPECT_EQ(control().live_host_allocations, 1U);
        runner.release_host_transfer_staging(0);
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // 4. Growth with failing rtFreeHost on the superseded generation retires it for reclaim,
    //    and double-fault allocation (non-null candidate + failing rtFreeHost) retains until finalize retry.
    {
        PinnedSchedulerRunner runner;
        void *h0 = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &h0), 0);
        void *old_raw = runner.slot_transfer_staging(0)->pinned_storage;
        ASSERT_NE(old_raw, nullptr);
        runner.release_host_transfer_staging(0);

        control().selected_host_free = old_raw;
        control().selected_host_free_rc = -4509;
        void *h1 = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 8192, alignof(std::max_align_t), &h1), 0);
        ASSERT_NE(h1, nullptr);
        runner.release_host_transfer_staging(0);
        EXPECT_EQ(control().live_host_allocations, 2U);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);

        control().selected_host_free = nullptr;
        control().selected_host_free_rc = 0;
        ASSERT_EQ(runner.reclaim_prepared(), 0);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_alloc_rc = -4510;
        control().host_alloc_failure_with_storage = true;
        control().host_free_rc = -4511;
        void *h_fail = nullptr;
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 32768, alignof(std::max_align_t), &h_fail), -4511);
        EXPECT_EQ(h_fail, nullptr);
        EXPECT_EQ(control().live_host_allocations, 2U);
        EXPECT_EQ(runner.retired_pinned_count(), 1U);

        // First finalize retries rtFreeHost and reports failure while retaining ownership.
        EXPECT_EQ(runner.finalize(), -4511);
        EXPECT_EQ(control().live_host_allocations, 2U);

        // Second finalize after rtFreeHost recovers frees both live and retained pinned blocks.
        control().host_free_rc = 0;
        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // 5. Quarantined runner rejects acquisition and abandons pinned storage without rtFreeHost
    //    on confirmed fatal teardown (finalize_common_impl(true)).
    {
        PinnedSchedulerRunner runner;
        void *h = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &h), 0);
        ASSERT_NE(h, nullptr);
        void *abandoned_raw = runner.slot_transfer_staging(0)->pinned_storage;
        ASSERT_NE(abandoned_raw, nullptr);
        runner.release_host_transfer_staging(0);
        EXPECT_EQ(control().live_host_allocations, 1U);

        runner.mark_device_unusable(-507018);
        void *h_rejected = reinterpret_cast<void *>(0x1);
        EXPECT_EQ(runner.acquire_host_transfer_staging(0, 2048, alignof(std::max_align_t), &h_rejected), -1);
        EXPECT_EQ(h_rejected, nullptr);

        runner.simulate_confirmed_fatal_reset();
        control().host_free_rc = -9999;  // Must not be called during abandon teardown.
        EXPECT_EQ(runner.finalize_abandoning(), 0);
        EXPECT_EQ(runner.slot_transfer_staging(0), nullptr);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 1U);

        // Release the stub's malloc backing after verifying abandon skipped rtFreeHost.
        control().host_free_rc = 0;
        ASSERT_EQ(rtFreeHost(abandoned_raw), 0);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }

    // 6. Direct abandon_scheduler_state_storage() also abandons host_transfer_staging_ without rtFreeHost.
    {
        PinnedSchedulerRunner runner;
        void *h = nullptr;
        ASSERT_EQ(runner.acquire_host_transfer_staging(0, 4096, alignof(std::max_align_t), &h), 0);
        ASSERT_NE(h, nullptr);
        void *abandoned_raw = runner.slot_transfer_staging(0)->pinned_storage;
        ASSERT_NE(abandoned_raw, nullptr);
        runner.release_host_transfer_staging(0);
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_free_rc = -9999;
        runner.abandon_scheduler_storage();
        EXPECT_EQ(runner.slot_transfer_staging(0), nullptr);
        EXPECT_EQ(runner.retired_pinned_count(), 0U);
        EXPECT_EQ(control().live_host_allocations, 1U);

        control().host_free_rc = 0;
        ASSERT_EQ(rtFreeHost(abandoned_raw), 0);
        EXPECT_EQ(control().live_host_allocations, 0U);
        ASSERT_EQ(runner.finalize(), 0);
    }
}

extern thread_local size_t refuse_host_allocation_after;
extern thread_local size_t refused_host_allocation_count;

TEST_F(NativeAdmissionTest, CopyBackPlanningBadAllocFallsBackDirectAndPreservesWorkspaceReuse) {
    const auto alloc_guard = RAIIScopeGuard([] {
        refuse_host_allocation_after = std::numeric_limits<size_t>::max();
    });

    // Under a tight 4096 B slot budget with two 1 B OUT tensors at dev and
    // dev + 1024 holding 11 and 22, inject std::bad_alloc at each planning and
    // pinned-staging operator new site (fail_after = 0..5). Copy-back must fall
    // back to zero-allocation direct D2H without throwing, deliver [11, 22],
    // record BindingsReleased, release pinned staging, keep zero blocks
    // quarantined, and let the next 4096 B acquisition reuse dev.
    for (size_t fail_after = 0; fail_after < 6; ++fail_after) {
        PinnedSchedulerRunner runner;
        WorkspaceManager workspace;
        std::vector<void *> raw_blocks;
        const auto free_blocks = RAIIScopeGuard([&] {
            for (void *b : raw_blocks)
                std::free(b);
        });
        WorkspaceManager::Backend backend{};
        backend.ctx = &raw_blocks;
        backend.acquire = [](void *ctx, size_t bytes) -> void * {
            void *ptr = std::malloc(bytes);
            if (ptr != nullptr) static_cast<std::vector<void *> *>(ctx)->push_back(ptr);
            return ptr;
        };
        backend.release = [](void *, void *, int *platform_rc) -> WorkspaceManager::ReleaseOutcome {
            if (platform_rc != nullptr) *platform_rc = 0;
            return WorkspaceManager::ReleaseOutcome::Freed;
        };
        ASSERT_TRUE(workspace.configure(backend));
        ASSERT_TRUE(workspace.set_limit(4096));

        const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);
        auto run1 = std::make_shared<WorkspaceRun>();
        void *dev = workspace.acquire(region, run1, 4096);
        ASSERT_NE(dev, nullptr);
        workspace.note_published(region, dev);
        workspace.note_run_fact(run1, WorkspaceManager::RunFact::Launched);
        workspace.note_run_fact(run1, WorkspaceManager::RunFact::DrainProvedComplete);

        auto *dev_bytes = static_cast<uint8_t *>(dev);
        std::memset(dev_bytes, 0, 4096);
        dev_bytes[0] = 11;
        dev_bytes[1024] = 22;

        uint8_t out0 = 0;
        uint8_t out1 = 0;
        ChipStorageTaskArgs args;
        const uint32_t shape[]{1};
        for (auto *ptr : {&out0, &out1}) {
            ChipTensor tensor;
            tensor.init_external(ptr, 1, shape, 1, DataType::UINT8, AddressSpace::HOST);
            tensor.tag = TensorArgType::OUTPUT_EXISTING;
            args.add_tensor(tensor);
        }
        HostTensorTransfers transfers;
        transfers.bind(args);

        HostApiOps ops{};
        ops.copy_from_device = [](void *, void *host, const void *src, size_t bytes) -> int {
            std::memcpy(host, src, bytes);
            return 0;
        };
        ops.acquire_host_transfer_staging = [](void *ctx, uint32_t slot, size_t bytes, size_t alignment,
                                               void **host_out) -> int {
            try {
                return static_cast<PinnedSchedulerRunner *>(ctx)->acquire_host_transfer_staging(
                    slot, bytes, alignment, host_out
                );
            } catch (...) {
                if (host_out != nullptr) *host_out = nullptr;
                return -1;
            }
        };
        ops.release_host_transfer_staging = [](void *ctx, uint32_t slot) {
            static_cast<PinnedSchedulerRunner *>(ctx)->release_host_transfer_staging(slot);
        };
        HostApi api(&runner, 0, 0, &ops);

        bool threw = false;
        int copy_rc = -1;
        bool bindings_recorded = false;
        const size_t refused_before = refused_host_allocation_count;
        try {
            refuse_host_allocation_after = fail_after;
            copy_rc = simpler::host_transfer::copy_back_retained_temp_outputs(
                transfers,
                [dev_bytes](int index) {
                    return dev_bytes + index * 1024;
                },
                &api, dev, 4096
            );
            refuse_host_allocation_after = std::numeric_limits<size_t>::max();
            workspace.note_run_fact(run1, WorkspaceManager::RunFact::BindingsReleased);
            bindings_recorded = true;
        } catch (...) {
            refuse_host_allocation_after = std::numeric_limits<size_t>::max();
            threw = true;
        }
        workspace.note_run_fact(run1, WorkspaceManager::RunFact::ContextDestroyed);

        EXPECT_GT(refused_host_allocation_count, refused_before) << "fail_after=" << fail_after;
        EXPECT_FALSE(threw) << "fail_after=" << fail_after;
        EXPECT_EQ(copy_rc, 0) << "fail_after=" << fail_after;
        EXPECT_TRUE(bindings_recorded) << "fail_after=" << fail_after;
        EXPECT_EQ(out0, 11) << "fail_after=" << fail_after;
        EXPECT_EQ(out1, 22) << "fail_after=" << fail_after;
        EXPECT_FALSE(runner.storage_in_use()) << "fail_after=" << fail_after;

        SimplerWorkspaceReport report{};
        ASSERT_TRUE(workspace.report(&report));
        EXPECT_EQ(report.relinquished_bytes, 0u) << "fail_after=" << fail_after;
        EXPECT_EQ(report.live_blocked, 0u) << "fail_after=" << fail_after;

        // Next run under the exact same 4096 B budget must reuse the block cleanly.
        auto run2 = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal refusal = WorkspaceManager::AcquireRefusal::None;
        void *dev2 = workspace.acquire(region, run2, 4096, &refusal);
        EXPECT_EQ(refusal, WorkspaceManager::AcquireRefusal::None) << "fail_after=" << fail_after;
        EXPECT_EQ(dev2, dev) << "fail_after=" << fail_after;

        workspace.note_run_fact(run2, WorkspaceManager::RunFact::NoDeviceSubmission);
        workspace.note_run_fact(run2, WorkspaceManager::RunFact::BindingsReleased);
        workspace.note_run_fact(run2, WorkspaceManager::RunFact::ContextDestroyed);
        ASSERT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().live_host_allocations, 0U);
    }
}

#if defined(SIMPLER_TEST_HAS_A5_AICPU_CACHE)
TEST_F(NativeAdmissionTest, A5TwoSlotLaunchPlanSnapshotSurvivesConcurrentDrainRecoveryAndRejectsSubsequentWork) {
    ASSERT_EXIT(
        {
            struct A5TwoSlotLaunchPlanCacheRunner final : public Runner {
                std::atomic<bool> device_unusable{false};
                std::atomic<int> probe_calls{0};
                std::atomic<int> plan_builds{0};
                std::atomic<int> inject_slot0_drain_error{0};
                std::atomic<bool> hold_slot1_after_acquire{false};
                simpler::a5::AicpuLaunchStateCache cache;
                simpler::a5::AicpuTopology test_topology{};

                std::promise<bool> slot1_acquired;
                std::promise<void> release_slot1;
                std::future<bool> slot1_ready = slot1_acquired.get_future();
                std::future<void> allow_slot1 = release_slot1.get_future();
                std::atomic<bool> slot1_notified{false};
                std::atomic<bool> slot1_released{false};
                std::atomic<bool> slot1_release_timed_out{false};

                void notify_slot1_ready(bool parked) noexcept {
                    if (!slot1_notified.exchange(true, std::memory_order_acq_rel)) {
                        try {
                            slot1_acquired.set_value(parked);
                        } catch (...) {}
                    }
                }

                void signal_release_slot1() noexcept {
                    if (!slot1_released.exchange(true, std::memory_order_acq_rel)) {
                        try {
                            release_slot1.set_value();
                        } catch (...) {}
                    }
                }

                std::vector<int32_t> slot1_observed_allowed_cpus;
                std::string slot1_observed_soc_name;
                int32_t slot1_observed_active_count{0};
                int32_t slot1_observed_launch_count{0};
                size_t slot1_observed_sched_cpu_count{0};

                A5TwoSlotLaunchPlanCacheRunner() {
                    test_topology.soc_name = "Ascend950PR_two_slot";
                    test_topology.source = simpler::a5::AicpuTopologySource::kDriver;
                    test_topology.scenario_type = simpler::a5::AicpuScenarioType::kFg;
                    for (int32_t cpu = 0; cpu < 8; ++cpu) {
                        test_topology.os_schedulable_cpus.push_back(
                            simpler::a5::AicpuLogicalCpu{cpu, cpu, 0, cpu / 2, cpu / 4}
                        );
                    }
                    test_topology.device_occupancy.occupy = 0xffU;
                    test_topology.device_occupancy.occupy_valid = true;
                }

                bool can_accept_run() const override { return !device_unusable.load(std::memory_order_acquire); }
                bool ready_to_join_launch() const override { return can_accept_run(); }

                void mark_device_unusable(int rc) override {
                    device_unusable.store(true, std::memory_order_release);
                    quarantine_rc = rc;
                    ++quarantine_calls;
                }

                void recover_device_or_mark_unusable(int rc) override {
                    mark_device_unusable(rc);
                    recovery_rc = rc;
                    ++recovery_calls;
                    cache.clear();
                }

                int prepare_execution(
                    Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
                    std::unique_ptr<PreparedExecution> *out
                ) override {
                    if (!can_accept_run()) return PTO_RUNTIME_ERR_INTERNAL;
                    std::shared_ptr<const simpler::a5::CachedAicpuLaunchState> launch_state;
                    const int plan_rc = cache.acquire_launch_state(
                        launch_state,
                        [this](simpler::a5::AicpuTopology &topology) -> int {
                            probe_calls.fetch_add(1, std::memory_order_relaxed);
                            topology = test_topology;
                            return 0;
                        },
                        [this](const simpler::a5::AicpuTopology &topology, simpler::a5::AicpuLaunchPlan &plan) -> int {
                            plan_builds.fetch_add(1, std::memory_order_relaxed);
                            std::string err;
                            return simpler::a5::build_aicpu_launch_plan(topology, plan, err) ? 0 :
                                                                                               PTO_RUNTIME_ERR_INTERNAL;
                        },
                        [this]() {
                            return device_unusable.load(std::memory_order_acquire);
                        }
                    );
                    if (plan_rc != 0 || launch_state == nullptr) {
                        return plan_rc != 0 ? plan_rc : PTO_RUNTIME_ERR_INTERNAL;
                    }

                    if (slot == 1 && hold_slot1_after_acquire.exchange(false, std::memory_order_acq_rel)) {
                        notify_slot1_ready(true);
                        if (allow_slot1.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                            slot1_release_timed_out.store(true, std::memory_order_release);
                            return PTO_RUNTIME_ERR_INTERNAL;
                        }
                    }

                    const auto &topology = launch_state->topology;
                    const auto &launch_plan = launch_state->plan;
                    const auto &allowed = launch_plan.allowed_cpus;
                    const size_t cap = runtime.aicpu_allowed_cpus_capacity();
                    if (allowed.size() > cap) return PTO_RUNTIME_ERR_INTERNAL;
                    int32_t *allowed_cpus = runtime.get_aicpu_allowed_cpus();
                    for (size_t i = 0; i < allowed.size(); ++i)
                        allowed_cpus[i] = allowed[i];
                    runtime.set_aicpu_allowed_cpu_count(static_cast<int32_t>(allowed.size()));
                    runtime.set_aicpu_launch_count(launch_plan.launch_count);
                    runtime.set_aicpu_thread_num(launch_plan.effective_active_count);
                    if (slot == 1) {
                        slot1_observed_allowed_cpus = allowed;
                        slot1_observed_soc_name = topology.soc_name;
                        slot1_observed_active_count = launch_plan.effective_active_count;
                        slot1_observed_launch_count = launch_plan.launch_count;
                        slot1_observed_sched_cpu_count = topology.os_schedulable_cpus.size();
                    }
                    return Runner::prepare_execution(runtime, config, slot, identity, out);
                }

                DrainOutcome drain_execution(ActiveExecution &active) override {
                    const int injected = inject_slot0_drain_error.load(std::memory_order_acquire);
                    if (injected != 0 && active.prepared != nullptr && active.prepared->pipeline_slot == 0) {
                        ++drain_calls;
                        recover_device_or_mark_unusable(injected);
                        return DrainOutcome::device_error(injected);
                    }
                    return Runner::drain_execution(active);
                }
            };

            auto run_case = []() {
                A5TwoSlotLaunchPlanCacheRunner runner;
                simpler::a5::AicpuLaunchPlan expected_plan;
                std::string expected_err;
                ASSERT_TRUE(simpler::a5::build_aicpu_launch_plan(runner.test_topology, expected_plan, expected_err));
                ASSERT_FALSE(expected_plan.allowed_cpus.empty());

                // Slot 0 warms the cached AICPU launch state and launches onto the device.
                Attempt slot0(runner, 0, 5001);
                slot0.args.tensor(0).address_space = AddressSpace::DEVICE;
                slot0.args.tensor(0).transfer = TensorTransfer::NONE;
                ASSERT_EQ(slot0.prepare(), 0);
                ASSERT_EQ(simpler_launch_run(&runner, slot0.storage), 0);
                EXPECT_TRUE(runner.cache.has_cached_launch_state());
                EXPECT_EQ(runner.cache.generation(), 0u);
                EXPECT_EQ(runner.probe_calls.load(), 1);
                EXPECT_EQ(runner.plan_builds.load(), 1);

                // Thread B prepares slot 1 and blocks deterministically right after
                // acquiring the immutable snapshot, before reading allowed_cpus/topology.
                Attempt slot1(runner, 1, 5002);
                slot1.args.tensor(0).address_space = AddressSpace::DEVICE;
                slot1.args.tensor(0).transfer = TensorTransfer::NONE;
                runner.hold_slot1_after_acquire.store(true, std::memory_order_release);

                std::atomic<int> slot1_prepare_rc{-1};
                std::thread slot1_thread([&]() {
                    auto notify_on_exit = RAIIScopeGuard([&] {
                        runner.notify_slot1_ready(false);
                    });
                    try {
                        slot1_prepare_rc.store(slot1.prepare(), std::memory_order_release);
                    } catch (...) {
                        slot1_prepare_rc.store(PTO_RUNTIME_ERR_INTERNAL, std::memory_order_release);
                    }
                });
                auto join_slot1 = RAIIScopeGuard([&] {
                    runner.signal_release_slot1();
                    if (slot1_thread.joinable()) slot1_thread.join();
                });
                if (runner.slot1_ready.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                    ADD_FAILURE() << "Timed out waiting for slot 1 prepare to acquire launch state snapshot";
                    runner.signal_release_slot1();
                    std::fflush(stdout);
                    std::fflush(stderr);
                    std::_Exit(1);
                }
                ASSERT_TRUE(runner.slot1_ready.get())
                    << "slot 1 prepare exited before parking after snapshot acquire (rc="
                    << slot1_prepare_rc.load(std::memory_order_acquire) << ")";

                // Thread A injects slot 0's drain failure -> Program recovery poisons
                // the runner and clears the shared cache while thread B is still parked.
                runner.inject_slot0_drain_error.store(-507018, std::memory_order_release);
                EXPECT_EQ(simpler_wait_run(&runner, slot0.storage), -507018);
                EXPECT_FALSE(runner.can_accept_run());
                EXPECT_FALSE(runner.cache.has_cached_launch_state());
                EXPECT_EQ(runner.cache.generation(), 1u);

                // Release thread B: its retained immutable snapshot must remain valid
                // and uncorrupted throughout its read of allowed_cpus and topology.
                runner.signal_release_slot1();
                slot1_thread.join();

                const int observed_slot1_prepare_rc = slot1_prepare_rc.load(std::memory_order_acquire);
                EXPECT_FALSE(runner.slot1_release_timed_out.load(std::memory_order_acquire));
                EXPECT_EQ(observed_slot1_prepare_rc, 0);
                EXPECT_EQ(runner.probe_calls.load(), 1);
                EXPECT_EQ(runner.plan_builds.load(), 1);
                EXPECT_EQ(runner.slot1_observed_allowed_cpus, expected_plan.allowed_cpus);
                EXPECT_EQ(runner.slot1_observed_soc_name, runner.test_topology.soc_name);
                EXPECT_EQ(runner.slot1_observed_active_count, expected_plan.effective_active_count);
                EXPECT_EQ(runner.slot1_observed_launch_count, expected_plan.launch_count);
                EXPECT_EQ(runner.slot1_observed_sched_cpu_count, runner.test_topology.os_schedulable_cpus.size());

                // Slot 1 cannot launch on the poisoned runner.
                if (observed_slot1_prepare_rc == 0) {
                    EXPECT_EQ(simpler_launch_run(&runner, slot1.storage), PTO_RUNTIME_ERR_INTERNAL);
                }

                // Subsequent work on the poisoned runner is rejected and never repopulates the cache.
                Attempt slot_after(runner, 0, 5003);
                slot_after.args.tensor(0).address_space = AddressSpace::DEVICE;
                slot_after.args.tensor(0).transfer = TensorTransfer::NONE;
                EXPECT_EQ(slot_after.prepare(), PTO_RUNTIME_ERR_INTERNAL);
                EXPECT_TRUE(slot_after.empty());
                EXPECT_FALSE(runner.cache.has_cached_launch_state());
                EXPECT_EQ(runner.probe_calls.load(), 1);
                EXPECT_EQ(runner.plan_builds.load(), 1);

                EXPECT_EQ(simpler_finalize_run(&runner, slot0.storage), -507018);
                EXPECT_EQ(simpler_finalize_run(&runner, slot1.storage), 0);
                // Exit before ~Runner() runs ordinary finalize_common() on the
                // intentionally quarantined device allocations from slot 0's failed drain.
                std::fflush(stdout);
                std::fflush(stderr);
                std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
            };

            run_case();
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}
#endif

}  // namespace native_admission_test
