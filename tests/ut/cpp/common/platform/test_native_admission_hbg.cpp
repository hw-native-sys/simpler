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
#include <cerrno>
#include <future>
#include <pthread.h>
#include <stdexcept>
#include <thread>
#if __has_include("aicpu_launch_state_cache.h")
#define SIMPLER_TEST_HAS_A5_AICPU_CACHE 1
#include "aicpu_launch_state_cache.h"
#endif
#ifdef CONTEXT_ARCH_A5
#include "device_runner.h"
#endif
#include "aicpu/hbg_execution_image.h"
#include "aicpu/runtime_launch_view.h"
#include "host/platform_compile_info.h"
#include "acl/acl.h"
#include "common/support/native_run_execution_peer.h"
#include "fixture.h"
#include "host_log.h"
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
    explicit HeapLeaseRunner(AdmissionMode mode, bool managed_workspace = true) :
        Runner(managed_workspace, mode) {}
    size_t heap_leases() const { return heap_pool_->live_leases(); }
    size_t arena_bank_count() const { return arena_banks_.size(); }
    size_t heap_allocations() const { return heap_pool_->allocation_count(); }
    size_t heap_capacity() const { return heap_pool_->capacity(); }
    size_t retired_heaps() const { return heap_pool_->retired_count(); }
    void *heap_raw() const { return heap_pool_->current_raw(); }
    bool workspace_owns(void *raw) const { return workspace_.owns(raw); }
    WorkspaceManager::BackingIdentity heap_backing_identity() {
        return workspace_.retain_backing(heap_pool_->current_raw());
    }
    ScratchPool &heap_pool() { return *heap_pool_; }
    std::shared_ptr<ScratchPool> heap_pool_ptr() { return heap_pool_; }
    std::shared_ptr<ArenaRegion> runtime_pool_region(uint32_t bank_id) { return arena_bank(bank_id).runtime_pool; }
    void *gm_sm_raw(uint32_t bank_id) { return arena_bank(bank_id).gm_sm->arena.raw_backing(); }
    ScratchPool::Lease detach_heap_lease(uint32_t slot) { return take_heap_lease(slot); }
    void wrap_heap_release_observer(std::function<void(void *)> observer) {
        heap_release_observer_ = std::move(observer);
        heap_pool_ =
            std::make_shared<ScratchPool>(&arena_alloc_trampoline, &arena_free_trampoline, this, [this](void *raw) {
                if (heap_release_observer_) heap_release_observer_(raw);
                on_heap_released(raw);
            });
    }
    WorkspaceManager &workspace_ledger() { return workspace_; }
    AutoAdmissionState &raw_auto_admission() { return auto_admission_; }
    int call_claim_growth_permission(uint32_t slot) {
        return claim_growth_permission(slot, AutoAdmissionState::Phase::Committing);
    }
    std::function<void(void *)> heap_release_observer_;
    std::function<void(size_t)> heap_alloc_observer_;
    std::function<void(void *)> heap_post_alloc_observer_;
    std::function<void(void *)> heap_pre_free_observer_;
    std::function<void(void *)> heap_post_retire_observer_;
    std::function<void(void *)> gm_sm_post_free_observer_;
    void install_heap_alloc_observer(std::function<void(size_t)> observer) {
        heap_alloc_observer_ = std::move(observer);
        auto alloc_trampoline = [](void *ctx, size_t bytes) -> void * {
            auto *self = static_cast<HeapLeaseRunner *>(ctx);
            if (self->heap_alloc_observer_) self->heap_alloc_observer_(bytes);
            return self->acquire_arena_backing(bytes);
        };
        heap_pool_ = std::make_shared<ScratchPool>(alloc_trampoline, &arena_free_trampoline, this, [this](void *raw) {
            on_heap_released(raw);
        });
    }
    void install_heap_lifecycle_observers(
        std::function<void(void *)> post_alloc, std::function<void(void *)> pre_free,
        std::function<void(void *)> post_retire = {}
    ) {
        heap_post_alloc_observer_ = std::move(post_alloc);
        heap_pre_free_observer_ = std::move(pre_free);
        heap_post_retire_observer_ = std::move(post_retire);
        auto alloc_trampoline = [](void *ctx, size_t bytes) -> void * {
            auto *self = static_cast<HeapLeaseRunner *>(ctx);
            void *p = self->acquire_arena_backing(bytes);
            if (p != nullptr && self->heap_post_alloc_observer_) self->heap_post_alloc_observer_(p);
            return p;
        };
        auto free_trampoline = [](void *ctx, void *ptr) -> int {
            auto *self = static_cast<HeapLeaseRunner *>(ctx);
            if (ptr != nullptr && self->heap_pre_free_observer_) self->heap_pre_free_observer_(ptr);
            return self->release_arena_backing(ptr);
        };
        heap_pool_ = std::make_shared<ScratchPool>(alloc_trampoline, free_trampoline, this, [this](void *raw) {
            on_heap_released(raw);
            if (raw != nullptr && heap_post_retire_observer_) heap_post_retire_observer_(raw);
        });
    }
    void install_gm_sm_post_free_observer(uint32_t bank_id, std::function<void(void *)> post_free) {
        gm_sm_post_free_observer_ = std::move(post_free);
        auto free_trampoline = [](void *ctx, void *ptr) -> int {
            auto *self = static_cast<HeapLeaseRunner *>(ctx);
            const int rc = self->release_arena_backing(ptr);
            if (ptr != nullptr && self->gm_sm_post_free_observer_) self->gm_sm_post_free_observer_(ptr);
            return rc;
        };
        arena_bank(bank_id).gm_sm = std::make_shared<ArenaRegion>(&arena_alloc_trampoline, free_trampoline, this);
    }
    struct BankAllocHookCtx {
        HeapLeaseRunner *runner{nullptr};
        uint32_t bank_id{0};
    };
    void intercept_runtime_pool_alloc(uint32_t bank_id, std::function<void *()> hook) {
        ASSERT_LT(bank_id, runtime_pool_hooks_.size());
        runtime_pool_hooks_[bank_id] = std::move(hook);
        runtime_pool_hook_ctxs_[bank_id] = {this, bank_id};
        auto alloc_trampoline = [](void *ctx, size_t bytes) -> void * {
            auto *h = static_cast<BankAllocHookCtx *>(ctx);
            auto &fn = h->runner->runtime_pool_hooks_[h->bank_id];
            return fn ? fn() : h->runner->acquire_arena_backing(bytes);
        };
        auto free_trampoline = [](void *ctx, void *ptr) -> int {
            auto *h = static_cast<BankAllocHookCtx *>(ctx);
            return h->runner->release_arena_backing(ptr);
        };
        arena_bank(bank_id).runtime_pool =
            std::make_shared<ArenaRegion>(alloc_trampoline, free_trampoline, &runtime_pool_hook_ctxs_[bank_id]);
    }
    void clear_runtime_pool_hooks() {
        for (auto &fn : runtime_pool_hooks_)
            fn = {};
    }
    std::array<std::function<void *()>, 16> runtime_pool_hooks_{};
    std::array<BankAllocHookCtx, 16> runtime_pool_hook_ctxs_{};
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
    ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, runner.heap_capacity(), 0, 4096), 0);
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
    ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, runner.heap_capacity(), 0, 4096), 0);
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

static int trace_refused_prepare(Attempt &attempt, bool retry) {
    using simpler::log::LogLevel;
    auto &logger = HostLogger::get_instance();
    const auto previous = static_cast<LogLevel>(logger.level());
    auto restore = RAIIScopeGuard([&] {
        logger.set_level(previous, true);
    });
    logger.set_level(LogLevel::TIMING, true);
    testing::internal::CaptureStderr();
    const int rc = attempt.prepare();
    EXPECT_TRUE(logger.flush());
    const auto records = testing::internal::GetCapturedStderr();
    const auto root = records.find(" name=chip.run ");
    EXPECT_NE(root, std::string::npos) << records;
    if (root != std::string::npos) {
        const auto line = records.substr(root, records.find('\n', root) - root);
        EXPECT_NE(line.find(" dispatch_id=" + std::to_string(attempt.descriptor.dispatch_id)), std::string::npos);
        EXPECT_EQ(line.find(" retry=1") != std::string::npos, retry) << line;
    }
    return rc;
}

TEST_F(NativeAdmissionTest, RealHbgCallbackAndOwnedInputsSurviveNativeParkExactlyOnce) {
    Runner runner;
    ASSERT_EQ(staging(runner, 0, 20 * kUnit), 0);
    launched(runner, 0);
    refuse_after_callback = true;
    Attempt candidate(runner, 1, 20);
    diagnostics(candidate);
    ASSERT_EQ(trace_refused_prepare(candidate, true), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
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
        EXPECT_EQ(trace_refused_prepare(refused, c.prepare_rc == PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE), c.prepare_rc);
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
                EXPECT_EQ(simpler_query_run_cleanup(&runner, run.storage), SIMPLER_RUN_CLEANUP_UNKNOWN);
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
    EXPECT_EQ(simpler_query_run_cleanup(&runner, run.storage), SIMPLER_RUN_CLEANUP_RELEASED);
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

TEST_F(NativeAdmissionTest, ParkedProgramInputIsUploadedOnlyAfterResumeAndLaunch) {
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
        EXPECT_EQ(snapshot_copies(), 0);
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
        EXPECT_EQ(snapshot_copies(), 0);
        ASSERT_EQ(simpler_launch_run(&runner, candidate.storage), 0);
        EXPECT_EQ(*dst, cancel ? 9 : 7);
        EXPECT_EQ(snapshot_copies(), cancel ? 0 : 1);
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
    size_t heap_allocations() const { return heap_pool_->allocation_count(); }
    size_t heap_capacity() const { return heap_pool_->capacity(); }
    size_t retired_heaps() const { return heap_pool_->retired_count(); }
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
    const auto report = simpler_finalize_run_with_origin(&runner, run.storage, nullptr, 0);
    EXPECT_EQ(report.code, -4872);
    EXPECT_FALSE(report.replace_wait_error);
    EXPECT_EQ(runner.native_run_claim_count(), 1u);
    control().stream_sync_rc = 0;
    const auto retry = simpler_finalize_run_with_origin(&runner, run.storage, nullptr, 0);
    EXPECT_EQ(retry.code, -4871);
    EXPECT_FALSE(retry.replace_wait_error);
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

TEST_F(NativeAdmissionTest, RetainedCaptureGrowthReclaimsSupersededHeapOnFinalize) {
    HbgImageCaptureRunner runner;
    runner.use_other_entry();
    ASSERT_EQ(runner.initialize_kernel(), 0);
    Attempt small_capture(runner, 0, 7091, 16);
    small_capture.caller_owned = true;
    small_capture.args.tensor(0).address_space = AddressSpace::DEVICE;
    small_capture.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(small_capture.prepare(), 0);
    void *small_heap = prepared_heap_base(small_capture);
    ASSERT_NE(small_heap, nullptr);
    const size_t small_cap = runner.heap_capacity();
    ASSERT_GT(small_cap, 0u);
    std::memset(small_heap, 0x5a, small_cap);
    int caller;

    auto cleanup = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, small_capture.storage);
    });
    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, small_capture.storage, &caller), 0);
    control().recording_active = false;
    ASSERT_EQ(runner.heap_leases(), 1u);
    ASSERT_EQ(runner.heap_allocations(), 1u);

    // A larger graph grows the shared heap while the retained capture keeps
    // its superseded generation pinned and untouched.
    Attempt larger_capture(runner, 0, 7092, 2048);
    larger_capture.caller_owned = true;
    larger_capture.args.tensor(0).address_space = AddressSpace::DEVICE;
    larger_capture.args.tensor(0).transfer = TensorTransfer::NONE;
    ASSERT_EQ(larger_capture.prepare(), 0);
    auto cleanup_larger = RAIIScopeGuard([&] {
        control().recording_active = false;
        (void)simpler_finalize_run(&runner, larger_capture.storage);
    });
    void *large_heap = prepared_heap_base(larger_capture);
    ASSERT_NE(large_heap, nullptr);
    EXPECT_NE(large_heap, small_heap);
    EXPECT_GT(runner.heap_capacity(), small_cap);
    EXPECT_EQ(runner.heap_allocations(), 2u);
    EXPECT_EQ(runner.retired_heaps(), 1u);
    EXPECT_EQ(runner.heap_leases(), 2u);
    const std::vector<unsigned char> expected_small(small_cap, 0x5a);
    EXPECT_EQ(std::memcmp(small_heap, expected_small.data(), expected_small.size()), 0);

    control().recording_active = true;
    ASSERT_EQ(simpler_submit_run_on_stream(&runner, larger_capture.storage, &caller), 0);
    control().recording_active = false;

    const auto charged_with_both = runner.charged();
    // Finalizing the superseded capture immediately releases its generation
    // and returns its workspace bytes.
    ASSERT_EQ(simpler_finalize_run(&runner, small_capture.storage), 0);
    cleanup.dismiss();
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_LT(runner.charged(), charged_with_both);

    ASSERT_EQ(simpler_finalize_run(&runner, larger_capture.storage), 0);
    cleanup_larger.dismiss();
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_EQ(runner.heap_allocations(), 2u);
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
                ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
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
#ifdef CONTEXT_ARCH_A5
                EXPECT_EQ(attempt.prepare(), -4324);
#else
                EXPECT_EQ(attempt.prepare(), -4321);
#endif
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

namespace {

struct UnconfirmedResetGateRunner : public DeviceRunnerBase {
    std::atomic<bool> poisoned{false};
    UnconfirmedResetGateRunner() {
        device_id_ = 0;
        timeout_configuration_rc_ = 0;
        EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    }
    bool can_accept_run() const override { return !poisoned.load(std::memory_order_acquire); }
    void mark_device_unusable(int) override { poisoned.store(true, std::memory_order_release); }
    void recover_device_or_mark_unusable(int) override { poisoned.store(true, std::memory_order_release); }
    bool supports_execution_gate() const override { return true; }
    int bind_execution_gate(PreparedExecution &) override { return 0; }
    int prepare_execution(
        Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &, std::unique_ptr<PreparedExecution> *
    ) override {
        return 0;
    }
    void abandon_prepared_execution(PreparedExecution &) noexcept override {}
    int poll_execution(const ActiveExecution &) override { return 0; }
    DrainOutcome drain_execution(ActiveExecution &) override { return DrainOutcome{}; }
    LaunchTransactionResult launch_execution_impl(PreparedExecution &, LaunchPermit) override { return {}; }
    int finalize_impl() override {
        begin_fatal_close();
        return -500;
    }
    int call_prepare_execution_gate(PreparedExecution &prepared) { return prepare_execution_gate(prepared); }
    int call_retire_execution_gate(PreparedExecution &prepared, bool complete) {
        return retire_execution_gate(prepared, complete);
    }
    void poison_with(int rc) { note_device_unusable(rc); }
};

struct RecoveringResetRunner : public Runner {
    explicit RecoveringResetRunner(bool managed_workspace = false, AdmissionMode mode = AdmissionMode::FixedGrant) :
        Runner(managed_workspace, mode) {
        EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    }
    int finalize_impl() override {
        if (can_accept_run()) {
            const int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
        if (terminal_reset_confirmed()) return 0;
        begin_fatal_close();
        device_health_.retire_generation();
        const int rc = abandon_common_after_device_failure();
        if (rc == 0) device_id_ = -1;
        return rc;
    }
    int call_acquire_host_transfer_staging(uint32_t slot, size_t bytes, void **host_out) {
        return acquire_host_transfer_staging(slot, bytes, alignof(std::max_align_t), host_out);
    }
    void call_release_host_transfer_staging(uint32_t slot) { release_host_transfer_staging(slot); }
    int call_reclaim_prepared_storage() { return reclaim_prepared_storage(); }
    bool try_retain_current_heap(size_t bytes, ScratchPool::Lease *lease_out) {
        return heap_pool_ && heap_pool_->try_acquire_existing(bytes, lease_out);
    }
    void release_heap_lease(ScratchPool::Lease lease) {
        if (heap_pool_) heap_pool_->release(lease);
    }
    size_t retired_heap_count() const { return heap_pool_ ? heap_pool_->retired_count() : 0u; }
    int call_acquire_scheduler_state_storage(
        uint32_t slot, size_t bytes, size_t alignment, void **dev_out, void **host_out,
        SchedulerStorageKind kind = SchedulerStorageKind::Execution, std::shared_ptr<void> *sample_owner = nullptr
    ) {
        return acquire_scheduler_state_storage(slot, bytes, alignment, dev_out, host_out, kind, sample_owner);
    }
    void *alloc_raw_device(size_t bytes) { return mem_alloc_.alloc(bytes); }
    void seed_chip_callable(uint64_t hash, void *ptr, size_t bytes) {
        chip_callable_buffers_[hash] = ChipCallableBuffer{reinterpret_cast<uint64_t>(ptr), ptr, bytes, 1};
    }
    PreparedSubmissionStorage &slot_storage(uint32_t slot) { return *submission_storage_[slot]; }
    MemoryAllocator &raw_allocator() { return mem_alloc_; }
    ReportedPool &raw_reported_pool() { return reported_pool_; }
    int call_release_submission_storage(PreparedSubmissionStorage &storage, bool abandon) {
        return release_submission_storage(storage, abandon);
    }
    void seed_retired_pinned(void *ptr, size_t bytes) {
        auto s = std::make_shared<AlignedImageStorage>();
        s->pinned_storage = ptr;
        s->pinned_capacity = bytes;
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        retired_pinned_host_storage_.push_back(std::move(s));
    }
    void seed_retired_scheduler(std::shared_ptr<RetainedSchedulerStorage> sched) {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        retired_prepared_schedulers_.push_back(std::move(sched));
    }
    void poison_with(int rc) { note_device_unusable(rc); }
    WorkspaceManager &raw_workspace() { return workspace_; }
    int call_init_runtime_args_with_metadata(Runtime &runtime, KernelArgsHelper &ka, SlotPersistentArgs &slot) {
        return init_runtime_args_with_metadata(runtime, ka, slot);
    }
    int call_ensure_device_run_result_region(
        const NativeRunIdentity &id, KernelArgsHelper &ka, const DfxRunConfig &dfx = {}, bool errors_only = false
    ) {
        return ensure_device_run_result_region(id, ka, dfx, errors_only);
    }
    int call_finalize_common() { return finalize_common(); }
    int call_recover_failed_close(int rc) { return recover_failed_close(rc); }
    int call_prepare_spare_submission_storage() { return prepare_spare_submission_storage(); }
    int call_allocate_program_input(size_t bytes, size_t alignment, std::shared_ptr<void> &out) {
        return allocate_program_input(bytes, alignment, out);
    }
    void seed_persistent_streams(rtStream_t aicpu, rtStream_t aicore) {
        stream_aicpu_ = aicpu;
        stream_aicore_ = aicore;
    }
    void seed_host_view(void *alloc_base, size_t bytes, void *host_view) {
        child_memory_host_views_.insert(alloc_base, bytes, host_view);
    }
    int call_release_child_memory_host_views(simpler::DeviceReleaseOutcome *outcome_out = nullptr) {
        return release_child_memory_host_views(outcome_out);
    }
    int
    call_release_device_run_result(const OnboardRunResultHandle &result, bool last_use_proved, bool observed_success) {
        return release_device_run_result(result, last_use_proved, observed_success);
    }
    OnboardRunResultHandle seed_outstanding_evidence_result(uint32_t slot) {
        auto res = std::make_shared<OnboardRunResult>(slot);
        EXPECT_EQ(reported_pool_.acquire(slot, sizeof(NativeInvocationResultStorage), res->lease), 0);
        res->lease.mark_initialized();
        res->retain_evidence = true;
        std::lock_guard<std::mutex> lock(run_result_mu_);
        outstanding_results_.insert(res);
        return res;
    }
    size_t spare_submission_count() const { return spare_submission_storage_.size(); }
    int call_clear_temporary_buffer() { return clear_temporary_buffer(); }
    int call_release_scheduler_state_storage() { return release_scheduler_state_storage(); }
    int call_acquire_retained_temp(uint32_t slot, size_t bytes, void **addr_out, size_t *size_out) {
        return acquire_retained_temp(slot, bytes, addr_out, size_out);
    }
    void seed_shared_scheduler(std::shared_ptr<RetainedSchedulerStorage> sched) {
        shared_scheduler_state_ = std::move(sched);
    }
    void *call_acquire_arena_backing(size_t bytes) { return acquire_arena_backing(bytes); }
    int call_allocate_required_pinned_host(void **ptr, size_t bytes, int (*alloc_fn)(void **, size_t)) {
        return allocate_required_pinned_host(ptr, bytes, alloc_fn);
    }
    bool enable_execution_gate{false};
    bool supports_execution_gate() const override { return enable_execution_gate; }
    int call_prepare_execution_gate(DeviceRunnerBase::PreparedExecution &prepared) {
        enable_execution_gate = true;
        if (device_id_ < 0) device_id_ = 0;
        if (timeout_config_.stream_sync_timeout_ms <= 0) timeout_config_.stream_sync_timeout_ms = 1000;
        return prepare_execution_gate(prepared);
    }
    int bind_execution_gate(PreparedExecution &prepared) override {
        if (enable_execution_gate) return 0;
        return Runner::bind_execution_gate(prepared);
    }
    int call_retire_execution_gate(DeviceRunnerBase::PreparedExecution &prepared, bool complete) {
        return retire_execution_gate(prepared, complete);
    }
    int call_initialize_program_device() {
        if (device_id_ < 0) device_id_ = 0;
        return initialize_program_device();
    }
    int call_acquire_transfer_storage(uint32_t slot, size_t bytes, size_t alignment, void **out) {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return acquire_transfer_storage_locked(slot, bytes, alignment, out, nullptr);
    }
    mutable std::function<void()> can_accept_run_hook;
    bool can_accept_run() const override {
        if (can_accept_run_hook) can_accept_run_hook();
        return Runner::can_accept_run();
    }
    std::function<int()> reclaim_streams_hook;
    std::function<int(void *)> unmap_host_view_hook;
    std::function<
        int(Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &,
            std::unique_ptr<DeviceRunnerBase::PreparedExecution> *)>
        prepare_execution_hook;

protected:
    int reclaim_execution_streams() override {
        if (reclaim_streams_hook) return reclaim_streams_hook();
        return Runner::reclaim_execution_streams();
    }
    int unregister_device_memory_from_host(void *dev_ptr) override {
        if (unmap_host_view_hook) return unmap_host_view_hook(dev_ptr);
        return Runner::unregister_device_memory_from_host(dev_ptr);
    }
    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *out
    ) override {
        if (prepare_execution_hook) return prepare_execution_hook(runtime, config, slot, identity, out);
        return Runner::prepare_execution(runtime, config, slot, identity, out);
    }
};

void reset_pinned_transport_state() {
    auto &c = control();
    c.free_hook = {};
    c.copy_hook = {};
    c.host_alloc_hook = {};
    c.host_free_hook = {};
    c.stream_create_hook = {};
    c.stream_destroy_hook = {};
    c.get_current_context_rc = 0;
    c.get_current_context_hook = {};
    c.set_current_context_calls = 0;
    c.cnt_notify_release_hook = {};
    c.selected_host_free = nullptr;
    c.selected_host_free_rc = 0;
    c.selected_host_free_attempts = 0;
    c.host_free_rc = 0;
    c.host_alloc_rc = 0;
    c.host_alloc_failure_with_storage = false;
    c.event_destroy_hook = {};
    c.event_destroy_rc = 0;
    c.failed_allocation_bytes = 0;
    c.allocation_failure_rc = -12;
    c.allocation_failure_with_storage = false;
    native_admission_transport::release_provider_state();
    for (auto &entry : c.budgeted_pinned)
        std::free(entry.first);
    c.budgeted_pinned.clear();
    c.pinned_available = std::numeric_limits<size_t>::max();
}

}  // namespace

TEST_F(NativeAdmissionTest, DestroyingUnfinalizedUnmanagedRunnerNeverCallsPureVirtualOnArenaRelease) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    constexpr size_t kUnit = 4096;
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;

    struct UnfinalizedUnmanagedRunner final : public DeviceRunnerBase {
        bool poisoned{false};
        bool partial_launch_fault{false};
        UnfinalizedUnmanagedRunner() {
            device_id_ = 0;
            EXPECT_TRUE(set_run_resource_grant(2));
        }
        ~UnfinalizedUnmanagedRunner() override = default;
        bool can_accept_run() const override { return !poisoned; }
        void mark_device_unusable(int) override { poisoned = true; }
        void recover_device_or_mark_unusable(int) override { poisoned = true; }
        bool ready_to_join_launch() const override { return !poisoned; }
        int prepare_execution(
            Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &, std::unique_ptr<PreparedExecution> *
        ) override {
            return 0;
        }
        void abandon_prepared_execution(PreparedExecution &) noexcept override {}
        int poll_execution(const ActiveExecution &) override { return SIMPLER_NATIVE_RUN_POLL_COMPLETE; }
        DrainOutcome drain_execution(ActiveExecution &) override { return DrainOutcome::device_complete(0); }
        LaunchTransactionResult launch_execution_impl(PreparedExecution &, LaunchPermit) override {
            if (partial_launch_fault) return {kResetFaultRc, LaunchProgress::Partial, {}};
            return {0, LaunchProgress::NotStarted, {}};
        }
        int finalize_impl() override { return finalize_common(); }
        int setup_static_arena(
            uint32_t slot, RegionBanks banks, bool pooled_heap, size_t heap_sz, size_t sm_sz, size_t img_sz
        ) {
            return DeviceRunnerBase::setup_static_arena(slot, banks, pooled_heap, heap_sz, sm_sz, img_sz);
        }
    };

    struct UnboundFinalizeRunner final : public DeviceRunnerBase {
        bool poisoned{false};
        UnboundFinalizeRunner() {
            device_id_ = -1;
            EXPECT_TRUE(set_run_resource_grant(2));
        }
        ~UnboundFinalizeRunner() override { (void)finalize(); }
        bool can_accept_run() const override { return !poisoned; }
        void mark_device_unusable(int) override { poisoned = true; }
        void recover_device_or_mark_unusable(int) override { poisoned = true; }
        bool ready_to_join_launch() const override { return !poisoned; }
        int prepare_execution(
            Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &, std::unique_ptr<PreparedExecution> *
        ) override {
            return 0;
        }
        void abandon_prepared_execution(PreparedExecution &) noexcept override {}
        int poll_execution(const ActiveExecution &) override { return SIMPLER_NATIVE_RUN_POLL_COMPLETE; }
        DrainOutcome drain_execution(ActiveExecution &) override { return DrainOutcome::device_complete(0); }
        LaunchTransactionResult launch_execution_impl(PreparedExecution &, LaunchPermit) override {
            return {0, LaunchProgress::NotStarted, {}};
        }
        int finalize_impl() override { return finalize_common(); }
        int setup_static_arena(
            uint32_t slot, RegionBanks banks, bool pooled_heap, size_t heap_sz, size_t sm_sz, size_t img_sz
        ) {
            return DeviceRunnerBase::setup_static_arena(slot, banks, pooled_heap, heap_sz, sm_sz, img_sz);
        }
    };

    // Case 1: healthy unfinalized unmanaged runner destroys cleanly without
    // calling pure-virtual `can_accept_run()` and frees all arena backings.
    {
        auto runner = std::make_unique<UnfinalizedUnmanagedRunner>();
        ASSERT_EQ(runner->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        ASSERT_GT(control().bytes, 0u);
        runner.reset();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Case 2: poisoned unfinalized unmanaged runner (after `note_device_unusable`)
    // destroys cleanly without calling virtual hooks AND issues zero rtFree calls.
    {
        auto runner = std::make_unique<UnfinalizedUnmanagedRunner>();
        ASSERT_EQ(runner->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        runner->note_device_unusable(kResetFaultRc);
        ASSERT_TRUE(runner->poisoned);
        size_t dtor_frees = 0;
        control().free_hook = [&](void *) {
            ++dtor_frees;
            return 0;
        };
        runner.reset();
        control().free_hook = {};
        EXPECT_EQ(dtor_frees, 0u);
        native_admission_transport::release_provider_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Case 3: healthy unfinalized unmanaged runner with multiple live arenas
    // stops issuing follow-up rtFree calls inside `~DeviceRunnerBase()` once the
    // first rtFree returns 507899, without calling virtual `mark_device_unusable()`.
    {
        auto runner = std::make_unique<UnfinalizedUnmanagedRunner>();
        ASSERT_EQ(runner->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        ASSERT_GT(control().bytes, 0u);

        size_t dtor_frees = 0;
        control().free_hook = [&](void *) {
            ++dtor_frees;
            return kResetFaultRc;
        };
        runner.reset();
        control().free_hook = {};
        EXPECT_EQ(dtor_frees, 1u);
        native_admission_transport::release_provider_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Case 4: unbound `DeviceRunner`-shaped teardown (`device_id_ == -1`,
    // destructor calls `finalize()`, returning early via `finalize_unbound()`).
    {
        auto healthy = std::make_unique<UnboundFinalizeRunner>();
        ASSERT_EQ(healthy->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        ASSERT_GT(control().bytes, 0u);
        healthy.reset();
        EXPECT_EQ(control().bytes, 0u);

        auto poisoned = std::make_unique<UnboundFinalizeRunner>();
        ASSERT_EQ(
            poisoned->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0
        );
        ASSERT_GT(control().bytes, 0u);
        poisoned->poisoned = true;
        size_t dtor_frees = 0;
        control().free_hook = [&](void *) {
            ++dtor_frees;
            return 0;
        };
        poisoned.reset();
        control().free_hook = {};
        EXPECT_EQ(dtor_frees, 0u);
        native_admission_transport::release_provider_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Case 5: unfinalized unmanaged runner poisoned via `launch_execution`
    // (`LaunchProgress::Partial` -> `note_recover_device_or_mark_unusable`).
    {
        auto runner = std::make_unique<UnfinalizedUnmanagedRunner>();
        runner->partial_launch_fault = true;
        ASSERT_EQ(runner->setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        ASSERT_GT(control().bytes, 0u);

        Runtime runtime{};
        CallConfig config{};
        const NativeRunIdentity identity{1, 1, 0};
        auto prepared = std::make_unique<DeviceRunnerBase::PreparedExecution>(identity, runtime, config, 0);
        auto outcome = runner->launch_execution(std::move(prepared), NativeRunExecutionTestPeer::mint(identity));
        EXPECT_EQ(outcome.rc, kResetFaultRc);
        EXPECT_TRUE(outcome.poisoned());
        ASSERT_TRUE(runner->poisoned);
        outcome = {};

        size_t dtor_frees = 0;
        control().free_hook = [&](void *) {
            ++dtor_frees;
            return 0;
        };
        runner.reset();
        control().free_hook = {};
        EXPECT_EQ(dtor_frees, 0u);
        native_admission_transport::release_provider_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    (void)kAlignPad;
}

TEST_F(NativeAdmissionTest, FinalizeUnmanagedArenaResetFaultRoutesToFatalRecoveryWithoutFollowUpFrees) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    constexpr size_t kUnit = 4096;

    struct KernelRecoveringFinalizeRunner final : public Runner {
        KernelRecoveringFinalizeRunner() :
            Runner(/*managed_workspace=*/false, AdmissionMode::FixedGrant) {
            EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_KERNEL), 0);
        }
        int finalize_impl() override {
            if (!can_accept_run()) {
                begin_fatal_close();
                return PTO_RUNTIME_ERR_INVALID_STATE;
            }
            const int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
        ~KernelRecoveringFinalizeRunner() override { device_id_ = -1; }
    };

    // Subcases A & B: unmanaged Program-mode runner holding multiple live arenas
    // hits 507899 on the first arena `rtFree` during healthy `finalize()`.
    for (bool with_pinned_host : {false, true}) {
        SCOPED_TRACE(testing::Message() << "with_pinned_host=" << with_pinned_host);
        if (with_pinned_host) control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        if (with_pinned_host) {
            void *host_buf = nullptr;
            ASSERT_EQ(runner.call_acquire_host_transfer_staging(0, 4 * kUnit, &host_buf), 0);
            ASSERT_NE(host_buf, nullptr);
            runner.call_release_host_transfer_staging(0);
            ASSERT_EQ(control().budgeted_pinned.size(), 1u);
            control().selected_host_free = control().budgeted_pinned.begin()->first;
            control().selected_host_free_attempts = 0;
        }
        const size_t live_host_before = control().live_host_allocations;

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, 1u);
        if (with_pinned_host) EXPECT_EQ(control().selected_host_free_attempts, 0u);
        EXPECT_EQ(control().live_host_allocations, live_host_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase C: an earlier non-reset arena release error (-12) must not mask a
    // subsequent 507899 from `release_scheduler_state_storage()`'s pinned host
    // reclaim, must call `rtFreeHost` strictly once, and must stop before temp free.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        void *temp_buf = nullptr;
        size_t temp_cap = 0;
        ASSERT_EQ(runner.acquire_retained_temp(0, 4 * kUnit, &temp_buf, &temp_cap), 0);
        ASSERT_NE(temp_buf, nullptr);
        void *host_buf = nullptr;
        ASSERT_EQ(runner.call_acquire_host_transfer_staging(0, 4 * kUnit, &host_buf), 0);
        ASSERT_NE(host_buf, nullptr);
        runner.call_release_host_transfer_staging(0);
        ASSERT_EQ(control().budgeted_pinned.size(), 1u);
        void *const pinned_ptr = control().budgeted_pinned.begin()->first;
        const size_t live_host_before = control().live_host_allocations;

        size_t free_calls = 0;
        bool temp_freed = false;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            if (ptr == temp_buf) temp_freed = true;
            return free_calls == 1u ? -12 : 0;
        };
        control().selected_host_free = pinned_ptr;
        control().selected_host_free_rc = kResetFaultRc;
        control().selected_host_free_attempts = 0;
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, 3u);
        EXPECT_FALSE(temp_freed);
        EXPECT_EQ(control().selected_host_free_attempts, 1u);
        EXPECT_EQ(control().live_host_allocations, live_host_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase D: an earlier non-reset arena release error (-12) must not mask a
    // subsequent 507899 from `clear_temporary_buffer()`, stopping before slot 1.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        void *temp0 = nullptr;
        void *temp1 = nullptr;
        size_t cap0 = 0;
        size_t cap1 = 0;
        ASSERT_EQ(runner.acquire_retained_temp(0, 4 * kUnit, &temp0, &cap0), 0);
        ASSERT_EQ(runner.acquire_retained_temp(1, 4 * kUnit, &temp1, &cap1), 0);
        ASSERT_NE(temp0, nullptr);
        ASSERT_NE(temp1, nullptr);

        size_t free_calls = 0;
        bool temp1_freed = false;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            if (ptr == temp1) temp1_freed = true;
            if (free_calls == 1u) return -12;
            if (ptr == temp0) return kResetFaultRc;
            return 0;
        };
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, 4u);
        EXPECT_FALSE(temp1_freed);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase E: Kernel-mode (borrowed device) healthy `finalize()` hitting
    // 507899 on unmanaged arena release returns 507899 without resetting the
    // device, poisons admission on BOTH a2a3 and a5, and issues zero follow-up frees.
    {
        auto runner_owner = std::make_unique<KernelRecoveringFinalizeRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(runner.terminal_reset_confirmed());

        EXPECT_EQ(runner.finalize(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(free_calls, 1u);
        runner_owner.reset();
        control().free_hook = {};
        EXPECT_EQ(free_calls, 1u);
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Unmanaged `mem_alloc_.finalize()` sweep hitting
    // `[507899, sentinel]` and `[-44, 507899, sentinel]` stops immediately on
    // BOTH a2a3 and a5, returns 507899, poisons admission, and routes to fatal reset.
    for (bool lead_with_nonfatal : {false, true}) {
        SCOPED_TRACE(testing::Message() << "lead_with_nonfatal=" << lead_with_nonfatal);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_NE(runner.alloc_raw_device(512), nullptr);
        ASSERT_NE(runner.alloc_raw_device(512), nullptr);
        ASSERT_NE(runner.alloc_raw_device(512), nullptr);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            if (lead_with_nonfatal && free_calls == 1u) return -44;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, lead_with_nonfatal ? 2u : 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, FinalizeAndReclaimResetCutOffCoversCallablesPersistentArgsReportedPoolAndSchedulers) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    constexpr size_t kUnit = 4096;

    // `chip_callable_buffers_` loop stops immediately on 507899 before
    // freeing the second callable or any subsequent arena.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *c1 = runner.alloc_raw_device(512);
        void *c2 = runner.alloc_raw_device(512);
        ASSERT_NE(c1, nullptr);
        ASSERT_NE(c2, nullptr);
        runner.seed_chip_callable(0x101, c1, 512);
        runner.seed_chip_callable(0x102, c2, 512);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.finalize(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `release_slot_persistent_args` and `release_submission_storage`
    // stop immediately on 507899 without freeing remaining device or pinned host blocks.
    for (bool lead_with_nonfatal : {false, true}) {
        SCOPED_TRACE(testing::Message() << "persistent_args_lead_nonfatal=" << lead_with_nonfatal);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &slot = runner.slot_storage(0);
        slot.args.device_snapshot = runner.alloc_raw_device(256);
        slot.args.snapshot_capacity = 256;
        slot.args.shared_state = static_cast<RuntimeSharedState *>(runner.alloc_raw_device(256));
        slot.device_wall = runner.alloc_raw_device(256);
        void *pinned_src = nullptr;
        ASSERT_EQ(rtMallocHost(&pinned_src, 256, 0), 0);
        slot.args.runtime_upload_source = pinned_src;
        slot.args.runtime_upload_bytes = 256;

        size_t device_frees = 0;
        size_t host_frees = 0;
        bool wall_freed = false;
        control().free_hook = [&](void *ptr) {
            ++device_frees;
            if (ptr == slot.device_wall) wall_freed = true;
            if (lead_with_nonfatal && ptr == slot.args.device_snapshot) return -44;
            return kResetFaultRc;
        };
        control().host_free_hook = [&](void *) {
            ++host_frees;
            return 0;
        };
        EXPECT_EQ(runner.call_release_submission_storage(slot, /*abandon=*/false), kResetFaultRc);
        control().free_hook = {};
        control().host_free_hook = {};

        EXPECT_EQ(device_frees, lead_with_nonfatal ? 2u : 1u);
        EXPECT_EQ(host_frees, 0u);
        EXPECT_FALSE(wall_freed);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        std::free(pinned_src);
        control().live_host_allocations = 0;
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `ReportedPool::finalize()` stops immediately when `idle_` hits 507899
    // (skipping `pending_`), and stops on `[-44, 507899, sentinel]` inside `pending_`.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &pool = runner.raw_reported_pool();
        ReportedPool::Lease idle_lease, p0, p1, p2;
        // Populate `pending_` with 3 genuine State::AllocationFailed leases on
        // distinct slots so recycling them queues all three in `pending_`.
        control().failed_allocation_bytes = 128;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = true;
        ASSERT_EQ(pool.acquire(0, 128, p0), -12);
        ASSERT_EQ(pool.acquire(1, 128, p1), -12);
        ASSERT_EQ(pool.acquire(2, 128, p2), -12);
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        void *const p0_ptr = p0.device_ptr();
        void *const p1_ptr = p1.device_ptr();
        void *const p2_ptr = p2.device_ptr();
        ASSERT_NE(p0_ptr, nullptr);
        ASSERT_NE(p1_ptr, nullptr);
        ASSERT_NE(p2_ptr, nullptr);
        ASSERT_EQ(pool.recycle(0, p0, /*observed_success=*/false), 0);
        ASSERT_EQ(pool.recycle(1, p1, /*observed_success=*/false), 0);
        ASSERT_EQ(pool.recycle(2, p2, /*observed_success=*/false), 0);
        // Acquire and recycle an idle region on slot 3 (doesn't touch slots 0..2 pending_).
        ASSERT_EQ(pool.acquire(3, 64, idle_lease), 0);
        void *const idle_ptr = idle_lease.device_ptr();
        ASSERT_EQ(pool.recycle(3, idle_lease, /*observed_success=*/true), 0);

        // Hitting 507899 on idle_ stops immediately before pending_.
        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            EXPECT_EQ(ptr, idle_ptr);
            return kResetFaultRc;
        };
        EXPECT_EQ(pool.finalize(), kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);

        // Now allow idle_ to succeed, return -44 on p0 and 507899 on p1 -> must stop before p2.
        free_calls = 0;
        bool p2_seen = false;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            if (ptr == idle_ptr) return 0;
            if (ptr == p0_ptr) return -44;
            if (ptr == p1_ptr) return kResetFaultRc;
            if (ptr == p2_ptr) p2_seen = true;
            return 0;
        };
        EXPECT_EQ(pool.finalize(), kResetFaultRc);
        control().free_hook = {};
        EXPECT_EQ(free_calls, 3u);
        EXPECT_FALSE(p2_seen);

        pool.abandon();
        runner.poison_with(kResetFaultRc);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `release_scheduler_state_storage` and `retired_prepared_schedulers_`
    // stop immediately on 507899 without freeing `failed_release_` or later entries.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto s1 = std::make_shared<RetainedSchedulerStorage>();
        auto s2 = std::make_shared<RetainedSchedulerStorage>();
        void *dev1 = nullptr;
        void *dev2 = nullptr;
        auto alloc_fn = [&](size_t n) {
            return runner.alloc_raw_device(n);
        };
        auto free_fn = [&](void *p) {
            return runner.raw_allocator().free(p);
        };
        ASSERT_EQ(s1->acquire_device(256, 64, alloc_fn, free_fn, &dev1), RetainedSchedulerStorage::Status::Ok);
        // Force a failed_release_ inside s1 so s1 owns 2 device blocks.
        control().free_rc = -44;
        ASSERT_EQ(s1->acquire_device(512, 64, alloc_fn, free_fn, &dev1), RetainedSchedulerStorage::Status::Ok);
        control().free_rc = 0;
        ASSERT_NE(s1->held_after_failed_release(), nullptr);
        ASSERT_EQ(s2->acquire_device(256, 64, alloc_fn, free_fn, &dev2), RetainedSchedulerStorage::Status::Ok);
        runner.seed_retired_scheduler(s1);
        runner.seed_retired_scheduler(s2);
        s1.reset();
        s2.reset();

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.call_reclaim_prepared_storage(), kResetFaultRc);
        control().free_hook = {};

        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, ConcurrentReclaimPreparedStorageHonorsResetPoisonBarrierUnderLock) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
    auto &runner = *runner_owner;
    void *pinned_ptr = nullptr;
    ASSERT_EQ(rtMallocHost(&pinned_ptr, 4096, 0), 0);
    ASSERT_NE(pinned_ptr, nullptr);
    runner.seed_retired_pinned(pinned_ptr, 4096);

    std::promise<void> entered_free_hook;
    std::promise<void> release_thread_a;
    std::shared_future<void> release_future = release_thread_a.get_future().share();
    std::atomic<size_t> host_free_calls{0};
    control().host_free_hook = [&](void *ptr) {
        EXPECT_EQ(ptr, pinned_ptr);
        const size_t n = host_free_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n == 1u) {
            entered_free_hook.set_value();
            release_future.wait();
        }
        return kResetFaultRc;
    };

    std::atomic<int> rc_a{0};
    std::atomic<int> rc_b{0};
    std::thread thread_a([&] {
        rc_a.store(runner.call_reclaim_prepared_storage(), std::memory_order_release);
    });
    entered_free_hook.get_future().wait();

    // Intercept `reclaim_execution_streams()`, which runs strictly after the
    // pre-lock `!can_accept_run()` check and before taking
    // `prepared_storage_mutex_`. Waiting until Thread B reaches this hook
    // proves Thread B passed the entry check and can only be stopped by the
    // lock-held `!can_accept_run()` barrier once Thread A poisons and unlocks.
    std::promise<void> thread_b_past_entry_check;
    std::atomic<bool> thread_b_active{false};
    runner.reclaim_streams_hook = [&]() -> int {
        if (thread_b_active.exchange(false, std::memory_order_acq_rel)) {
            thread_b_past_entry_check.set_value();
        }
        return 0;
    };

    std::thread thread_b([&] {
        thread_b_active.store(true, std::memory_order_release);
        rc_b.store(runner.call_reclaim_prepared_storage(), std::memory_order_release);
    });
    thread_b_past_entry_check.get_future().wait();
    release_thread_a.set_value();

    thread_a.join();
    thread_b.join();
    control().host_free_hook = {};

    EXPECT_EQ(rc_a.load(), kResetFaultRc);
    EXPECT_EQ(rc_b.load(), 0);
    EXPECT_EQ(host_free_calls.load(), 1u);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_TRUE(runner.terminal_reset_confirmed());
    runner_owner.reset();
    std::free(pinned_ptr);
    control().live_host_allocations = 0;
    reset_pinned_transport_state();
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, AcquireSchedulerSnapshotEvidenceAndFailedPrepareEnforceResetCutOff) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // `acquire_scheduler_state_storage` hitting 507899 while freeing the
    // superseded device block poisons the runner, returns 507899, and prevents
    // `UnpinnedRestoreGuard` from issuing a follow-up `rtFreeHost`.
    {
        control().pinned_available = 64 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        // Start with unpinned host storage by failing pinned alloc once.
        control().host_alloc_rc = -12;
        void *dev1 = nullptr;
        void *host1 = nullptr;
        ASSERT_EQ(runner.call_acquire_scheduler_state_storage(0, 256, 64, &dev1, &host1), 0);
        ASSERT_NE(dev1, nullptr);
        ASSERT_NE(host1, nullptr);
        control().host_alloc_rc = 0;
        // Drop slot 0's device reference so `shared_scheduler_state_.use_count() == 1`
        // and the next larger acquire replaces and frees the superseded block inline.
        ASSERT_EQ(runner.prepare_run_storage(0, /*caller_owned=*/false), 0);

        // Now grow device scheduler storage while upgrading unpinned -> pinned host;
        // inject 507899 when freeing the superseded device block.
        size_t host_free_calls = 0;
        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            return kResetFaultRc;
        };
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };
        void *dev2 = nullptr;
        void *host2 = nullptr;
        EXPECT_EQ(runner.call_acquire_scheduler_state_storage(0, 1024, 64, &dev2, &host2), kResetFaultRc);
        control().free_hook = {};
        control().host_free_hook = {};

        EXPECT_EQ(dev2, nullptr);
        EXPECT_EQ(dev_free_calls, 1u);
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `acquire_scheduler_state_storage` encountering a non-reset device
    // allocation failure whose `UnpinnedRestoreGuard` candidate `rtFreeHost`
    // returns 507899 must surface 507899 (not `-1`) and poison admission so
    // optional sample callers abort instead of falling back.
    {
        control().pinned_available = 64 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        control().host_alloc_rc = -12;
        void *dev1 = nullptr;
        void *host1 = nullptr;
        ASSERT_EQ(runner.call_acquire_scheduler_state_storage(0, 256, 64, &dev1, &host1), 0);
        ASSERT_NE(dev1, nullptr);
        ASSERT_NE(host1, nullptr);
        control().host_alloc_rc = 0;

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return kResetFaultRc;
        };
        control().fail_allocation = control().allocations + 1;
        void *sample_dev = nullptr;
        void *sample_host = nullptr;
        std::shared_ptr<void> sample_owner;
        EXPECT_EQ(
            runner.call_acquire_scheduler_state_storage(
                0, 256, 64, &sample_dev, &sample_host, SchedulerStorageKind::Execution, &sample_owner
            ),
            kResetFaultRc
        );
        control().fail_allocation = 0;
        control().host_free_hook = {};

        EXPECT_EQ(sample_dev, nullptr);
        EXPECT_EQ(sample_host, nullptr);
        EXPECT_EQ(sample_owner, nullptr);
        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `KernelArgsHelper::prepare_device_snapshot` hitting 507899 on rtMalloc
    // (both with null and non-null returned pointer) returns 507899 directly with
    // zero follow-up rtFree calls.
    for (bool with_storage : {false, true}) {
        SCOPED_TRACE(testing::Message() << "snapshot_with_storage=" << with_storage);
        control().pinned_available = 64 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        constexpr size_t kSnapshotHeader = 128;
        std::array<uint8_t, 3 * kSnapshotHeader> image{};
        image.fill(0x37);
        alignas(kSnapshotHeader) decltype(image) working{};
        uint64_t prerequisite = 0x42;
        uint64_t target = 0;
        const HostMetadataRegion regions[] = {
            {&target, &prerequisite, sizeof(prerequisite)}, {working.data(), image.data(), image.size(), true}
        };
        auto &slot_args = runner.slot_storage(0).args;
        ASSERT_EQ(slot_args.staged_launch_metadata.prepare(regions, 2, true), 0);
        const size_t snapshot_bytes = slot_args.staged_launch_metadata.snapshot_bytes();
        ASSERT_GT(snapshot_bytes, 0u);
        Runtime runtime{};
        KernelArgsHelper helper;
        ASSERT_EQ(helper.prepare_runtime_args(runtime, runner.raw_allocator(), slot_args), 0);

        size_t free_calls = 0;
        control().failed_allocation_bytes = snapshot_bytes;
        control().allocation_failure_rc = kResetFaultRc;
        control().allocation_failure_with_storage = with_storage;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int rc = helper.prepare_device_snapshot([](void *, const void *, size_t, bool &) {
            ADD_FAILURE() << "upload callback must not run after 507899 alloc fault";
            return 0;
        });
        control().free_hook = {};
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;

        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 0u);
        runner.poison_with(kResetFaultRc);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // `release_device_run_result` on a poisoned runner with unread retained
    // evidence must skip `read_result_evidence()` (0 D2H copies) and retain region.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.prepare_result(0, 10099), 0);
        const auto result = runner.take_result(0);
        ASSERT_NE(result, nullptr);
        const size_t d2h_before = control().d2h_calls;
        runner.poison_with(kResetFaultRc);
        EXPECT_EQ(runner.release_device_run_result(result, /*last_use_proved=*/true), 0);
        EXPECT_EQ(control().d2h_calls, d2h_before);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Late `reclaim_workspace_obsolete()` inside `cleanup_failed_prepare()` hitting
    // 507899 after a clean prepare failure must poison admission and withhold
    // `publish_released_preparation`. Retry-control responses are replaced by
    // 507899, while a genuine local Program primary error (-4311) is preserved
    // on platforms that enable `PLATFORM_PROGRAM_DEVICE_ERROR`.
    for (int primary_rc : {static_cast<int>(PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE), -4311}) {
        SCOPED_TRACE(testing::Message() << "late_reclaim_primary_rc=" << primary_rc);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *pinned_ptr = nullptr;
        ASSERT_EQ(rtMallocHost(&pinned_ptr, 512, 0), 0);
        ASSERT_NE(pinned_ptr, nullptr);

        // Leave entry reclamation clean; seed the retired pinned block only when
        // `cleanup_failed_prepare()` enters its late reclamation pass after the
        // primary prepare failure has occurred.
        size_t reclaim_stream_calls = 0;
        bool primary_failed = false;
        bool seeded_late = false;
        runner.prepare_execution_hook = [&](Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &,
                                            std::unique_ptr<DeviceRunnerBase::PreparedExecution> *) {
            primary_failed = true;
            return primary_rc;
        };
        runner.reclaim_streams_hook = [&]() -> int {
            ++reclaim_stream_calls;
            if (primary_failed && !seeded_late) {
                seeded_late = true;
                runner.seed_retired_pinned(pinned_ptr, 512);
            }
            return 0;
        };

        Attempt attempt(runner, 0, 7701);
        size_t host_free_calls = 0;
        bool freed_during_late_reclaim = false;
        control().host_free_hook = [&](void *ptr) {
            EXPECT_EQ(ptr, pinned_ptr);
            ++host_free_calls;
            freed_during_late_reclaim = primary_failed && seeded_late;
            return kResetFaultRc;
        };
        const int rc = attempt.prepare();
        control().host_free_hook = {};

        EXPECT_TRUE(primary_failed);
        EXPECT_TRUE(seeded_late);
        EXPECT_GE(reclaim_stream_calls, 2u);
        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_TRUE(freed_during_late_reclaim);
        const int expected_rc = (PLATFORM_PROGRAM_DEVICE_ERROR && primary_rc == -4311) ? -4311 : kResetFaultRc;
        EXPECT_EQ(rc, expected_rc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(attempt.consume_release());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        std::free(pinned_ptr);
        control().live_host_allocations = 0;
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, PinnedSchedulerAndUploadAndResultPoolResetFaultsPoisonWithoutFollowUpFrees) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Pinned scheduler acquisition hitting 507899 with a non-null candidate
    // must skip `rtFreeHost`, preserve 507899 (never masked by a secondary free
    // error), retain the pointer for fatal abandon, and poison admission.
    {
        control().pinned_available = 64 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        size_t host_free_calls = 0;
        control().host_alloc_rc = kResetFaultRc;
        control().host_alloc_failure_with_storage = true;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return -44;
        };
        void *dev = nullptr;
        void *host = nullptr;
        EXPECT_EQ(runner.call_acquire_scheduler_state_storage(0, 256, 64, &dev, &host), kResetFaultRc);
        control().host_alloc_rc = 0;
        control().host_alloc_failure_with_storage = false;
        control().host_free_hook = {};

        EXPECT_EQ(dev, nullptr);
        EXPECT_EQ(host, nullptr);
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Required upload source allocation hitting 507899 with non-null storage
    // inside native prepare poisons admission immediately, issues zero host
    // frees, and prevents clean-release publication.
    {
        control().pinned_available = 64 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        uint64_t src_val = 0x11;
        uint64_t dst_val = 0;
        const HostMetadataRegion region{&dst_val, &src_val, sizeof(src_val), false};
        RuntimeSharedState host_shared_state{};

        size_t host_free_calls = 0;
        runner.prepare_execution_hook = [&](Runtime &runtime, const CallConfig &, uint32_t slot,
                                            const NativeRunIdentity &,
                                            std::unique_ptr<DeviceRunnerBase::PreparedExecution> *) {
            auto &slot_args = runner.slot_storage(slot).args;
            if (const int prep_rc = slot_args.staged_launch_metadata.prepare(&region, 1, false); prep_rc != 0) {
                return prep_rc;
            }
            EXPECT_GT(slot_args.staged_launch_metadata.non_pinned_size(), 0u);
            runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(&host_shared_state);
            KernelArgsHelper helper;
            control().host_alloc_rc = kResetFaultRc;
            control().host_alloc_failure_with_storage = true;
            const int rc = runner.call_init_runtime_args_with_metadata(runtime, helper, slot_args);
            control().host_alloc_rc = 0;
            control().host_alloc_failure_with_storage = false;
            return rc;
        };
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };

        Attempt attempt(runner, 0, 7711);
        EXPECT_EQ(attempt.prepare(), kResetFaultRc);
        control().host_free_hook = {};

        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(attempt.consume_release());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // ReportedPool::acquire hitting 507899 while freeing a pending failed
    // allocation inside native prepare poisons admission immediately, stops
    // follow-up frees, and prevents clean-release publication.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        // Seed a pending failed-allocation entry on slot 0 in ReportedPool.
        {
            ReportedPool::Lease failed_lease;
            control().allocation_failure_rc = -12;
            control().allocation_failure_with_storage = true;
            control().failed_allocation_bytes = sizeof(NativeInvocationResultStorage);
            ASSERT_EQ(runner.raw_reported_pool().acquire(0, sizeof(NativeInvocationResultStorage), failed_lease), -12);
            ASSERT_NE(failed_lease.device_ptr(), nullptr);
            control().failed_allocation_bytes = 0;
            control().allocation_failure_with_storage = false;
            ASSERT_EQ(runner.raw_reported_pool().recycle(0, failed_lease), 0);
            ASSERT_NE(runner.raw_reported_pool().pending_failed_device_ptr(), nullptr);
        }

        size_t free_calls = 0;
        runner.prepare_execution_hook = [&](Runtime &, const CallConfig &, uint32_t, const NativeRunIdentity &id,
                                            std::unique_ptr<DeviceRunnerBase::PreparedExecution> *) {
            KernelArgsHelper helper;
            control().free_hook = [&](void *) {
                ++free_calls;
                return kResetFaultRc;
            };
            const int rc = runner.call_ensure_device_run_result_region(id, helper);
            control().free_hook = {};
            return rc;
        };

        Attempt attempt(runner, 0, 7712);
        EXPECT_EQ(attempt.prepare(), kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(attempt.consume_release());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, EventDestructionAndManagedCloseHonorResetCutOffAndFirstError) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Multi-event destruction in RunCallerOrder hitting [-44, 507899] stops
    // before the third event, preserves unvisited handles, and surfaces 507899
    // alongside the first ordinary error (-44).
    {
        int tokens[3] = {1, 2, 3};
        size_t created = 0;
        size_t destroyed = 0;
        RunCompletionFence::DeviceEventOps ops{};
        ops.create = [&](void **out) -> int {
            *out = &tokens[created++];
            return 0;
        };
        ops.record = [](void *, void *) {
            return 0;
        };
        ops.query = [](void *, bool *done) {
            *done = true;
            return 0;
        };
        ops.wait = [](void *, int) {
            return 0;
        };
        ops.destroy = [&](void *) -> int {
            ++destroyed;
            return destroyed == 1u ? -44 : kResetFaultRc;
        };

        RunCallerOrder order(
            ops,
            [](void *, void *) {
                return 0;
            },
            [](void *, int) {
                return 0;
            }
        );
        int caller_s = 1, aicpu_s = 2, aicore_s = 3;
        const NativeRunIdentity id{1, 1, 0};
        ASSERT_EQ(order.arm(id, &caller_s, &aicpu_s, &aicore_s), 0);
        ASSERT_EQ(created, 3u);
        ASSERT_EQ(order.retire(id), 0);

        simpler::DeviceReleaseOutcome outcome;
        EXPECT_EQ(order.release(&outcome), kResetFaultRc);
        EXPECT_EQ(destroyed, 2u);
        EXPECT_EQ(outcome.first_error, -44);
        EXPECT_EQ(outcome.reset_error, kResetFaultRc);
        order.abandon();
    }

    // Multi-event destruction in RunCompletionFence hitting [-44, 507899] stops
    // immediately on reset and records both first_error and reset_error.
    {
        int tokens[2] = {1, 2};
        size_t created = 0;
        size_t destroyed = 0;
        RunCompletionFence::DeviceEventOps ops{};
        ops.create = [&](void **out) -> int {
            *out = &tokens[created++];
            return 0;
        };
        ops.record = [](void *, void *) {
            return 0;
        };
        ops.query = [](void *, bool *done) {
            *done = true;
            return 0;
        };
        ops.wait = [](void *, int) {
            return 0;
        };
        ops.destroy = [&](void *) -> int {
            ++destroyed;
            return destroyed == 1u ? -44 : kResetFaultRc;
        };

        RunCompletionFence fence(ops);
        const NativeRunIdentity id{1, 2, 0};
        ASSERT_EQ(fence.arm(id), 0);
        ASSERT_EQ(created, 2u);
        ASSERT_EQ(fence.retire(id), 0);

        simpler::DeviceReleaseOutcome outcome;
        EXPECT_EQ(fence.release(&outcome), kResetFaultRc);
        EXPECT_EQ(destroyed, 2u);
        EXPECT_EQ(outcome.first_error, -44);
        EXPECT_EQ(outcome.reset_error, kResetFaultRc);
        fence.abandon();
    }

    // Managed close hitting [-44, 507899] across three chip callable buffers
    // stops before freeing the third callable, triggers fatal recovery, and on
    // A5 preserves the first ordinary release error (-44).
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *c1 = runner.alloc_raw_device(512);
        void *c2 = runner.alloc_raw_device(512);
        void *c3 = runner.alloc_raw_device(512);
        ASSERT_NE(c1, nullptr);
        ASSERT_NE(c2, nullptr);
        ASSERT_NE(c3, nullptr);
        runner.seed_chip_callable(0x201, c1, 512);
        runner.seed_chip_callable(0x202, c2, 512);
        runner.seed_chip_callable(0x203, c3, 512);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return free_calls == 1u ? -44 : kResetFaultRc;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        const bool is_a5 =
            std::string_view{SIMPLER_PLATFORM_NAME} == "a5" || std::string_view{SIMPLER_PLATFORM_NAME} == "a5sim";
        EXPECT_EQ(free_calls, 2u);
        EXPECT_EQ(close_rc, is_a5 ? -44 : kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // When admission becomes poisoned before or during the terminal sweep in
    // `finalize_common_impl` (both managed and unmanaged), close must stop
    // without calling `workspace_.release_unreferenced()` or `mem_alloc_.finalize*()`.
    for (bool managed : {false, true}) {
        SCOPED_TRACE(testing::Message() << "poison_before_sweep_managed=" << managed);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(managed);
        auto &runner = *runner_owner;
        void *callable = runner.alloc_raw_device(256);
        ASSERT_NE(callable, nullptr);
        runner.seed_chip_callable(0x399, callable, 256);
        void *b1 = nullptr;
        void *b2 = nullptr;
        if (managed) {
            b1 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512);
            b2 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512);
        } else {
            b1 = runner.alloc_raw_device(512);
            b2 = runner.alloc_raw_device(512);
        }
        ASSERT_NE(b1, nullptr);
        ASSERT_NE(b2, nullptr);

        // Let early reclaim + callable teardown complete, then poison admission on
        // the 2nd `reclaim_execution_streams()` right before the terminal sweep.
        size_t stream_calls = 0;
        runner.reclaim_streams_hook = [&]() -> int {
            if (++stream_calls == 2u) runner.poison_with(kResetFaultRc);
            return 0;
        };
        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            return 0;
        };
        const int common_rc = runner.call_finalize_common();
        control().free_hook = {};

        EXPECT_NE(common_rc, 0);
        EXPECT_EQ(stream_calls, 2u);
        EXPECT_EQ(freed_ptrs, (std::vector<void *>{callable}));
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, FinalizeStreamHostViewsPinnedTransferAndColdSlotEnforceResetCutOff) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    const bool is_a5 =
        std::string_view{SIMPLER_PLATFORM_NAME} == "a5" || std::string_view{SIMPLER_PLATFORM_NAME} == "a5sim";

    // 1. Persistent `rtStreamDestroy(stream_aicpu_)` hitting 507899 must stop
    // immediately before destroying `stream_aicore_` or freeing callables,
    // poison admission, and trigger Program fatal recovery.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        rtStream_t s_cpu = nullptr;
        rtStream_t s_core = nullptr;
        ASSERT_EQ(rtStreamCreate(&s_cpu, 0), 0);
        ASSERT_EQ(rtStreamCreate(&s_core, 0), 0);
        runner.seed_persistent_streams(s_cpu, s_core);
        void *c1 = runner.alloc_raw_device(512);
        ASSERT_NE(c1, nullptr);
        runner.seed_chip_callable(0x301, c1, 512);

        control().stream_destroy_calls = 0;
        control().stream_destroy_rc = kResetFaultRc;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int close_rc = runner.finalize();
        control().stream_destroy_rc = 0;
        control().free_hook = {};

        EXPECT_EQ(close_rc, kResetFaultRc);
        EXPECT_EQ(control().stream_destroy_calls, 1u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 2. Concurrent mid-close poison during `reclaim_execution_streams()` must
    // stop before persistent stream destruction and callable frees, and
    // `recover_failed_close()` must trigger Program recovery even when the
    // returned status is non-reset (`PTO_RUNTIME_ERR_INVALID_STATE`).
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        rtStream_t s_cpu = nullptr;
        rtStream_t s_core = nullptr;
        ASSERT_EQ(rtStreamCreate(&s_cpu, 0), 0);
        ASSERT_EQ(rtStreamCreate(&s_core, 0), 0);
        runner.seed_persistent_streams(s_cpu, s_core);
        void *c1 = runner.alloc_raw_device(512);
        ASSERT_NE(c1, nullptr);
        runner.seed_chip_callable(0x302, c1, 512);

        runner.reclaim_streams_hook = [&]() -> int {
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        control().stream_destroy_calls = 0;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int common_rc = runner.call_finalize_common();
        control().free_hook = {};

        EXPECT_EQ(common_rc, PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(control().stream_destroy_calls, 0u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.call_recover_failed_close(common_rc), common_rc);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 3. `allocate_program_input()` growth hitting 507899 on superseded pinned
    // `rtFreeHost` must return 507899, retain both caches without issuing a
    // second host free, and poison admission.
    {
        control().pinned_available = 128 * 1024;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        std::shared_ptr<void> buf;
        ASSERT_EQ(runner.call_allocate_program_input(256, 64, buf), 0);
        ASSERT_NE(buf, nullptr);
        buf.reset();

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return kResetFaultRc;
        };
        const int grow_rc = runner.call_allocate_program_input(4096, 64, buf);
        control().host_free_hook = {};

        EXPECT_EQ(grow_rc, kResetFaultRc);
        EXPECT_EQ(buf, nullptr);
        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 4. Managed A5 nested close across genuine `ReportedPool::pending_` (3
    // failed-allocation leases) and drained `RetainedSchedulerStorage` (2 blocks,
    // use_count == 1) hitting `[-44, 507899]` stops before any 3rd release,
    // preserves `-44` on managed A5 (`507899` on A2A3), and skips terminal sweep.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        auto &pool = runner.raw_reported_pool();
        ReportedPool::Lease p0, p1, p2;
        control().failed_allocation_bytes = 128;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = true;
        ASSERT_EQ(pool.acquire(0, 128, p0), -12);
        ASSERT_EQ(pool.acquire(1, 128, p1), -12);
        ASSERT_EQ(pool.acquire(2, 128, p2), -12);
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        void *const p0_ptr = p0.device_ptr();
        void *const p1_ptr = p1.device_ptr();
        void *const p2_ptr = p2.device_ptr();
        ASSERT_EQ(pool.recycle(0, p0, /*observed_success=*/false), 0);
        ASSERT_EQ(pool.recycle(1, p1, /*observed_success=*/false), 0);
        ASSERT_EQ(pool.recycle(2, p2, /*observed_success=*/false), 0);
        ASSERT_NE(pool.pending_failed_device_ptr(), nullptr);
        void *const sweep_canary = runner.alloc_raw_device(256);
        ASSERT_NE(sweep_canary, nullptr);

        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            return freed_ptrs.size() == 1u ? -44 : kResetFaultRc;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_EQ(freed_ptrs, (std::vector<void *>{p0_ptr, p1_ptr}));
        EXPECT_EQ(std::find(freed_ptrs.begin(), freed_ptrs.end(), p2_ptr), freed_ptrs.end());
        EXPECT_EQ(std::find(freed_ptrs.begin(), freed_ptrs.end(), sweep_canary), freed_ptrs.end());
        EXPECT_EQ(close_rc, is_a5 ? -44 : kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        auto sched = std::make_shared<RetainedSchedulerStorage>();
        void *dev = nullptr;
        void *host = nullptr;
        auto alloc_fn = [&](size_t bytes) {
            return runner.alloc_raw_device(bytes);
        };
        auto fail_free = [](void *) {
            return -44;
        };
        ASSERT_EQ(sched->acquire(1024, 64, alloc_fn, fail_free, &dev, &host), RetainedSchedulerStorage::Status::Ok);
        ASSERT_EQ(sched->acquire(2048, 64, alloc_fn, fail_free, &dev, &host), RetainedSchedulerStorage::Status::Ok);
        void *const active_blk = sched->device_addr();
        void *const failed_blk = sched->held_after_failed_release();
        ASSERT_NE(active_blk, nullptr);
        ASSERT_NE(failed_blk, nullptr);
        runner.seed_retired_scheduler(sched);
        sched.reset();  // Drop local owner so reclaim_prepared_storage() owns and frees it.
        void *const sweep_canary = runner.alloc_raw_device(256);
        ASSERT_NE(sweep_canary, nullptr);

        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            return freed_ptrs.size() == 1u ? -44 : kResetFaultRc;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_EQ(freed_ptrs.size(), 2u);
        EXPECT_EQ(std::find(freed_ptrs.begin(), freed_ptrs.end(), sweep_canary), freed_ptrs.end());
        EXPECT_EQ(close_rc, is_a5 ? -44 : kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 5. `release_child_memory_host_views()` hitting 507899 on the 1st of 2
    // mapped workspace blocks stops before unmapping the 2nd, poisons admission,
    // and skips workspace/allocator sweeps.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *b1 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512);
        void *b2 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512);
        ASSERT_NE(b1, nullptr);
        ASSERT_NE(b2, nullptr);
        runner.seed_host_view(b1, 512, b1);
        runner.seed_host_view(b2, 512, b2);

        size_t unmap_calls = 0;
        runner.unmap_host_view_hook = [&](void *) {
            ++unmap_calls;
            return kResetFaultRc;
        };
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_EQ(close_rc, kResetFaultRc);
        EXPECT_EQ(unmap_calls, 1u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 6. Cold `shared_state` allocation (`init_runtime_args_with_metadata`) and
    // Kernel `prepare_spare_submission_storage()` hitting 507899 (even with
    // non-null storage returned) must preserve 507899, issue zero follow-up
    // `rtFree`s, poison admission, and never publish the failed pointer.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        Runtime runtime{};
        KernelArgsHelper ka;
        SlotPersistentArgs slot{};

        size_t free_calls = 0;
        control().fail_allocation = control().allocations + 1u;
        control().allocation_failure_rc = kResetFaultRc;
        control().allocation_failure_with_storage = true;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int rc = runner.call_init_runtime_args_with_metadata(runtime, ka, slot);
        control().fail_allocation = 0;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = false;
        control().free_hook = {};

        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(slot.shared_state, nullptr);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        size_t free_calls = 0;
        control().fail_allocation = control().allocations + 1u;
        control().allocation_failure_rc = kResetFaultRc;
        control().allocation_failure_with_storage = true;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int rc = runner.call_prepare_spare_submission_storage();
        control().fail_allocation = 0;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = false;
        control().free_hook = {};

        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(runner.spare_count(), 0u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 7. A successful 1st `unregister_device_memory_from_host` (rc == 0) that
    // concurrently poisons admission stops before unmapping the 2nd block and
    // skips terminal workspace/allocator sweeps.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *b1 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512);
        void *b2 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512);
        ASSERT_NE(b1, nullptr);
        ASSERT_NE(b2, nullptr);
        runner.seed_host_view(b1, 512, b1);
        runner.seed_host_view(b2, 512, b2);

        size_t unmap_calls = 0;
        runner.unmap_host_view_hook = [&](void *) {
            ++unmap_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(unmap_calls, 1u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 8. `release_submission_storage` must preserve non-zero early refusal from
    // `caller_order->release()` when an outstanding wait exists (never convert
    // it into 0).
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &slot = runner.slot_storage(0);
        ASSERT_TRUE(slot.caller_order != nullptr);
        NativeRunIdentity id{1, 1, 0};
        int s_cpu = 0;
        int s_core = 0;
        ASSERT_EQ(slot.caller_order->arm(id, nullptr, &s_cpu, &s_core), 0);
        EXPECT_EQ(runner.call_release_submission_storage(slot, /*abandon=*/false), PTO_RUNTIME_ERR_INVALID_STATE);
        ASSERT_EQ(slot.caller_order->retire(id), 0);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 9. `copy_from_device` / `copy_to_device` preserve caller buffer transfer
    // readout after bounded faults (without pre-gating on `can_accept_run()`),
    // poison admission if `rtMemcpy` itself returns 507899, and
    // `prepare_spare_submission_storage()` frees non-null storage on non-reset
    // `alloc_rc` without installing a spare.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        uint64_t dev_val = 0x12345678u;
        uint64_t host_val = 0;
        runner.poison_with(kResetFaultRc);
        EXPECT_EQ(runner.copy_from_device(&host_val, &dev_val, sizeof(host_val)), 0);
        EXPECT_EQ(host_val, 0x12345678u);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    for (const bool d2h : {false, true}) {
        SCOPED_TRACE(testing::Message() << "direct_copy_reset_d2h=" << d2h);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        uint64_t host_val = 42;
        uint64_t dev_val = 0;
        control().copy_hook = [](rtMemcpyKind_t) {
            return kResetFaultRc;
        };
        const int rc = d2h ? runner.copy_from_device(&host_val, &dev_val, sizeof(host_val)) :
                             runner.copy_to_device(&dev_val, &host_val, sizeof(host_val));
        control().copy_hook = {};
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        control().fail_allocation = control().allocations + 1u;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = true;
        const size_t before_bytes = control().bytes;
        const int rc = runner.call_prepare_spare_submission_storage();
        control().fail_allocation = 0;
        control().allocation_failure_with_storage = false;
        EXPECT_EQ(rc, -12);
        EXPECT_EQ(runner.spare_count(), 0u);
        EXPECT_EQ(control().bytes, before_bytes);
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 10. Ordinary unmap error (-44) combined with concurrent admission poison
    // stops before the 2nd host-view unmap and skips terminal sweep frees.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *b1 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512);
        void *b2 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512);
        ASSERT_NE(b1, nullptr);
        ASSERT_NE(b2, nullptr);
        runner.seed_host_view(b1, 512, b1);
        runner.seed_host_view(b2, 512, b2);

        size_t unmap_calls = 0;
        runner.unmap_host_view_hook = [&](void *) {
            ++unmap_calls;
            runner.poison_with(kResetFaultRc);
            return -44;
        };
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(unmap_calls, 1u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 12. Two callable allocations: 1st rtFree poisons admission and returns 0
    // -> 1st callable bookkeeping is erased and 2nd callable is NOT freed.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *c1 = runner.alloc_raw_device(256);
        void *c2 = runner.alloc_raw_device(256);
        ASSERT_NE(c1, nullptr);
        ASSERT_NE(c2, nullptr);
        runner.seed_chip_callable(0x501, c1, 256);
        runner.seed_chip_callable(0x502, c2, 256);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 13. Two retired pinned host allocations: 1st rtFreeHost poisons admission
    // while returning either 0 or an ordinary error (-44) -> 2nd rtFreeHost is
    // NOT called.
    for (const int first_rc : {0, -44}) {
        SCOPED_TRACE(testing::Message() << "pinned_poison_first_rc=" << first_rc);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *p1 = nullptr;
        void *p2 = nullptr;
        ASSERT_EQ(rtMallocHost(&p1, 256, 0), 0);
        ASSERT_EQ(rtMallocHost(&p2, 256, 0), 0);
        runner.seed_retired_pinned(p1, 256);
        runner.seed_retired_pinned(p2, 256);

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            runner.poison_with(kResetFaultRc);
            return first_rc;
        };
        (void)runner.call_reclaim_prepared_storage();
        control().host_free_hook = {};

        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        if (first_rc != 0) (void)rtFreeHost(p1);
        (void)rtFreeHost(p2);
        EXPECT_EQ(control().bytes, 0u);
    }

    // 14. Submission-storage cleanup: poisoning admission during a successful
    // (rc == 0) caller-order event destroy skips fence/persistent-args/wall frees.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &slot = runner.slot_storage(0);
        NativeRunIdentity id{1, 1, 0};
        int s_caller = 0;
        int s_cpu = 0;
        int s_core = 0;
        ASSERT_EQ(slot.caller_order->arm(id, &s_caller, &s_cpu, &s_core), 0);
        ASSERT_EQ(slot.caller_order->retire(id), 0);
        slot.device_wall = runner.alloc_raw_device(256);
        ASSERT_NE(slot.device_wall, nullptr);

        size_t destroy_calls = 0;
        control().event_destroy_hook = [&](void *) {
            ++destroy_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            return 0;
        };
        const int rc = runner.call_release_submission_storage(slot, /*abandon=*/false);
        control().event_destroy_hook = {};
        control().free_hook = {};

        EXPECT_NE(rc, 0);
        EXPECT_EQ(destroy_calls, 1u);
        EXPECT_EQ(dev_free_calls, 0u);
        EXPECT_NE(slot.device_wall, nullptr);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 15. Result cleanup: (a) poisoning during successful read_result_evidence
    // skips reported_pool_.release(); (b) ReportedPool::finalize stops between
    // idle_ and pending_ when idle_ free returns 0 after poisoning admission.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto res = runner.seed_outstanding_evidence_result(0);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        control().copy_hook = [&](rtMemcpyKind_t kind) {
            if (kind == RT_MEMCPY_DEVICE_TO_HOST) runner.poison_with(kResetFaultRc);
            return 0;
        };
        EXPECT_EQ(runner.call_release_device_run_result(res, /*last_use_proved=*/true, /*observed_success=*/true), 0);
        control().copy_hook = {};
        control().free_hook = {};

        EXPECT_EQ(free_calls, 0u);
        EXPECT_NE(res->lease.device_ptr(), nullptr);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &pool = runner.raw_reported_pool();
        ReportedPool::Lease idle_lease, pending_lease;
        control().failed_allocation_bytes = 128;
        control().allocation_failure_rc = -12;
        control().allocation_failure_with_storage = true;
        ASSERT_EQ(pool.acquire(1, 128, pending_lease), -12);
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        ASSERT_EQ(pool.recycle(1, pending_lease, /*observed_success=*/false), 0);
        ASSERT_EQ(pool.acquire(0, 128, idle_lease), 0);
        ASSERT_EQ(pool.recycle(0, idle_lease, /*observed_success=*/true), 0);
        void *const idle_ptr = pool.idle_device_ptr();
        void *const pending_ptr = pool.pending_failed_device_ptr();
        ASSERT_NE(idle_ptr, nullptr);
        ASSERT_NE(pending_ptr, nullptr);

        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(freed_ptrs, (std::vector<void *>{idle_ptr}));
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 16. Managed A5 close across workspace_.release_unreferenced() hitting
    // [-44, 507899] across 3 unreferenced blocks stops at the 2nd free,
    // preserves -44 on managed A5 (507899 on A2A3), and confirms fatal reset.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        ASSERT_NE(runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512), nullptr);
        ASSERT_NE(runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512), nullptr);
        ASSERT_NE(runner.raw_workspace().acquire(WorkspaceManager::staging_region(2), {}, 512), nullptr);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return free_calls == 1u ? -44 : kResetFaultRc;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_EQ(free_calls, 2u);
        EXPECT_EQ(close_rc, is_a5 ? -44 : kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 17. prepare_spare_submission_storage() receiving a non-reset allocation
    // error with non-null storage frees it without pushing or memsetting a spare.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        control().failed_allocation_bytes = sizeof(RuntimeSharedState);
        control().allocation_failure_rc = -44;
        control().allocation_failure_with_storage = true;
        const size_t before_bytes = control().bytes;
        const int rc = runner.call_prepare_spare_submission_storage();
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;

        EXPECT_EQ(rc, -44);
        EXPECT_EQ(runner.spare_submission_count(), 0u);
        EXPECT_EQ(control().bytes, before_bytes);
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 18. release_child_memory_host_views() on an already-poisoned runner
    // issues 0 unmap calls and quarantines all non-must_keep managed blocks.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/true);
        auto &runner = *runner_owner;
        void *b1 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(0), {}, 512);
        void *b2 = runner.raw_workspace().acquire(WorkspaceManager::staging_region(1), {}, 512);
        ASSERT_NE(b1, nullptr);
        ASSERT_NE(b2, nullptr);
        runner.seed_host_view(b1, 512, b1);
        runner.seed_host_view(b2, 512, b2);
        runner.poison_with(kResetFaultRc);

        size_t unmap_calls = 0;
        runner.unmap_host_view_hook = [&](void *) {
            ++unmap_calls;
            return 0;
        };
        EXPECT_EQ(runner.call_release_child_memory_host_views(), 0);
        EXPECT_EQ(unmap_calls, 0u);
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(runner.raw_workspace().report(&report));
        EXPECT_EQ(report.quarantined_blocks, 2u);
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 19. Full finalization event teardown: poisoning admission during a
    // successful (rc == 0) caller-order event destroy in finalize() stops
    // immediately after 1 event destroy.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto &slot = runner.slot_storage(0);
        NativeRunIdentity id{1, 1, 0};
        int s_caller = 0;
        int s_cpu = 0;
        int s_core = 0;
        ASSERT_EQ(slot.caller_order->arm(id, &s_caller, &s_cpu, &s_core), 0);
        ASSERT_EQ(slot.caller_order->retire(id), 0);

        size_t destroy_calls = 0;
        control().event_destroy_hook = [&](void *) {
            ++destroy_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        const int close_rc = runner.finalize();
        control().event_destroy_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(destroy_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 20. release_scheduler_state_storage(): poisoning admission during a
    // successful rtFreeHost stops before calling mem_alloc_.free() on
    // shared_scheduler_state_; and 2-block RetainedSchedulerStorage stops
    // after 1st successful rtFree + poison without freeing the 2nd block.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *p1 = nullptr;
        ASSERT_EQ(rtMallocHost(&p1, 256, 0), 0);
        runner.seed_retired_pinned(p1, 256);
        auto sched = std::make_shared<RetainedSchedulerStorage>();
        void *dev = nullptr;
        void *host = nullptr;
        ASSERT_EQ(
            sched->acquire(
                512, 64,
                [&](size_t bytes) {
                    return runner.alloc_raw_device(bytes);
                },
                [](void *) {
                    return 0;
                },
                &dev, &host
            ),
            RetainedSchedulerStorage::Status::Ok
        );
        runner.seed_shared_scheduler(sched);
        sched.reset();

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            return 0;
        };
        (void)runner.call_release_scheduler_state_storage();
        control().host_free_hook = {};
        control().free_hook = {};

        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_EQ(dev_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        auto sched = std::make_shared<RetainedSchedulerStorage>();
        void *dev = nullptr;
        void *host = nullptr;
        auto alloc_fn = [&](size_t bytes) {
            return runner.alloc_raw_device(bytes);
        };
        auto fail_free = [](void *) {
            return -44;
        };
        ASSERT_EQ(sched->acquire(512, 64, alloc_fn, fail_free, &dev, &host), RetainedSchedulerStorage::Status::Ok);
        ASSERT_EQ(sched->acquire(1024, 64, alloc_fn, fail_free, &dev, &host), RetainedSchedulerStorage::Status::Ok);
        runner.seed_retired_scheduler(sched);
        sched.reset();

        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        (void)runner.call_reclaim_prepared_storage();
        control().free_hook = {};

        EXPECT_EQ(dev_free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 21. clear_temporary_buffer(): poisoning admission during a successful
    // 1st slot free stops before freeing the 2nd slot's temporary buffer.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *a0 = nullptr;
        void *a1 = nullptr;
        size_t s0 = 0;
        size_t s1 = 0;
        ASSERT_EQ(runner.call_acquire_retained_temp(0, 512, &a0, &s0), 0);
        ASSERT_EQ(runner.call_acquire_retained_temp(1, 512, &a1, &s1), 0);

        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        EXPECT_EQ(runner.call_clear_temporary_buffer(), PTO_RUNTIME_ERR_INVALID_STATE);
        control().free_hook = {};

        EXPECT_EQ(dev_free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 22. Two-thread post-lock poison barrier in acquire_retained_temp():
    // Thread 1 holds prepared_storage_mutex_ (via reclaim_prepared_storage),
    // poisons admission, and releases the lock while Thread 2 waits inside
    // acquire_retained_temp -> Thread 2 fails with 0 new device allocations.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *p1 = nullptr;
        ASSERT_EQ(rtMallocHost(&p1, 256, 0), 0);
        runner.seed_retired_pinned(p1, 256);

        std::promise<void> lock_held;
        std::promise<void> t2_past_entry;
        auto lock_held_f = lock_held.get_future();
        auto t2_past_entry_f = t2_past_entry.get_future();
        std::atomic<bool> t2_signaled{false};
        std::atomic<std::thread::id> t2_id{};

        control().host_free_hook = [&](void *) {
            lock_held.set_value();
            t2_past_entry_f.wait();
            runner.poison_with(kResetFaultRc);
            return kResetFaultRc;
        };

        const size_t allocs_before = control().allocations;
        std::thread t1([&]() {
            (void)runner.call_reclaim_prepared_storage();
        });
        lock_held_f.wait();

        runner.can_accept_run_hook = [&]() {
            if (std::this_thread::get_id() == t2_id.load(std::memory_order_acquire) &&
                !t2_signaled.exchange(true, std::memory_order_acq_rel)) {
                t2_past_entry.set_value();
            }
        };

        int t2_rc = 0;
        void *t2_addr = nullptr;
        size_t t2_size = 0;
        std::promise<void> t2_ready;
        auto t2_ready_f = t2_ready.get_future();
        std::thread t2([&]() {
            t2_id.store(std::this_thread::get_id(), std::memory_order_release);
            t2_ready.set_value();
            t2_rc = runner.call_acquire_retained_temp(0, 512, &t2_addr, &t2_size);
        });
        t2_ready_f.wait();
        t1.join();
        t2.join();
        runner.can_accept_run_hook = {};
        control().host_free_hook = {};

        EXPECT_NE(t2_rc, 0);
        EXPECT_EQ(t2_addr, nullptr);
        EXPECT_EQ(control().allocations, allocs_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        (void)rtFreeHost(p1);
        EXPECT_EQ(control().bytes, 0u);
    }

    // 23. Non-reset rtMalloc failure with non-null storage in
    // acquire_scheduler_state_storage() and reserve_slot_runtime_args() frees
    // the returned block immediately without leaking committed bytes.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        const size_t before_bytes = control().bytes;
        void *dev = nullptr;
        void *host = nullptr;
        control().fail_allocation = control().allocations + 1u;
        control().allocation_failure_rc = -44;
        control().allocation_failure_with_storage = true;
        EXPECT_NE(runner.call_acquire_scheduler_state_storage(0, 512, 64, &dev, &host), 0);
        control().fail_allocation = 0;
        control().allocation_failure_with_storage = false;
        EXPECT_EQ(dev, nullptr);
        EXPECT_EQ(control().bytes, before_bytes);

        Runtime host_rt{};
        SlotPersistentArgs slot_args{};
        control().failed_allocation_bytes = sizeof(RuntimeSharedState);
        control().allocation_failure_rc = -44;
        control().allocation_failure_with_storage = true;
        EXPECT_EQ(reserve_slot_runtime_args(host_rt, runner.raw_allocator(), slot_args, 0), PTO_RUNTIME_ERR_INTERNAL);
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        EXPECT_EQ(slot_args.shared_state, nullptr);
        EXPECT_EQ(control().bytes, before_bytes);

        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24. prepare_execution_gate(): when aclrtMallocHost returns 507899
    // (both with null and non-null storage), skip gate->retire(false) so no
    // aclrtFreeHost/aclrtDestroyStream runs on the poisoned context, including
    // during runner/gate destruction if fatal reset fails to confirm.
    for (const bool with_storage : {false, true}) {
        for (const bool confirm_reset : {true, false}) {
            SCOPED_TRACE(
                testing::Message() << "gate_reset_with_storage=" << with_storage << ",confirm_reset=" << confirm_reset
            );
            Runtime gate_rt{};
            CallConfig gate_cfg{};
            DeviceRunnerBase::PreparedExecution prepared(NativeRunIdentity{1, 1, 0}, gate_rt, gate_cfg, 0);
            control().host_alloc_rc = kResetFaultRc;
            control().host_alloc_failure_with_storage = with_storage;
            size_t host_free_calls = 0;
            size_t device_free_calls = 0;
            control().host_free_hook = [&](void *) {
                ++host_free_calls;
                return 0;
            };
            control().free_hook = [&](void *) {
                ++device_free_calls;
                return 0;
            };
            const size_t stream_destroys_before = control().stream_destroy_calls;
            if (confirm_reset) {
                auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
                auto &runner = *runner_owner;
                const int rc = runner.call_prepare_execution_gate(prepared);
                control().host_alloc_rc = 0;
                control().host_alloc_failure_with_storage = false;
                EXPECT_EQ(rc, kResetFaultRc);
                EXPECT_NE(prepared.execution_gate, nullptr);
                EXPECT_EQ(host_free_calls, 0u);
                EXPECT_EQ(device_free_calls, 0u);
                EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
                EXPECT_FALSE(runner.can_accept_run());
                EXPECT_EQ(runner.call_retire_execution_gate(prepared, false), PTO_RUNTIME_ERR_INVALID_STATE);
                EXPECT_EQ(host_free_calls, 0u);
                EXPECT_EQ(device_free_calls, 0u);
                EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
                control().host_free_hook = {};
                control().free_hook = {};
                EXPECT_EQ(runner.finalize(), 0);
                prepared.execution_gate.reset();
                runner_owner.reset();
            } else {
                auto runner_owner = std::make_unique<UnconfirmedResetGateRunner>();
                auto &runner = *runner_owner;
                const int rc = runner.call_prepare_execution_gate(prepared);
                control().host_alloc_rc = 0;
                control().host_alloc_failure_with_storage = false;
                EXPECT_EQ(rc, kResetFaultRc);
                EXPECT_NE(prepared.execution_gate, nullptr);
                EXPECT_FALSE(runner.can_accept_run());
                EXPECT_EQ(runner.call_retire_execution_gate(prepared, false), PTO_RUNTIME_ERR_INVALID_STATE);
                EXPECT_EQ(runner.finalize(), -500);
                prepared.execution_gate.reset();
                runner_owner.reset();
                control().host_free_hook = {};
                control().free_hook = {};
                EXPECT_EQ(host_free_calls, 0u);
                EXPECT_EQ(device_free_calls, 0u);
                EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
            }
            reset_pinned_transport_state();
            EXPECT_EQ(control().bytes, 0u);
        }
    }

    // 24b. retire_execution_gate() on an already-poisoned runner refuses
    // without calling gate->retire() (no free/sync/destroy) while leaving the
    // gate reachable for fatal abandon, and unconfirmed-reset destruction
    // suppresses ~NativeExecutionGate() SDK cleanup.
    for (const bool confirm_reset : {true, false}) {
        SCOPED_TRACE(testing::Message() << "retire_poisoned_gate_confirm_reset=" << confirm_reset);
        control().pinned_available = 16u << 20;
        Runtime gate_rt{};
        CallConfig gate_cfg{};
        DeviceRunnerBase::PreparedExecution prepared(NativeRunIdentity{2, 2, 0}, gate_rt, gate_cfg, 0);
        size_t host_free_calls = 0;
        size_t device_free_calls = 0;
        const size_t stream_destroys_before = control().stream_destroy_calls;
        if (confirm_reset) {
            auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
            auto &runner = *runner_owner;
            ASSERT_EQ(runner.call_prepare_execution_gate(prepared), 0);
            ASSERT_NE(prepared.execution_gate, nullptr);
            runner.poison_with(kResetFaultRc);
            control().host_free_hook = [&](void *) {
                ++host_free_calls;
                return 0;
            };
            control().free_hook = [&](void *) {
                ++device_free_calls;
                return 0;
            };
            EXPECT_EQ(runner.call_retire_execution_gate(prepared, false), PTO_RUNTIME_ERR_INVALID_STATE);
            EXPECT_NE(prepared.execution_gate, nullptr);
            EXPECT_EQ(host_free_calls, 0u);
            EXPECT_EQ(device_free_calls, 0u);
            EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
            control().host_free_hook = {};
            control().free_hook = {};
            EXPECT_EQ(runner.finalize(), 0);
            prepared.execution_gate.reset();
            runner_owner.reset();
        } else {
            auto runner_owner = std::make_unique<UnconfirmedResetGateRunner>();
            auto &runner = *runner_owner;
            ASSERT_EQ(runner.call_prepare_execution_gate(prepared), 0);
            ASSERT_NE(prepared.execution_gate, nullptr);
            runner.poison_with(kResetFaultRc);
            control().host_free_hook = [&](void *) {
                ++host_free_calls;
                return 0;
            };
            control().free_hook = [&](void *) {
                ++device_free_calls;
                return 0;
            };
            EXPECT_EQ(runner.call_retire_execution_gate(prepared, false), PTO_RUNTIME_ERR_INVALID_STATE);
            EXPECT_NE(prepared.execution_gate, nullptr);
            EXPECT_EQ(runner.finalize(), -500);
            prepared.execution_gate.reset();
            runner_owner.reset();
            control().host_free_hook = {};
            control().free_hook = {};
            EXPECT_EQ(host_free_calls, 0u);
            EXPECT_EQ(device_free_calls, 0u);
            EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
        }
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24c. initialize_program_device(): when AICore stream creation fails with
    // an ordinary error and rollback rtStreamDestroy(stream_aicpu_) returns
    // 507899, surface 507899 and poison; when already poisoned during AICore
    // stream creation, skip rtStreamDestroy(stream_aicpu_).
    for (const bool already_poisoned : {false, true}) {
        SCOPED_TRACE(testing::Message() << "stream_rollback_already_poisoned=" << already_poisoned);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        const size_t destroys_before = control().stream_destroy_calls;
        control().stream_create_hook = [&](size_t call_index) -> int {
            if (call_index == 2u) {
                if (already_poisoned) runner.poison_with(kResetFaultRc);
                return -44;
            }
            return 0;
        };
        control().stream_destroy_rc = already_poisoned ? 0 : kResetFaultRc;
        control().stream_create_calls = 0;
        const int rc = runner.call_initialize_program_device();
        control().stream_create_hook = {};
        control().stream_destroy_rc = 0;

        if (already_poisoned) {
            EXPECT_EQ(rc, -44);
            EXPECT_EQ(control().stream_destroy_calls, destroys_before);
        } else {
            EXPECT_EQ(rc, kResetFaultRc);
            EXPECT_EQ(control().stream_destroy_calls, destroys_before + 1u);
        }
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24c-2. Ordinary rtStreamDestroy failure during bootstrap rollback retains
    // the stream out of `stream_aicpu_` (preventing silent reuse on retry and
    // allowing later init or finalize retry to destroy it), and ordinary
    // close failure retains both persistent streams until retry succeeds.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        control().stream_create_calls = 0;
        control().stream_create_hook = [](size_t call_index) -> int {
            return call_index == 2u ? -44 : 0;
        };
        control().stream_destroy_rc = -45;
        const size_t destroys_before = control().stream_destroy_calls;
        EXPECT_EQ(runner.call_initialize_program_device(), -44);
        EXPECT_EQ(control().stream_destroy_calls, destroys_before + 1u);
        EXPECT_TRUE(runner.can_accept_run());

        // Retrying init while destroy still fails reports -45 and does not
        // silently reuse the failed AICPU stream or create a second pair.
        const size_t creates_after_first = control().stream_create_calls;
        EXPECT_EQ(runner.call_initialize_program_device(), -45);
        EXPECT_EQ(control().stream_create_calls, creates_after_first);

        // Once destroy recovers, finalize destroys the retained rollback handle.
        control().stream_create_hook = {};
        control().stream_destroy_rc = 0;
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().stream_destroy_calls, destroys_before + 3u);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        rtStream_t s_cpu = nullptr;
        rtStream_t s_core = nullptr;
        ASSERT_EQ(rtStreamCreate(&s_cpu, 0), 0);
        ASSERT_EQ(rtStreamCreate(&s_core, 0), 0);
        runner.seed_persistent_streams(s_cpu, s_core);

        const size_t destroys_before = control().stream_destroy_calls;
        control().stream_destroy_rc = -45;
        EXPECT_EQ(runner.call_finalize_common(), -45);
        EXPECT_EQ(control().stream_destroy_calls, destroys_before + 2u);
        EXPECT_TRUE(runner.can_accept_run());

        // Retry after ordinary failure destroys both retained persistent streams.
        control().stream_destroy_rc = 0;
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().stream_destroy_calls, destroys_before + 4u);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24d. reserve_slot_runtime_args() / reserve_upload_source(): should_stop
    // halts before rtMemcpy and suppresses rtFreeHost on failed or superseded
    // pinned allocations while retaining pending_upload_release.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        Runtime host_rt{};
        RuntimeSharedState shared_src{};
        host_rt.dev.shared_state_addr = reinterpret_cast<uint64_t>(&shared_src);
        SlotPersistentArgs slot_args{};
        bool stop_flag = false;
        auto should_stop = +[](void *p) -> bool {
            return *static_cast<const bool *>(p);
        };

        // 1) Pre-allocated shared_state with !workers_initialized stops before rtMemcpy.
        slot_args.shared_state = static_cast<RuntimeSharedState *>(runner.alloc_raw_device(sizeof(RuntimeSharedState)));
        ASSERT_NE(slot_args.shared_state, nullptr);
        slot_args.workers_initialized = false;
        stop_flag = true;
        size_t copy_calls = 0;
        control().copy_hook = [&](rtMemcpyKind_t) {
            ++copy_calls;
            return 0;
        };
        EXPECT_EQ(
            reserve_slot_runtime_args(
                host_rt, runner.raw_allocator(), slot_args, 64, allocate_rt_pinned_host, should_stop, &stop_flag
            ),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        control().copy_hook = {};
        EXPECT_EQ(copy_calls, 0u);

        // 2) Pre-existing should_stop skips rtFreeHost on the live upload
        // source, and concurrent poison during a failed non-null pinned
        // allocation retains pending_upload_release without calling rtFreeHost.
        slot_args.workers_initialized = true;
        stop_flag = false;
        ASSERT_EQ(
            reserve_slot_runtime_args(
                host_rt, runner.raw_allocator(), slot_args, 64, allocate_rt_pinned_host, should_stop, &stop_flag
            ),
            0
        );
        void *const first_upload = slot_args.runtime_upload_source;
        ASSERT_NE(first_upload, nullptr);
        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };
        stop_flag = true;
        EXPECT_EQ(
            reserve_slot_runtime_args(
                host_rt, runner.raw_allocator(), slot_args, 128, allocate_rt_pinned_host, should_stop, &stop_flag
            ),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_EQ(slot_args.runtime_upload_source, first_upload);

        // Failed non-null pinned allocation that coincides with should_stop
        // retains pending_upload_release and skips rtFreeHost.
        SlotPersistentArgs cold_slot{};
        cold_slot.shared_state = slot_args.shared_state;
        cold_slot.workers_initialized = true;
        stop_flag = false;
        control().host_alloc_hook = [&](void *, size_t) {
            stop_flag = true;
            return -44;
        };
        EXPECT_EQ(
            reserve_slot_runtime_args(
                host_rt, runner.raw_allocator(), cold_slot, 128, allocate_rt_pinned_host, should_stop, &stop_flag
            ),
            -44
        );
        control().host_alloc_hook = {};
        control().host_free_hook = {};
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_NE(cold_slot.pending_upload_release, nullptr);
        EXPECT_EQ(cold_slot.runtime_upload_source, nullptr);

        // 3) Pinned-image replacement in allocate_program_input(),
        // acquire_transfer_storage_locked(), and acquire_scheduler_state_storage()
        // skips rtFreeHost on concurrent poison.
        std::shared_ptr<void> in0;
        ASSERT_EQ(runner.call_allocate_program_input(256, 64, in0), 0);
        in0.reset();
        host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };
        control().host_alloc_hook = [&](void *, size_t) {
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        EXPECT_EQ(runner.call_allocate_program_input(512, 64, in0), PTO_RUNTIME_ERR_INVALID_STATE);
        control().host_alloc_hook = {};
        control().host_free_hook = {};
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_EQ(in0, nullptr);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24d-2. acquire_transfer_storage_locked() and acquire_scheduler_state_storage()
    // skip rtFreeHost on concurrent poison during pinned replacement growth.
    for (const bool scheduler_path : {false, true}) {
        SCOPED_TRACE(testing::Message() << "pinned_replace_scheduler=" << scheduler_path);
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *dev = nullptr;
        void *host = nullptr;
        if (scheduler_path) {
            ASSERT_EQ(runner.call_acquire_scheduler_state_storage(0, 256, 64, &dev, &host), 0);
        } else {
            ASSERT_EQ(runner.call_acquire_transfer_storage(0, 256, 64, &host), 0);
        }
        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };
        control().host_alloc_hook = [&](void *, size_t) {
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        if (scheduler_path) {
            EXPECT_EQ(
                runner.call_acquire_scheduler_state_storage(0, 512, 64, &dev, &host), PTO_RUNTIME_ERR_INVALID_STATE
            );
        } else {
            EXPECT_EQ(runner.call_acquire_transfer_storage(0, 512, 64, &host), PTO_RUNTIME_ERR_INVALID_STATE);
            EXPECT_EQ(host, nullptr);
        }
        control().host_alloc_hook = {};
        control().host_free_hook = {};
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

#ifdef CONTEXT_ARCH_A5
    // 24e. A5 scheduler_notifications_.release() stops immediately on 507899
    // and surfaces 507899 past an earlier ordinary error (-44) so finalize()
    // poisons admission and enters fatal reset recovery.
    for (const bool ordinary_first : {false, true}) {
        SCOPED_TRACE(testing::Message() << "a5_cnt_notify_ordinary_first=" << ordinary_first);
        struct RecoveringA5NotifyRunner final : public ::DeviceRunner {
            RecoveringA5NotifyRunner() {
                device_id_ = 0;
                timeout_configuration_rc_ = 0;
            }
            using ::DeviceRunner::attach_current_thread;
            int finalize_impl() override {
                if (can_accept_run()) {
                    const int rc = finalize_common();
                    return rc != 0 ? recover_failed_close(rc) : 0;
                }
                if (terminal_reset_confirmed()) return 0;
                begin_fatal_close();
                device_health_.retire_generation();
                const int rc = abandon_common_after_device_failure();
                if (rc == 0) device_id_ = -1;
                return rc;
            }
        };
        control().cnt_notify_capacity = 16;
        auto runner_owner = std::make_unique<RecoveringA5NotifyRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
        ASSERT_EQ(runner.attach_current_thread(0), 0);
        SchedulerDoneNotifications notifs;
        ASSERT_EQ(runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::TASK_STATE, 3, &notifs), 0);
        ASSERT_EQ(notifs.addresses().size(), 3u);
        ASSERT_EQ(control().cnt_notify_slots.size(), 3u);
        notifs = {};

        control().cnt_notify_release_calls = 0;
        control().cnt_notify_destroyed = 0;
        size_t hook_calls = 0;
        control().cnt_notify_release_hook = [&](uint32_t) -> int {
            ++hook_calls;
            if (ordinary_first && hook_calls == 1u) return -44;
            return kResetFaultRc;
        };
        const int close_rc = runner.finalize();
        control().cnt_notify_release_hook = {};

        EXPECT_EQ(close_rc, kResetFaultRc);
        EXPECT_EQ(control().cnt_notify_release_calls, ordinary_first ? 2u : 1u);
        EXPECT_EQ(control().cnt_notify_destroyed, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24f. A5 acquire_scheduler_notifications() poisons admission immediately
    // on 507899 from quota-reclaim release or aclrtGetCurrentContext lookup,
    // and NotificationPool::release_with_outcome() stops on 507899 from
    // aclrtGetCurrentContext without calling aclrtSetCurrentContext or release.
    {
        struct RecoveringA5NotifyRunner final : public ::DeviceRunner {
            RecoveringA5NotifyRunner() {
                device_id_ = 0;
                timeout_configuration_rc_ = 0;
            }
            using ::DeviceRunner::attach_current_thread;
            int finalize_impl() override {
                if (can_accept_run()) {
                    const int rc = finalize_common();
                    return rc != 0 ? recover_failed_close(rc) : 0;
                }
                if (terminal_reset_confirmed()) return 0;
                begin_fatal_close();
                device_health_.retire_generation();
                const int rc = abandon_common_after_device_failure();
                if (rc == 0) device_id_ = -1;
                return rc;
            }
        };

        // 1) Quota exhaustion -> reclaim_idle returns 507899 -> poisons runner
        // and surfaces 507899 without follow-up release/destroy.
        {
            control().cnt_notify_capacity = 2;
            auto runner_owner = std::make_unique<RecoveringA5NotifyRunner>();
            auto &runner = *runner_owner;
            ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
            ASSERT_EQ(runner.attach_current_thread(0), 0);
            SchedulerDoneNotifications optional_lease;
            ASSERT_EQ(
                runner.acquire_scheduler_notifications(
                    0, SchedulerNotificationPurpose::CLAIM_SUPPLY, 2, &optional_lease
                ),
                0
            );
            optional_lease = {};

            control().cnt_notify_release_calls = 0;
            control().cnt_notify_destroyed = 0;
            control().cnt_notify_release_hook = [&](uint32_t) -> int {
                return kResetFaultRc;
            };
            SchedulerDoneNotifications calendar_lease;
            EXPECT_EQ(
                runner.acquire_scheduler_notifications(
                    1, SchedulerNotificationPurpose::CALENDAR_COUNTER, 2, &calendar_lease
                ),
                kResetFaultRc
            );
            control().cnt_notify_release_hook = {};
            EXPECT_FALSE(runner.can_accept_run());
            EXPECT_EQ(control().cnt_notify_release_calls, 1u);
            EXPECT_EQ(control().cnt_notify_destroyed, 0u);
            EXPECT_EQ(runner.finalize(), 0);
            runner_owner.reset();
            reset_pinned_transport_state();
            EXPECT_EQ(control().bytes, 0u);
        }

        // 2) aclrtGetCurrentContext returning 507899 inside NotificationPool
        // release stops before aclrtSetCurrentContext and rtReleaseDevResAddress.
        {
            control().cnt_notify_capacity = 8;
            auto runner_owner = std::make_unique<RecoveringA5NotifyRunner>();
            auto &runner = *runner_owner;
            ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
            ASSERT_EQ(runner.attach_current_thread(0), 0);
            SchedulerDoneNotifications lease;
            ASSERT_EQ(
                runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::TASK_STATE, 2, &lease), 0
            );
            lease = {};

            control().cnt_notify_release_calls = 0;
            control().cnt_notify_destroyed = 0;
            control().set_current_context_calls = 0;
            size_t ctx_calls = 0;
            control().get_current_context_hook = [&]() -> int {
                ++ctx_calls;
                return kResetFaultRc;
            };
            const int close_rc = runner.finalize();
            control().get_current_context_hook = {};

            EXPECT_EQ(close_rc, kResetFaultRc);
            EXPECT_EQ(ctx_calls, 1u);
            EXPECT_EQ(control().set_current_context_calls, 0u);
            EXPECT_EQ(control().cnt_notify_release_calls, 0u);
            EXPECT_EQ(control().cnt_notify_destroyed, 0u);
            EXPECT_FALSE(runner.can_accept_run());
            EXPECT_TRUE(runner.terminal_reset_confirmed());
            runner_owner.reset();
            reset_pinned_transport_state();
            EXPECT_EQ(control().bytes, 0u);
        }

        // 3) aclrtGetCurrentContext returning 507899 during acquire poisons
        // admission immediately with zero aclrtSetCurrentContext calls.
        {
            control().cnt_notify_capacity = 8;
            auto runner_owner = std::make_unique<RecoveringA5NotifyRunner>();
            auto &runner = *runner_owner;
            ASSERT_EQ(runner.execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
            ASSERT_EQ(runner.attach_current_thread(0), 0);
            control().set_current_context_calls = 0;
            size_t ctx_calls = 0;
            control().get_current_context_hook = [&]() -> int {
                ++ctx_calls;
                return kResetFaultRc;
            };
            SchedulerDoneNotifications blocked;
            EXPECT_EQ(
                runner.acquire_scheduler_notifications(0, SchedulerNotificationPurpose::TASK_STATE, 1, &blocked),
                kResetFaultRc
            );
            control().get_current_context_hook = {};
            EXPECT_EQ(ctx_calls, 1u);
            EXPECT_FALSE(runner.can_accept_run());
            EXPECT_EQ(control().set_current_context_calls, 0u);
            EXPECT_EQ(runner.finalize(), 0);
            runner_owner.reset();
            reset_pinned_transport_state();
            EXPECT_EQ(control().bytes, 0u);
        }
    }
#endif

    // 24g. reserve_calendar_sample() poisons admission immediately on 507899
    // from pinned host or device allocation so subsequent prepares cannot run.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *sample_dev = nullptr;
        std::shared_ptr<void> sample_owner;
        control().host_alloc_rc = kResetFaultRc;
        EXPECT_EQ(runner.reserve_calendar_sample(0, 256, &sample_dev, sample_owner), kResetFaultRc);
        control().host_alloc_rc = 0;
        EXPECT_EQ(sample_owner, nullptr);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        void *sample_dev = nullptr;
        std::shared_ptr<void> sample_owner;
        control().fail_allocation = control().allocations + 1u;
        control().allocation_failure_rc = kResetFaultRc;
        EXPECT_EQ(runner.reserve_calendar_sample(0, 256, &sample_dev, sample_owner), kResetFaultRc);
        control().fail_allocation = 0;
        control().allocation_failure_rc = -12;
        EXPECT_EQ(sample_owner, nullptr);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24h. prepare_device_snapshot() stops immediately when should_stop is set,
    // issuing zero pinned/device allocations, frees, or uploads.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        constexpr size_t kSnapshotHeader = 128;
        std::array<uint8_t, 3 * kSnapshotHeader> image{};
        image.fill(0x37);
        alignas(kSnapshotHeader) decltype(image) working{};
        uint64_t prerequisite = 0x42;
        uint64_t target = 0;
        const HostMetadataRegion regions[] = {
            {&target, &prerequisite, sizeof(prerequisite)}, {working.data(), image.data(), image.size(), true}
        };
        auto &slot_args = runner.slot_storage(0).args;
        ASSERT_EQ(slot_args.staged_launch_metadata.prepare(regions, 2, true), 0);
        Runtime host_rt{};
        KernelArgsHelper helper;
        ASSERT_EQ(helper.prepare_runtime_args(host_rt, runner.raw_allocator(), slot_args), 0);

        bool stop_flag = true;
        auto stopped = +[](void *p) -> bool {
            return *static_cast<const bool *>(p);
        };
        const size_t host_allocs_before = control().host_allocations;
        const size_t dev_allocs_before = control().allocations;
        size_t upload_calls = 0;
        EXPECT_EQ(
            helper.prepare_device_snapshot(
                [&](void *, const void *, size_t, bool &) {
                    ++upload_calls;
                    return 0;
                },
                stopped, &stop_flag
            ),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(control().host_allocations, host_allocs_before);
        EXPECT_EQ(control().allocations, dev_allocs_before);
        EXPECT_EQ(upload_calls, 0u);

        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24i. simpler_finalize_run() on a poisoned runner with an active execution
    // gate skips gate->retire(), preserves fatal execution_rc (507899), tears
    // down native run claims/observations/context cleanly, and never wedges
    // finalize().
    for (const bool fatal_exec : {false, true}) {
        SCOPED_TRACE(testing::Message() << "finalize_run_poisoned_gate_fatal_exec=" << fatal_exec);
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        Attempt attempt(runner, 0, 10099);
        ASSERT_EQ(attempt.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        ASSERT_NE(state, nullptr);
        ASSERT_NE(state->prepared_execution, nullptr);
        ASSERT_EQ(runner.call_prepare_execution_gate(*state->prepared_execution), 0);
        ASSERT_NE(state->prepared_execution->execution_gate, nullptr);
        if (fatal_exec) {
            state->active_execution = std::make_unique<DeviceRunnerBase::ActiveExecution>(
                std::move(state->prepared_execution), LaunchProgress::Complete
            );
            state->result_observed = true;
        }
        state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
        state->completion_rc = fatal_exec ? kResetFaultRc : 0;
        state->physical_complete = true;
        runner.poison_with(kResetFaultRc);

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            return 0;
        };
        const size_t stream_destroys_before = control().stream_destroy_calls;
        const int finalize_run_rc = simpler_finalize_run(&runner, attempt.storage);
        control().host_free_hook = {};

        EXPECT_EQ(finalize_run_rc, fatal_exec ? kResetFaultRc : PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(host_free_calls, 0u);
        EXPECT_EQ(control().stream_destroy_calls, stream_destroys_before);
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24j. simpler_finalize_run() surfaces fatal cleanup reset (507899) from
    // release_device_run_result() ahead of an ordinary non-reset execution_rc
    // (-1000) while completing host-side teardown cleanly.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        Attempt attempt(runner, 0, 10100);
        ASSERT_EQ(attempt.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        ASSERT_NE(state, nullptr);
        ASSERT_NE(state->prepared_execution, nullptr);
        ASSERT_EQ(
            runner.call_ensure_device_run_result_region(
                state->prepared_execution->identity, state->prepared_execution->kernel_args
            ),
            0
        );
        ASSERT_NE(state->prepared_execution->kernel_args.run_result, nullptr);
        void *const result_ptr = state->prepared_execution->kernel_args.run_result->lease.device_ptr();
        ASSERT_NE(result_ptr, nullptr);
        state->prepared_execution->kernel_args.run_result->retain_evidence = true;
        state->prepared_execution->kernel_args.run_result->read = RunRecordRead::Ok;
        state->active_execution = std::make_unique<DeviceRunnerBase::ActiveExecution>(
            std::move(state->prepared_execution), LaunchProgress::Complete
        );
        state->result_observed = true;
        state->physical_complete = true;
        state->completion_rc = PTO_RUNTIME_ERR_INTERNAL;
        state->phase.store(NativeRunPhase::Complete, std::memory_order_release);

        size_t target_free_hits = 0;
        control().free_hook = [&](void *ptr) {
            if (ptr == result_ptr) {
                ++target_free_hits;
                return kResetFaultRc;
            }
            return 0;
        };
        const int finalize_run_rc = simpler_finalize_run(&runner, attempt.storage);
        control().free_hook = {};

        EXPECT_EQ(target_free_hits, 1u);
        EXPECT_EQ(finalize_run_rc, kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24k. Confirmed reset via recover_failed_close(507899) returns 507899
    // while restoring healthy admission and keeping terminal_reset_confirmed()
    // latched. Re-attaching the same runner on a healthy device clears stale
    // device_unusable_observed_ so unmanaged arena releases and destruction
    // without a second finalize() free live HBM instead of silently leaking.
    {
        struct ReusableResetRunner final : public UnconfirmedResetGateRunner {
            int finalize_impl() override {
                if (can_accept_run()) {
                    const int rc = finalize_common();
                    return rc != 0 ? recover_failed_close(rc) : 0;
                }
                if (terminal_reset_confirmed()) return 0;
                begin_fatal_close();
                device_health_.retire_generation();
                const int rc = abandon_common_after_device_failure();
                if (rc == 0) {
                    device_id_ = -1;
                    poisoned.store(false, std::memory_order_release);
                }
                return rc;
            }
            int reinit_healthy() { return attach_current_thread(0); }
            void *alloc_raw_device(size_t bytes) { return mem_alloc_.alloc(bytes); }
            int call_release_arena_backing(void *p) { return release_arena_backing(p); }
        };

        auto runner_owner = std::make_unique<ReusableResetRunner>();
        auto &runner = *runner_owner;
        void *initial_dev = runner.alloc_raw_device(4096);
        ASSERT_NE(initial_dev, nullptr);
        control().free_rc = kResetFaultRc;
        const int close_rc = runner.finalize();
        control().free_rc = 0;
        EXPECT_EQ(close_rc, kResetFaultRc);
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());

        // Re-initialize the same runner on a healthy device.
        reset_pinned_transport_state();
        ASSERT_EQ(runner.reinit_healthy(), 0);
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        void *reused_dev = runner.alloc_raw_device(4096);
        ASSERT_NE(reused_dev, nullptr);
        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            if (ptr == reused_dev) ++free_calls;
            return 0;
        };
        // Unmanaged arena backing release must free HBM instead of silently leaking.
        EXPECT_EQ(runner.call_release_arena_backing(reused_dev), 0);
        EXPECT_EQ(free_calls, 1u);

        // Allocate live raw and pooled-heap HBM on the re-attached healthy
        // runner and destroy it without calling a second finalize(): destruction
        // must free all live HBM rather than re-poisoning from terminal reset.
        void *dtor_dev = runner.alloc_raw_device(4096);
        ASSERT_NE(dtor_dev, nullptr);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 4096, 0, 0), 0);
        ASSERT_GT(control().bytes, 0u);
        size_t dtor_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dtor_free_calls;
            return 0;
        };
        runner_owner.reset();
        control().free_hook = {};
        EXPECT_GE(dtor_free_calls, 2u);
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24l. When export_host_clock_alignment_log fails
    // (unwritable output_prefix) alongside 507899 from release_device_run_result,
    // simpler_finalize_run() preserves 507899 rather than masking it behind -1000.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        Attempt attempt(runner, 0, 10101);
        ASSERT_EQ(attempt.prepare(), 0);
        auto *state = static_cast<NativeRunContext<DeviceRunnerBase> *>(attempt.storage);
        ASSERT_NE(state, nullptr);
        ASSERT_NE(state->prepared_execution, nullptr);
        ASSERT_EQ(
            runner.call_ensure_device_run_result_region(
                state->prepared_execution->identity, state->prepared_execution->kernel_args
            ),
            0
        );
        void *const result_ptr = state->prepared_execution->kernel_args.run_result->lease.device_ptr();
        ASSERT_NE(result_ptr, nullptr);
        state->prepared_execution->kernel_args.run_result->retain_evidence = true;
        state->prepared_execution->kernel_args.run_result->read = RunRecordRead::Ok;
        std::snprintf(
            state->config.output_prefix, sizeof(state->config.output_prefix), "%s",
            "/proc/nonexistent_dir_clock_log/clock_align"
        );
        state->execution_retired = true;
        state->clock_alignment_log_required = true;
        state->active_execution = std::make_unique<DeviceRunnerBase::ActiveExecution>(
            std::move(state->prepared_execution), LaunchProgress::Complete
        );
        state->result_observed = true;
        state->physical_complete = true;
        state->completion_rc = 0;
        state->phase.store(NativeRunPhase::Complete, std::memory_order_release);

        control().free_hook = [&](void *ptr) {
            return ptr == result_ptr ? kResetFaultRc : 0;
        };
        const int finalize_run_rc = simpler_finalize_run(&runner, attempt.storage);
        control().free_hook = {};

        EXPECT_EQ(finalize_run_rc, kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24m. When KernelExecutionState::close() encounters an ordinary failure
    // (-44) followed by a device reset (507899), close stops immediately,
    // latches -44 in unexpected_teardown_error(), poisons admission with 507899,
    // and lets managed A5 return the first error (-44) while A2/A3 surfaces 507899.
    {
        struct FakeKernelCloseOps {
            size_t destroy_event_calls{0};
            size_t destroy_stream_calls{0};
            int next_handle{1};
            int current_ctx_token{1};
            static int get_device(void *, int *out) noexcept {
                *out = 0;
                return 0;
            }
            static int get_context(void *ctx, void **out) noexcept {
                *out = &static_cast<FakeKernelCloseOps *>(ctx)->current_ctx_token;
                return 0;
            }
            static int create_handle(void *ctx, void **out) noexcept {
                auto *self = static_cast<FakeKernelCloseOps *>(ctx);
                *out = reinterpret_cast<void *>(static_cast<uintptr_t>(self->next_handle++));
                return 0;
            }
            static int destroy_event(void *ctx, void *) noexcept {
                auto *self = static_cast<FakeKernelCloseOps *>(ctx);
                ++self->destroy_event_calls;
                return self->destroy_event_calls == 1u ? -44 : kResetFaultRc;
            }
            static int destroy_stream(void *ctx, void *) noexcept {
                auto *self = static_cast<FakeKernelCloseOps *>(ctx);
                ++self->destroy_stream_calls;
                return 0;
            }
            KernelContextOps table() {
                KernelContextOps ops{};
                ops.context = this;
                ops.get_current_device = &get_device;
                ops.get_current_context = &get_context;
                ops.create_hidden_stream = &create_handle;
                ops.destroy_hidden_stream = &destroy_stream;
                ops.create_event = &create_handle;
                ops.destroy_event = &destroy_event;
                return ops;
            }
        };
        struct ManagedKernelCloseRunner final : public RecoveringResetRunner {
            ManagedKernelCloseRunner() :
                RecoveringResetRunner(/*managed_workspace=*/true) {}
            int init_kernel_state(const KernelContextOps &ops) { return kernel_exec_state_.initialize(0, ops); }
            int call_finalize_common() { return finalize_common(); }
            int kernel_unexpected_teardown_error() const { return kernel_exec_state_.unexpected_teardown_error(); }
            int fatal_rc() const { return close_fatal_rc_; }
        };

        FakeKernelCloseOps fake_ops;
        auto runner_owner = std::make_unique<ManagedKernelCloseRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.init_kernel_state(fake_ops.table()), 0);
        const int close_rc = runner.call_finalize_common();
#ifdef CONTEXT_ARCH_A5
        EXPECT_EQ(close_rc, -44);
#else
        EXPECT_EQ(close_rc, kResetFaultRc);
#endif
        EXPECT_EQ(fake_ops.destroy_event_calls, 2u);
        EXPECT_EQ(fake_ops.destroy_stream_calls, 0u);
        EXPECT_EQ(runner.kernel_unexpected_teardown_error(), -44);
        EXPECT_EQ(runner.fatal_rc(), kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 24n. ~DeviceRunnerBase() and mid-destructor release_arena_backing() reset
    // cut-off must call load_aicpu_op_.ForgetWithoutUnload() so ~LoadAicpuOp()
    // never invokes RTS/ACL cleanup on a faulted device context.
    for (const bool mid_destructor_reset : {false, true}) {
        SCOPED_TRACE(testing::Message() << "loader_forget_mid_dtor=" << mid_destructor_reset);
        control().loader_forget_calls = 0;
        control().loader_destructor_finalize_calls = 0;
        control().loader_has_live_state = true;
        auto runner_owner = std::make_unique<UnconfirmedResetGateRunner>();
        auto &runner = *runner_owner;
        if (mid_destructor_reset) {
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 4096, 0, 0), 0);
            control().free_hook = [](void *) {
                return kResetFaultRc;
            };
        } else {
            runner.poison_with(kResetFaultRc);
        }
        runner_owner.reset();
        control().free_hook = {};
        EXPECT_GE(control().loader_forget_calls, 1u);
        EXPECT_EQ(control().loader_destructor_finalize_calls, 0u);
        EXPECT_FALSE(control().loader_has_live_state);
        native_admission_transport::release_provider_state();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 25. allocate_required_pinned_host() / reclaim_idle_transfers_locked()
    // stops before 2nd free & retry alloc when 1st rtFreeHost poisons admission
    // and returns 0; acquire_arena_backing() skips rtFree when non-reset alloc
    // failure with storage coincides with poison.
    {
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        std::shared_ptr<void> in0, in1;
        ASSERT_EQ(runner.call_allocate_program_input(256, 64, in0), 0);
        ASSERT_EQ(runner.call_allocate_program_input(512, 64, in1), 0);
        in0.reset();
        in1.reset();

        size_t host_free_calls = 0;
        control().host_free_hook = [&](void *) {
            ++host_free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        static size_t alloc_attempts = 0;
        alloc_attempts = 0;
        void *out_ptr = nullptr;
        const int rc = runner.call_allocate_required_pinned_host(&out_ptr, 256, [](void **p, size_t) -> int {
            ++alloc_attempts;
            *p = nullptr;
            return ACL_ERROR_RT_MEMORY_ALLOCATION;
        });
        control().host_free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(host_free_calls, 1u);
        EXPECT_EQ(alloc_attempts, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // 11. Terminal allocator sweep (both unmanaged and managed) stops before
    // freeing the 2nd block when the 1st free returns 0 after poisoning admission.
    for (bool managed : {false, true}) {
        SCOPED_TRACE(testing::Message() << "sweep_poison_managed=" << managed);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(managed);
        auto &runner = *runner_owner;
        ASSERT_NE(runner.alloc_raw_device(512), nullptr);
        ASSERT_NE(runner.alloc_raw_device(512), nullptr);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        const int close_rc = runner.finalize();
        control().free_hook = {};

        EXPECT_NE(close_rc, 0);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_TRUE(runner.terminal_reset_confirmed());
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, SharedHeapQuotaRefusalOnGrowthPreservesLivePeer) {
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
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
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

TEST_F(NativeAdmissionTest, IdleSharedHeapGrowsWithinBudgetAndReusesHighWaterMark) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    // Strict two-phase CoW growth holds old (64) and new (128) concurrently until
    // commit, then reclaims the idle superseded 64 * kUnit generation on commit.
    ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    const auto gen1_id = runner.heap_backing_identity();
    ASSERT_FALSE(gen1_id.expired());
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);
    ASSERT_GT(runner.charged(), 64 * kUnit);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(1);
    }
    void *grown_base = runner.pooled_heap_base();
    ASSERT_NE(grown_base, nullptr);
    EXPECT_TRUE(gen1_id.expired());
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_EQ(runner.heap_allocations(), 2u);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_LE(runner.charged(), 140 * kUnit);

    // Smaller follow-up request reuses the high-water backing with zero allocation.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 32 * kUnit, 0, kUnit), 0);
    }
    EXPECT_EQ(runner.pooled_heap_base(), grown_base);
    EXPECT_EQ(runner.heap_allocations(), 2u);
    EXPECT_EQ(runner.heap_leases(), 2u);

    runner.release_heap_lease(0);
    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, IdlePooledHeapSurvivesTemporaryAllocationPressure) {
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

TEST_F(NativeAdmissionTest, SharedHeapGrowthWaitsForLivePeerThenSucceedsAfterRetirement) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    // Live slot 0 holds 64 * kUnit staging + 64 * kUnit heap (~130 * kUnit).
    // Within 220 * kUnit, slot 1's 128 * kUnit CoW growth cannot coexist with
    // slot 0's live staging (130 + 128 > 220) and must park until slot 0 retires;
    // once slot 0 retires, 64 (old heap) + 128 (new heap) <= 220 succeeds CoW
    // and commit reclaims the superseded 64 * kUnit heap.
    ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        void *temporary = nullptr;
        size_t temp_cap = 0;
        ASSERT_EQ(runner.acquire_retained_temp(0, 64 * kUnit, &temporary, &temp_cap), 0);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *old = runner.pooled_heap_base();
    std::memset(old, 0x5a, 64 * kUnit);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT
        );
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
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(1);
    }
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_EQ(runner.heap_allocations(), 2u);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_LE(runner.charged(), 140 * kUnit);
    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, SharedHeapGrowthBesideLivePeerRetainsAndReclaimsSupersededGeneration) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(256 * kUnit));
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
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(1);
    }
    void *grown = runner.pooled_heap_base();
    EXPECT_NE(grown, old);
    EXPECT_EQ(runner.heap_leases(), 2u);
    EXPECT_EQ(runner.heap_allocations(), 2u);
    EXPECT_EQ(runner.retired_heaps(), 1u);
    const auto charged_with_both = runner.charged();
    const std::vector<unsigned char> expected(64 * kUnit, 0x5a);
    EXPECT_EQ(std::memcmp(old, expected.data(), expected.size()), 0);

    // Retiring slot 0 allows reclaim to free the superseded 64 * kUnit heap.
    runner.release_heap_lease(0);
    runner.retire(0);
    ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_LT(runner.charged(), charged_with_both);

    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, QuantizedHeapGrowthFallsBackToRequiredBytesUnderTightBudget) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(150 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        // Quantized target (192 * kUnit) exceeds the 150 * kUnit budget; exact 128 * kUnit fits.
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 128 * kUnit, 0, kUnit, false, 192 * kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *base = runner.pooled_heap_base();
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_EQ(runner.heap_allocations(), 1u);

    // Next request with the same required/target sizes hits covers(required) with zero allocation.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit, false, 192 * kUnit), 0);
    }
    EXPECT_EQ(runner.pooled_heap_base(), base);
    EXPECT_EQ(runner.heap_allocations(), 1u);

    runner.release_heap_lease(0);
    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, ImpossibleHeapGrowthPreservesIdleHeap) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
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
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 256 * kUnit, 0, kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    EXPECT_EQ(runner.pooled_heap_base(), base);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, OverflowingHeapSizeIsRejectedBeforeAllocation) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *base = runner.pooled_heap_base();
    const auto charged = runner.charged();
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, SIZE_MAX - 10, 0, kUnit), PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    EXPECT_EQ(runner.pooled_heap_base(), base);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_EQ(runner.charged(), charged);
    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
}

TEST_F(NativeAdmissionTest, QuantizedHeapHeadroomDoesNotStarvePeerRegionsAndPeerFailureRollsBackGrowth) {
    // Part A: quantized headroom would starve runtime_pool, so setup drops
    // headroom to exact gm_heap_size and succeeds on the first call.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 128 * kUnit, 0, 48 * kUnit, false, 200 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
        EXPECT_EQ(runner.heap_allocations(), 1u);
        EXPECT_LE(runner.charged(), 220 * kUnit);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
    }

    // Part B: when peer runtime_pool staging fails after a heap growth, the
    // unused heap growth is rolled back, freeing the candidate and restoring
    // the predecessor as current.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *old_base = runner.pooled_heap_base();
        void *old_raw = runner.heap_raw();
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        const auto charged_before = runner.charged();

        // Heap growth (96 * kUnit) fits beside live 64 * kUnit (total 160 <= 220),
        // but peer runtime_pool (96 * kUnit) exceeds the 220 * kUnit budget.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 0, 96 * kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        EXPECT_EQ(runner.pooled_heap_base(), old_base);
        EXPECT_EQ(runner.heap_raw(), old_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(1);

        // Context is not wedged: a fitting peer succeeds next.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 64 * kUnit, 0, 16 * kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        runner.release_heap_lease(0);
        runner.release_heap_lease(1);
        runner.retire(0);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
    }
}

TEST_F(NativeAdmissionTest, FixedGrantReclaimsDrainedRetiredHeapBeforeGrowth) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(350 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    const auto gen1_id = runner.heap_backing_identity();
    ASSERT_FALSE(gen1_id.expired());
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(1);
    }
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::Launched);
    ASSERT_EQ(runner.retired_heaps(), 1u);

    // Drain slot 0 without calling explicit reclaim so gen1 sits drained in retired_.
    runner.release_heap_lease(0);
    runner.retire(0);
    ASSERT_EQ(runner.retired_heaps(), 1u);
    ASSERT_FALSE(gen1_id.expired());

    // 128 + 192 = 320 <= 350 fits once drained gen1 (64) is reclaimed; 64 + 128 + 192 = 384 does not.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 192 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    EXPECT_EQ(runner.heap_capacity(), 192 * kUnit);
    EXPECT_TRUE(gen1_id.expired());
    EXPECT_LE(runner.charged(), 350 * kUnit);
    EXPECT_EQ(runner.retired_heaps(), 1u);  // live gen2 on slot 1

    runner.release_heap_lease(0);
    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.retire(1);

    // Subcase B: managed workspace with an unenforced limit (`limit = 0`) and a
    // tight physical device ceiling. Drained retired gen1 must be physically
    // freed before allocating gen3 even though `make_room_locked` sees no quota
    // cap (128 + 192 <= 350 fits after freeing gen1; 64 + 128 + 192 = 384 fails).
    {
        HeapLeaseRunner phys_runner(AdmissionMode::FixedGrant);
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, phys_runner.begin_workspace(0));
            ASSERT_EQ(phys_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            phys_runner.note_run_resources_proven(0);
        }
        const auto phys_gen1_id = phys_runner.heap_backing_identity();
        ASSERT_FALSE(phys_gen1_id.expired());
        phys_runner.note_workspace_run_fact(phys_runner.direct_runs[0], Fact::Launched);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, phys_runner.begin_workspace(1));
            ASSERT_EQ(phys_runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
            phys_runner.note_run_resources_proven(1);
        }
        phys_runner.note_workspace_run_fact(phys_runner.direct_runs[1], Fact::Launched);
        ASSERT_EQ(phys_runner.retired_heaps(), 1u);

        phys_runner.release_heap_lease(0);
        phys_runner.retire(0);
        ASSERT_EQ(phys_runner.retired_heaps(), 1u);
        ASSERT_FALSE(phys_gen1_id.expired());

        control().ceiling = base_bytes + 350 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, phys_runner.begin_workspace(0));
            ASSERT_EQ(phys_runner.setup_static_arena(0, {0, 0, 0}, true, 192 * kUnit, 0, kUnit), 0);
            phys_runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(phys_runner.heap_capacity(), 192 * kUnit);
        EXPECT_TRUE(phys_gen1_id.expired());
        EXPECT_LE(control().bytes, base_bytes + 350 * kUnit);
        EXPECT_EQ(phys_runner.retired_heaps(), 1u);  // live gen2 on slot 1

        control().ceiling = std::numeric_limits<size_t>::max();
        phys_runner.release_heap_lease(0);
        phys_runner.release_heap_lease(1);
        phys_runner.note_workspace_run_fact(phys_runner.direct_runs[0], Fact::NoDeviceSubmission);
        phys_runner.retire(0);
        phys_runner.retire(1);
    }

    // Subcase C (pre-unpublished retired heap, matching `reclaim_caller_backing`):
    // `reclaim_prepared_storage()` removes drained gen1 from `ScratchPool::retired_`
    // without physically freeing it, leaving `retired_heaps() == 0` while gen1 is
    // unpublished and reclaimable in `WorkspaceManager`. Subsequent `FixedGrant`
    // growth under `limit = 0` + tight physical ceiling must physically free gen1
    // before allocating gen3 without disturbing an unrelated detached gm_sm block.
    {
        HeapLeaseRunner runner_c(AdmissionMode::FixedGrant);
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_c.begin_workspace(0));
            ASSERT_EQ(runner_c.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 8 * kUnit, kUnit), 0);
            runner_c.note_run_resources_proven(0);
        }
        const auto gen1_id_c = runner_c.heap_backing_identity();
        void *const sm_raw = runner_c.gm_sm_raw(0);
        ASSERT_NE(sm_raw, nullptr);
        runner_c.note_workspace_run_fact(runner_c.direct_runs[0], Fact::Launched);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner_c.begin_workspace(1));
            ASSERT_EQ(runner_c.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
            runner_c.note_run_resources_proven(1);
        }
        runner_c.note_workspace_run_fact(runner_c.direct_runs[1], Fact::Launched);

        runner_c.release_heap_lease(0);
        runner_c.retire(0);
        // Drain `ScratchPool::retired_` directly (same effect as `reclaim_caller_backing`
        // calling `reclaim_prepared_storage()`).
        ASSERT_EQ(runner_c.heap_pool().reclaim_retired(), 1u);
        ASSERT_EQ(runner_c.retired_heaps(), 0u);
        ASSERT_FALSE(gen1_id_c.expired());

        // 128 + 192 + 8 (gm_sm) + pads <= 360 fits once gen1 (64) is physically freed;
        // 64 + 128 + 192 + 8 > 360 fails if gen1 stays allocated.
        control().ceiling = base_bytes + 360 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_c.begin_workspace(0));
            ASSERT_EQ(runner_c.setup_static_arena(0, {0, 0, 0}, true, 192 * kUnit, 0, kUnit), 0);
            runner_c.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner_c.heap_capacity(), 192 * kUnit);
        EXPECT_TRUE(gen1_id_c.expired());
        // Unrelated detached gm_sm block stays owned (region-scoped heap reclaim).
        EXPECT_TRUE(runner_c.workspace_owns(sm_raw));

        control().ceiling = std::numeric_limits<size_t>::max();
        runner_c.release_heap_lease(0);
        runner_c.release_heap_lease(1);
        runner_c.note_workspace_run_fact(runner_c.direct_runs[0], Fact::NoDeviceSubmission);
        runner_c.retire(0);
        runner_c.retire(1);
    }

    // Subcase D (post-BackendFailed retry on concurrently drained GmHeap):
    // gen1 is unpublished in WorkspaceManager, but an external BackingLease keeps
    // it non-reclaimable across `setup_static_arena` entry and drops right before
    // the first backend allocation hits `control().ceiling` (`BackendFailed`).
    // `acquire_pooled_heap` must reclaim obsolete GmHeap blocks outside
    // `heap_pool_->mutex_` and succeed on retry.
    {
        HeapLeaseRunner runner_d(AdmissionMode::FixedGrant);
        WorkspaceManager::BackingLease external_lease;
        size_t alloc_attempts = 0;
        runner_d.install_heap_alloc_observer([&](size_t bytes) {
            if (bytes >= 192 * kUnit) {
                ++alloc_attempts;
                if (alloc_attempts == 1) external_lease.reset();
            }
        });
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_d.begin_workspace(0));
            ASSERT_EQ(runner_d.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner_d.note_run_resources_proven(0);
        }
        external_lease = runner_d.workspace_ledger().retain_backing(runner_d.heap_raw());
        ASSERT_NE(external_lease, nullptr);
        const auto gen1_id_d = runner_d.heap_backing_identity();
        runner_d.note_workspace_run_fact(runner_d.direct_runs[0], Fact::Launched);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner_d.begin_workspace(1));
            ASSERT_EQ(runner_d.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
            runner_d.note_run_resources_proven(1);
        }
        runner_d.note_workspace_run_fact(runner_d.direct_runs[1], Fact::Launched);

        runner_d.release_heap_lease(0);
        runner_d.retire(0);
        ASSERT_EQ(runner_d.heap_pool().reclaim_retired(), 1u);
        ASSERT_EQ(runner_d.retired_heaps(), 0u);

        control().ceiling = base_bytes + 350 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_d.begin_workspace(0));
            ASSERT_EQ(runner_d.setup_static_arena(0, {0, 0, 0}, true, 192 * kUnit, 0, kUnit), 0);
            runner_d.note_run_resources_proven(0);
        }
        EXPECT_EQ(alloc_attempts, 2u);
        EXPECT_EQ(runner_d.heap_capacity(), 192 * kUnit);
        EXPECT_TRUE(gen1_id_d.expired());
        EXPECT_LE(control().bytes, base_bytes + 350 * kUnit);

        control().ceiling = std::numeric_limits<size_t>::max();
        runner_d.heap_alloc_observer_ = {};
        runner_d.release_heap_lease(0);
        runner_d.release_heap_lease(1);
        runner_d.note_workspace_run_fact(runner_d.direct_runs[0], Fact::NoDeviceSubmission);
        runner_d.retire(0);
        runner_d.retire(1);
    }

    // Subcase E (post-acquire GmHeap reclaim before peer staging):
    // gen1 becomes reclaimable during `ScratchPool::acquire` while gen3 (192)
    // still fits beside gen1 (64) + gen2 (128) under a 400 * kUnit physical
    // ceiling, whereas peer runtime_pool (48) fits ONLY once gen1 is physically
    // freed before `run_peer_setup()` (128 + 192 + 48 <= 400; + 64 = 432 > 400).
    {
        HeapLeaseRunner runner_e(AdmissionMode::FixedGrant);
        WorkspaceManager::BackingLease external_lease;
        bool dropped_external = false;
        runner_e.install_heap_alloc_observer([&](size_t bytes) {
            if (!dropped_external && bytes >= 192 * kUnit) {
                dropped_external = true;
                external_lease.reset();
            }
        });
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_e.begin_workspace(0));
            ASSERT_EQ(runner_e.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner_e.note_run_resources_proven(0);
        }
        external_lease = runner_e.workspace_ledger().retain_backing(runner_e.heap_raw());
        ASSERT_NE(external_lease, nullptr);
        const auto gen1_id_e = runner_e.heap_backing_identity();
        runner_e.note_workspace_run_fact(runner_e.direct_runs[0], Fact::Launched);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner_e.begin_workspace(1));
            ASSERT_EQ(runner_e.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
            runner_e.note_run_resources_proven(1);
        }
        runner_e.note_workspace_run_fact(runner_e.direct_runs[1], Fact::Launched);

        runner_e.release_heap_lease(0);
        runner_e.retire(0);
        ASSERT_EQ(runner_e.heap_pool().reclaim_retired(), 1u);
        ASSERT_EQ(runner_e.retired_heaps(), 0u);

        control().ceiling = base_bytes + 400 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner_e.begin_workspace(0));
            ASSERT_EQ(runner_e.setup_static_arena(0, {0, 0, 0}, true, 192 * kUnit, 0, 48 * kUnit), 0);
            runner_e.note_run_resources_proven(0);
        }
        EXPECT_TRUE(dropped_external);
        EXPECT_EQ(runner_e.heap_capacity(), 192 * kUnit);
        EXPECT_TRUE(gen1_id_e.expired());
        EXPECT_LE(control().bytes, base_bytes + 400 * kUnit);

        control().ceiling = std::numeric_limits<size_t>::max();
        runner_e.heap_alloc_observer_ = {};
        runner_e.release_heap_lease(0);
        runner_e.release_heap_lease(1);
        runner_e.note_workspace_run_fact(runner_e.direct_runs[0], Fact::NoDeviceSubmission);
        runner_e.retire(0);
        runner_e.retire(1);
    }
}

TEST_F(NativeAdmissionTest, PooledHeapPeerAllocationThrowAndGenerationResetPreserveInvariants) {
    // Subcase A (FixedGrant same-backing gm_sm reuse + throwing runtime_pool):
    // `cleanup_aborted_peers` with `last_announced_region` must drop the run ref
    // on reused gm_sm without unpublishing it, roll back gen2 restoring gen1,
    // and allow the next call to reuse gm_sm cleanly.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 32 * kUnit, 16 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const sm_raw = runner.gm_sm_raw(0);
        ASSERT_NE(sm_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        // Detach gm_sm (0 bytes), then re-commit at 16 * kUnit reusing the same
        // 32 * kUnit sm_raw backing so `gm_sm->cached_size` is genuinely 16 * kUnit.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, true, 64 * kUnit, 0, 16 * kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, true, 64 * kUnit, 16 * kUnit, 16 * kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        ASSERT_EQ(runner.gm_sm_raw(0), sm_raw);
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
        const auto charged_before = runner.charged();

        auto run2 = runner.begin_workspace(2);
        bool saw_run2_holding_sm_before_throw = false;
        runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
            // Confirm gm_sm (24 > 16) actually entered Replace and referenced
            // sm_raw in place before runtime_pool throws.
            saw_run2_holding_sm_before_throw = runner.holds(run2);
            throw std::runtime_error("injected runtime_pool throw");
        });
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, run2);
            EXPECT_THROW(
                (void)runner.setup_static_arena(2, {0, 0, 1}, true, 128 * kUnit, 24 * kUnit, 32 * kUnit),
                std::runtime_error
            );
        }
        runner.clear_runtime_pool_hooks();
        EXPECT_TRUE(saw_run2_holding_sm_before_throw);
        EXPECT_FALSE(runner.holds(run2));
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_TRUE(runner.workspace_owns(sm_raw));
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(2);

        // Next call reuses preserved gen1 and sm_raw cleanly.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 24 * kUnit, 16 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner.gm_sm_raw(0), sm_raw);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B (Automatic mode with freshly staged gm_sm + throwing runtime_pool):
    // `release_pool_lease` must roll back Automatic peer claims and physically
    // reclaim both aborted gm_sm and gen2 while preserving gen1.
    {
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();

        runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
            throw std::runtime_error("injected automatic peer throw");
        });
        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            EXPECT_THROW(
                (void)runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 32 * kUnit, 48 * kUnit),
                std::runtime_error
            );
        }
        runner.clear_runtime_pool_hooks();
        EXPECT_FALSE(runner.holds(run1));
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase C (`instance_heap_generation` preserved on commit-time reclaim
    // failure and cleared to 0 by `finalize()`).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        const uint64_t gen1_id = runner.runtime_pool_region(0)->instance_heap_generation;
        ASSERT_NE(gen1_id, 0u);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        control().free_hook = [&](void *ptr) -> int {
            return ptr == gen1_raw ? -41 : 0;
        };
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            EXPECT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 128 * kUnit, 0, kUnit), -41);
        }
        EXPECT_EQ(runner.runtime_pool_region(0)->instance_heap_generation, gen1_id);
        control().free_hook = {};
        runner.rollback_run_plan(0);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(runner.runtime_pool_region(0)->instance_heap_generation, 0u);
    }
}

TEST_F(NativeAdmissionTest, AutomaticPooledHeapGrowthTokenWaitDoesNotReclaimUnrelatedObsoleteBlock) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 16 * kUnit, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *const sm_raw = runner.gm_sm_raw(0);
    ASSERT_NE(sm_raw, nullptr);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    // Detach gm_sm on slot 0 (leaving sm_raw obsolete and reclaimable) while
    // slot 0 acquires the Automatic growth token and stays unproven.
    auto run0 = runner.begin_workspace(0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 96 * kUnit, 0, kUnit), 0);
    }
    ASSERT_TRUE(runner.workspace_owns(sm_raw));

    size_t sm_free_attempts = 0;
    control().free_hook = [&](void *ptr) -> int {
        if (ptr == sm_raw) {
            ++sm_free_attempts;
            return -53;
        }
        return 0;
    };

    // Slot 1 requests a larger heap and hits `claim_growth_permission` -> WAIT.
    // Unwinding `release_pool_lease` must NOT touch unrelated obsolete `sm_raw`,
    // must NOT swallow a failing free, and must NOT degrade the ledger.
    auto run1 = runner.begin_workspace(1);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT
        );
    }
    EXPECT_EQ(sm_free_attempts, 0u);
    EXPECT_FALSE(runner.workspace_ledger().degraded());
    EXPECT_TRUE(runner.workspace_owns(sm_raw));

    control().free_hook = {};
    runner.rollback_run_plan(1);
    runner.note_run_resources_proven(0);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
    runner.retire(0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, FixedGrantPooledHeapRefusalPreservesUnrelatedDetachedGmSm) {
    // Subcase A (heap refusal before peer staging): managed workspace with
    // generous limit (400 * kUnit) and a physical ceiling that rejects heap
    // growth (128 * kUnit). `finish_heap_growth_refusal` must not sweep the
    // unrelated detached gm_sm block or degrade on its free hook.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 16 * kUnit, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const sm_raw = runner.gm_sm_raw(0);
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        ASSERT_TRUE(runner.workspace_owns(sm_raw));

        size_t sm_free_attempts = 0;
        control().free_hook = [&](void *ptr) -> int {
            if (ptr == sm_raw) {
                ++sm_free_attempts;
                return -55;
            }
            return 0;
        };
        control().ceiling = base_bytes + 120 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INTERNAL);
        }
        EXPECT_EQ(sm_free_attempts, 0u);
        EXPECT_FALSE(runner.workspace_ledger().degraded());
        EXPECT_TRUE(runner.workspace_owns(sm_raw));
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);

        control().ceiling = std::numeric_limits<size_t>::max();
        control().free_hook = {};
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B (peer runtime_pool refusal with gm_sm_size == 0): heap growth
    // (96 * kUnit) succeeds beside gen1 (64 * kUnit) and detached sm_raw
    // (16 * kUnit); peer runtime_pool (120 * kUnit) hits physical ceiling.
    // Rollback must free gen2 (GmHeap only) while leaving sm_raw untouched.
    {
        HeapLeaseRunner phys_runner(AdmissionMode::FixedGrant);
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, phys_runner.begin_workspace(0));
            ASSERT_EQ(phys_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 16 * kUnit, kUnit), 0);
            phys_runner.note_run_resources_proven(0);
        }
        void *const phys_sm_raw = phys_runner.gm_sm_raw(0);
        void *const phys_gen1_base = phys_runner.pooled_heap_base();
        phys_runner.release_heap_lease(0);
        phys_runner.note_workspace_run_fact(phys_runner.direct_runs[0], Fact::NoDeviceSubmission);
        phys_runner.retire(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, phys_runner.begin_workspace(0));
            ASSERT_EQ(phys_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            phys_runner.note_run_resources_proven(0);
        }
        phys_runner.release_heap_lease(0);
        phys_runner.note_workspace_run_fact(phys_runner.direct_runs[0], Fact::NoDeviceSubmission);
        phys_runner.retire(0);
        ASSERT_TRUE(phys_runner.workspace_owns(phys_sm_raw));

        size_t phys_sm_free_attempts = 0;
        control().free_hook = [&](void *ptr) -> int {
            if (ptr == phys_sm_raw) {
                ++phys_sm_free_attempts;
                return -57;
            }
            return 0;
        };
        control().ceiling = base_bytes + 220 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, phys_runner.begin_workspace(1));
            EXPECT_EQ(
                phys_runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 0, 120 * kUnit), PTO_RUNTIME_ERR_INTERNAL
            );
        }
        EXPECT_EQ(phys_sm_free_attempts, 0u);
        EXPECT_FALSE(phys_runner.workspace_ledger().degraded());
        EXPECT_TRUE(phys_runner.workspace_owns(phys_sm_raw));
        EXPECT_EQ(phys_runner.pooled_heap_base(), phys_gen1_base);
        EXPECT_EQ(phys_runner.heap_capacity(), 64 * kUnit);

        control().ceiling = std::numeric_limits<size_t>::max();
        control().free_hook = {};
        phys_runner.rollback_run_plan(1);
        EXPECT_EQ(phys_runner.finalize(), 0);
    }

    // Subcase C (per-bank RegionKey peer scoping): bank 0 holds an obsolete
    // detached gm_sm block while slot 1 stages gm_sm on bank 1 (24 * kUnit)
    // and fails on bank 1 runtime_pool (120 * kUnit). Rollback must reclaim
    // only bank 1's aborted gm_sm block and leave bank 0's detached gm_sm untouched.
    {
        HeapLeaseRunner bank_runner(AdmissionMode::FixedGrant);
        const size_t base_bytes = control().bytes;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, bank_runner.begin_workspace(0));
            ASSERT_EQ(bank_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 16 * kUnit, kUnit), 0);
            bank_runner.note_run_resources_proven(0);
        }
        void *const bank0_sm_raw = bank_runner.gm_sm_raw(0);
        void *const gen1_base = bank_runner.pooled_heap_base();
        bank_runner.release_heap_lease(0);
        bank_runner.note_workspace_run_fact(bank_runner.direct_runs[0], Fact::NoDeviceSubmission);
        bank_runner.retire(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, bank_runner.begin_workspace(0));
            ASSERT_EQ(bank_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            bank_runner.note_run_resources_proven(0);
        }
        bank_runner.release_heap_lease(0);
        bank_runner.note_workspace_run_fact(bank_runner.direct_runs[0], Fact::NoDeviceSubmission);
        bank_runner.retire(0);
        ASSERT_TRUE(bank_runner.workspace_owns(bank0_sm_raw));
        const size_t reserved_before_failure = bank_runner.workspace_ledger().reserved_bytes();

        size_t bank0_sm_free_attempts = 0;
        control().free_hook = [&](void *ptr) -> int {
            if (ptr == bank0_sm_raw) {
                ++bank0_sm_free_attempts;
                return -58;
            }
            return 0;
        };
        // Allows bank 1 gm_sm (24 * kUnit) to stage beside existing ~81 * kUnit,
        // while rejecting bank 1 runtime_pool (120 * kUnit).
        control().ceiling = base_bytes + 160 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, bank_runner.begin_workspace(1));
            EXPECT_EQ(
                bank_runner.setup_static_arena(1, {0, 1, 1}, true, 64 * kUnit, 24 * kUnit, 120 * kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        EXPECT_EQ(bank0_sm_free_attempts, 0u);
        EXPECT_FALSE(bank_runner.workspace_ledger().degraded());
        EXPECT_TRUE(bank_runner.workspace_owns(bank0_sm_raw));
        EXPECT_EQ(bank_runner.workspace_ledger().reserved_bytes(), reserved_before_failure);
        EXPECT_EQ(bank_runner.pooled_heap_base(), gen1_base);

        control().ceiling = std::numeric_limits<size_t>::max();
        control().free_hook = {};
        bank_runner.rollback_run_plan(1);
        EXPECT_EQ(bank_runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, LiveHostStagingPreventsDestroyingIdleHeapOnImpossibleGrowth) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *old_base = runner.pooled_heap_base();
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);

    // Slot 1 holds 64 * kUnit of live host staging, so 128 * kUnit heap cannot fit
    // even if the idle 64 * kUnit heap were freed (64 + 128 = 192 > 160).
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        void *temporary = nullptr;
        size_t temp_cap = 0;
        ASSERT_EQ(runner.acquire_retained_temp(1, 64 * kUnit, &temporary, &temp_cap), 0);
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    EXPECT_EQ(runner.pooled_heap_base(), old_base);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    runner.rollback_run_plan(1);
}

TEST_F(NativeAdmissionTest, FixedGrantPublishFailureUnpublishesCandidateBlockForReclaim) {
    WorkspaceManager workspace;
    WorkspaceManager::Backend backend{};
    backend.acquire = [](void *, size_t bytes) -> void * {
        return std::malloc(bytes);
    };
    backend.release = [](void *, void *ptr, int *rc) -> WorkspaceManager::ReleaseOutcome {
        if (rc != nullptr) *rc = 0;
        std::free(ptr);
        return WorkspaceManager::ReleaseOutcome::Freed;
    };
    ASSERT_TRUE(workspace.configure(backend));

    const auto region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
    auto run = std::make_shared<WorkspaceRun>();
    struct AllocCtx {
        WorkspaceManager *ws;
        WorkspaceManager::RegionKey region;
        WorkspaceManager::Run run;
    } ctx{&workspace, region, run};
    auto alloc_fn = [](void *raw_ctx, size_t bytes) -> void * {
        auto *c = static_cast<AllocCtx *>(raw_ctx);
        return c->ws->acquire(c->region, c->run, bytes);
    };
    auto free_fn = [](void *raw_ctx, void *ptr) {
        auto *c = static_cast<AllocCtx *>(raw_ctx);
        if (!c->ws->owns(ptr)) std::free(ptr);
    };
    ScratchPool pool(alloc_fn, free_fn, &ctx, [&](void *raw) {
        workspace.note_unpublished(raw);
    });

    // Non-zero publish return must unpublish the candidate block so dropping
    // the run ref alone lets reclaim_obsolete() release it.
    void *failed_raw = nullptr;
    ScratchPool::Lease lease;
    EXPECT_EQ(
        pool.acquire(
            4096, &lease, 4096,
            [&](void *raw, std::shared_ptr<const void> *) {
                failed_raw = raw;
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    ASSERT_NE(failed_raw, nullptr);
    ASSERT_TRUE(workspace.release_ref(failed_raw, run, /*unpublish=*/false));
    EXPECT_EQ(workspace.reclaim_obsolete(), 0);
    EXPECT_FALSE(workspace.owns(failed_raw));
    EXPECT_EQ(workspace.reserved_bytes(), 0u);

    // Thrown publish callback must also unpublish the candidate block.
    void *thrown_raw = nullptr;
    EXPECT_EQ(
        pool.acquire(
            4096, &lease, 4096,
            [&](void *raw, std::shared_ptr<const void> *) -> int {
                thrown_raw = raw;
                throw std::runtime_error("publish threw");
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    ASSERT_NE(thrown_raw, nullptr);
    ASSERT_TRUE(workspace.release_ref(thrown_raw, run, /*unpublish=*/false));
    EXPECT_EQ(workspace.reclaim_obsolete(), 0);
    EXPECT_FALSE(workspace.owns(thrown_raw));
    EXPECT_EQ(workspace.reserved_bytes(), 0u);
}

TEST_F(NativeAdmissionTest, PooledHeapArenaReleaseObservesManagedBlockPinnedAndOwned) {
    // Deterministically exercises the concurrent-reclaimer race during
    // `gen.arena.release()`: before `release_arena_backing(ptr)` checks
    // `workspace_.owns(ptr)`, an adversarial reclaimer runs
    // `reclaim_obsolete_arena_region(GmHeap)`. Every managed block must stay
    // non-reclaimable and owned until `arena.release()` finishes.

    // Subcase A & B: Real `DeviceRunnerBase::setup_static_arena` retired-generation
    // release (`commit_growth`) and uncommitted growth rollback (`rollback_unused_growth`).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        size_t free_calls = 0;
        size_t reclaimable_during_free = 0;
        size_t unowned_during_free = 0;
        std::vector<void *> seen_freed_ptrs;
        runner.install_heap_lifecycle_observers({}, [&](void *ptr) {
            ++free_calls;
            seen_freed_ptrs.push_back(ptr);
            if (runner.workspace_ledger().has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                ++reclaimable_during_free;
            }
            EXPECT_EQ(
                runner.workspace_ledger().reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 0
            );
            if (!runner.workspace_owns(ptr)) ++unowned_during_free;
        });

        // Initial gen1 (64 * kUnit), then retire it so growing to gen2 (128 * kUnit)
        // releases drained gen1 inside `commit_growth`.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        ASSERT_NE(gen1_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        void *const gen2_raw = runner.heap_raw();
        ASSERT_NE(gen2_raw, nullptr);
        EXPECT_NE(gen2_raw, gen1_raw);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(seen_freed_ptrs.back(), gen1_raw);
        EXPECT_EQ(reclaimable_during_free, 0u);
        EXPECT_EQ(unowned_during_free, 0u);
        EXPECT_FALSE(runner.workspace_owns(gen1_raw));

        // Trigger rollback of uncommitted gen3 (192 * kUnit) via peer runtime_pool failure.
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
        runner.intercept_runtime_pool_alloc(2, []() -> void * {
            return nullptr;
        });
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
            EXPECT_EQ(
                runner.setup_static_arena(2, {0, 0, 2}, true, 192 * kUnit, 0, 16 * kUnit), PTO_RUNTIME_ERR_INTERNAL
            );
        }
        runner.clear_runtime_pool_hooks();
        EXPECT_EQ(free_calls, 2u);
        void *const gen3_raw = seen_freed_ptrs.back();
        EXPECT_NE(gen3_raw, gen2_raw);
        EXPECT_EQ(reclaimable_during_free, 0u);
        EXPECT_EQ(unowned_during_free, 0u);
        EXPECT_FALSE(runner.workspace_owns(gen3_raw));
        EXPECT_EQ(runner.heap_raw(), gen2_raw);
        EXPECT_TRUE(runner.workspace_owns(gen2_raw));
        runner.rollback_run_plan(2);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase C: Real `DeviceRunnerBase::setup_static_arena` `on_new_gen` failure
    // in both FixedGrant and Automatic modes. Retiring the active run right after
    // `acquire_arena_backing` drops `b.refs` while leaving `b.current == true` as
    // the sole pin; `on_new_gen` fails on `workspace_.reference`, and `arena.release()`
    // must complete before `retire_`/post-`acquire` cleanup makes `raw` reclaimable.
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        HeapLeaseRunner runner(mode);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        size_t free_calls = 0;
        size_t reclaimable_during_free = 0;
        size_t unowned_during_free = 0;
        void *aborted_raw = nullptr;
        WorkspaceManager::Run run_to_retire;
        runner.install_heap_lifecycle_observers(
            [&](void *raw) {
                if (run_to_retire) {
                    aborted_raw = raw;
                    auto r = std::move(run_to_retire);
                    runner.note_workspace_run_fact(r, Fact::NoDeviceSubmission);
                    runner.note_workspace_run_fact(r, Fact::BindingsReleased);
                }
            },
            [&](void *ptr) {
                ++free_calls;
                if (runner.workspace_ledger().has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                    ++reclaimable_during_free;
                }
                EXPECT_EQ(
                    runner.workspace_ledger().reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 0
                );
                if (!runner.workspace_owns(ptr)) ++unowned_during_free;
            }
        );

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        ASSERT_NE(gen1_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        auto failing_run = runner.begin_workspace(1);
        run_to_retire = failing_run;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, failing_run);
            EXPECT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INTERNAL);
        }
        ASSERT_NE(aborted_raw, nullptr);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(reclaimable_during_free, 0u);
        EXPECT_EQ(unowned_during_free, 0u);
        EXPECT_FALSE(runner.workspace_owns(aborted_raw));
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_TRUE(runner.workspace_owns(gen1_raw));
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase D: Direct `ScratchPool` + `WorkspaceManager` `on_new_gen` failure
    // with null (context-owned) run, where `b.current == true` is the sole pin.
    {
        WorkspaceManager workspace;
        WorkspaceManager::Backend backend{};
        backend.acquire = [](void *, size_t bytes) -> void * {
            return std::malloc(bytes);
        };
        backend.release = [](void *, void *ptr, int *rc) -> WorkspaceManager::ReleaseOutcome {
            if (rc != nullptr) *rc = 0;
            std::free(ptr);
            return WorkspaceManager::ReleaseOutcome::Freed;
        };
        ASSERT_TRUE(workspace.configure(backend));

        struct Ctx {
            WorkspaceManager *ws;
            WorkspaceManager::RegionKey region;
            size_t free_calls{0};
            size_t double_free_attempts{0};
            size_t reclaimable_during_free{0};
        } ctx{&workspace, WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap)};
        auto alloc_fn = [](void *raw_ctx, size_t bytes) -> void * {
            auto *c = static_cast<Ctx *>(raw_ctx);
            return c->ws->acquire(c->region, WorkspaceManager::Run{}, bytes);
        };
        auto free_fn = [](void *raw_ctx, void *ptr) {
            auto *c = static_cast<Ctx *>(raw_ctx);
            ++c->free_calls;
            if (c->ws->has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap)) {
                ++c->reclaimable_during_free;
            }
            EXPECT_EQ(c->ws->reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 0);
            if (!c->ws->owns(ptr)) {
                ++c->double_free_attempts;
                std::free(ptr);
            }
        };
        ScratchPool pool(alloc_fn, free_fn, &ctx, [&](void *raw) {
            workspace.note_unpublished(raw);
        });

        void *failed_raw = nullptr;
        ScratchPool::Lease lease;
        EXPECT_EQ(
            pool.acquire(
                4096, &lease, 4096,
                [&](void *raw, std::shared_ptr<const void> *) -> int {
                    failed_raw = raw;
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
            ),
            PTO_RUNTIME_ERR_INTERNAL
        );
        ASSERT_NE(failed_raw, nullptr);
        EXPECT_EQ(ctx.free_calls, 1u);
        EXPECT_EQ(ctx.reclaimable_during_free, 0u);
        EXPECT_EQ(ctx.double_free_attempts, 0u);
        EXPECT_TRUE(workspace.has_reclaimable_arena_region(WorkspaceManager::ArenaRegion::GmHeap));
        EXPECT_EQ(workspace.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 0);
        EXPECT_FALSE(workspace.owns(failed_raw));
        EXPECT_EQ(workspace.reserved_bytes(), 0u);
    }
}

TEST_F(NativeAdmissionTest, NullRunAbortCleanupDoesNotUnpublishReissuedBlock) {
    // Exercises null-run (context-owned `setup_static_arena` without an active
    // WorkspaceRun) abort cleanup in both FixedGrant and Automatic modes. Once
    // `retire_` or `StageAborted` unpublishes the aborted block, a concurrent
    // reclaim + allocator reuse can hand the exact same address to an unrelated
    // live block `B2`. Post-abort cleanup must not call `release_ref(ptr, nullptr, true)`
    // and silently unpublish `B2`.
    const auto other_region = WorkspaceManager::arena_region(3, WorkspaceManager::ArenaRegion::GmSm);

    // Subcase A: `on_new_gen` failure inside `setup_static_arena` with null run.
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        HeapLeaseRunner runner(mode);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));

        auto retired_run = std::make_shared<WorkspaceRun>();
        runner.note_workspace_run_fact(retired_run, Fact::NoDeviceSubmission);
        runner.note_workspace_run_fact(retired_run, Fact::BindingsReleased);

        void *aborted_raw = nullptr;
        size_t aborted_bytes = 0;
        void *reissued_b2 = nullptr;
        bool trigger_failure = false;
        DeviceRunnerBase::PrepareWorkspaceScope *active_null_scope = nullptr;
        runner.install_heap_lifecycle_observers(
            [&](void *raw) {
                if (!trigger_failure) return;
                trigger_failure = false;
                aborted_raw = raw;
                aborted_bytes = runner.workspace_ledger().block_bytes(raw);
                // Force real `on_new_gen` to fail on `workspace_.reference` without
                // altering `B1` (`B1.current == true`, `B1.refs.empty()`).
                active_null_scope->set_run(1, retired_run);
                DeviceRunnerBase::set_workspace_plan_region(
                    WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap)
                );
            },
            {},
            [&](void *raw) {
                if (raw != aborted_raw || reissued_b2 != nullptr) return;
                // Restore null-run context before `release_failed_candidate` runs,
                // reclaim `B1`, and deterministically reissue its exact pointer to `B2`.
                active_null_scope->set_run(1, WorkspaceManager::Run{});
                DeviceRunnerBase::set_workspace_plan_region(
                    WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap)
                );
                control().reuse_once = {raw, aborted_bytes};
                EXPECT_EQ(
                    runner.workspace_ledger().reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 0
                );
                EXPECT_FALSE(runner.workspace_owns(raw));
                reissued_b2 = runner.workspace_ledger().acquire(other_region, WorkspaceManager::Run{}, aborted_bytes);
                EXPECT_EQ(reissued_b2, raw);
            }
        );

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        ASSERT_NE(gen1_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        {
            // Explicit null-run PrepareWorkspaceScope keeps a single ClaimScope
            // active across `acquire_arena_backing` (`Claim{raw, nullptr, false}`)
            // and `release_failed_candidate`.
            DeviceRunnerBase::PrepareWorkspaceScope null_scope(1);
            active_null_scope = &null_scope;
            trigger_failure = true;
            EXPECT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), PTO_RUNTIME_ERR_INTERNAL);
            active_null_scope = nullptr;
        }
        ASSERT_NE(aborted_raw, nullptr);
        ASSERT_EQ(reissued_b2, aborted_raw);
        EXPECT_FALSE(runner.workspace_ledger().has_reclaimable_region(other_region));
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
        EXPECT_TRUE(runner.workspace_owns(reissued_b2));
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_TRUE(runner.workspace_owns(gen1_raw));

        control().reuse_once = {};
        ASSERT_TRUE(runner.workspace_ledger().note_unpublished(reissued_b2));
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
        EXPECT_FALSE(runner.workspace_owns(reissued_b2));
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: Aborted peer `gm_sm` staging inside `setup_static_arena` with null run.
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        HeapLeaseRunner runner(mode);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        ASSERT_NE(gen1_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        void *aborted_sm_raw = nullptr;
        void *reissued_b2 = nullptr;
        const auto bank1_sm_region = WorkspaceManager::arena_region(1, WorkspaceManager::ArenaRegion::GmSm);
        runner.install_gm_sm_post_free_observer(1, [&](void *ptr) {
            if (reissued_b2 != nullptr) return;
            aborted_sm_raw = ptr;
            const size_t sm_bytes = runner.workspace_ledger().block_bytes(ptr);
            ASSERT_GT(sm_bytes, 0u);
            control().reuse_once = {ptr, sm_bytes};
            EXPECT_EQ(runner.workspace_ledger().reclaim_obsolete_region(bank1_sm_region), 0);
            EXPECT_FALSE(runner.workspace_owns(ptr));
            reissued_b2 = runner.workspace_ledger().acquire(other_region, WorkspaceManager::Run{}, sm_bytes);
            EXPECT_EQ(reissued_b2, ptr);
        });
        runner.intercept_runtime_pool_alloc(1, []() -> void * {
            return nullptr;
        });

        // No `PrepareWorkspaceScope` -> context-owned `setup_static_arena` (`run == nullptr`).
        EXPECT_NE(runner.setup_static_arena(1, {0, 1, 1}, true, 64 * kUnit, 24 * kUnit, 120 * kUnit), 0);
        runner.clear_runtime_pool_hooks();
        runner.gm_sm_post_free_observer_ = {};
        ASSERT_NE(aborted_sm_raw, nullptr);
        ASSERT_EQ(reissued_b2, aborted_sm_raw);
        EXPECT_FALSE(runner.workspace_ledger().has_reclaimable_region(other_region));
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
        EXPECT_TRUE(runner.workspace_owns(reissued_b2));
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_TRUE(runner.workspace_owns(gen1_raw));

        control().reuse_once = {};
        ASSERT_TRUE(runner.workspace_ledger().note_unpublished(reissued_b2));
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), 0);
        EXPECT_FALSE(runner.workspace_owns(reissued_b2));
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, ConcurrentReuseAndGrowthPreservesPublishedHeap) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(1024 * kUnit));

    size_t cur_units = 32;
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, cur_units * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    for (int round = 0; round < 8; ++round) {
        const size_t reuse_units = cur_units;
        const size_t grow_units = cur_units + 16;
        void *const prev_raw = runner.heap_raw();
        auto run_reuse = runner.begin_workspace(0);
        auto run_grow = runner.begin_workspace(1);

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        int ready = 0;
        auto barrier = [&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            if (++ready == 2) gate_cv.notify_all();
            else
                gate_cv.wait(lk, [&]() {
                    return ready == 2;
                });
        };

        int rc_reuse = -1;
        int rc_grow = -1;
        std::thread t_reuse([&]() {
            barrier();
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run_reuse);
            rc_reuse = runner.setup_static_arena(0, {0, 0, 0}, true, reuse_units * kUnit, 0, kUnit);
        });
        std::thread t_grow([&]() {
            barrier();
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run_grow);
            rc_grow = runner.setup_static_arena(1, {0, 0, 1}, true, grow_units * kUnit, 0, kUnit);
        });
        t_reuse.join();
        t_grow.join();
        ASSERT_EQ(rc_reuse, 0);
        ASSERT_EQ(rc_grow, 0);

        void *const new_raw = runner.heap_raw();
        ASSERT_NE(new_raw, nullptr);
        ASSERT_NE(new_raw, prev_raw);
        EXPECT_EQ(runner.heap_capacity(), grow_units * kUnit);

        runner.release_heap_lease(0);
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(run_reuse, Fact::NoDeviceSubmission);
        runner.note_workspace_run_fact(run_grow, Fact::NoDeviceSubmission);
        runner.retire(0);
        runner.retire(1);
        ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);

        // Superseded heap must be reclaimed while the newly published generation stays current.
        EXPECT_FALSE(runner.workspace_owns(prev_raw));
        EXPECT_TRUE(runner.workspace_owns(new_raw));
        EXPECT_EQ(runner.retired_heaps(), 0u);
        cur_units = grow_units;
    }
}

TEST_F(NativeAdmissionTest, FailedHeapOrPeerGrowthNeverDiscardsIdleHeapUnderQuotaOrPhysicalOom) {
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        SCOPED_TRACE(mode == AdmissionMode::FixedGrant ? "FixedGrant" : "Automatic");

        // Subcase A (tight workspace quota): 64 * kUnit idle heap in 160 * kUnit
        // budget cannot coexist with 128 * kUnit replacement. Strict CoW refuses
        // without releasing the idle 64 * kUnit heap, and a follow-up <= 64 * kUnit
        // run reuses it with zero allocation even with zero free device memory.
        {
            HeapLeaseRunner runner(mode);
            ASSERT_TRUE(runner.set_workspace_limit(160 * kUnit));
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            void *const gen1_base = runner.pooled_heap_base();
            void *const gen1_raw = runner.heap_raw();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
            const auto charged_before = runner.charged();
            const size_t allocs_before = runner.heap_allocations();

            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
                EXPECT_EQ(
                    runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit),
                    SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
                );
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_raw(), gen1_raw);
            EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
            EXPECT_EQ(runner.heap_allocations(), allocs_before);
            EXPECT_EQ(runner.retired_heaps(), 0u);
            EXPECT_EQ(runner.charged(), charged_before);
            runner.rollback_run_plan(1);

            // Follow-up small run reuses preserved gen1 with zero allocation.
            control().ceiling = control().bytes;
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_allocations(), allocs_before);
            control().ceiling = std::numeric_limits<size_t>::max();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
        }

        // Subcase B (workspace quota sufficient, physical device allocation fails on
        // new heap): 128 * kUnit fits in workspace limit (300 * kUnit), but device
        // allocator ceiling blocks the 128 * kUnit allocation. The idle 64 * kUnit
        // heap must remain untouched and reusable with zero allocation.
        {
            HeapLeaseRunner runner(mode);
            ASSERT_TRUE(runner.set_workspace_limit(300 * kUnit));
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            void *const gen1_base = runner.pooled_heap_base();
            void *const gen1_raw = runner.heap_raw();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
            const auto charged_before = runner.charged();
            const size_t allocs_before = runner.heap_allocations();

            control().ceiling = control().bytes + 96 * kUnit;
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
                const int rc = runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit);
                EXPECT_EQ(
                    rc, mode == AdmissionMode::FixedGrant ? PTO_RUNTIME_ERR_INTERNAL :
                                                            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
                );
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_raw(), gen1_raw);
            EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
            EXPECT_EQ(runner.heap_allocations(), allocs_before);
            EXPECT_EQ(runner.retired_heaps(), 0u);
            EXPECT_EQ(runner.charged(), charged_before);
            runner.rollback_run_plan(1);

            control().ceiling = control().bytes;
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_allocations(), allocs_before);
            control().ceiling = std::numeric_limits<size_t>::max();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
        }

        // Subcase C (workspace quota sufficient, new heap succeeds, physical device
        // allocation fails on peer runtime_pool): gen2 (128) allocates beside pinned
        // idle gen1 (64), gm_sm (24) stages, then runtime_pool (48) hits physical
        // ceiling. Both gen2 and aborted gm_sm must roll back and restore gen1 intact.
        {
            HeapLeaseRunner runner(mode);
            ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            void *const gen1_base = runner.pooled_heap_base();
            void *const gen1_raw = runner.heap_raw();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
            const auto charged_before = runner.charged();

            // Ceiling admits gen2 (128 + pad) + gm_sm (24 + pad) ~ 154, blocks
            // runtime_pool (48 + pad).
            control().ceiling = control().bytes + 170 * kUnit;
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
                const int rc = runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 24 * kUnit, 48 * kUnit);
                EXPECT_EQ(
                    rc, mode == AdmissionMode::FixedGrant ? PTO_RUNTIME_ERR_INTERNAL :
                                                            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
                );
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_raw(), gen1_raw);
            EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
            EXPECT_EQ(runner.retired_heaps(), 0u);
            EXPECT_EQ(runner.charged(), charged_before);
            const size_t allocs_after_rollback = runner.heap_allocations();
            runner.rollback_run_plan(1);

            // Follow-up <= 64 * kUnit run reuses preserved gen1 with zero allocation.
            control().ceiling = control().bytes;
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
                runner.note_run_resources_proven(0);
            }
            EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
            EXPECT_EQ(runner.heap_allocations(), allocs_after_rollback);
            control().ceiling = std::numeric_limits<size_t>::max();
            runner.release_heap_lease(0);
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
        }
    }

    // Subcase D (quantized headroom pre-drop): optional headroom (128) does not fit
    // alongside idle gen1 (64) and peer runtime_pool (48) in 220, so setup drops
    // headroom to exact 96 * kUnit and commits cleanly (64 + 96 + 48 <= 220).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto gen1_id = runner.heap_backing_identity();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 0, 48 * kUnit, false, 128 * kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        EXPECT_EQ(runner.heap_capacity(), 96 * kUnit);
        EXPECT_TRUE(gen1_id.expired());
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_LE(runner.charged(), 160 * kUnit);

        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
    }
}

TEST_F(NativeAdmissionTest, AutomaticAdmissionYieldsIdleStagingBeforeCoWHeapGrowth) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    // 64 (idle staging) + 64 (idle heap) + 128 (new heap) > 220, so attempt 1
    // reclaims idle HostStaging[0]; attempt 2 then grows 64 -> 128 CoW within 220
    // and reclaims superseded 64 on commit.
    ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        void *temporary = nullptr;
        size_t temp_cap = 0;
        ASSERT_EQ(runner.acquire_retained_temp(0, 64 * kUnit, &temporary, &temp_cap), 0);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    const auto gen1_id = runner.heap_backing_identity();
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);

    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(1);
    }
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_TRUE(gen1_id.expired());
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_LE(runner.charged(), 140 * kUnit);

    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(1);
}

TEST_F(NativeAdmissionTest, ProvisionalConsumerCommitPromotesGrowthAndUnpinsPredecessor) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(256 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *const gen1_raw = runner.heap_raw();
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);

    // Simulate a grower (slot 1) having published provisional gen2 with
    // defer_reclaim=true (pinning idle gen1 in retired_) while mid-way through
    // peer staging.
    ScratchPool::Lease gen2_lease;
    const auto heap_region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
    auto grower_run = runner.begin_workspace(1);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, grower_run);
        DeviceRunnerBase::set_workspace_plan_region(heap_region);
        bool grew = false;
        ASSERT_EQ(
            runner.heap_pool().acquire(
                128 * kUnit, &gen2_lease, 128 * kUnit,
                [&](void *raw, std::shared_ptr<const void> *backing_out) -> int {
                    if (!runner.workspace_ledger().reference(raw, grower_run)) return PTO_RUNTIME_ERR_INTERNAL;
                    auto backing = runner.workspace_ledger().retain_backing(raw);
                    if (!backing) return PTO_RUNTIME_ERR_INTERNAL;
                    runner.workspace_ledger().note_published(heap_region, raw);
                    *backing_out = std::move(backing);
                    return 0;
                },
                &grew, /*defer_reclaim=*/true
            ),
            0
        );
        ASSERT_TRUE(grew);
    }
    void *const gen2_base = runner.pooled_heap_base();
    ASSERT_EQ(runner.retired_heaps(), 1u);

    // A concurrent consumer (slot 0) joins provisional gen2 and commits peer
    // staging. Because slot 0 is now a committed consumer of gen2, commit
    // promotes gen2 to committed and unpins/reclaims idle gen1.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_FALSE(runner.workspace_owns(gen1_raw));
    EXPECT_EQ(runner.pooled_heap_base(), gen2_base);

    // Even if slot 0 later releases its lease before the original grower's peer
    // staging fails, gen2 is already committed and must NOT be rolled back.
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    EXPECT_FALSE(runner.heap_pool().rollback_unused_growth(gen2_lease, [&](void *restored_raw) {
        runner.workspace_ledger().note_published(heap_region, restored_raw);
    }));
    ASSERT_TRUE(runner.workspace_ledger().release_ref(gen2_lease.raw, grower_run, /*unpublish=*/false));
    ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
    EXPECT_EQ(runner.pooled_heap_base(), gen2_base);
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_EQ(runner.retired_heaps(), 0u);
}

TEST_F(NativeAdmissionTest, PeerStagingOverQuotaWithBothGmSmAndRuntimePoolRollsBackCleanly) {
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        SCOPED_TRACE(mode == AdmissionMode::FixedGrant ? "FixedGrant" : "Automatic");
        HeapLeaseRunner runner(mode);
        ASSERT_TRUE(runner.set_workspace_limit(250 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        ASSERT_EQ(runner.heap_leases(), 0u);
        const auto charged_before = runner.charged();

        // Allocates gen2 (128) beside pinned idle gen1 (64), stages gm_sm (40)
        // -> reserved ~233, then runtime_pool (48) hits OverQuota (~281 > 250).
        // Strict CoW rolls back both gen2 and aborted gm_sm without leaking or
        // disturbing gen1.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 40 * kUnit, 48 * kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(1);
    }
}

TEST_F(NativeAdmissionTest, ReleaseAttemptRefsReleasesParkedHeapLeaseSoSupersededHeapReclaimsOnGrowth) {
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        SCOPED_TRACE(mode == AdmissionMode::FixedGrant ? "FixedGrant" : "Automatic");
        HeapLeaseRunner runner(mode);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));

        // Warm gen1 (64 * kUnit) and prove/retire slot 0 so no growth token is held.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto gen1_id = runner.heap_backing_identity();
        ASSERT_FALSE(gen1_id.expired());
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        ASSERT_EQ(runner.heap_leases(), 0u);

        // Slot 1 acquires gen1 via fast-path reuse, then parks before launch
        // (e.g. SoC SRAM notification wait): releasing unsubmitted attempt refs
        // must also release slot 1's pooled heap lease so gen1 is not pinned
        // across subsequent growth.
        auto run1 = runner.begin_workspace(1);
        const int wait_owner = 1;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            ASSERT_EQ(runner.heap_leases(), 1u);
            runner.release_attempt_refs(1, run1, &wait_owner);
        }
        EXPECT_EQ(runner.heap_leases(), 0u);

        // Slot 0 now grows to 128 * kUnit CoW within 220 * kUnit; because slot 1
        // dropped its parked lease, commit reclaims gen1 immediately instead of
        // leaving it pinned in retired_.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 128 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
        EXPECT_TRUE(gen1_id.expired());
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_LE(runner.charged(), 140 * kUnit);

        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        runner.rollback_run_plan(1);
    }
}

TEST_F(NativeAdmissionTest, FixedGrantPeerFailureWithoutIdlePredecessorReleasesAbortedGmSmRef) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    // Keep gen1 live on slot 0 while slot 1 grows to gen2 and fails peer staging.
    void *const gen1_base = runner.pooled_heap_base();
    void *const gen1_raw = runner.heap_raw();
    ASSERT_EQ(runner.heap_leases(), 1u);
    const auto charged_before = runner.charged();

    // Slot 1 allocates gen2 (96) beside live gen1 (64), stages gm_sm (40), then
    // fails runtime_pool (120) OverQuota. Both gen2 and aborted gm_sm must be
    // rolled back and reclaimed immediately so charged bytes return to baseline.
    auto run1 = runner.begin_workspace(1);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 40 * kUnit, 120 * kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_EQ(runner.heap_raw(), gen1_raw);
    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_FALSE(runner.holds(run1));
    EXPECT_EQ(runner.charged(), charged_before);

    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
}

TEST_F(NativeAdmissionTest, AutomaticAdmissionDirectSetupOnNonZeroSlotWithoutOuterScopeSucceeds) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(256 * kUnit));
    // Direct setup_static_arena on a non-zero slot without an outer
    // PrepareWorkspaceScope must propagate `pipeline_slot` into its fallback
    // scope so the peer-region phase does not self-deadlock on slot 0's token.
    ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 64 * kUnit, 0, 4 * kUnit), 0);
    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
    EXPECT_EQ(runner.heap_leases(), 1u);
    runner.rollback_run_plan(1);
    EXPECT_EQ(runner.heap_leases(), 0u);
}

TEST_F(NativeAdmissionTest, PeerFailureWhileConcurrentConsumerReusesGrownHeapKeepsItPublished) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(320 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    const auto gen1_id = runner.heap_backing_identity();
    ASSERT_FALSE(gen1_id.expired());
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.heap_leases(), 0u);

    auto run0 = runner.begin_workspace(0);
    void *gen2_base = nullptr;
    void *gen2_raw = nullptr;
    bool hooked = false;
    runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
        EXPECT_FALSE(hooked);
        hooked = true;
        gen2_base = runner.pooled_heap_base();
        gen2_raw = runner.heap_raw();
        {
            // Nested PrepareWorkspaceScope models a concurrent consumer on slot 0
            // reusing gen2 before slot 1's runtime_pool staging fails.
            DeviceRunnerBase::PrepareWorkspaceScope peer_scope(0, run0);
            EXPECT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        return nullptr;
    });

    auto run1 = runner.begin_workspace(1);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
        EXPECT_NE(runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 40 * kUnit, 48 * kUnit), 0);
    }
    ASSERT_TRUE(hooked);
    ASSERT_NE(gen2_base, nullptr);
    ASSERT_NE(gen2_raw, nullptr);
    // Rollback sees live consumer on slot 0 (`rolled_back == false`): gen2
    // stays published and current, idle gen1 and aborted gm_sm are reclaimed,
    // and failed slot 1 retains no workspace references.
    EXPECT_TRUE(gen1_id.expired());
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_EQ(runner.pooled_heap_base(), gen2_base);
    EXPECT_EQ(runner.heap_raw(), gen2_raw);
    EXPECT_EQ(runner.heap_capacity(), 128 * kUnit);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_TRUE(runner.workspace_owns(gen2_raw));
    EXPECT_FALSE(runner.holds(run1));
    EXPECT_TRUE(runner.holds(run0));

    // Retiring slot 0 must leave gen2 published and reusable without reallocation.
    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
    runner.retire(0);
    ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
    EXPECT_TRUE(runner.workspace_owns(gen2_raw));
    EXPECT_EQ(runner.heap_leases(), 0u);

    const size_t allocs_before = runner.heap_allocations();
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
        ASSERT_EQ(runner.setup_static_arena(2, {0, 0, 2}, true, 128 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(2);
    }
    EXPECT_EQ(runner.pooled_heap_base(), gen2_base);
    EXPECT_EQ(runner.heap_allocations(), allocs_before);
    runner.release_heap_lease(2);
    runner.note_workspace_run_fact(runner.direct_runs[2], Fact::NoDeviceSubmission);
    runner.retire(2);
}

TEST_F(NativeAdmissionTest, AutomaticAdmissionRollbackFreeFailureDegradesInsteadOfParking) {
    HeapLeaseRunner runner(AdmissionMode::Automatic);
    ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    // Mark slot 0 launched so `workspace_.eligible_holders()` is non-empty.
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
    void *const gen1_raw = runner.heap_raw();
    ASSERT_NE(gen1_raw, nullptr);
    ASSERT_EQ(runner.heap_leases(), 1u);

    // Slot 1 grows gen2 (96) beside live gen1 (64), then fails runtime_pool
    // (120) OverQuota. Injecting a free failure on gen2's rollback must latch
    // the ledger degraded and fail immediately rather than parking on slot 0.
    auto run1 = runner.begin_workspace(1);
    control().free_rc = -19;
    int rc1 = 0;
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
        rc1 = runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 0, 120 * kUnit);
    }
    EXPECT_NE(rc1, 0);
    EXPECT_NE(rc1, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::None);
    EXPECT_TRUE(runner.workspace_ledger().degraded());
    SimplerWorkspaceReport degraded_report{};
    ASSERT_TRUE(runner.workspace_ledger().report(&degraded_report));
    EXPECT_EQ(degraded_report.proof_unavailable, 1u);
    EXPECT_EQ(runner.heap_raw(), gen1_raw);
    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
    EXPECT_EQ(runner.heap_leases(), 1u);

    EXPECT_EQ(degraded_report.release_unconfirmed_blocks, 1u);

    // Clearing the injected free failure lets teardown finalize cleanly.
    control().free_rc = 0;
    runner.rollback_run_plan(1);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::DrainProvedComplete);
    runner.retire(0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, FixedGrantRetryAfterStagingReclaimReclaimsAbortedGmSmAndPropagatesFreeFailure) {
    // Subcase A: Attempt 1 grows gen1 -> gen2, stages gm_sm, and hits a backend
    // failure on runtime_pool (aborting gm_sm). `reclaim_unused_staging` frees
    // idle ExecutionInput so Attempt 2 succeeds cleanly, reclaims idle gen1
    // once, and dismisses the cleanup guard without double-charging gm_sm.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        void *input = nullptr;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 32 * kUnit, 0, kUnit), 0);
            void *retained = nullptr;
            ASSERT_EQ(runner.acquire_split_staging(0, 64 * kUnit, kUnit, &input, &retained), 0);
            runner.note_run_resources_proven(0);
        }
        ASSERT_NE(input, nullptr);
        const auto gen1_id = runner.heap_backing_identity();
        ASSERT_FALSE(gen1_id.expired());
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        // Allocation +1 = gen2, +2 = gm_sm, +3 = runtime_pool (injected failure).
        control().fail_allocation = control().allocations + 3;
        size_t non_input_frees = 0;
        control().free_hook = [&](void *ptr) -> int {
            if (ptr != input) ++non_input_frees;
            return 0;
        };
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, true, 64 * kUnit, 40 * kUnit, 48 * kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        control().free_hook = {};
        EXPECT_TRUE(gen1_id.expired());
        EXPECT_EQ(non_input_frees, 1u);
        EXPECT_FALSE(runner.workspace_ledger().has_reclaimable());
        EXPECT_LE(runner.charged(), 162 * kUnit);
        EXPECT_EQ(runner.heap_leases(), 1u);

        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
    }

    // Subcase B: when freeing idle gen1 fails on the post-retry success path's
    // reclaim, setup_static_arena must propagate the error, release slot 1's
    // heap lease, and avoid a redundant second reclaim in the RAII unwind.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        void *input = nullptr;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 32 * kUnit, 0, kUnit), 0);
            void *retained = nullptr;
            ASSERT_EQ(runner.acquire_split_staging(0, 64 * kUnit, kUnit, &input, &retained), 0);
            runner.note_run_resources_proven(0);
        }
        ASSERT_NE(input, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        control().fail_allocation = control().allocations + 3;
        size_t non_input_frees = 0;
        control().free_hook = [&](void *ptr) -> int {
            if (ptr == input) return 0;
            ++non_input_frees;
            return -23;
        };
        auto run1 = runner.begin_workspace(1);
        int rc1 = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc1 = runner.setup_static_arena(1, {0, 0, 1}, true, 64 * kUnit, 40 * kUnit, 48 * kUnit);
        }
        EXPECT_NE(rc1, 0);
        EXPECT_EQ(non_input_frees, 1u);
        EXPECT_EQ(runner.heap_leases(), 0u);
        EXPECT_TRUE(runner.workspace_ledger().degraded());

        control().free_hook = {};
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, RollbackOrReleaseHeapLeaseDropsWorkspaceRefBeforeReleasingPoolLease) {
    // Subcase A (growth rollback path): `on_heap_released(gen2)` runs inside
    // `rollback_unused_growth`; the failed run's workspace ref on `gen2` must
    // already be dropped before `rollback_unused_growth` releases `gen2`.
    {
        WorkspaceManager::Run failed_run;
        bool observed_gen2_release = false;
        bool failed_run_still_held_ref = true;
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
        runner.wrap_heap_release_observer([&](void *) {
            if (failed_run) {
                observed_gen2_release = true;
                failed_run_still_held_ref = runner.workspace_ledger().holds_references(failed_run);
            }
        });
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        failed_run = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, failed_run);
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, true, 128 * kUnit, 0, 120 * kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        runner.heap_release_observer_ = {};
        EXPECT_TRUE(observed_gen2_release);
        EXPECT_FALSE(failed_run_still_held_ref);
        runner.rollback_run_plan(1);
    }

    // Subcase B (reuse failure path): hold `heap_pool_->mutex_` inside a
    // probe `acquire` callback while slot 1 enters `rollback_or_release_heap_lease`.
    // Because `workspace_.release_ref` must run BEFORE `heap_pool_->release`,
    // the failed run's workspace ref must disappear while `heap_pool_->mutex_`
    // is still held (whereas reversed ordering blocks on `heap_pool_->mutex_`
    // with `run1` still referenced until the bounded deadline expires).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(320 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_raw = runner.heap_raw();
        ASSERT_NE(gen1_raw, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        auto run1 = runner.begin_workspace(1);
        auto probe_run = runner.begin_workspace(2);
        std::mutex mu;
        std::condition_variable cv;
        bool start_probe = false;
        bool pool_mutex_held = false;
        bool ref_dropped_before_pool_lock = false;

        std::thread probe([&]() {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return start_probe;
                });
            }
            DeviceRunnerBase::PrepareWorkspaceScope probe_scope(2, probe_run);
            DeviceRunnerBase::set_workspace_plan_region(
                WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap)
            );
            ScratchPool::Lease dummy;
            void *probe_raw = nullptr;
            (void)runner.heap_pool().acquire(
                128 * kUnit, &dummy, 128 * kUnit, [&](void *raw, std::shared_ptr<const void> *) -> int {
                    probe_raw = raw;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        pool_mutex_held = true;
                    }
                    cv.notify_one();
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                    while (std::chrono::steady_clock::now() < deadline) {
                        if (!runner.workspace_ledger().holds_references(run1)) {
                            ref_dropped_before_pool_lock = true;
                            break;
                        }
                        std::this_thread::yield();
                    }
                    return -1;
                }
            );
            if (probe_raw != nullptr) {
                (void)runner.workspace_ledger().release_ref(probe_raw, probe_run, /*unpublish=*/true);
            }
        });

        runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
            {
                std::lock_guard<std::mutex> lk(mu);
                start_probe = true;
            }
            cv.notify_one();
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() {
                return pool_mutex_held;
            });
            return nullptr;
        });

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            EXPECT_NE(runner.setup_static_arena(1, {0, 0, 1}, true, 64 * kUnit, 0, 16 * kUnit), 0);
        }
        probe.join();
        runner.clear_runtime_pool_hooks();
        EXPECT_TRUE(ref_dropped_before_pool_lock);
        EXPECT_EQ(runner.heap_leases(), 0u);
        ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
        runner.rollback_run_plan(1);
        runner.rollback_run_plan(2);
    }
}

TEST_F(NativeAdmissionTest, PreparedRunResourcesDestructorDropsBackingLeaseBeforePoolRelease) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(320 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *const gen1_raw = runner.heap_raw();
    ASSERT_NE(gen1_raw, nullptr);
    auto lease = runner.detach_heap_lease(0);
    ASSERT_TRUE(lease.valid());
    auto backing = runner.workspace_ledger().retain_backing(gen1_raw);
    ASSERT_NE(backing, nullptr);
    const std::weak_ptr<const void> backing_observer = backing;
    // Block::prepared_reference + ScratchPool::Generation::backing_lease + `backing`.
    ASSERT_EQ(backing_observer.use_count(), 3);

    // Retire the run so `b.refs` is empty while PreparedRunResources holds
    // both the BackingLease and the ScratchPool lease.
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    auto prepared = std::make_shared<PreparedRunResources>(
        nullptr, nullptr, std::vector<std::shared_ptr<PreparedRunResources::ArenaRegion>>{},
        std::vector<WorkspaceManager::BackingLease>{std::move(backing)}
    );
    prepared->take_heap_lease(runner.heap_pool_ptr(), lease);
    ASSERT_EQ(runner.heap_leases(), 1u);
    ASSERT_EQ(backing_observer.use_count(), 3);

    // Hold `heap_pool_->mutex_` inside a probe `acquire` callback while
    // `prepared.reset()` destroys `PreparedRunResources`. Because `backing_.clear()`
    // runs BEFORE `heap_pool_->release()`, `backing_observer.use_count()` must
    // drop to 2 while `heap_pool_->mutex_` is still held.
    auto probe_run = runner.begin_workspace(2);
    std::mutex mu;
    std::condition_variable cv;
    bool pool_mutex_held = false;
    bool backing_dropped_before_pool_lock = false;

    std::thread destroyer([&]() {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() {
                return pool_mutex_held;
            });
        }
        prepared.reset();
    });

    {
        DeviceRunnerBase::PrepareWorkspaceScope probe_scope(2, probe_run);
        DeviceRunnerBase::set_workspace_plan_region(
            WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap)
        );
        ScratchPool::Lease dummy;
        void *probe_raw = nullptr;
        (void)runner.heap_pool().acquire(
            128 * kUnit, &dummy, 128 * kUnit, [&](void *raw, std::shared_ptr<const void> *) -> int {
                probe_raw = raw;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    pool_mutex_held = true;
                }
                cv.notify_one();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (std::chrono::steady_clock::now() < deadline) {
                    if (backing_observer.use_count() == 2) {
                        backing_dropped_before_pool_lock = true;
                        break;
                    }
                    std::this_thread::yield();
                }
                return -1;
            }
        );
        if (probe_raw != nullptr) {
            (void)runner.workspace_ledger().release_ref(probe_raw, probe_run, /*unpublish=*/true);
        }
    }
    destroyer.join();
    EXPECT_TRUE(backing_dropped_before_pool_lock);
    EXPECT_EQ(runner.heap_leases(), 0u);
    EXPECT_EQ(runner.heap_raw(), gen1_raw);
    ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
    runner.rollback_run_plan(2);
}

TEST_F(NativeAdmissionTest, PooledHeapGrowthDetachesSharedWorkerRuntimePoolAndAccountsPeerNeed) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(264 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, 48 * kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    auto prev_region = runner.runtime_pool_region(0);
    ASSERT_NE(prev_region, nullptr);
    prev_region->instance_owner = WorkspaceRun::RetirementOwner::Worker;
    void *const prev_rt_raw = prev_region->arena.raw_backing();
    ASSERT_NE(prev_rt_raw, nullptr);
    ASSERT_GT(prev_region.use_count(), 1);
    // Keep gen1 live on slot 0 (~114 * kUnit charged with prev_region).
    // Slot 1 requests exact 96 * kUnit with quantized target 128 * kUnit and
    // identical runtime_arena_size (48 * kUnit) on bank 0:
    // - Without peer_need, 114 + 129 = 243 <= 264 would keep quantized 128.
    // - With peer_need (49), 114 + 129 + 49 = 292 > 264 drops to exact 96,
    //   detaches runtime_pool into a fresh ArenaRegion, and leaves prev_region's
    //   backing and Worker instance_owner untouched.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(
            runner.setup_static_arena(
                1, {0, 0, 0}, true, 96 * kUnit, 0, 48 * kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            ),
            0
        );
        runner.note_run_resources_proven(1);
    }
    auto next_region = runner.runtime_pool_region(0);
    ASSERT_NE(next_region, nullptr);
    EXPECT_NE(next_region, prev_region);
    EXPECT_NE(next_region->arena.raw_backing(), prev_rt_raw);
    EXPECT_EQ(prev_region->instance_owner, WorkspaceRun::RetirementOwner::Worker);
    EXPECT_FALSE(next_region->instance_owner.has_value());
    EXPECT_EQ(runner.heap_capacity(), 96 * kUnit);
    EXPECT_LE(runner.charged(), 264 * kUnit);

    prev_region.reset();
    runner.release_heap_lease(0);
    runner.release_heap_lease(1);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.retire(1);

    // Cross-bank growth + fast-path reuse: bank 0 holds gen1 with Worker
    // instance_owner; bank 1 grows the shared pool to gen2; bank 0 then reuses
    // gen2 via `try_acquire_existing()` (`heap_growth_pending == false`).
    // Because bank 0's `instance_heap_generation` is still gen1, bank 0 must
    // detach its shared runtime_pool and reset `instance_owner`.
    {
        HeapLeaseRunner cross_runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(cross_runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, cross_runner.begin_workspace(0));
            ASSERT_EQ(cross_runner.setup_static_arena(0, {0, 0, 0}, true, 64 * kUnit, 0, 32 * kUnit), 0);
            cross_runner.note_run_resources_proven(0);
        }
        auto bank0_gen1 = cross_runner.runtime_pool_region(0);
        bank0_gen1->instance_owner = WorkspaceRun::RetirementOwner::Worker;
        void *const bank0_gen1_raw = bank0_gen1->arena.raw_backing();

        // Bank 1 grows the pool from 64 -> 96 * kUnit.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, cross_runner.begin_workspace(1));
            ASSERT_EQ(cross_runner.setup_static_arena(1, {0, 0, 1}, true, 96 * kUnit, 0, 32 * kUnit), 0);
            cross_runner.note_run_resources_proven(1);
        }
        EXPECT_EQ(cross_runner.heap_capacity(), 96 * kUnit);

        // Bank 0 now reuses gen2 via fast-path (`heap_growth_pending == false`):
        // must still detach `bank0_gen1` and reset `instance_owner` on the new region.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, cross_runner.begin_workspace(2));
            ASSERT_EQ(cross_runner.setup_static_arena(2, {0, 0, 0}, true, 64 * kUnit, 0, 32 * kUnit), 0);
            cross_runner.note_run_resources_proven(2);
        }
        auto bank0_gen2 = cross_runner.runtime_pool_region(0);
        EXPECT_NE(bank0_gen2, bank0_gen1);
        EXPECT_NE(bank0_gen2->arena.raw_backing(), bank0_gen1_raw);
        EXPECT_EQ(bank0_gen1->instance_owner, WorkspaceRun::RetirementOwner::Worker);
        EXPECT_FALSE(bank0_gen2->instance_owner.has_value());

        bank0_gen1.reset();
        cross_runner.release_heap_lease(0);
        cross_runner.release_heap_lease(1);
        cross_runner.release_heap_lease(2);
        cross_runner.note_workspace_run_fact(cross_runner.direct_runs[0], Fact::NoDeviceSubmission);
        cross_runner.note_workspace_run_fact(cross_runner.direct_runs[1], Fact::NoDeviceSubmission);
        cross_runner.note_workspace_run_fact(cross_runner.direct_runs[2], Fact::NoDeviceSubmission);
        cross_runner.retire(0);
        cross_runner.retire(1);
        cross_runner.retire(2);
    }
}

TEST_F(NativeAdmissionTest, UnenforcedLimitRetriesCombinedAllocationAtExactHeapWhenHeadroomStarvesPeer) {
    constexpr size_t kKiB = 1024;

    // Subcase A: managed workspace with unenforced limit (limit = 0) and a
    // 220 KiB backend allocation ceiling. Quantized target (192 KiB) fits alone
    // but leaves too little backend memory for runtime_pool (48 KiB). Unwinding
    // the unused headroom and retrying at exact 129 KiB succeeds.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        control().ceiling = control().bytes + 220 * kKiB;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(
                runner.setup_static_arena(
                    0, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 0, 48 * kKiB, /*shared_runtime_arena=*/false,
                    192 * kKiB
                ),
                0
            );
            runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner.heap_capacity(), 129 * kKiB);
        EXPECT_NE(runner.acquire_pooled_gm_heap(0, 0), nullptr);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        control().ceiling = std::numeric_limits<size_t>::max();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: with a previously committed 64 KiB heap under a 260 KiB
    // backend ceiling, 64 + 192 + 48 > 260 fails peer staging, unwinds the
    // 192 KiB candidate while keeping the 64 KiB predecessor intact, and
    // succeeds at exact 129 KiB (64 + 129 + 48 <= 260); under a 200 KiB ceiling
    // where even exact fails, the 64 KiB predecessor stays committed intact.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kKiB, 0, 0), 0);
            runner.note_run_resources_proven(0);
        }
        void *const initial_heap = runner.acquire_pooled_gm_heap(0, 0);
        ASSERT_NE(initial_heap, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        const size_t base_bytes = control().bytes;
        // Double-rollback path: ceiling allows 192 KiB heap staging alone, peer
        // 80 KiB fails -> unwinds 192 KiB -> exact 129 KiB succeeds -> peer
        // 80 KiB still fails (129 + 80 > 200) -> unwinds 129 KiB and restores 64 KiB.
        control().ceiling = base_bytes + 200 * kKiB;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_NE(
                runner.setup_static_arena(
                    1, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 0, 80 * kKiB, /*shared_runtime_arena=*/false,
                    192 * kKiB
                ),
                0
            );
        }
        EXPECT_EQ(runner.heap_capacity(), 64 * kKiB);
        EXPECT_EQ(runner.pooled_heap_base(), initial_heap);

        control().ceiling = base_bytes + 196 * kKiB;  // 64 (live) + 192 + 48 > 260, but 64 + 129 + 48 <= 260
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
            ASSERT_EQ(
                runner.setup_static_arena(
                    2, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 0, 48 * kKiB, /*shared_runtime_arena=*/false,
                    192 * kKiB
                ),
                0
            );
            runner.note_run_resources_proven(2);
        }
        EXPECT_EQ(runner.heap_capacity(), 129 * kKiB);
        EXPECT_NE(runner.acquire_pooled_gm_heap(2, 0), initial_heap);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        control().ceiling = std::numeric_limits<size_t>::max();
        runner.release_heap_lease(2);
        runner.note_workspace_run_fact(runner.direct_runs[2], Fact::NoDeviceSubmission);
        runner.retire(2);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase C: Automatic admission with unenforced limit retries combined
    // allocation at exact 129 KiB after rolling back aborted peer claims and
    // unused 192 KiB headroom.
    {
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        control().ceiling = control().bytes + 220 * kKiB;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(
                runner.setup_static_arena(
                    0, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 16 * kKiB, 48 * kKiB,
                    /*shared_runtime_arena=*/false, 192 * kKiB
                ),
                0
            );
            runner.note_run_resources_proven(0);
        }
        EXPECT_EQ(runner.heap_capacity(), 129 * kKiB);
        EXPECT_NE(runner.acquire_pooled_gm_sm(0), nullptr);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        control().ceiling = std::numeric_limits<size_t>::max();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase D: if a concurrent consumer joins the 192 KiB optional-headroom
    // candidate before peer allocation fails, rollback_unused_growth returns
    // false, retry is skipped, and the concurrent consumer keeps the 192 KiB
    // generation published and referenced cleanly.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        auto run0 = runner.begin_workspace(0);
        int peer_alloc_calls = 0;
        void *candidate_base = nullptr;
        void *candidate_raw = nullptr;
        runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
            ++peer_alloc_calls;
            candidate_base = runner.pooled_heap_base();
            candidate_raw = runner.heap_raw();
            {
                DeviceRunnerBase::PrepareWorkspaceScope peer_scope(0, run0);
                EXPECT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kKiB, 0, kKiB), 0);
                runner.note_run_resources_proven(0);
            }
            return nullptr;
        });

        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            EXPECT_NE(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 129 * kKiB, 0, 48 * kKiB, /*shared_runtime_arena=*/false,
                    192 * kKiB
                ),
                0
            );
        }
        EXPECT_EQ(peer_alloc_calls, 1);
        EXPECT_NE(candidate_base, nullptr);
        EXPECT_EQ(runner.pooled_heap_base(), candidate_base);
        EXPECT_EQ(runner.heap_raw(), candidate_raw);
        EXPECT_EQ(runner.heap_capacity(), 192 * kKiB);
        EXPECT_EQ(runner.heap_leases(), 1u);
        EXPECT_TRUE(runner.holds(run0));
        EXPECT_FALSE(runner.holds(run1));

        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase E: unmanaged workspace (`!workspace_.enabled()`) still unwinds
    // optional 192 KiB heap headroom and retries at exact 129 KiB on peer OOM.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/false);
        control().ceiling = control().bytes + 220 * kKiB;
        ASSERT_EQ(
            runner.setup_static_arena(
                0, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 0, 48 * kKiB, /*shared_runtime_arena=*/false, 192 * kKiB
            ),
            0
        );
        EXPECT_EQ(runner.heap_capacity(), 129 * kKiB);
        EXPECT_NE(runner.acquire_pooled_gm_heap(0, 0), nullptr);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        control().ceiling = std::numeric_limits<size_t>::max();
        runner.release_heap_lease(0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, FixedGrantSameBackingGmSmReuseDropsRefOnPeerFailureAndReusesOnRetry) {
    constexpr size_t kKiB = 1024;
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);

    // 1. Allocate a 64 KiB gm_sm block P on bank 0, then detach it via a 0-size
    // request while retiring its run so P remains reusable for bank 0 GmSm.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kKiB, 64 * kKiB, 0), 0);
        runner.note_run_resources_proven(0);
    }
    void *const large_sm_base = runner.acquire_pooled_gm_sm(0);
    ASSERT_NE(large_sm_base, nullptr);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 32 * kKiB, 0, 0), 0);
        runner.note_run_resources_proven(1);
    }
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    // 2. Request a smaller 16 KiB gm_sm so WorkspaceManager reuses P (b.bytes
    // >= 64 KiB) while gm_sm->cached_size becomes 16 KiB.
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
        ASSERT_EQ(runner.setup_static_arena(2, {0, 0, 0}, /*pooled_heap=*/true, 32 * kKiB, 16 * kKiB, 0), 0);
        runner.note_run_resources_proven(2);
    }
    ASSERT_EQ(runner.acquire_pooled_gm_sm(0), large_sm_base);
    runner.release_heap_lease(1);
    runner.release_heap_lease(2);
    runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
    runner.note_workspace_run_fact(runner.direct_runs[2], Fact::NoDeviceSubmission);
    runner.retire(1);
    runner.retire(2);

    // 3. Grow heap with optional headroom (129 -> 192 KiB), grow gm_sm from
    // cached 16 KiB to 48 KiB (reusing P in-place, skipping StageAborted), and
    // request 48 KiB runtime_pool under a ceiling that fits
    // (32 live + 64 P + 129 exact + 48 rt) but NOT (32 + 64 + 192 + 48) and NOT
    // a duplicate 48 KiB gm_sm block. Attempt 1 reuses P and fails runtime_pool;
    // release_aborted_peer_refs must drop the failed attempt's ref on P so the
    // exact-heap retry reuses P instead of allocating a second gm_sm block.
    const size_t base_bytes = control().bytes;
    control().ceiling = base_bytes + 196 * kKiB;
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(3, runner.begin_workspace(3));
        ASSERT_EQ(
            runner.setup_static_arena(
                3, {0, 0, 0}, /*pooled_heap=*/true, 129 * kKiB, 48 * kKiB, 48 * kKiB, /*shared_runtime_arena=*/false,
                192 * kKiB
            ),
            0
        );
        runner.note_run_resources_proven(3);
    }
    EXPECT_EQ(runner.heap_capacity(), 129 * kKiB);
    EXPECT_EQ(runner.acquire_pooled_gm_sm(0), large_sm_base);
    EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
    control().ceiling = std::numeric_limits<size_t>::max();
    runner.release_heap_lease(3);
    runner.note_workspace_run_fact(runner.direct_runs[3], Fact::NoDeviceSubmission);
    runner.retire(3);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ExactHeapRetryPreservesIdleHeapWhenExactRetryHitsOverQuota) {
    std::shared_ptr<PreparedRunResources::ArenaRegion> retained_rt;
    bool captured_g2 = false;
    bool staged_before_exact_acquire = false;
    void *extra_staging = nullptr;
    WorkspaceManager::Run staging_run{};
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(330 * kUnit));
    staging_run = runner.begin_workspace(2);
    runner.install_heap_alloc_observer([&](size_t bytes) {
        // Call 1 (G2 = 192 * kUnit + pad): fires AFTER pre-detach peer_need == 0
        // is computed and BEFORE prepared_storage_mutex_ detaches runtime_pool.
        if (!captured_g2 && bytes >= 192 * kUnit) {
            captured_g2 = true;
            retained_rt = runner.runtime_pool_region(0);
            return;
        }
        // Call 2 (exact retry = 180 * kUnit + pad): fires AFTER G2 rolls back and
        // BEFORE acquire_arena_backing(180 * kUnit). Acquire 40 * kUnit directly
        // so exact 180 * kUnit hits OverQuota beside G1 (32 * kUnit) and must
        // preserve G1 intact without early eviction.
        if (captured_g2 && !staged_before_exact_acquire && bytes >= 180 * kUnit && bytes < 192 * kUnit) {
            staged_before_exact_acquire = true;
            WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
            extra_staging = runner.workspace_ledger().acquire(
                WorkspaceManager::RegionKey{WorkspaceManager::Domain::HostStaging, 2}, staging_run, 40 * kUnit, &why,
                /*exact=*/true
            );
            EXPECT_NE(extra_staging, nullptr);
        }
    });

    // Warm bank 0 with idle G1 (32 * kUnit) and committed runtime_pool
    // (100 * kUnit, use_count == 1 -> pre-detach peer_need == 0).
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, 100 * kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *const gen1_base = runner.pooled_heap_base();
    ASSERT_NE(gen1_base, nullptr);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
        EXPECT_EQ(
            runner.setup_static_arena(
                1, {0, 0, 0}, /*pooled_heap=*/true, 180 * kUnit, 0, 100 * kUnit, /*shared_runtime_arena=*/false,
                192 * kUnit
            ),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
    }
    EXPECT_TRUE(captured_g2);
    EXPECT_TRUE(staged_before_exact_acquire);
    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_EQ(runner.heap_capacity(), 32 * kUnit);

    if (extra_staging != nullptr) {
        (void)runner.workspace_ledger().release_ref(extra_staging, staging_run, /*unpublish=*/true);
    }
    retained_rt.reset();
    runner.note_workspace_run_fact(staging_run, Fact::NoDeviceSubmission);
    runner.retire(2);
    runner.heap_alloc_observer_ = {};
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, AutomaticAdmissionPeerFailureReclaimsAbortedGmSmAndDegradesOnFreeFailure) {
    // Subcase A (healthy reclaim on heap-reuse peer failure): run0 is launched
    // (providing an eligible holder), run1 reuses the pooled heap, stages a new
    // gm_sm block S2, and fails runtime_pool with OverQuota. Automatic admission
    // must roll back peer claims BEFORE reclaim so S2 is immediately reclaimed
    // (has_reclaimable() == false) before parking run1.
    {
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_workspace_limit(140 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto run0 = runner.direct_runs[0];
        runner.note_workspace_run_fact(run0, Fact::Launched);

        // Slot 1 reuses the 64 * kUnit heap, stages gm_sm (24 * kUnit -> S2),
        // and fails runtime_pool (64 * kUnit) with OverQuota.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 64 * kUnit, 24 * kUnit, 64 * kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_WAIT
            );
        }
        EXPECT_FALSE(runner.workspace_ledger().has_reclaimable());
        EXPECT_FALSE(runner.workspace_ledger().degraded());

        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::DrainProvedComplete);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B (injected free failure on aborted gm_sm S2): when freeing S2
    // fails during Automatic peer-failure rollback, the runner must degrade
    // immediately (returning PTO_RUNTIME_ERR_INTERNAL) instead of parking run1.
    {
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_workspace_limit(140 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto run0 = runner.direct_runs[0];
        runner.note_workspace_run_fact(run0, Fact::Launched);

        // Attempt 1's aborted S2 is freed cleanly inside attempt_with_one_retry;
        // inject free failure on the 2nd free attempt so final-failure rollback
        // detects the fault and degrades immediately instead of parking.
        int sm_free_attempts = 0;
        control().free_hook = [&](void *) -> int {
            if (++sm_free_attempts == 2) return -6271;
            return 0;
        };
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 64 * kUnit, 24 * kUnit, 64 * kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().free_hook = {};
        EXPECT_GE(sm_free_attempts, 2);
        EXPECT_TRUE(runner.workspace_ledger().degraded());

        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::DrainProvedComplete);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, FixedGrantRollbackFreeFailureReturnsInternalInsteadOfResourceUnavailable) {
    // Subcase A: FixedGrant exact-size heap growth succeeds, peer runtime_pool
    // fails OverQuota, and freeing the rolled-back heap generation fails.
    // Must degrade and return PTO_RUNTIME_ERR_INTERNAL (not RESOURCE_UNAVAILABLE).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(220 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto run0 = runner.direct_runs[0];
        runner.note_workspace_run_fact(run0, Fact::Launched);

        int free_calls = 0;
        control().free_hook = [&](void *) -> int {
            ++free_calls;
            return -6272;
        };
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, 64 * kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().free_hook = {};
        EXPECT_GE(free_calls, 1);
        EXPECT_TRUE(runner.workspace_ledger().degraded());

        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::DrainProvedComplete);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: FixedGrant heap reuse stages a new gm_sm block, runtime_pool
    // fails OverQuota, and freeing the aborted gm_sm block fails. Must degrade
    // and return PTO_RUNTIME_ERR_INTERNAL (not RESOURCE_UNAVAILABLE).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(140 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        const auto run0 = runner.direct_runs[0];
        runner.note_workspace_run_fact(run0, Fact::Launched);

        int free_calls = 0;
        control().free_hook = [&](void *) -> int {
            ++free_calls;
            return -6273;
        };
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 64 * kUnit, 24 * kUnit, 64 * kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().free_hook = {};
        EXPECT_GE(free_calls, 1);
        EXPECT_TRUE(runner.workspace_ledger().degraded());

        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::DrainProvedComplete);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, PooledHeapFailedTargetAllocationWithStorageFreesOrDegradesWithoutLeak) {
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;
    constexpr size_t kFailedTargetBytes = 128 * kUnit + kAlignPad;

    // Subcase A (managed, release succeeds): failed quantized target (128 KiB)
    // returns non-null storage with an error status. WorkspaceManager frees it
    // immediately so exact fallback (96 KiB) succeeds with zero leaked bytes.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        const size_t allocs_before = control().allocations;
        size_t immediate_frees = 0;
        control().free_hook = [&](void *) -> int {
            ++immediate_frees;
            return 0;
        };
        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_with_storage = true;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false,
                    128 * kUnit
                ),
                0
            );
            runner.note_run_resources_proven(1);
        }
        control().free_hook = {};
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;
        EXPECT_EQ(control().allocations, allocs_before + 3u);  // Failed target + exact fallback + peer runtime_pool.
        EXPECT_GE(immediate_frees, 1u);
        EXPECT_EQ(runner.heap_capacity(), 96 * kUnit);
        EXPECT_FALSE(runner.workspace_ledger().degraded());
        EXPECT_EQ(runner.charged(), control().bytes);
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase B (managed, release fails): failed quantized target returns
    // non-null storage whose immediate free fails. Ledger must account the block,
    // latch degraded, suppress exact fallback retry, preserve gen1, and return
    // PTO_RUNTIME_ERR_INTERNAL (even if allocation_failure_rc was explicit OOM).
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();
        const size_t allocs_before = control().allocations;

        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_with_storage = true;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().free_rc = -751;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false,
                    128 * kUnit
                ),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;
        EXPECT_EQ(control().allocations, allocs_before + 1u);  // No exact-size retry after degraded release failure.
        EXPECT_TRUE(runner.workspace_ledger().degraded());
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(runner.workspace_report(&report));
        EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
        EXPECT_EQ(report.reserved_bytes, charged_before + kFailedTargetBytes);
        EXPECT_EQ(report.reserved_bytes, control().bytes);

        control().free_rc = 0;
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase C (unmanaged): failed target allocation with storage either frees
    // cleanly and falls back to exact size, or stops without retrying when free fails.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/false);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);
        const size_t bytes_after_gen1 = control().bytes;

        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_with_storage = true;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().free_rc = -752;
        const size_t allocs_before = control().allocations;
        EXPECT_EQ(
            runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            ),
            PTO_RUNTIME_ERR_INTERNAL
        );
        EXPECT_EQ(control().allocations, allocs_before + 1u);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(control().bytes, bytes_after_gen1 + kFailedTargetBytes);

        // Clearing free_rc lets clean release + exact fallback succeed and finalize reclaim everything.
        control().free_rc = 0;
        ASSERT_EQ(
            runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            ),
            0
        );
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;
        EXPECT_EQ(runner.heap_capacity(), 96 * kUnit);
        runner.release_heap_lease(1);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, HostBadAllocDuringWorkspaceAcquireAndClaimRecordingLeavesNoLeak) {
    // Subcase A: in Automatic mode with a fresh ClaimScope (capacity == 0),
    // failing the very first host allocation inside `acquire_arena_backing` must
    // abort in `AutoAdmissionState::reserve_claims` BEFORE any device allocation
    // or workspace publication occurs, with an explicit injection-hit assertion.
    {
        bool inject_now = false;
        bool armed = false;
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        runner.install_heap_alloc_observer([&](size_t) {
            if (inject_now && !armed) {
                armed = true;
                refuse_next_host_allocation = true;
            }
        });
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();
        const size_t device_bytes_before = control().bytes;

        static_assert(
            sizeof(AutoAdmissionState::Claim) != sizeof(WorkspaceManager::Run),
            "Claim and Run sizes must stay distinct so byte-size check pins reserve_claims(1)"
        );
        inject_now = true;
        const size_t device_allocs_before = control().allocations;
        const size_t refused_before = refused_host_allocation_count;
        refused_host_allocation_bytes = 0;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            ASSERT_EQ(AutoAdmissionState::claims().capacity(), 0u);
            rc = runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
        }
        refuse_next_host_allocation = false;
        runner.heap_alloc_observer_ = {};
        EXPECT_TRUE(armed);
        EXPECT_EQ(refused_host_allocation_count, refused_before + 1u);
        EXPECT_EQ(refused_host_allocation_bytes, sizeof(AutoAdmissionState::Claim));
        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, device_allocs_before);  // Reserve failed before rtMalloc.
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_FALSE(runner.holds(run1));
        EXPECT_EQ(runner.workspace_ledger().reclaim_obsolete(), 0);
        EXPECT_EQ(runner.charged(), charged_before);
        EXPECT_EQ(control().bytes, device_bytes_before);
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: failing `heap_leases_.resize` pre-sizing at `setup_static_arena`
    // entry (before any heap or peer staging) must trigger the injector once,
    // issue zero device allocations, and preserve gen1 + peers intact.
    {
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_run_resource_grant(65));
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();
        const size_t device_bytes_before = control().bytes;
        const size_t device_allocs_before = control().allocations;
        const size_t refused_before = refused_host_allocation_count;

        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        refused_host_allocation_bytes = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            refuse_next_host_allocation = true;
            // Pipeline slot 64 forces `heap_leases_.resize(65)` at entry.
            rc = runner.setup_static_arena(64, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
            refuse_next_host_allocation = false;
        }
        EXPECT_EQ(refused_host_allocation_count, refused_before + 1u);
        EXPECT_GE(refused_host_allocation_bytes, 65u * sizeof(ScratchPool::Lease));
        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, device_allocs_before);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_FALSE(runner.holds(run1));
        EXPECT_EQ(runner.charged(), charged_before);
        EXPECT_EQ(control().bytes, device_bytes_before);
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase C: failing the first host allocation right AFTER the candidate
    // pooled-heap device block has been acquired (post-device-alloc handoff into
    // `on_new_gen` / `retain_backing` / peer setup) must roll back the candidate
    // cleanly, preserve gen1, and leak zero device bytes.
    {
        bool inject_post_alloc = false;
        bool armed = false;
        HeapLeaseRunner runner(AdmissionMode::Automatic);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        runner.install_heap_lifecycle_observers(
            [&](void *) {
                if (inject_post_alloc && !armed) {
                    armed = true;
                    refuse_next_host_allocation = true;
                }
            },
            {}
        );
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();
        const size_t device_bytes_before = control().bytes;
        const size_t device_allocs_before = control().allocations;
        const size_t refused_before = refused_host_allocation_count;

        inject_post_alloc = true;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
        }
        refuse_next_host_allocation = false;
        runner.heap_post_alloc_observer_ = {};
        EXPECT_TRUE(armed);
        EXPECT_EQ(refused_host_allocation_count, refused_before + 1u);
        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_GT(control().allocations, device_allocs_before);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_EQ(runner.retired_heaps(), 0u);
        EXPECT_FALSE(runner.holds(run1));
        EXPECT_EQ(runner.workspace_ledger().reclaim_obsolete(), 0);
        EXPECT_EQ(runner.charged(), charged_before);
        EXPECT_EQ(control().bytes, device_bytes_before);
        runner.rollback_run_plan(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase D: dynamic host-allocation exhaustion sweep across both admission
    // modes and both target == required (96) and target > required (128). Every
    // in-range offset must explicitly prove `refused_host_allocation_count`
    // incremented, the loop terminates at the first uninjected boundary round
    // (failing immediately if injection were disabled at offset 0), and both
    // pre-device-alloc and post-device-alloc failure phases must be observed.
    for (AdmissionMode mode : {AdmissionMode::Automatic, AdmissionMode::FixedGrant}) {
        for (size_t target_units : {96u, 128u}) {
            SCOPED_TRACE(
                testing::Message() << (mode == AdmissionMode::Automatic ? "Automatic" : "FixedGrant")
                                   << " target=" << target_units
            );
            // Negative baseline check: with injection unarmed, refused count must stay 0.
            {
                HeapLeaseRunner baseline(mode);
                ASSERT_TRUE(baseline.set_workspace_limit(400 * kUnit));
                {
                    DeviceRunnerBase::PrepareWorkspaceScope scope(0, baseline.begin_workspace(0));
                    ASSERT_EQ(baseline.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
                    baseline.note_run_resources_proven(0);
                }
                baseline.release_heap_lease(0);
                baseline.note_workspace_run_fact(baseline.direct_runs[0], Fact::NoDeviceSubmission);
                baseline.retire(0);
                const size_t refused_before = refused_host_allocation_count;
                auto run1 = baseline.begin_workspace(1);
                {
                    DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
                    ASSERT_EQ(
                        baseline.setup_static_arena(
                            1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false,
                            target_units * kUnit
                        ),
                        0
                    );
                }
                EXPECT_EQ(refused_host_allocation_count, refused_before);
                baseline.release_heap_lease(1);
                baseline.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
                baseline.retire(1);
                EXPECT_EQ(baseline.finalize(), 0);
                EXPECT_EQ(control().bytes, 0u);
            }

            size_t injected_rounds = 0;
            bool reached_boundary = false;
            bool saw_pre_device_alloc_fail = false;
            bool saw_post_device_alloc_fail = false;
            constexpr size_t kMaxSweepOffsets = 64;
            for (size_t fail_after = 0; fail_after < kMaxSweepOffsets; ++fail_after) {
                HeapLeaseRunner runner(mode);
                ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
                {
                    DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                    ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
                    runner.note_run_resources_proven(0);
                }
                void *const gen1_base = runner.pooled_heap_base();
                void *const gen1_raw = runner.heap_raw();
                runner.release_heap_lease(0);
                runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
                runner.retire(0);
                const auto charged_before = runner.charged();
                const size_t device_bytes_before = control().bytes;
                const size_t device_success_allocs_before = control().successful_allocations;

                auto run1 = runner.begin_workspace(1);
                int rc = 0;
                bool threw = false;
                const size_t refused_before = refused_host_allocation_count;
                {
                    DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
                    refuse_host_allocation_after = fail_after;
                    try {
                        rc = runner.setup_static_arena(
                            1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false,
                            target_units * kUnit
                        );
                    } catch (const std::bad_alloc &) {
                        threw = true;
                        rc = PTO_RUNTIME_ERR_INTERNAL;
                    }
                    refuse_host_allocation_after = std::numeric_limits<size_t>::max();
                }
                const size_t refused_delta = refused_host_allocation_count - refused_before;

                if (refused_delta == 0u) {
                    // Explicit boundary round past the last host allocation in this path:
                    // must not be offset 0 (proves injection is active) and must succeed cleanly.
                    EXPECT_GT(fail_after, 0u) << "host allocation injector did not fire";
                    EXPECT_FALSE(threw) << "fail_after=" << fail_after;
                    EXPECT_EQ(rc, 0) << "fail_after=" << fail_after;
                    EXPECT_GE(runner.heap_capacity(), 96 * kUnit);
                    EXPECT_EQ(runner.charged(), control().bytes);
                    runner.release_heap_lease(1);
                    runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
                    runner.retire(1);
                    EXPECT_EQ(runner.finalize(), 0);
                    EXPECT_EQ(control().bytes, 0u);
                    reached_boundary = true;
                    break;
                }

                EXPECT_EQ(refused_delta, 1u) << "fail_after=" << fail_after;
                ++injected_rounds;
                if (rc == 0 && !threw) {
                    // Non-fatal caught host allocation (e.g. optional log/fallback) still leaves consistent state.
                    EXPECT_GE(runner.heap_capacity(), 96 * kUnit) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.charged(), control().bytes) << "fail_after=" << fail_after;
                    runner.release_heap_lease(1);
                    runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
                    runner.retire(1);
                } else {
                    if (control().successful_allocations == device_success_allocs_before) {
                        saw_pre_device_alloc_fail = true;
                    } else {
                        saw_post_device_alloc_fail = true;
                    }
                    EXPECT_EQ(runner.pooled_heap_base(), gen1_base) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.heap_raw(), gen1_raw) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.retired_heaps(), 0u) << "fail_after=" << fail_after;
                    EXPECT_FALSE(runner.holds(run1)) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.workspace_ledger().reclaim_obsolete(), 0) << "fail_after=" << fail_after;
                    EXPECT_EQ(runner.charged(), charged_before) << "fail_after=" << fail_after;
                    EXPECT_EQ(control().bytes, device_bytes_before) << "fail_after=" << fail_after;
                    runner.rollback_run_plan(1);

                    // Preserved gen1 remains reusable with zero allocation.
                    const size_t allocs_before = runner.heap_allocations();
                    {
                        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
                        ASSERT_EQ(
                            runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0
                        );
                        runner.note_run_resources_proven(0);
                    }
                    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
                    EXPECT_EQ(runner.heap_allocations(), allocs_before);
                    runner.release_heap_lease(0);
                    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
                    runner.retire(0);
                }
                EXPECT_EQ(runner.finalize(), 0);
                EXPECT_EQ(control().bytes, 0u);
            }
            EXPECT_TRUE(reached_boundary);
            EXPECT_GT(injected_rounds, 0u);
            EXPECT_TRUE(saw_pre_device_alloc_fail);
            EXPECT_TRUE(saw_post_device_alloc_fail);
        }
    }
}

namespace {

struct FatalAwareHeapRunner : public HeapLeaseRunner {
    explicit FatalAwareHeapRunner(AdmissionMode mode, bool managed_workspace = true) :
        HeapLeaseRunner(mode, managed_workspace) {
        EXPECT_EQ(execution_mode_latch().latch(SIMPLER_MODE_PROGRAM), 0);
    }
    int finalize_impl() override {
        if (can_accept_run()) return finalize_common();
        if (terminal_reset_confirmed()) return 0;
        begin_fatal_close();
        device_health_.retire_generation();
        const int rc = abandon_common_after_device_failure();
        if (rc == 0) device_id_ = -1;
        return rc;
    }
    int call_acquire_host_transfer_staging(uint32_t slot, size_t bytes, void **host_out) {
        return acquire_host_transfer_staging(slot, bytes, alignof(std::max_align_t), host_out);
    }
    void call_release_host_transfer_staging(uint32_t slot) { release_host_transfer_staging(slot); }
    std::shared_ptr<ArenaRegion> bank_gm_sm(uint32_t bank_id) { return arena_bank(bank_id).gm_sm; }
    std::shared_ptr<ArenaRegion> bank_runtime_pool(uint32_t bank_id) { return arena_bank(bank_id).runtime_pool; }
    size_t retired_regions() const {
        std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
        return retired_prepared_regions_.size();
    }
    int call_reclaim_prepared_storage() { return reclaim_prepared_storage(); }
    int retain_slot_resources(PreparedExecution &prepared, RegionBanks banks) {
        return retain_prepared_run_resources(prepared, banks, /*callable_id=*/-1);
    }
    void poison_with(int rc) { note_device_unusable(rc); }
    void settle_prepared_use(PreparedExecution &prepared) {
        note_prepared_run_fact(prepared.prepared_use, Fact::NoDeviceSubmission);
        note_prepared_run_fact(prepared.prepared_use, Fact::BindingsReleased);
        note_prepared_run_fact(prepared.prepared_use, Fact::ContextDestroyed);
        note_prepared_waits_consumed(prepared.prepared_use);
    }
    int call_reclaim_caller_backing(PreparedExecution &prepared) { return reclaim_caller_backing(prepared); }
};

void finalize_poisoned_runner(FatalAwareHeapRunner &runner) {
    size_t teardown_frees = 0;
    control().free_hook = [&](void *) {
        ++teardown_frees;
        return 0;
    };
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(runner.finalize(), 0);
    EXPECT_EQ(teardown_frees, 0u);
    control().free_hook = {};
    native_admission_transport::release_provider_state();
    EXPECT_EQ(control().bytes, 0u);
}

}  // namespace

TEST_F(NativeAdmissionTest, DeviceResetFaultStopsExactFallbackPeerRetryAndCapacityWait) {
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;
    constexpr size_t kFailedTargetBytes = 128 * kUnit + kAlignPad;
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Subcase A: target-only 507899 (96 KiB exact would otherwise succeed) must
    // NOT fall back to exact size, must NOT enter automatic capacity wait, must
    // issue zero follow-up rtFree calls, must mark the device unusable with
    // 507899, and must preserve gen1 intact across Automatic (with a live
    // launched consumer), FixedGrant, and unmanaged modes.
    for (int variant = 0; variant < 3; ++variant) {
        const AdmissionMode mode = variant == 0 ? AdmissionMode::Automatic : AdmissionMode::FixedGrant;
        const bool managed = variant != 2;
        SCOPED_TRACE(testing::Message() << "variant=" << variant);
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(mode, managed);
        auto &runner = *runner_owner;
        if (managed) ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        if (variant == 0) {
            // Keep slot 0 launched so Automatic admission has an eligible waiter target.
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        } else {
            runner.release_heap_lease(0);
            if (managed) {
                runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
                runner.retire(0);
            }
        }
        const auto charged_before = runner.charged();
        const size_t allocs_before = control().allocations;
        size_t frees_during_fault = 0;
        control().free_hook = [&](void *) {
            ++frees_during_fault;
            return 0;
        };

        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_rc = kResetFaultRc;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 1u);  // No exact-size fallback or reclaim retry.
        EXPECT_EQ(frees_during_fault, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::None);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        if (managed) {
            EXPECT_EQ(runner.charged(), charged_before);
            runner.rollback_run_plan(1);
        }
        if (variant == 0) {
            runner.release_heap_lease(0);
            runner.retire(0);
        }
        finalize_poisoned_runner(runner);
    }

    // Subcase B: persistent 507899 on (1) pooled heap, (2) peer runtime_pool
    // after gen2 + gm_sm succeeded (managed and unmanaged — zero rtFree after
    // poison!), (3) host staging, and (4) failed allocation returning non-null
    // storage (507899 + storage skips rtFree in managed/unmanaged; 207001 +
    // storage whose rtFree returns 507899 poisons with 1 rtFree).
    // (B1) Persistent pooled heap 507899 with live Automatic consumer.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        const size_t allocs_before = control().allocations;
        size_t frees_during_fault = 0;
        control().free_hook = [&](void *) {
            ++frees_during_fault;
            return 0;
        };

        control().allocation_failure_rc = kResetFaultRc;
        control().ceiling = control().bytes;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            );
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 1u);
        EXPECT_EQ(frees_during_fault, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::None);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.retire(0);
        finalize_poisoned_runner(runner);
    }

    // (B2) Peer runtime_pool fails with 507899 after quantized heap target (128 KiB)
    // and peer gm_sm (16 KiB) succeed: must preserve gen1, skip exact-heap retry,
    // skip Automatic capacity wait, mark device unusable, and issue ZERO rtFree
    // calls on the poisoned device in both managed and unmanaged modes.
    for (bool managed : {true, false}) {
        SCOPED_TRACE(testing::Message() << "B2 managed=" << managed);
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(
            managed ? AdmissionMode::Automatic : AdmissionMode::FixedGrant, managed
        );
        auto &runner = *runner_owner;
        if (managed) ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        if (managed) {
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        } else {
            runner.release_heap_lease(0);
        }
        const size_t allocs_before = control().allocations;
        size_t frees_during_fault = 0;
        control().free_hook = [&](void *) {
            ++frees_during_fault;
            return 0;
        };

        // Alloc +1 = 128 KiB heap target, +2 = 16 KiB gm_sm, +3 = 48 KiB runtime_pool (fails 507899).
        control().failed_allocation_bytes = 48 * kUnit + kAlignPad;
        control().allocation_failure_rc = kResetFaultRc;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 1, 1}, /*pooled_heap=*/true, 96 * kUnit, 16 * kUnit, 48 * kUnit, /*shared_runtime_arena=*/false,
                128 * kUnit
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(
            control().allocations, allocs_before + 3u
        );                                  // Heap target + gm_sm + failed peer only; no exact retry.
        EXPECT_EQ(frees_during_fault, 0u);  // Zero rtFree calls on poisoned context.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::None);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        if (managed) {
            runner.rollback_run_plan(1);
            runner.release_heap_lease(0);
            runner.retire(0);
        }
        finalize_poisoned_runner(runner);
    }

    // (B3) Staging allocation fails with 507899 in Automatic mode: must NOT evict
    // idle retained staging on slot 1, must NOT retry, must NOT wait, must issue
    // zero rtFree calls, and must mark device unusable.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        void *retained_slot1 = nullptr;
        size_t retained_cap = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.acquire_retained_temp(1, 16 * kUnit, &retained_slot1, &retained_cap), 0);
            runner.note_run_resources_proven(1);
        }
        ASSERT_NE(retained_slot1, nullptr);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);

        const size_t allocs_before = control().allocations;
        size_t frees_during_fault = 0;
        control().free_hook = [&](void *) {
            ++frees_during_fault;
            return 0;
        };
        control().allocation_failure_rc = kResetFaultRc;
        control().ceiling = control().bytes;
        void *grown = nullptr;
        size_t grown_cap = 0;
        auto run2 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run2);
            rc = runner.acquire_retained_temp(1, 64 * kUnit, &grown, &grown_cap);
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 1u);
        EXPECT_EQ(frees_during_fault, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::None);
        EXPECT_EQ(runner.retained_temp_addr(1), reinterpret_cast<uint64_t>(retained_slot1));
        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.retire(0);
        finalize_poisoned_runner(runner);
    }

    // (B4) Failed target allocation returning non-null storage alongside 507899
    // must NOT issue rtFree on the poisoned context in either managed or
    // unmanaged mode; managed accounts the unpublished block as ReleaseUnconfirmed
    // + degraded, while unmanaged retains it in mem_alloc_ for fatal abandon.
    for (bool managed : {true, false}) {
        SCOPED_TRACE(testing::Message() << "B4_reset managed=" << managed);
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(
            managed ? AdmissionMode::Automatic : AdmissionMode::FixedGrant, managed
        );
        auto &runner = *runner_owner;
        if (managed) ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);
        if (managed) {
            runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
            runner.retire(0);
        }
        const size_t allocs_before = control().allocations;
        const size_t bytes_before = control().bytes;
        size_t frees_during_fault = 0;
        control().free_hook = [&](void *) {
            ++frees_during_fault;
            return 0;
        };

        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_with_storage = true;
        control().allocation_failure_rc = kResetFaultRc;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 1u);
        EXPECT_EQ(frees_during_fault, 0u);  // Zero rtFree after 507899-with-storage.
        EXPECT_GT(control().bytes, bytes_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        if (managed) {
            EXPECT_TRUE(runner.workspace_ledger().degraded());
            SimplerWorkspaceReport report{};
            ASSERT_TRUE(runner.workspace_ledger().report(&report));
            EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
            runner.rollback_run_plan(1);
        }
        finalize_poisoned_runner(runner);
    }

    // (B4b) Non-reset allocation error (207001) returning non-null storage whose
    // cleanup rtFree hits 507899 must poison the runner immediately and issue
    // zero follow-up rtFree or fallback rtMalloc calls.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_with_storage = true;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 1u);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_TRUE(runner.workspace_ledger().degraded());
        runner.rollback_run_plan(1);
        finalize_poisoned_runner(runner);
    }

    // Subcase C: contrast with explicit OOM (207001 / ACL_ERROR_RT_MEMORY_ALLOCATION):
    // target-only 207001 falls back cleanly to exact 96 KiB in both Automatic and
    // FixedGrant, and persistent 207001 with a live Automatic consumer enters
    // SIMPLER_RUNTIME_ERR_RESOURCE_WAIT without poisoning the runner.
    for (AdmissionMode mode : {AdmissionMode::Automatic, AdmissionMode::FixedGrant}) {
        auto runner_owner = std::make_unique<HeapLeaseRunner>(mode);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        control().failed_allocation_bytes = kFailedTargetBytes;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            ASSERT_EQ(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false,
                    128 * kUnit
                ),
                0
            );
            runner.note_run_resources_proven(1);
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_EQ(runner.heap_capacity(), 96 * kUnit);
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }
    {
        auto runner_owner = std::make_unique<HeapLeaseRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);

        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().ceiling = control().bytes;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit, /*shared_runtime_arena=*/false, 128 * kUnit
            );
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        EXPECT_EQ(rc, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_EQ(runner.plan(1).parked, AutoAdmissionState::Park::Bytes);
        runner.rollback_run_plan(1);
        runner.release_heap_lease(0);
        runner.retire(0);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, DeviceResetFaultOnReclaimAndPreparePoisonsRunnerWithoutFollowUpFrees) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Subcase D: post-acquire heap reclaim hitting 507899 freeing an older
    // obsolete heap block after candidate gen2 succeeded must poison the runner,
    // restore gen1, and issue ZERO follow-up rtFree calls on gen2.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        WorkspaceManager::BackingLease pin_gen0;
        void *gen0_raw = nullptr;
        size_t free_calls = 0;
        void *first_freed_ptr = nullptr;
        bool arm_post_alloc_unpin = false;
        runner.install_heap_lifecycle_observers(
            [&](void *) {
                if (arm_post_alloc_unpin) {
                    arm_post_alloc_unpin = false;
                    // Unpin retired gen0 right after gen2 allocates so the
                    // post-acquire GmHeap reclaim attempts to free gen0_raw.
                    pin_gen0.reset();
                }
            },
            {}
        );
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        gen0_raw = runner.heap_raw();
        pin_gen0 = runner.workspace_ledger().retain_backing(gen0_raw);
        ASSERT_TRUE(pin_gen0 != nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(1);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);

        arm_post_alloc_unpin = true;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            if (first_freed_ptr == nullptr) first_freed_ptr = ptr;
            return kResetFaultRc;
        };
        auto run2 = runner.begin_workspace(2);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, run2);
            rc = runner.setup_static_arena(2, {0, 0, 2}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
        }
        control().free_hook = {};
        runner.heap_post_alloc_observer_ = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(first_freed_ptr, gen0_raw);  // Only gen0 attempted; gen2 was NOT freed after 507899.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        runner.rollback_run_plan(2);
        finalize_poisoned_runner(runner);
    }

    // Subcase E: reclaim-path 507899 faults must poison the runner and stop
    // issuing follow-up rtFree / rtMalloc retries across all four reclaim paths:
    // (E1) setup_static_arena entry GmHeap reclaim (2 obsolete blocks -> 1 rtFree).
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        const auto heap_region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
        for (size_t sz : {16 * kUnit, 24 * kUnit}) {
            auto r = std::make_shared<WorkspaceRun>();
            void *p = runner.workspace_ledger().acquire(heap_region, r, sz);
            ASSERT_NE(p, nullptr);
            runner.workspace_ledger().note_published(heap_region, p);
            runner.workspace_ledger().note_unpublished(p);
            for (auto fact : {Fact::NoDeviceSubmission, Fact::BindingsReleased, Fact::ContextDestroyed}) {
                runner.note_workspace_run_fact(r, fact);
            }
        }
        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            return ++free_calls == 1u ? kResetFaultRc : -44;
        };
        auto run0 = runner.begin_workspace(0);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            rc = runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit);
        }
        control().free_hook = {};

        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(control().allocations, allocs_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        runner.rollback_run_plan(0);
        finalize_poisoned_runner(runner);
    }

    // (E2) grow_staging release_idle_staging hitting 507899.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(40 * kUnit));
        void *retained = nullptr;
        size_t cap = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.acquire_retained_temp(0, 24 * kUnit, &retained, &cap), 0);
            runner.note_run_resources_proven(0);
        }
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        void *grown = nullptr;
        size_t grown_cap = 0;
        auto run1 = runner.begin_workspace(0);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run1);
            rc = runner.acquire_retained_temp(0, 32 * kUnit, &grown, &grown_cap);
        }
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(control().allocations, allocs_before);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        runner.rollback_run_plan(0);
        finalize_poisoned_runner(runner);
    }

    // (E3) FixedGrant attempt_with_one_retry reclaim_unused_staging hitting 507899.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        void *obs_staging = nullptr;
        size_t cap = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.acquire_retained_temp(0, 24 * kUnit, &obs_staging, &cap), 0);
            runner.note_run_resources_proven(0);
        }
        ASSERT_NE(obs_staging, nullptr);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        ASSERT_TRUE(runner.workspace_ledger().note_unpublished(obs_staging));

        // Force physical 207001 (no workspace limit so make_room_locked does not run);
        // slot 1 has no idle staging, so FixedGrant falls into reclaim_unused_staging.
        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().ceiling = control().bytes;
        void *grown = nullptr;
        size_t grown_cap = 0;
        auto run1 = runner.begin_workspace(1);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            rc = runner.acquire_retained_temp(1, 32 * kUnit, &grown, &grown_cap);
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(control().allocations, allocs_before + 1u);  // No retry after reclaim 507899.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        runner.rollback_run_plan(1);
        finalize_poisoned_runner(runner);
    }

    // (E4) Automatic attempt_with_one_retry reclaim_after_refusal hitting 507899.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        ASSERT_TRUE(runner.set_workspace_limit(100 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::Launched);
        void *idle_slot1 = nullptr;
        size_t idle_cap = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.acquire_retained_temp(1, 24 * kUnit, &idle_slot1, &idle_cap), 0);
            runner.note_run_resources_proven(1);
        }
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(1);

        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        void *grown = nullptr;
        size_t grown_cap = 0;
        auto run2 = runner.begin_workspace(2);
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, run2);
            rc = runner.acquire_retained_temp(2, 32 * kUnit, &grown, &grown_cap);
        }
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(control().allocations, allocs_before);  // OverQuota -> reclaim_after_refusal 507899 -> stop.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.plan(2).parked, AutoAdmissionState::Park::None);
        runner.rollback_run_plan(2);
        runner.release_heap_lease(0);
        runner.retire(0);
        finalize_poisoned_runner(runner);
    }

    // Subcase F: end-to-end Attempt::prepare() (simpler_prepare_run ->
    // cleanup_failed_prepare) hitting 507899 must poison the runner, withhold
    // publish_released_preparation (!consume_release()), issue zero follow-up
    // rtFree calls, and reject subsequent prepares.
    {
        // Track any pinned host buffers allocated by A5 calendar state so the
        // test harness can release abandoned stub mallocs after fatal teardown.
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::Automatic);
        auto &runner = *runner_owner;
        runner.use_other_entry();
        {
            Attempt warm(runner, 0, 10, 64);
            ASSERT_EQ(warm.prepare(), 0);
            ASSERT_NE(prepared_heap_base(warm), nullptr);
            EXPECT_EQ(simpler_finalize_run(&runner, warm.storage), 0);
        }

        size_t frees_after_poison = 0;
        control().free_hook = [&](void *) {
            ++frees_after_poison;
            return 0;
        };
        control().allocation_failure_rc = kResetFaultRc;
        control().ceiling = control().bytes;
        {
            Attempt failed(runner, 1, 11, 2048);
            EXPECT_NE(failed.prepare(), 0);
            EXPECT_FALSE(runner.can_accept_run());
            EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
            EXPECT_FALSE(failed.consume_release());
            EXPECT_TRUE(failed.empty());
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        EXPECT_EQ(frees_after_poison, 0u);

        const size_t allocs_after_poison = control().allocations;
        {
            Attempt follow_up(runner, 0, 12, 64);
            EXPECT_NE(follow_up.prepare(), 0);
            EXPECT_FALSE(follow_up.consume_release());
        }
        control().free_hook = {};
        EXPECT_EQ(control().allocations, allocs_after_poison);
        EXPECT_EQ(frees_after_poison, 0u);
        finalize_poisoned_runner(runner);
        for (auto &entry : control().budgeted_pinned) {
            std::free(entry.first);
        }
        control().budgeted_pinned.clear();
        control().pinned_available = std::numeric_limits<size_t>::max();
    }
}

TEST_F(NativeAdmissionTest, ReclaimPreparedAndPinnedStoragePreservesResetOverEarlierErrorAndGuardsPoisonedEntry) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // 1. reclaim_prepared_storage() encountering -44 on retired temp 0 then 507899
    // on retired temp 1 must return 507899 (not -44), poison the runner, and stop
    // before calling rtFree on retired temp 2.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, /*managed=*/false);
        auto &runner = *runner_owner;
        // Seed 3 retired unmanaged temporary_storage entries by growing slot 0 while
        // failing retirement frees with -44 so all 3 stay queued.
        control().free_rc = -44;
        for (size_t sz : {4 * kUnit, 8 * kUnit, 12 * kUnit, 16 * kUnit}) {
            void *p = nullptr;
            size_t cap = 0;
            (void)runner.acquire_retained_temp(0, sz, &p, &cap);
            ASSERT_NE(p, nullptr);
        }
        control().free_rc = 0;

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            if (free_calls == 1u) return -44;
            if (free_calls == 2u) return kResetFaultRc;
            return -45;
        };
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), kResetFaultRc);
        control().free_hook = {};
        EXPECT_EQ(free_calls, 2u);  // Stopped immediately after 507899; item 2 untouched.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
    }

    // 2. reclaim_pinned_host_storage_locked() encountering -44 then 507899 returns
    // 507899 and poisons the runner; encountering 507899 on item 0 stops before
    // freeing item 1.
    for (bool earlier_non_reset : {true, false}) {
        SCOPED_TRACE(testing::Message() << "pinned earlier_non_reset=" << earlier_non_reset);
        control().pinned_available = 16u << 20;
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        // Queue 2 retired pinned host transfer buffers on slot 0 by growing 4K -> 8K -> 16K
        // while rtFreeHost returns -44 so retired entries remain queued.
        void *h0 = nullptr;
        void *h1 = nullptr;
        void *h2 = nullptr;
        ASSERT_EQ(runner.call_acquire_host_transfer_staging(0, 4 * kUnit, &h0), 0);
        runner.call_release_host_transfer_staging(0);
        control().host_free_rc = -44;
        ASSERT_EQ(runner.call_acquire_host_transfer_staging(0, 8 * kUnit, &h1), 0);
        runner.call_release_host_transfer_staging(0);
        ASSERT_EQ(runner.call_acquire_host_transfer_staging(0, 16 * kUnit, &h2), 0);
        runner.call_release_host_transfer_staging(0);
        control().host_free_rc = 0;
        ASSERT_EQ(control().budgeted_pinned.size(), 3u);

        // Identify the two retired pinned allocations (smallest = 4K, middle = 8K).
        std::vector<std::pair<size_t, void *>> pinned;
        for (const auto &kv : control().budgeted_pinned)
            pinned.push_back({kv.second, kv.first});
        std::sort(pinned.begin(), pinned.end());
        void *const retired0 = pinned[0].second;
        void *const retired1 = pinned[1].second;
        const size_t live_before = control().live_host_allocations;

        control().selected_host_free_attempts = 0;
        if (earlier_non_reset) {
            control().host_free_rc = -44;
            control().selected_host_free = retired1;
            control().selected_host_free_rc = kResetFaultRc;
        } else {
            control().host_free_rc = 0;
            control().selected_host_free = retired0;
            control().selected_host_free_rc = kResetFaultRc;
        }
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), kResetFaultRc);
        control().host_free_rc = 0;
        control().selected_host_free = nullptr;
        control().selected_host_free_rc = 0;

        EXPECT_EQ(control().selected_host_free_attempts, 1u);
        EXPECT_EQ(control().live_host_allocations, live_before);  // No subsequent pinned buffer freed after 507899.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
        for (auto &entry : control().budgeted_pinned)
            std::free(entry.first);
        control().budgeted_pinned.clear();
        control().pinned_available = std::numeric_limits<size_t>::max();
    }

    // 3. Already-poisoned runner fails fast at reclaim_workspace_obsolete() entry
    // without issuing any rtFree.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        const auto heap_region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
        auto r = std::make_shared<WorkspaceRun>();
        void *p = runner.workspace_ledger().acquire(heap_region, r, 16 * kUnit);
        ASSERT_NE(p, nullptr);
        runner.workspace_ledger().note_published(heap_region, p);
        runner.workspace_ledger().note_unpublished(p);
        for (auto fact : {Fact::NoDeviceSubmission, Fact::BindingsReleased, Fact::ContextDestroyed})
            runner.note_workspace_run_fact(r, fact);

        runner.note_device_unusable(kResetFaultRc);
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        EXPECT_EQ(runner.reclaim_workspace_obsolete(), PTO_RUNTIME_ERR_INTERNAL);
        control().free_hook = {};
        EXPECT_EQ(free_calls, 0u);
        finalize_poisoned_runner(runner);
    }
}

TEST_F(NativeAdmissionTest, UnmanagedArenaReleaseFaultPoisonsRunnerWithoutFollowUpAllocOrOomMasking) {
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Trigger 1a: commit-time unmanaged rtFree(gen1_raw) hits 507899 -> must NOT
    // return 0; must return 507899, poison the runner, and issue zero follow-up frees.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        }
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);

        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            return ptr == gen1_raw ? kResetFaultRc : 0;
        };
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            rc = runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
        }
        control().free_hook = {};
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
    }

    // Trigger 1b: unmanaged peer free_superseded() hits 507899 freeing old
    // runtime_pool on bank 0 -> must return 507899, poison runner, zero follow-up frees.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 8 * kUnit), 0);
        }
        void *const old_runtime_raw = runner.runtime_pool_region(0)->arena.raw_backing();
        ASSERT_NE(old_runtime_raw, nullptr);
        runner.release_heap_lease(0);

        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            return ptr == old_runtime_raw ? kResetFaultRc : 0;
        };
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            rc = runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 16 * kUnit);
        }
        control().free_hook = {};
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
    }

    // Trigger 2: pre-staging reclaim_prepared_storage() -> heap_pool_->reclaim_retired()
    // hits 507899 on a drained unmanaged gen0 -> must return 507899 with ZERO rtMalloc
    // and ZERO follow-up rtFree calls.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, kUnit), 0);
        }
        void *const gen0_raw = runner.heap_raw();
        // Grow to gen1 while slot 0 still holds gen0's lease so gen0 stays in retired_.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        }
        runner.release_heap_lease(0);  // gen0 now has live_leases == 0 in retired_.
        runner.release_heap_lease(1);

        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *ptr) {
            ++free_calls;
            return ptr == gen0_raw ? kResetFaultRc : 0;
        };
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(2, runner.begin_workspace(2));
            rc = runner.setup_static_arena(2, {0, 0, 2}, /*pooled_heap=*/true, 96 * kUnit, 0, kUnit);
        }
        control().free_hook = {};
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(control().allocations, allocs_before);  // Zero rtMalloc after poison.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
    }

    // Trigger 3: quantized gen2 (128 KiB for 96 KiB required) unwind after peer
    // 207001 hits 507899 on unmanaged rtFree(gen2_raw) -> must skip exact-heap
    // retry (zero follow-up rtMalloc), poison runner, and return PTO_RUNTIME_ERR_INTERNAL.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);

        const size_t allocs_before = control().allocations;
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        control().failed_allocation_bytes = 48 * kUnit + kAlignPad;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            rc = runner.setup_static_arena(
                1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, 48 * kUnit, /*shared_runtime_arena=*/false,
                128 * kUnit
            );
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(control().allocations, allocs_before + 2u);  // Heap 128K + failed peer 48K only; NO exact 96K retry.
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        finalize_poisoned_runner(runner);
    }

    // Trigger 4: exact gen2 rollback after peer 207001 hits 507899 or non-reset
    // -751 on unmanaged rtFree(gen2_raw) -> must return PTO_RUNTIME_ERR_INTERNAL
    // (-1000), never SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE (-1007).
    for (int free_err : {kResetFaultRc, -751}) {
        SCOPED_TRACE(testing::Message() << "Trigger3 free_err=" << free_err);
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return free_err;
        };
        control().failed_allocation_bytes = 48 * kUnit + kAlignPad;
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            rc = runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, 48 * kUnit);
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        control().free_hook = {};

        EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        if (free_err == kResetFaultRc) {
            EXPECT_FALSE(runner.can_accept_run());
            EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
            finalize_poisoned_runner(runner);
        } else {
            EXPECT_TRUE(runner.can_accept_run());
            EXPECT_EQ(runner.finalize(), 0);
            EXPECT_EQ(control().bytes, 0u);
        }
    }
}

TEST_F(NativeAdmissionTest, ReclaimPreparedStorageDrainsRemainingRegionsOnNonResetErrorAndStopsOnReset) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Part A: a non-reset -44 unmanaged free error on retired region R1 reports
    // -44 while still draining and erasing R2 (and erasing R1's empty shell so
    // no dead RetiredRegion remains queued). `sm_raw` stays tracked in
    // `mem_alloc_` until `finalize()` releases it cleanly.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(
                runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0
            );
        }
        auto held_sm = runner.bank_gm_sm(0);
        auto held_img = runner.bank_runtime_pool(0);
        void *const sm_raw = held_sm->arena.raw_backing();
        void *const img_raw = held_img->arena.raw_backing();
        ASSERT_NE(sm_raw, nullptr);
        ASSERT_NE(img_raw, nullptr);

        // Growing the pooled heap while bank 0's gm_sm and runtime_pool have
        // external refs retires both regions into `retired_prepared_regions_`.
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(
                runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 4 * kUnit, 4 * kUnit), 0
            );
        }
        ASSERT_EQ(runner.retired_regions(), 2u);
        held_sm.reset();
        held_img.reset();

        const size_t bytes_before_reclaim = control().bytes;
        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            return ptr == sm_raw ? -44 : 0;
        };
        EXPECT_EQ(runner.call_reclaim_prepared_storage(), -44);
        control().free_hook = {};
        EXPECT_EQ(freed_ptrs.size(), 2u);
        EXPECT_EQ(std::count(freed_ptrs.begin(), freed_ptrs.end(), sm_raw), 1);
        EXPECT_EQ(std::count(freed_ptrs.begin(), freed_ptrs.end(), img_raw), 1);
        EXPECT_EQ(runner.retired_regions(), 0u);
        EXPECT_TRUE(runner.can_accept_run());
        EXPECT_EQ(runner.call_reclaim_prepared_storage(), 0);
        // img_raw was released while sm_raw stayed tracked in mem_alloc_.
        EXPECT_LT(control().bytes, bytes_before_reclaim);
        EXPECT_GT(control().bytes, 0u);

        runner.release_heap_lease(0);
        runner.release_heap_lease(1);
        EXPECT_EQ(runner.finalize(), 0);
        EXPECT_EQ(control().bytes, 0u);
    }

    // Part B: -44 on R1 followed by 507899 on R2 must return 507899 (not -44),
    // poison the runner, and skip freeing a drained retired generation in heap_pool_.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, false);
        auto &runner = *runner_owner;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(
                runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0
            );
        }
        void *const gen0_raw = runner.heap_raw();
        auto held_sm = runner.bank_gm_sm(0);
        auto held_img = runner.bank_runtime_pool(0);
        void *const sm_raw = held_sm->arena.raw_backing();
        void *const img_raw = held_img->arena.raw_backing();
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            ASSERT_EQ(
                runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 4 * kUnit, 4 * kUnit), 0
            );
        }
        ASSERT_EQ(runner.retired_regions(), 2u);
        held_sm.reset();
        held_img.reset();
        runner.release_heap_lease(0);  // gen0 is now drainable in heap_pool_->retired_.
        runner.release_heap_lease(1);

        std::vector<void *> freed_ptrs;
        control().free_hook = [&](void *ptr) {
            freed_ptrs.push_back(ptr);
            if (ptr == sm_raw) return -44;
            if (ptr == img_raw) return kResetFaultRc;
            return 0;
        };
        EXPECT_EQ(runner.call_reclaim_prepared_storage(), kResetFaultRc);
        control().free_hook = {};
        EXPECT_EQ(freed_ptrs.size(), 2u);
        EXPECT_EQ(std::count(freed_ptrs.begin(), freed_ptrs.end(), gen0_raw), 0);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        finalize_poisoned_runner(runner);
    }
}

TEST_F(NativeAdmissionTest, ReclaimCallerBackingStopsOnDeviceResetAndSkipsAlreadyPoisonedRunner) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    // Subcase A: retained preparation holds two superseded workspace blocks
    // (superseded pooled GM heap Gen 1 + superseded runtime_pool). When the
    // first block free in `release_prepared_backing` hits 507899,
    // `reclaim_caller_backing` must stop after 1 rtFree, return 507899, poison
    // the runner, and issue zero rtFree calls on retry.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        auto runtime = std::make_unique<Runtime>();
        CallConfig config{};
        auto run0 = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, 4 * kUnit), 0);
        }
        DeviceRunnerBase::PreparedExecution retained(NativeRunIdentity{1, 1, 1}, *runtime, config, 0);
        ASSERT_EQ(runner.retain_slot_resources(retained, {0, 0, 0}), 0);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.retire(0);

        // Grow pooled heap (superseding Gen 1 AND detaching bank 0's runtime_pool
        // because `retained` holds both).
        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
        }
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);

        // Settle `retained`'s prepared-use obligations (matching `simpler_finalize_run`'s
        // `abandon_prepared_execution` before `reclaim_caller_backing`) so its backing
        // leases are held solely by `retained.prepared_use`.
        runner.settle_prepared_use(retained);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(runner.call_reclaim_caller_backing(retained), kResetFaultRc);
        ASSERT_EQ(retained.closing_backing.size(), 2u);  // Superseded runtime_pool + superseded Gen 1 heap.
        EXPECT_EQ(free_calls, 1u);                       // Stopped immediately after first reset fault.
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_EQ(retained.prepared_use, nullptr);

        // Retrying on the now-poisoned runner must issue zero rtFree calls.
        EXPECT_EQ(runner.call_reclaim_caller_backing(retained), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        control().free_hook = {};
        finalize_poisoned_runner(runner);
    }

    // Subcase B: runner is already poisoned before `reclaim_caller_backing`
    // runs on a retained preparation holding superseded Gen 1 + runtime_pool.
    // Must drop host leases, issue zero rtFree calls, and return INTERNAL.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant);
        auto &runner = *runner_owner;
        auto runtime = std::make_unique<Runtime>();
        CallConfig config{};
        auto run0 = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, 4 * kUnit), 0);
        }
        DeviceRunnerBase::PreparedExecution retained(NativeRunIdentity{1, 2, 2}, *runtime, config, 0);
        ASSERT_EQ(runner.retain_slot_resources(retained, {0, 0, 0}), 0);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.retire(0);

        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            ASSERT_EQ(runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
        }
        runner.release_heap_lease(1);
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);

        runner.settle_prepared_use(retained);
        runner.poison_with(kResetFaultRc);
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        EXPECT_EQ(runner.call_reclaim_caller_backing(retained), PTO_RUNTIME_ERR_INTERNAL);
        ASSERT_EQ(retained.closing_backing.size(), 2u);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_EQ(retained.prepared_use, nullptr);
        control().free_hook = {};
        finalize_poisoned_runner(runner);
    }
}

TEST_F(NativeAdmissionTest, StagingEntryPointsRejectPoisonedRunnerWithoutReusingOrAllocating) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    constexpr size_t kAlignPad = DeviceArena::kDefaultBaseAlign - 1;

    // Subcase A (managed): seed an idle staging block on slot 0, then poison
    // via a null-base 507899 acquire on bank 0's heap. Both
    // `acquire_retained_temp` (fast-path reuse) and `acquire_split_staging`
    // (`reuse_staging` fast path) must fail fast with INTERNAL and zero
    // rtMalloc/rtFree calls.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, /*managed=*/true);
        auto &runner = *runner_owner;
        auto run0 = runner.begin_workspace(0);
        void *seeded = nullptr;
        size_t seeded_cap = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            ASSERT_EQ(runner.acquire_retained_temp(0, 4 * kUnit, &seeded, &seeded_cap), 0);
        }
        ASSERT_NE(seeded, nullptr);
        ASSERT_GE(seeded_cap, 4 * kUnit);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.note_workspace_run_fact(run0, Fact::BindingsReleased);
        runner.note_workspace_run_fact(run0, Fact::ContextDestroyed);
        runner.retire(0);

        // Trigger null-base device-reset acquire (latches workspace_ reset + poisons runner).
        control().failed_allocation_bytes = 32 * kUnit + kAlignPad;
        control().allocation_failure_rc = kResetFaultRc;
        {
            auto run1 = runner.begin_workspace(1);
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 32 * kUnit, 0, kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
            runner.rollback_run_plan(1);
        }
        control().failed_allocation_bytes = 0;
        control().allocation_failure_rc = -12;
        ASSERT_FALSE(runner.can_accept_run());

        const size_t allocs_before = control().allocations;
        size_t frees = 0;
        control().free_hook = [&](void *) {
            ++frees;
            return 0;
        };
        auto run2 = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run2);
            void *addr = nullptr;
            size_t cap = 0;
            EXPECT_EQ(runner.acquire_retained_temp(0, 4 * kUnit, &addr, &cap), PTO_RUNTIME_ERR_INTERNAL);
            EXPECT_EQ(addr, nullptr);

            void *input = nullptr;
            void *retained = nullptr;
            EXPECT_EQ(runner.acquire_split_staging(0, 4 * kUnit, 0, &input, &retained), PTO_RUNTIME_ERR_INTERNAL);
            EXPECT_EQ(input, nullptr);
            EXPECT_EQ(retained, nullptr);
        }
        control().free_hook = {};
        EXPECT_EQ(control().allocations, allocs_before);
        EXPECT_EQ(frees, 0u);
        runner.rollback_run_plan(0);
        finalize_poisoned_runner(runner);
    }

    // Subcase B (unmanaged): seed an idle 4 KiB temp buffer on slot 0, poison
    // the runner, then request a larger 8 KiB temp buffer — must fail fast
    // before `mem_alloc_.alloc(bytes)` with zero rtMalloc/rtFree calls.
    {
        auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, /*managed=*/false);
        auto &runner = *runner_owner;
        void *seeded = nullptr;
        size_t seeded_cap = 0;
        ASSERT_EQ(runner.acquire_retained_temp(0, 4 * kUnit, &seeded, &seeded_cap), 0);
        ASSERT_NE(seeded, nullptr);

        runner.poison_with(kResetFaultRc);
        const size_t allocs_before = control().allocations;
        size_t frees = 0;
        control().free_hook = [&](void *) {
            ++frees;
            return 0;
        };
        void *addr = nullptr;
        size_t cap = 0;
        EXPECT_EQ(runner.acquire_retained_temp(0, 8 * kUnit, &addr, &cap), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(addr, nullptr);
        control().free_hook = {};
        EXPECT_EQ(control().allocations, allocs_before);
        EXPECT_EQ(frees, 0u);
        finalize_poisoned_runner(runner);
    }
}

TEST_F(NativeAdmissionTest, FixedGrantClassifiesExplicitDeviceOomAsResourceUnavailableAndGenericErrorAsInternal) {
    // Subcase A: explicit platform OOM (ACL_ERROR_RT_MEMORY_ALLOCATION) on
    // pooled heap growth, peer runtime_pool growth, and host staging returns
    // SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE in FixedGrant mode while
    // preserving the previously committed heap intact.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant);
        ASSERT_TRUE(runner.set_workspace_limit(400 * kUnit));
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        void *const gen1_raw = runner.heap_raw();
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);
        const auto charged_before = runner.charged();

        // 1. Pooled heap explicit OOM -> -1007.
        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().ceiling = control().bytes + 96 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(1);

        // 2. Peer runtime_pool explicit OOM -> -1007 and gen1 preserved.
        control().ceiling = control().bytes + 170 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 24 * kUnit, 48 * kUnit),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_raw(), gen1_raw);
        EXPECT_EQ(runner.charged(), charged_before);
        runner.rollback_run_plan(1);

        // 3. Host staging explicit OOM -> -1007.
        control().ceiling = control().bytes + 32 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            void *staging = nullptr;
            size_t staging_cap = 0;
            EXPECT_EQ(
                runner.acquire_retained_temp(1, 64 * kUnit, &staging, &staging_cap),
                SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
            );
        }
        runner.rollback_run_plan(1);

        // 4. Generic driver error (-12) stays PTO_RUNTIME_ERR_INTERNAL across all three.
        control().allocation_failure_rc = -12;
        control().ceiling = control().bytes + 96 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        runner.rollback_run_plan(1);
        control().ceiling = control().bytes + 170 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            EXPECT_EQ(
                runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 24 * kUnit, 48 * kUnit),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        runner.rollback_run_plan(1);
        control().ceiling = control().bytes + 32 * kUnit;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            void *staging = nullptr;
            size_t staging_cap = 0;
            EXPECT_EQ(runner.acquire_retained_temp(1, 64 * kUnit, &staging, &staging_cap), PTO_RUNTIME_ERR_INTERNAL);
        }
        runner.rollback_run_plan(1);
        control().ceiling = std::numeric_limits<size_t>::max();
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: unmanaged FixedGrant runner also classifies explicit device OOM
    // as SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE while preserving gen1.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/false);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, kUnit), 0);
        void *const gen1_base = runner.pooled_heap_base();
        runner.release_heap_lease(0);

        control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
        control().ceiling = control().bytes + 32 * kUnit;
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, kUnit),
            SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE
        );
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);

        control().allocation_failure_rc = -12;
        EXPECT_EQ(
            runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, kUnit),
            PTO_RUNTIME_ERR_INTERNAL
        );
        control().ceiling = std::numeric_limits<size_t>::max();
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, PooledHeapRollbackAndFinalizeSurvivePthreadKeyExhaustion) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    constexpr size_t kUnit = 4096;

    struct PthreadKeyExhaustionGuard {
        std::vector<pthread_key_t> keys;
        int probe_rc{0};
        PthreadKeyExhaustionGuard() {
            // Pre-reserve bounded capacity before allocating keys so `push_back`
            // cannot throw after `pthread_key_create` has succeeded.
            constexpr size_t kMaxKeys =
#ifdef PTHREAD_KEYS_MAX
                static_cast<size_t>(PTHREAD_KEYS_MAX);
#else
                4096u;
#endif
            keys.reserve(kMaxKeys);
            pthread_key_t key{};
            while (keys.size() < kMaxKeys && (probe_rc = pthread_key_create(&key, nullptr)) == 0) {
                keys.push_back(key);
            }
        }
        ~PthreadKeyExhaustionGuard() {
            for (pthread_key_t key : keys) {
                (void)pthread_key_delete(key);
            }
        }
    };

    // Managed PooledHeapTransaction peer-failure rollback must not
    // allocate any TLS key (`pthread_key_create`) or terminate when all
    // pthread keys are exhausted.
    {
        HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/true);
        ASSERT_TRUE(runner.set_workspace_limit(256 * kUnit));
        auto run0 = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        ASSERT_NE(gen1_base, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.retire(0);

        auto run1 = runner.begin_workspace(1);
        int rollback_rc = 0;
        int key_probe_rc = 0;
        void *base_after = nullptr;
        size_t cap_after = 0;
        bool healthy_after = false;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            control().allocation_failure_rc = ACL_ERROR_RT_MEMORY_ALLOCATION;
            runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
                return nullptr;
            });
            PthreadKeyExhaustionGuard exhaust_keys;
            key_probe_rc = exhaust_keys.probe_rc;
            rollback_rc = runner.setup_static_arena(1, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, 8 * kUnit);
            base_after = runner.pooled_heap_base();
            cap_after = runner.heap_capacity();
            healthy_after = runner.can_accept_run();
        }
        runner.clear_runtime_pool_hooks();
        control().allocation_failure_rc = -12;
        EXPECT_EQ(key_probe_rc, EAGAIN);
        EXPECT_NE(rollback_rc, 0);
        EXPECT_EQ(base_after, gen1_base);
        EXPECT_EQ(cap_after, 64 * kUnit);
        EXPECT_TRUE(healthy_after);
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Unmanaged healthy `finalize()` hitting 507899 during arena
    // backing release must propagate the status without creating any TLS key.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        int finalize_rc = 0;
        int key_probe_rc = 0;
        bool healthy_after = true;
        bool reset_confirmed = false;
        {
            PthreadKeyExhaustionGuard exhaust_keys;
            key_probe_rc = exhaust_keys.probe_rc;
            finalize_rc = runner.finalize();
            healthy_after = runner.can_accept_run();
            reset_confirmed = runner.terminal_reset_confirmed();
        }
        control().free_hook = {};
        EXPECT_EQ(key_probe_rc, EAGAIN);
        EXPECT_EQ(finalize_rc, kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(healthy_after);
        EXPECT_TRUE(reset_confirmed);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, PositiveNonOomAclErrorFailsImmediatelyWithoutRetryOrFallback) {
    constexpr int kAclInvalidParam = 107000;  // Positive non-OOM, non-reset ACL error.
    constexpr size_t kUnit = 4096;

    // Subcase A: heap growth with quantized target > required fails with
    // positive non-OOM ACL error -> must fail immediately with INTERNAL in both
    // FixedGrant and Automatic modes, with zero exact-size fallback and zero
    // capacity-wait (-1006) park, while preserving the idle Gen 1 heap.
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        SCOPED_TRACE(testing::Message() << "subcase=A mode=" << static_cast<int>(mode));
        HeapLeaseRunner runner(mode, /*managed_workspace=*/true);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        size_t heap_alloc_attempts = 0;
        runner.install_heap_alloc_observer([&](size_t) {
            ++heap_alloc_attempts;
        });
        auto run0b = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0b);
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const active_gen1 = runner.pooled_heap_base();
        ASSERT_NE(active_gen1, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0b, Fact::NoDeviceSubmission);
        runner.retire(0);
        ASSERT_EQ(runner.reclaim_workspace_obsolete(), 0);
        const size_t attempts_before = heap_alloc_attempts;

        control().allocation_failure_rc = kAclInvalidParam;
        control().ceiling = control().bytes + 32 * kUnit;
        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            // Required 70*kUnit with quantized target 128*kUnit > 70*kUnit.
            EXPECT_EQ(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 70 * kUnit, 0, 4 * kUnit, /*shared_runtime_arena=*/false,
                    /*gm_heap_alloc_size=*/128 * kUnit
                ),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().ceiling = std::numeric_limits<size_t>::max();
        control().allocation_failure_rc = -12;
        EXPECT_EQ(heap_alloc_attempts - attempts_before, 1u);
        EXPECT_EQ(runner.pooled_heap_base(), active_gen1);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_TRUE(runner.can_accept_run());
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);
        EXPECT_EQ(runner.finalize(), 0);
    }

    // Subcase B: quantized heap growth succeeds (128*kUnit for 70*kUnit
    // required) and peer `runtime_pool` fails with positive non-OOM ACL error ->
    // must NOT retry at exact 70*kUnit and must NOT park (-1006), must roll back
    // candidate Gen 2, restore Gen 1, and return INTERNAL.
    for (AdmissionMode mode : {AdmissionMode::FixedGrant, AdmissionMode::Automatic}) {
        SCOPED_TRACE(testing::Message() << "subcase=B mode=" << static_cast<int>(mode));
        HeapLeaseRunner runner(mode, /*managed_workspace=*/true);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        size_t heap_alloc_attempts = 0;
        runner.install_heap_alloc_observer([&](size_t) {
            ++heap_alloc_attempts;
        });
        auto run0 = runner.begin_workspace(0);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        void *const gen1_base = runner.pooled_heap_base();
        ASSERT_NE(gen1_base, nullptr);
        runner.release_heap_lease(0);
        runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
        runner.retire(0);
        const size_t attempts_before = heap_alloc_attempts;

        // Fail specifically the 16*kUnit peer runtime_pool allocation (with align
        // padding it is 16*kUnit + 63; fail via `fail_allocation` = next+1).
        control().allocation_failure_rc = kAclInvalidParam;
        control().fail_allocation = control().allocations + 2;
        auto run1 = runner.begin_workspace(1);
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, run1);
            EXPECT_EQ(
                runner.setup_static_arena(
                    1, {0, 0, 1}, /*pooled_heap=*/true, 70 * kUnit, 0, 16 * kUnit, /*shared_runtime_arena=*/false,
                    /*gm_heap_alloc_size=*/128 * kUnit
                ),
                PTO_RUNTIME_ERR_INTERNAL
            );
        }
        control().fail_allocation = 0;
        control().allocation_failure_rc = -12;
        EXPECT_EQ(heap_alloc_attempts - attempts_before, 1u);
        EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
        EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
        EXPECT_TRUE(runner.can_accept_run());
        runner.note_workspace_run_fact(run1, Fact::NoDeviceSubmission);
        runner.retire(1);
        EXPECT_EQ(runner.finalize(), 0);
    }
}

TEST_F(NativeAdmissionTest, OutOfRangePipelineSlotRejectedWithoutMutatingHeapLeases) {
    constexpr size_t kUnit = 4096;
    HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/true);
    auto run0 = runner.begin_workspace(0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
    }
    void *const gen1_base = runner.pooled_heap_base();
    ASSERT_NE(gen1_base, nullptr);
    const size_t allocs_before = control().allocations;

    const uint32_t oob_slot = static_cast<uint32_t>(runner.arena_bank_count());
    for (uint32_t bad_slot : {oob_slot, std::numeric_limits<uint32_t>::max()}) {
        EXPECT_EQ(
            runner.setup_static_arena(bad_slot, {0, 0, 0}, /*pooled_heap=*/true, 128 * kUnit, 0, 4 * kUnit),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
        EXPECT_EQ(
            runner.setup_static_arena(bad_slot, {0, 0, 0}, /*pooled_heap=*/false, 128 * kUnit, 0, 4 * kUnit),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    EXPECT_EQ(control().allocations, allocs_before);
    EXPECT_EQ(runner.heap_leases(), 1u);
    EXPECT_EQ(runner.heap_allocations(), 1u);
    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_TRUE(runner.can_accept_run());

    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
    runner.retire(0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, CallerOwnedFinalizeOnPoisonedRunnerAndMidReclaimResetNeverWedgesFinalizeDevice) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    class FatalCaptureRunner : public HbgImageCaptureRunner {
    public:
        void poison_with(int rc) { note_device_unusable(rc); }
        void supersede_heap_and_retire(uint32_t slot, size_t new_cap) {
            auto run = begin_workspace(slot);
            {
                DeviceRunnerBase::PrepareWorkspaceScope scope(slot, run);
                ASSERT_EQ(setup_static_arena(slot, {0, 0, slot}, /*pooled_heap=*/true, new_cap, 0, 4 * kUnit), 0);
            }
            release_heap_lease(slot);
            note_workspace_run_fact(run, Fact::NoDeviceSubmission);
            retire(slot);
        }
        bool test_teardown_done_{false};
        int finalize_impl() override {
            if (test_teardown_done_) return 0;
            if (!can_accept_run()) {
                begin_fatal_close();
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            const int rc = finalize_common();
            return rc != 0 ? recover_failed_close(rc) : 0;
        }
        void release_poisoned_for_test() {
            // Drain remaining host/mock storage after verifying `finalize_device`
            // was not wedged by `native_runs_outstanding()`.
            admission_poisoned.store(false, std::memory_order_release);
            (void)finalize_common();
            test_teardown_done_ = true;
            device_id_ = -1;
            native_admission_transport::release_provider_state();
        }
    };

    // Subcase A (Kernel caller_owned, already poisoned before finalize):
    // `capture` holds superseded Gen 1 heap backing. Finalize must skip all
    // device frees, still release caller submission, observation, and run
    // context (`!native_runs_outstanding()`), and never wedge teardown.
    {
        auto runner_owner = std::make_unique<FatalCaptureRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.initialize_kernel(), 0);

        Attempt capture(runner, 0, 8101);
        capture.caller_owned = true;
        capture.args.tensor(0).address_space = AddressSpace::DEVICE;
        capture.args.tensor(0).transfer = TensorTransfer::NONE;
        ASSERT_EQ(capture.prepare(), 0);
        const size_t gen1_cap = runner.heap_capacity();
        ASSERT_GT(gen1_cap, 0u);
        int caller = 0;
        control().recording_active = true;
        ASSERT_EQ(simpler_submit_run_on_stream(&runner, capture.storage, &caller), 0);
        control().recording_active = false;
        EXPECT_TRUE(runner.native_runs_outstanding());

        runner.supersede_heap_and_retire(1, gen1_cap * 2);
        ASSERT_GT(runner.heap_capacity(), gen1_cap);
        ASSERT_EQ(runner.retired_heaps(), 1u);

        runner.poison_with(kResetFaultRc);
        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return 0;
        };
        EXPECT_EQ(simpler_finalize_run(&runner, capture.storage), 0);
        EXPECT_EQ(free_calls, 0u);
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 0u);
        control().free_hook = {};
        runner.release_poisoned_for_test();
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase B (Kernel caller_owned, healthy at entry, mid-reclaim 507899):
    // `reclaim_caller_backing` hits 507899 on the first superseded block free.
    // Finalize must stop further device frees, poison admission, STILL release
    // caller submission / observation / run context (`!native_runs_outstanding`),
    // and return 507899 without wedging teardown.
    {
        auto runner_owner = std::make_unique<FatalCaptureRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.initialize_kernel(), 0);

        Attempt capture(runner, 0, 8103);
        capture.caller_owned = true;
        capture.args.tensor(0).address_space = AddressSpace::DEVICE;
        capture.args.tensor(0).transfer = TensorTransfer::NONE;
        ASSERT_EQ(capture.prepare(), 0);
        const size_t gen1_cap = runner.heap_capacity();
        ASSERT_GT(gen1_cap, 0u);
        int caller = 0;
        control().recording_active = true;
        ASSERT_EQ(simpler_submit_run_on_stream(&runner, capture.storage, &caller), 0);
        control().recording_active = false;

        runner.supersede_heap_and_retire(1, gen1_cap * 2);
        ASSERT_GT(runner.heap_capacity(), gen1_cap);
        ASSERT_EQ(runner.retired_heaps(), 1u);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(simpler_finalize_run(&runner, capture.storage), kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_FALSE(runner.native_runs_outstanding());
        // `finalize_device` must reach teardown instead of wedging with
        // `PTO_RUNTIME_ERR_INVALID_STATE` (`native_runs_outstanding()`).
        EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        control().free_hook = {};
        runner.release_poisoned_for_test();
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase C (unlaunched `caller_prepared` in Kernel mode, mid-reclaim 507899):
    // exercises `state->caller_prepared && !caller_owned` in `finalize_native_run`,
    // proving observation and run context still tear down without wedging.
    {
        auto runner_owner = std::make_unique<FatalCaptureRunner>();
        auto &runner = *runner_owner;
        ASSERT_EQ(runner.initialize_kernel(), 0);

        Attempt prepared(runner, 0, 8105);
        prepared.caller_owned = true;
        prepared.args.tensor(0).address_space = AddressSpace::DEVICE;
        prepared.args.tensor(0).transfer = TensorTransfer::NONE;
        ASSERT_EQ(prepared.prepare(), 0);
        const size_t gen1_cap = runner.heap_capacity();
        ASSERT_GT(gen1_cap, 0u);

        runner.supersede_heap_and_retire(1, gen1_cap * 2);
        ASSERT_GT(runner.heap_capacity(), gen1_cap);
        ASSERT_EQ(runner.retired_heaps(), 1u);

        size_t free_calls = 0;
        control().free_hook = [&](void *) {
            ++free_calls;
            return kResetFaultRc;
        };
        EXPECT_EQ(simpler_finalize_run(&runner, prepared.storage), kResetFaultRc);
        EXPECT_EQ(free_calls, 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
        EXPECT_FALSE(runner.native_runs_outstanding());
        EXPECT_EQ(finalize_device(&runner), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(free_calls, 1u);
        control().free_hook = {};
        runner.release_poisoned_for_test();
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

TEST_F(NativeAdmissionTest, ConcurrentProvisionalHeapReuseDualPeerFailureRestoresPredecessor) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/true);
    ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));

    // Commit idle Gen 1 (64 * kUnit) first and drop its lease so it is an idle
    // predecessor ready for CoW growth.
    auto run0 = runner.begin_workspace(0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run0);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
    }
    void *const gen1_base = runner.pooled_heap_base();
    ASSERT_NE(gen1_base, nullptr);
    const size_t allocs_after_gen1 = runner.heap_allocations();
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(run0, Fact::NoDeviceSubmission);
    runner.retire(0);

    std::promise<void> a_entered_peer;
    std::promise<void> allow_a_peer_fail;
    std::promise<void> b_entered_peer;
    std::promise<void> allow_b_peer_fail;
    auto a_entered_future = a_entered_peer.get_future();
    auto allow_a_future = allow_a_peer_fail.get_future().share();
    auto b_entered_future = b_entered_peer.get_future();
    auto allow_b_future = allow_b_peer_fail.get_future().share();

    std::atomic<bool> a_signaled{false};
    std::atomic<bool> b_signaled{false};
    runner.intercept_runtime_pool_alloc(0, [&]() -> void * {
        if (!a_signaled.exchange(true, std::memory_order_acq_rel)) {
            a_entered_peer.set_value();
            allow_a_future.wait();
        }
        return nullptr;
    });
    runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
        if (!b_signaled.exchange(true, std::memory_order_acq_rel)) {
            b_entered_peer.set_value();
            allow_b_future.wait();
        }
        return nullptr;
    });

    auto run_a = runner.begin_workspace(0);
    auto run_b = runner.begin_workspace(1);
    int rc_a = 0;
    int rc_b = 0;

    std::thread thread_a([&]() {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run_a);
        rc_a = runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 128 * kUnit, 0, 8 * kUnit);
    });
    a_entered_future.wait();
    void *const gen2_base = runner.pooled_heap_base();
    ASSERT_NE(gen2_base, nullptr);
    ASSERT_NE(gen2_base, gen1_base);
    EXPECT_EQ(runner.retired_heaps(), 1u);

    std::thread thread_b([&]() {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run_b);
        rc_b = runner.setup_static_arena(1, {0, 1, 1}, /*pooled_heap=*/true, 96 * kUnit, 0, 8 * kUnit);
    });
    b_entered_future.wait();
    EXPECT_EQ(runner.heap_leases(), 2u);
    EXPECT_EQ(runner.retired_heaps(), 1u);

    // Grower A fails first while provisional consumer B is still staging: Gen 1
    // must remain pinned in `retired_` rather than being unpinned/reclaimed.
    allow_a_peer_fail.set_value();
    thread_a.join();
    EXPECT_NE(rc_a, 0);
    EXPECT_EQ(runner.pooled_heap_base(), gen2_base);
    EXPECT_EQ(runner.retired_heaps(), 1u);
    EXPECT_EQ(runner.heap_leases(), 1u);

    // Provisional consumer B now fails too: as the final provisional consumer,
    // B must roll back Gen 2 and restore Gen 1 as current & published.
    allow_b_peer_fail.set_value();
    thread_b.join();
    EXPECT_NE(rc_b, 0);
    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_EQ(runner.heap_leases(), 0u);

    runner.note_workspace_run_fact(run_a, Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.note_workspace_run_fact(run_b, Fact::NoDeviceSubmission);
    runner.retire(1);

    // Subsequent 64 * kUnit setup must reuse restored Gen 1 with zero new heap
    // allocations.
    runner.clear_runtime_pool_hooks();
    auto run2 = runner.begin_workspace(0);
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run2);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
    }
    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_EQ(runner.heap_allocations(), allocs_after_gen1 + 1u);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(run2, Fact::NoDeviceSubmission);
    runner.retire(0);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ThrowingPeerAllocationPreservesUnmanagedAbortReleaseResetFault) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR

    auto runner_owner = std::make_unique<FatalAwareHeapRunner>(AdmissionMode::FixedGrant, /*managed_workspace=*/false);
    auto &runner = *runner_owner;
    ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 4 * kUnit, 4 * kUnit), 0);
    void *const gen1_base = runner.pooled_heap_base();
    void *const old_gm_sm_raw = runner.gm_sm_raw(0);
    ASSERT_NE(gen1_base, nullptr);
    ASSERT_NE(old_gm_sm_raw, nullptr);
    runner.release_heap_lease(0);

    // Install the throwing runtime-pool hook BEFORE arming `free_hook` so
    // replacing bank 0's region wrapper does not trigger the reset fault early.
    size_t throw_invoked = 0;
    runner.intercept_runtime_pool_alloc(0, [&]() -> void * {
        ++throw_invoked;
        throw std::bad_alloc();
    });

    // Next setup stages a larger `gm_sm` (8 * kUnit), then throws `std::bad_alloc`
    // from `runtime_pool` allocation. While unwinding `ArenaReplacementTransaction`,
    // aborting the staged `gm_sm` backing returns 507899 via `rtFree`. Explicit
    // `&peer_release_outcome` propagation must observe 507899 across the throw
    // (independent of NRVO), poison admission immediately, and abandon provisional
    // heap growth without any follow-up `rtFree`.
    size_t free_calls = 0;
    void *freed_ptr = nullptr;
    control().free_hook = [&](void *ptr) {
        ++free_calls;
        freed_ptr = ptr;
        return kResetFaultRc;
    };
    ASSERT_TRUE(runner.can_accept_run());
    ASSERT_EQ(free_calls, 0u);
    ASSERT_EQ(throw_invoked, 0u);

    EXPECT_THROW(
        (void)runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 8 * kUnit, 8 * kUnit),
        std::bad_alloc
    );
    runner.clear_runtime_pool_hooks();
    control().free_hook = {};

    EXPECT_EQ(throw_invoked, 1u);
    EXPECT_EQ(free_calls, 1u);
    EXPECT_NE(freed_ptr, nullptr);
    EXPECT_NE(freed_ptr, gen1_base);
    EXPECT_NE(freed_ptr, old_gm_sm_raw);
    EXPECT_FALSE(runner.can_accept_run());
    EXPECT_EQ(runner.quarantine_rc, kResetFaultRc);
    finalize_poisoned_runner(runner);
    runner_owner.reset();
    reset_pinned_transport_state();
    EXPECT_EQ(control().bytes, 0u);
}

TEST_F(NativeAdmissionTest, ChainedProvisionalHeapGrowthFailuresRestoreCommittedPredecessor) {
    HeapLeaseRunner runner(AdmissionMode::FixedGrant);
    ASSERT_TRUE(runner.set_workspace_limit(1024 * kUnit));
    {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 4 * kUnit), 0);
        runner.note_run_resources_proven(0);
    }
    void *const gen1_base = runner.pooled_heap_base();
    void *const gen1_raw = runner.heap_raw();
    const size_t charged_after_gen1 = runner.charged();
    ASSERT_NE(gen1_base, nullptr);
    ASSERT_NE(gen1_raw, nullptr);
    runner.release_heap_lease(0);
    runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
    runner.retire(0);

    std::promise<void> a_entered, allow_a_fail, b_entered, allow_b_fail;
    auto a_entered_f = a_entered.get_future();
    auto allow_a_f = allow_a_fail.get_future().share();
    auto b_entered_f = b_entered.get_future();
    auto allow_b_f = allow_b_fail.get_future().share();
    std::atomic<bool> a_sig{false}, b_sig{false};

    runner.intercept_runtime_pool_alloc(1, [&]() -> void * {
        if (!a_sig.exchange(true, std::memory_order_acq_rel)) {
            a_entered.set_value();
            allow_a_f.wait();
        }
        return nullptr;
    });
    runner.intercept_runtime_pool_alloc(2, [&]() -> void * {
        if (!b_sig.exchange(true, std::memory_order_acq_rel)) {
            b_entered.set_value();
            allow_b_f.wait();
        }
        return nullptr;
    });

    auto run_a = runner.begin_workspace(0);
    auto run_b = runner.begin_workspace(1);
    int rc_a = 0;
    int rc_b = 0;
    std::thread ta([&]() {
        DeviceRunnerBase::PrepareWorkspaceScope scope(0, run_a);
        rc_a = runner.setup_static_arena(0, {0, 0, 1}, /*pooled_heap=*/true, 128 * kUnit, 0, 8 * kUnit);
    });
    a_entered_f.wait();
    ASSERT_NE(runner.pooled_heap_base(), gen1_base);

    std::thread tb([&]() {
        DeviceRunnerBase::PrepareWorkspaceScope scope(1, run_b);
        rc_b = runner.setup_static_arena(1, {0, 0, 2}, /*pooled_heap=*/true, 192 * kUnit, 0, 8 * kUnit);
    });
    b_entered_f.wait();
    EXPECT_EQ(runner.heap_capacity(), 192 * kUnit);
    EXPECT_EQ(runner.retired_heaps(), 2u);

    // Chained provisional growths both fail peer staging: A fails first (G2
    // stays provisional/uncommitted), then B fails (G3 walks past dead G2 and
    // restores committed G1 cleanly in both ScratchPool and WorkspaceManager).
    allow_a_fail.set_value();
    ta.join();
    EXPECT_NE(rc_a, 0);
    allow_b_fail.set_value();
    tb.join();
    EXPECT_NE(rc_b, 0);

    runner.clear_runtime_pool_hooks();
    runner.rollback_run_plan(0);
    runner.rollback_run_plan(1);
    runner.note_workspace_run_fact(run_a, Fact::NoDeviceSubmission);
    runner.note_workspace_run_fact(run_b, Fact::NoDeviceSubmission);
    runner.retire(0);
    runner.retire(1);

    EXPECT_EQ(runner.pooled_heap_base(), gen1_base);
    EXPECT_EQ(runner.heap_raw(), gen1_raw);
    EXPECT_EQ(runner.heap_capacity(), 64 * kUnit);
    EXPECT_EQ(runner.retired_heaps(), 0u);
    EXPECT_EQ(runner.charged(), charged_after_gen1);
    EXPECT_EQ(runner.finalize(), 0);
}

TEST_F(NativeAdmissionTest, ProvisionalHeapRollbackResetSurfacesPastResourceWaitAndPeerSupersededFault) {
    constexpr int kResetFaultRc = 507899;
    constexpr size_t kUnit = 4096;

    // 1. Unmanaged peer superseded release failure (-44) while provisional heap
    // growth is uncommitted settles heap rollback and surfaces a reset fault
    // (507899) encountered while rolling back the provisional heap.
    {
        FatalAwareHeapRunner runner(AdmissionMode::FixedGrant, /*managed_workspace=*/false);
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 8 * kUnit), 0);
        void *const gen1_heap = runner.pooled_heap_base();
        void *const old_peer_raw = runner.runtime_pool_region(0)->arena.raw_backing();
        ASSERT_NE(gen1_heap, nullptr);
        ASSERT_NE(old_peer_raw, nullptr);

        bool saw_peer_free = false;
        control().free_hook = [&](void *ptr) {
            if (ptr == old_peer_raw && !saw_peer_free) {
                saw_peer_free = true;
                return -44;
            }
            return saw_peer_free ? kResetFaultRc : 0;
        };
        const int rc = runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 128 * kUnit, 0, 16 * kUnit);
        control().free_hook = {};

        EXPECT_TRUE(saw_peer_free);
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.pooled_heap_base(), gen1_heap);
        finalize_poisoned_runner(runner);
    }

    // 2. Auto-admission growth permission refusal (RESOURCE_WAIT) after
    // provisional heap growth settles heap rollback explicitly and surfaces
    // 507899 rather than returning RESOURCE_WAIT.
    {
        FatalAwareHeapRunner runner(AdmissionMode::Automatic, /*managed_workspace=*/true);
        ASSERT_TRUE(runner.set_workspace_limit(512 * kUnit));
        bool arm_slot1 = false;
        bool failed_rollback = false;
        runner.install_heap_lifecycle_observers(
            [&](void *new_heap) {
                if (!arm_slot1) return;
                arm_slot1 = false;
                // Transfer growth permission to slot 0 after provisional G2 is
                // staged so peer growth permission check returns RESOURCE_WAIT.
                runner.raw_auto_admission().end_plan(1);
                {
                    DeviceRunnerBase::PrepareWorkspaceScope scope0(0, runner.begin_workspace(0));
                    EXPECT_EQ(runner.call_claim_growth_permission(0), 0);
                }
                control().free_hook = [&, new_heap](void *ptr) {
                    if (ptr == new_heap) {
                        failed_rollback = true;
                        return kResetFaultRc;
                    }
                    return 0;
                };
            },
            {}
        );
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(0, runner.begin_workspace(0));
            ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 8 * kUnit), 0);
            runner.note_run_resources_proven(0);
        }
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.retire(0);

        arm_slot1 = true;
        int rc = 0;
        {
            DeviceRunnerBase::PrepareWorkspaceScope scope(1, runner.begin_workspace(1));
            rc = runner.setup_static_arena(1, {0, 0, 0}, /*pooled_heap=*/true, 128 * kUnit, 0, 16 * kUnit);
        }
        control().free_hook = {};
        runner.rollback_run_plan(0);
        runner.note_workspace_run_fact(runner.direct_runs[0], Fact::NoDeviceSubmission);
        runner.note_workspace_run_fact(runner.direct_runs[1], Fact::NoDeviceSubmission);
        runner.retire(0);
        runner.retire(1);

        EXPECT_TRUE(failed_rollback);
        EXPECT_EQ(rc, kResetFaultRc);
        EXPECT_FALSE(runner.can_accept_run());
        finalize_poisoned_runner(runner);
    }

    // 3. acquire_arena_backing() skips rtFree when non-reset failed allocation
    // with non-null storage coincides with concurrent admission poison.
    {
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        size_t dev_free_calls = 0;
        control().free_hook = [&](void *) {
            ++dev_free_calls;
            return 0;
        };
        control().failed_allocation_bytes = 512;
        control().allocation_failure_rc = -44;
        control().allocation_failure_with_storage = true;
        size_t accept_checks = 0;
        runner.can_accept_run_hook = [&]() {
            if (++accept_checks == 2u) runner.poison_with(kResetFaultRc);
        };
        EXPECT_EQ(runner.call_acquire_arena_backing(512), nullptr);
        EXPECT_EQ(accept_checks, 2u);
        EXPECT_EQ(dev_free_calls, 0u);
        EXPECT_FALSE(runner.can_accept_run());
        control().failed_allocation_bytes = 0;
        control().allocation_failure_with_storage = false;
        control().free_hook = {};
        runner.can_accept_run_hook = {};
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }

    // Subcase F: `reclaim_prepared_storage()` and `setup_static_arena()` pass
    // the admission `should_stop` callback to `ScratchPool::reclaim_retired()`,
    // so concurrent poison during Gen 1 release stops before detaching Gen 2
    // or attempting a follow-up allocation.
    for (const bool via_setup_arena : {false, true}) {
        SCOPED_TRACE(testing::Message() << "reclaim_retired_stop_via_setup=" << via_setup_arena);
        auto runner_owner = std::make_unique<RecoveringResetRunner>(/*managed_workspace=*/false);
        auto &runner = *runner_owner;
        // Build two drained retired pooled-heap generations by retaining
        // leases across growths, then dropping both leases before reclaim.
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 32 * kUnit, 0, 0), 0);
        ScratchPool::Lease gen1_lease;
        ASSERT_TRUE(runner.try_retain_current_heap(32 * kUnit, &gen1_lease));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 64 * kUnit, 0, 0), 0);
        ScratchPool::Lease gen2_lease;
        ASSERT_TRUE(runner.try_retain_current_heap(64 * kUnit, &gen2_lease));
        ASSERT_EQ(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 128 * kUnit, 0, 0), 0);
        runner.release_heap_lease(gen1_lease);
        runner.release_heap_lease(gen2_lease);
        ASSERT_EQ(runner.retired_heap_count(), 2u);

        size_t free_calls = 0;
        const size_t allocs_before = control().allocations;
        control().free_hook = [&](void *) {
            ++free_calls;
            runner.poison_with(kResetFaultRc);
            return 0;
        };
        if (via_setup_arena) {
            EXPECT_NE(runner.setup_static_arena(0, {0, 0, 0}, /*pooled_heap=*/true, 256 * kUnit, 0, 0), 0);
            EXPECT_EQ(control().allocations, allocs_before);
        } else {
            (void)runner.call_reclaim_prepared_storage();
        }
        control().free_hook = {};

        EXPECT_EQ(free_calls, 1u);
        EXPECT_EQ(runner.retired_heap_count(), 1u);
        EXPECT_FALSE(runner.can_accept_run());
        EXPECT_EQ(runner.finalize(), 0);
        runner_owner.reset();
        reset_pinned_transport_state();
        EXPECT_EQ(control().bytes, 0u);
    }
}

}  // namespace native_admission_test
