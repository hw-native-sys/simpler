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
/**
 * Onboard host common helpers — shared between a2a3 and a5 onboard host
 * runtime libraries (`libhost_runtime.so`).
 *
 * Migration target for code that's line-identical between arches; arch-specific
 * extensions (e.g. a2a3's `init_ffts_base_addr`) live as free functions in
 * the arch's own `device_runner.h` rather than being declared here.
 *
 * Current contents:
 *   - `KernelArgsHelper`: per-run launch snapshots, packet section offsets and
 *     borrowed views of slot-owned shared device state.
 *
 * Future migrations:
 *   - `DeviceRunnerBase` (lifecycle + registration + profiling init).
 *   - C-API common shims.
 */

#pragma once

#include <atomic>

#include <runtime/rt.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "common/kernel_args.h"  // arch-specific KernelArgs layout
#include "common/launch_entry_args.h"
#include "host/acl_error_names.h"
#include "host/memory_allocator.h"
#include "host/runtime_image_storage.h"
#include "host/runtime_launch_image.h"
#include "host/runtime_launch_metadata.h"
#include "runtime_c_api.h"
#include "native_run_execution.h"
#include "runtime.h"
#include "tensormap_and_ringbuffer/entry_args_codec.h"

struct OnboardRunResult;
using OnboardRunResultHandle = std::shared_ptr<OnboardRunResult>;

/**
 * Query both streams that form one onboard run without waiting.
 *
 * Completion is reported only after rtStreamQuery reports both the AICPU and
 * AICore streams complete. The return value is one of the
 * SIMPLER_NATIVE_RUN_POLL_* constants.
 */
int query_stream_pair_nonblocking(rtStream_t aicpu_stream, rtStream_t aicore_stream);

/**
 * The error either stream of one onboard run is already holding, or 0 for none.
 *
 * Non-blocking, and strictly weaker than a stream synchronize: it reports a
 * stream left in a sticky error state, which is what `rtStreamQuery` answers.
 * It does **not** detect a device exception raised by the work itself —
 * measured on a2a3, an AICPU kernel that returns a fatal status leaves both
 * streams reading drained and error-free here, and only
 * `aclrtSynchronizeStreamWithTimeout` produces the 507018. So this preserves
 * what a non-blocking poll used to report; it is not a substitute for the
 * synchronize on the drain path.
 *
 * Work still queued reads as no error, since a stream holds its error stickily.
 * Returns the AICPU error in preference to the AICore one, matching the order
 * `sync_stream_pair` reports them in.
 */
int query_stream_pair_error(rtStream_t aicpu_stream, rtStream_t aicore_stream);

using PinnedHostAllocator = std::function<int(void **, size_t)>;
inline int allocate_rt_pinned_host(void **ptr, size_t bytes) { return static_cast<int>(rtMallocHost(ptr, bytes, 0)); }

// Persistent backing for a slot: shared worker state, pinned metadata and
// Host launch staging. A retained use keeps its storage generation alive.
struct SlotPersistentArgs {
    // Pinned copy source, immutable while a prepared use retains this storage.
    // Slot reuse replaces the owner before binding if a previous use survives.
    void *runtime_upload_source{nullptr};
    uint64_t runtime_upload_bytes{0};
    // A failed free during pinned growth stays reachable for checked retry.
    void *pending_upload_release{nullptr};
    // Each prepared run keeps its own immutable source for D2D publication.
    void *device_snapshot{nullptr};
    size_t snapshot_capacity{0};

    // Bind hands owned metadata values to prepare; launch consumes them once.
    RuntimeLaunchMetadata staged_launch_metadata;
    RuntimeSharedState *shared_state{nullptr};
    uint64_t shared_state_generation{0};
    int32_t scheduler_timeout_ms{0};
    // Initialization precedes use and never overwrites a live core report.
    bool workers_initialized{false};
    bool private_initialization_pending{false};
    // Host-only staging. RTS copies the valid extent at launch.
    std::vector<std::byte> launch_package;

    // Length of the recorded Graph section this slot's current bind staged
    // into `launch_package`, or 0 when it staged none. Consumed by the
    // publication that stamps it onto the run's `KernelArgs`, which is what
    // keeps a value staged for one run from reaching the next: the bytes stay
    // in the grow-only package, but nothing names them until a bind stages
    // again.
    uint32_t graph_section_bytes{0};
};

inline uint64_t next_shared_state_generation() {
    static std::atomic<uint64_t> next_gen{1};
    return next_gen.fetch_add(1, std::memory_order_relaxed);
}

/**
 * Take one run's packed recorded Graph section into its slot's launch package.
 *
 * Host copy only: the section becomes the tail of the AICPU launch arguments,
 * which RTS copies with the launch, so no device block is allocated, uploaded or
 * freed for it. The length is recorded on the slot and consumed by
 * `KernelArgsHelper::publish_runtime_args`, which stamps the offset and length
 * into the runtime descriptor.
 *
 * Called from the bind, which is why it takes the slot rather than the per-run
 * helper: the package is the slot's, and the bind runs before the run's
 * publication.
 *
 * @return 0 on success; PTO_RUNTIME_ERR_INVALID_ARGUMENT for a null section or
 *         a package length that is not representable at the launch boundary
 */
int stage_graph_section(SlotPersistentArgs &slot, const void *bytes, size_t length);

/**
 * Helper class for managing `KernelArgs` with device memory.
 *
 * Wraps `KernelArgs` (defined per-arch in `common/kernel_args.h`) and provides
 * host-side initialization methods for publishing data to the device. The
 * `KernelArgs` value is per-run: every prepare refills it and copies it over.
 * The device blocks it names are not — they live in the slot's
 * `SlotPersistentArgs`, except the AICore register tables, which are owned per
 * device context by `DeviceRunnerBase`. Both are only rewritten here. Separates
 * device-memory management (host-only) from the structure layout (shared with
 * kernels).
 *
 * The helper provides implicit conversion to `KernelArgs *` for seamless use
 * with runtime APIs.
 *
 * Arch-specific extensions (a2a3-only `init_ffts_base_addr`, etc.) live as
 * free functions in the arch's own `device_runner.h`.
 */
struct KernelArgsHelper {
    KernelArgsHelper() = default;
    KernelArgsHelper(const KernelArgsHelper &) = delete;
    KernelArgsHelper &operator=(const KernelArgsHelper &) = delete;
    KernelArgsHelper(KernelArgsHelper &&other) noexcept :
        args(other.args),
        run_result(std::move(other.run_result)),
        allocator_(std::exchange(other.allocator_, nullptr)),
        runtime_image_(std::move(other.runtime_image_)),
        launch_metadata_(std::move(other.launch_metadata_)),
        snapshot_source_(std::exchange(other.snapshot_source_, nullptr)),
        runtime_args_state_(std::exchange(other.runtime_args_state_, RuntimeArgsState::Empty)),
        slot_(std::exchange(other.slot_, nullptr)),
        plan_(other.plan_),
        entry_args_prepared_(other.entry_args_prepared_),
        graph_section_bytes_(std::exchange(other.graph_section_bytes_, 0)),
        runtime_launch_bytes_(std::exchange(other.runtime_launch_bytes_, 0)),
        runtime_launch_image_(std::move(other.runtime_launch_image_)),
        execution_image_package_(std::move(other.execution_image_package_)),
        execution_image_owner_(std::move(other.execution_image_owner_)),
        launch_relocations_(std::move(other.launch_relocations_)),
        published_pinned_owners_(std::move(other.published_pinned_owners_)),
        launch_payload_(nullptr),
        launch_payload_bytes_(std::exchange(other.launch_payload_bytes_, 0)) {
        launch_payload_ = std::exchange(other.launch_payload_, nullptr);
        other.plan_ = LaunchEntryArgsPlan{};
        other.args = KernelArgs{};
    }
    KernelArgsHelper &operator=(KernelArgsHelper &&) = delete;

    KernelArgs args;
    // Observation can outlive the launch packet and its slot-owned views.
    OnboardRunResultHandle run_result;
    MemoryAllocator *allocator_{nullptr};

    // RTS packets carry the descriptor for both modes. Shared-state backing is retained.
    int prepare_runtime_args(
        const Runtime &host_runtime, MemoryAllocator &allocator, SlotPersistentArgs &slot,
        const PinnedHostAllocator &allocate_host = allocate_rt_pinned_host, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    );

    int prepare_entry_args(const simpler::tmr::EntryCallableIdentity &identity);

    /**
     * Assemble the RTS packet from the prepare snapshot. Normally the packet
     * carries the complete execution image and the stream copies prerequisites
     * from pinned host storage. A staged A5 HBG snapshot copies prerequisites
     * D2D. Only a full reset follows them with a D2D body copy and leaves the
     * header alone in the packet. A referenced image stays in the packet.
     *
     * The submission generation retains the sources through recorded and
     * in-flight uses. The sink records each attempt before the RTS call.
     * An error leaves the run unpublished and forbids retry or kernel submission.
     */
    int publish_runtime_args(rtStream_t stream, LaunchProgressSink &sink);

    // A non-null destination alone may still contain a previous run's bytes.
    // This verdict covers the Runtime descriptor and staged launch metadata,
    // not late DFX publication.
    bool runtime_args_published() const {
        return runtime_args_state_ == RuntimeArgsState::Published && slot_ != nullptr && slot_->shared_state != nullptr;
    }

    // Whether this run holds a snapshot that has yet to be published. A launch
    // entry admits this as well as Published, because publication is what the
    // launch does first; only a kernel submission requires Published.
    bool runtime_args_prepared() const {
        return runtime_args_state_ == RuntimeArgsState::Prepared && slot_ != nullptr && slot_->shared_state != nullptr;
    }

    // What a launch entry admits: a run that has published, or one that still
    // can. Both arches gate on this, so the two cannot disagree about which
    // states reach a launch.
    bool launchable() const { return runtime_args_prepared() || runtime_args_published(); }
    bool uses_rts_runtime_args() const { return args.runtime_descriptor_bytes != 0; }

    /**
     * The AICPU launch payload and its length for this run.
     *
     * The header, control prefix, and runtime arguments. Meaningful only once
     * `publish_runtime_args` has returned success.
     *
     * Call it at the submission, not before: it re-copies the header from
     * `args` as it now stands, so fields armed after publication — the wall
     * buffer, the collector bases, this run's terminal bank — are the ones RTS
     * copies. That is the same point the AICore launch reads `args` from, and
     * it costs no second device copy. The entry region is untouched: those
     * bytes came from the prepare snapshot and stay that run's.
     */
    void *launch_payload();
    size_t launch_payload_bytes() const { return launch_payload_bytes_; }
    const std::vector<rtHostInputInfo_t> &launch_relocations() const { return launch_relocations_; }
    bool has_execution_image() const { return launch_metadata_.has_execution_image(); }
    // A private upload must drain before publication. A failed attempt keeps
    // both buffers protected until drain and invalidates this run's launch.
    using SnapshotUpload = std::function<int(void *, const void *, size_t, bool &)>;
    int prepare_device_snapshot(
        const SnapshotUpload &upload, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    );
    bool read_aicore_descriptor(unsigned char (&out)[RUNTIME_LAUNCH_DESCRIPTOR_BYTES]) const {
        if (runtime_launch_image_.size() == sizeof(out)) {
            std::memcpy(out, runtime_launch_image_.data(), sizeof(out));
            return true;
        }
        return runtime_image_.read(0, out, sizeof(out));
    }
    const void *runtime_launch_data() const { return runtime_launch_image_.data(); }
    size_t runtime_launch_bytes() const { return runtime_launch_image_.size(); }
    RuntimeSharedState *shared_state() const { return slot_ != nullptr ? slot_->shared_state : nullptr; }

    /**
     * Drop this run's view of the slot's device blocks.
     *
     * The blocks themselves stay committed for the next run on this slot; only
     * the per-run `KernelArgs` stops naming them.
     */
    void release_run_view() {
        runtime_image_.clear();
        launch_metadata_.clear();
        snapshot_source_ = nullptr;
        std::vector<std::byte>().swap(execution_image_package_);
        execution_image_owner_.reset();
        launch_relocations_.clear();
        published_pinned_owners_.clear();
        runtime_args_state_ = RuntimeArgsState::Empty;
        args.runtime_args = nullptr;
        args.runtime_descriptor_bytes = 0;
        args.runtime_section = {};
        slot_ = nullptr;
        plan_ = LaunchEntryArgsPlan{};
        entry_args_prepared_ = false;
        runtime_launch_bytes_ = 0;
        runtime_launch_image_.clear();
        launch_payload_ = nullptr;
        launch_payload_bytes_ = 0;
    }

    /**
     * Clear device-pointer bookkeeping without calling the allocator.
     *
     * Used only by fatal teardown after reset/quarantine.
     */
    void abandon_after_device_failure() {
        release_run_view();
        allocator_ = nullptr;
    }

    /**
     * Implicit conversion operators for seamless use with runtime APIs.
     *
     * These allow `KernelArgsHelper` to be used wherever a payload
     * `KernelArgs *` is expected.
     */
    operator KernelArgs *() { return &args; }
    KernelArgs *operator&() { return &args; }

private:
    enum class RuntimeArgsState : uint8_t { Empty, Prepared, Published };

    RuntimeLaunchImage runtime_image_;
    RuntimeLaunchMetadata launch_metadata_;
    const std::byte *snapshot_source_{nullptr};
    RuntimeArgsState runtime_args_state_{RuntimeArgsState::Empty};

    // The slot this run prepared against, which owns both the destination and
    // the host staging a launch package is built in. Held for the whole run
    // because publication happens at launch, by which time the caller's
    // `Runtime` is no longer this run's only reader.
    SlotPersistentArgs *slot_{nullptr};

    // This run's entry-argument routing facts, read while the source was still
    // this run's. The launch side works from this and the snapshot alone.
    LaunchEntryArgsPlan plan_{};
    bool entry_args_prepared_{false};
    // The Graph-section length this run's descriptor names, captured with
    // the snapshot. The publication stamps the section only when the slot's
    // staged length agrees with it, so a length a failed prepare left staged
    // cannot be adopted by the next run on this slot.
    uint32_t graph_section_bytes_{0};
    size_t runtime_launch_bytes_{0};
    std::vector<std::byte> runtime_launch_image_;
    // The combined package is temporary Host storage of the original run.
    // The retained submission slot is also used by models after that run ends.
    std::vector<std::byte> execution_image_package_;
    std::shared_ptr<const RuntimeImageStorage> execution_image_owner_;
    std::vector<rtHostInputInfo_t> launch_relocations_;
    std::vector<std::shared_ptr<const AlignedImageStorage>> published_pinned_owners_;

    void *launch_payload_{nullptr};
    size_t launch_payload_bytes_{0};
};

/**
 * Enqueue this run's descriptor on the actual AICPU stream.
 *
 * The prepare snapshot supplies the bytes and the slot supplies pinned storage
 * that outlives the DMA reader. Success means the descriptor is ordered before
 * the fork event and both kernels; it does not mean the DMA has completed.
 * Any attempted copy marks the transaction sink before entering RTS, so a
 * failure cannot acquire a no-submission receipt.
 * An already-published run is an idempotent no-op.
 */
int publish_for_launch(KernelArgsHelper &kernel_args, rtStream_t aicpu_stream, LaunchProgressSink &sink);

/**
 * Reserve shared worker state and initialize its reports once.
 * Pinned sources cover only external metadata published by DMA.
 * Failed frees retain ownership. Failed allocations preserve committed device
 * storage and leave missing pinned backing retryable.
 */
int reserve_slot_runtime_args(
    const Runtime &host_runtime, MemoryAllocator &allocator, SlotPersistentArgs &slot, uint64_t metadata_bytes,
    const PinnedHostAllocator &allocate_host = allocate_rt_pinned_host, bool (*should_stop)(void *) = nullptr,
    void *stop_ctx = nullptr
);

/**
 * Release a retired slot's device block and pinned source, retaining failed frees.
 *
 * Attempts each remaining block on ordinary failures so one failure cannot
 * strand the rest, keeping any failed address for retry. Stops immediately once
 * a device-reset fault is observed, prioritizes the reset status over earlier
 * ordinary errors in the return value, and reports both via `outcome_out`.
 */
int release_slot_persistent_args(
    SlotPersistentArgs &slot, MemoryAllocator &allocator, simpler::DeviceReleaseOutcome *outcome_out = nullptr,
    bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
);

/**
 * Abandon a slot's device block and pinned DMA source without release calls.
 *
 * Used by fatal teardown when the generation has ended or its completion is
 * unproven; a queued reader can still name the source on an unconfirmed device.
 */
void abandon_slot_persistent_args(SlotPersistentArgs &slot);
