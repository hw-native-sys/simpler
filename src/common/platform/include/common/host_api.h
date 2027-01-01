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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <new>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "common/chip_swimlane_extension.h"
#include "common/device_run_result.h"
#include "common/launch_entry_args.h"
#include "platform_comm/urma_run_lease.h"
#include "host/program_input_upload.h"
#include "host/scheduler_notifications.h"

/**
 * The arena bank selected for each pooled device region of one run.
 *
 * Each region is selected from its own declaration: a runtime may share its
 * heap while still delivering a per-run image. A missing kind keeps zero,
 * which is the only bank a context without that region can name.
 */
struct RegionBanks {
    uint32_t heap;
    uint32_t sm;
    uint32_t image;
};

enum class SchedulerStorageKind { Execution, Profiling };
enum class CalendarFeedbackMode { Synchronous, Background, Disabled, Isolated };
enum class CalendarPgoMode : int32_t { Default = 0, GraphOnly = 1, Disabled = 2 };

inline constexpr bool is_valid_calendar_pgo_mode(int32_t mode) noexcept {
    return mode >= static_cast<int32_t>(CalendarPgoMode::Default) &&
           mode <= static_cast<int32_t>(CalendarPgoMode::Disabled);
}

enum class CallableHostStateKind { CalendarCache, GraphConfigStructures };
using HostCallableStateFactory = std::shared_ptr<void> (*)();

// Borrowed source views, valid through stage_launch_metadata; the platform
// captures values and never takes ownership of the source containers.
struct HostMetadataRegion {
    void *device_target;
    const void *host_source;
    size_t bytes;
    // RTS carries the image or its header when a device copy restores the body.
    bool execution_image{false};
    uint64_t mutable_prefix_bytes{UINT64_MAX};
    const HbgImageReference *image_references{nullptr};
    size_t reference_count{0};
    const HbgImageRelocation *relocations{nullptr};
    size_t relocation_count{0};
};

/**
 * Host API function pointers for device memory operations.
 * Allows a runtime to use pluggable device-memory backends.
 *
 * The platform layer owns one immutable function table per backend. A HostApi
 * value binds that table to one runner and one run's slot/bank selection, so
 * callbacks never recover mutable context from process or thread globals.
 */
struct HostApiOps {
    void *(*device_malloc)(void *runner_ctx, size_t size);
    void (*device_free)(void *runner_ctx, void *dev_ptr);
    int (*copy_to_device)(void *runner_ctx, void *dev_ptr, const void *host_ptr, size_t size);
    int (*copy_from_device)(void *runner_ctx, void *host_ptr, const void *dev_ptr, size_t size);
    // Map a device buffer into host address space and return a host-readable VA
    // (nullptr on failure); the paired unregister releases it. The returned VA
    // may differ from dev_ptr, so callers must use it, not dev_ptr, for host
    // access, and pair every register with an unregister before free. Used by a
    // host-side orchestrator (host_build_graph) to read control tensors whose
    // buffer.addr is a device address. a2a3 onboard wraps
    // halHostRegister(DEV_SVM_MAP_HOST); sim is identity; a5 onboard and any
    // backend without a host-map path return nullptr / no-op.
    void *(*register_device_memory_to_host)(void *runner_ctx, void *dev_ptr, size_t bytes);
    void (*unregister_device_memory_from_host)(void *runner_ctx, void *dev_ptr);
    // Host view of a child-memory address, for a host-side orchestrator
    // (host_build_graph) that reads or writes a device-resident tensor's bytes
    // to shape the graph. Unlike the pair above, the runner owns the mapping:
    // it is established over the whole containing allocation on first request
    // and released by the free of that allocation, so a bind neither pays for
    // it again nor has to pair an unregister. Returns a host address carrying
    // dev_ptr's offset, or nullptr when this backend cannot map device memory
    // to the host (a5 onboard) or the mapping was refused for this allocation
    // (see issue #1531) — the caller then serves each access with a copy.
    void *(*acquire_child_memory_host_view)(void *runner_ctx, void *dev_ptr, size_t bytes);
    // Set a device buffer to a byte value (device-side, no PCIe). Used to
    // zero-init pure OUTPUT buffers in lieu of an H2D copy-in.
    int (*device_memset)(void *runner_ctx, void *dev_ptr, int value, size_t size);
    // Inspect this pipeline slot's staging buffer without acquiring it.
    // An empty slot returns {nullptr, 0}. The platform owns the allocation.
    void (*get_retained_temp_buffer)(void *runner_ctx, uint32_t pipeline_slot, void **addr, size_t *size);
    // Grow that slot to at least `bytes` and report the block naming it. The
    // platform owns the sequence because a managed context must not release the
    // previous block while a consumer may still read it. Under allocation
    // pressure the slot can relinquish an idle, undersized block before retrying.
    // `bytes` at or below the retained size is answered from the slot with no
    // allocation. Returns 0 on success.
    int (*acquire_retained_temp)(
        void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
    );
    // Runner-owned recorded Graph storage: one device block per pipeline slot
    // holding every Graph object of a run end to end, plus the host block
    // the caller assembles them in before the single H2D that ships them.
    // `staging_out` receives the host block, `device_out` the device one; the
    // caller owns the layout inside both and the offsets it hands to the device
    // are its own. Grow-only retention: a request that fits the retained
    // capacity reuses it, a larger one replaces it, both are released at Worker
    // finalization. `alignment` must be a power of two and the returned base
    // carries it, so a recorder may build its objects straight into the block at
    // the offsets it claims. Host memory only: a Graph's bytes reach the
    // device inside the run's AICPU launch package, so nothing here allocates,
    // uploads or frees device storage. Growth preserves the bytes already in
    // the block, because the recorders' objects are already in its prefix by
    // the time a bind knows the run's total. Execution storage needs no
    // counterpart here — it is the tail of the outer Graph task's own heap
    // allocation. Returns 0 on success.
    int (*acquire_graph_staging)(
        void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **staging_out
    );
    // Take this run's packed Graph section into whatever carrier this
    // platform delivers it by, and report which one that is. Onboard it is the
    // AICPU launch package RTS copies with the launch, and `base_out` is 0
    // because that section's address is each reading thread's own; in simulation
    // it is a run-owned host snapshot whose address `base_out` returns. No
    // device allocation, upload or free is involved on either, and no runtime
    // keeps a device copy of a Graph. Returns 0 on success; a length the
    // carrier cannot represent is refused here, before any submission.
    int (*publish_graph_section)(
        void *runner_ctx, uint32_t pipeline_slot, const void *bytes, size_t length, uint32_t *source_out,
        uint64_t *base_out
    );
    // The retained host staging block as it stands, without allocating or growing:
    // {nullptr, 0} until a run has acquired one. A bind reads it before
    // orchestration so its recorders can build their Graph objects straight
    // into it — the run's total is not known until every recording has ended, so
    // the capacity on offer is whatever the previous bind left behind.
    void (*get_graph_staging)(void *runner_ctx, uint32_t pipeline_slot, void **addr, size_t *size);
    // The bind builds scheduler state at host_out for publication to device_out.
    // Both bases satisfy alignment and cover bytes. Onboard shares execution
    // scratch across ordered launches and retains profiling storage per run.
    int (*acquire_scheduler_state_storage)(
        void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **device_out, void **host_out,
        SchedulerStorageKind kind
    );
    // Records which device-side scheduler a bind selected, so a caller can
    // observe the choice after the run. The runtime publishes the same value
    // into its own launch descriptor, but that field is cleared when the run
    // releases its bindings; the runner's copy is what outlives the run.
    // Called only where a selection is published, never where one is cleared.
    void (*record_scheduler_runtime_mode)(void *runner_ctx, uint32_t pipeline_slot, uint32_t mode);
    // Runner-owned host mirror of the runtime shared memory, one retained buffer
    // per pipeline slot: the block a host-side orchestrator (host_build_graph)
    // writes its shared-memory image into before the bounded H2D ships the live
    // prefix.
    // Host memory only — nothing device-side is reserved here. `addr_out`
    // receives a pointer aligned to `alignment` (a power of two) with at least
    // `bytes` usable behind it. Grow-only retention: a request that fits the
    // retained buffer reuses it, a larger one replaces it, and the buffer is
    // released at Worker finalization, so a page of it faults once per Worker
    // instead of once per bind. The block is handed over uninitialized and its
    // bytes carry no meaning between binds — the caller re-clears the header and
    // re-writes every segment it ships, so only the pages it touches ever become
    // resident. Returns 0 on success.
    int (*acquire_sm_mirror)(void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out);
    // Retain the host buffer a run assembles its device execution image in, so
    // the bytes outlive the preparation that wrote them: the publication that
    // ships them is a separate step, and a write that is enqueued rather than
    // issued immediately reads this buffer after its caller has returned.
    // Host memory only. Same retention contract as acquire_sm_mirror above —
    // per pipeline slot, grow-only, released at Worker finalization, handed over
    // uninitialized with no meaning carried between binds. `addr_out` receives a
    // pointer aligned to `alignment` (a power of two) with at least `bytes`
    // behind it. Returns 0 on success.
    // A nonzero image_reference_count describes an inline RTS image with patched
    // references. Platforms may reserve the final packet around the returned
    // image for both nonzero and zero image_reference_count (for example, A5
    // 128B-aligned images); callers write only the requested bytes. After
    // stage_launch_metadata succeeds, these bytes are sealed: writers must
    // reacquire staging for another preparation. Simulation and raw-image
    // transports retain plain staging.
    int (*acquire_run_image_staging)(
        void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out,
        size_t image_reference_count
    );
    // Commit the three pooled regions (GM heap, runtime shared memory, and
    // runtime arena) into the bank each one selects, as independent
    // device allocations. `runtime_arena_size == 0` skips the third region.
    // Idempotent when existing committed capacities cover the request.
    // Returns 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT (-1004) on invalid
    // or overflowing pooled-heap size, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT (-1006)
    // when automatic admission must wait on in-flight consumers,
    // SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE (-1007) on workspace quota
    // exhaustion or explicit device OOM (`207001`; legacy negative backend
    // allocation errors remain retryable capacity pressure),
    // PTO_RUNTIME_ERR_INTERNAL (-1000) on device-reset faults, positive
    // non-OOM CANN/ACL errors (e.g., `107000`, which fail immediately without
    // parking or exact-size retry), or degraded-ledger failures, or a non-zero
    // runtime/platform status propagated from pre-staging or commit
    // reclamation failures.
    int (*setup_static_arena)(
        void *runner_ctx, uint32_t pipeline_slot, RegionBanks banks, size_t gm_heap_size, size_t gm_sm_size,
        size_t runtime_arena_size
    );
    // Return the per-Worker pooled pointer for the GM heap / runtime shared
    // memory / runtime arena. setup_static_arena must have already
    // committed the relevant region; the returned pointer is owned by the
    // DeviceRunner (do NOT pass it to device_free). Do not cache a pooled
    // pointer across generations: each pointer stays valid for the active
    // preparation/run lease that acquired it, and superseded generations are
    // reclaimed once their last lease retires (or at `DeviceRunner::finalize()`).
    //
    // The runtime-arena region exists only when setup_static_arena was invoked
    // with runtime_arena_size > 0; otherwise acquire_pooled_runtime_arena
    // returns nullptr.
    void *(*acquire_pooled_gm_heap)(void *runner_ctx, uint32_t pipeline_slot, uint32_t arena_bank);
    void *(*acquire_pooled_gm_sm)(void *runner_ctx, uint32_t arena_bank);
    void *(*acquire_pooled_runtime_arena)(void *runner_ctx, uint32_t arena_bank);
    // Construct the runtime in new device storage before it can be bound to an execution.
    int (*initialize_runtime_arena)(void *runner_ctx, uint32_t arena_bank, const void *args, size_t size);
    // Single-shot upload of the entire ChipCallable buffer. `callable` is a
    // `const ChipCallable *` (declared void* to avoid pulling task_interface
    // headers into this header). DeviceRunner walks child_offsets_ to compute
    // total byte size, allocates device GM once, fixes up each child's
    // resolved_addr_ in an internal host scratch (onboard: device addr; sim:
    // dlopen function pointer), H2D's once, and returns the device-side
    // address of the ChipCallable header. Pool-managed: identical buffer
    // contents (FNV-1a 64-bit) hit the dedup cache; all chip buffers are
    // bulk-freed in DeviceRunner::finalize(). Returns 0 on error or when
    // child_count() == 0. The same call builds the callable's func_id-indexed
    // function tables in the aligned tail of that one allocation, so a bind
    // publishes a reference to them and no run rebuilds them.
    uint64_t (*upload_chip_callable_buffer)(void *runner_ctx, const void *callable);
    // Host phase records. The pool is platform-allocated but written directly by
    // the runtime through the inline path in host/host_phase_records.h, so these
    // two run once per prepare pass rather than once per record. Arming is the
    // union of the two enabling conditions: the runner contributes the
    // chip-swimlane level, `producer_wants_records` carries the producer's own
    // (a runtime knob the platform does not read).
    uint32_t (*get_chip_swimlane_level)(void *runner_ctx);
    int (*get_pmu_enabled)(void *runner_ctx);
    void *(*host_phase_pool_arm)(void *runner_ctx, uint32_t pipeline_slot, int producer_wants_records);
    void (*host_phase_pool_finish)(
        void *runner_ctx, uint32_t pipeline_slot, uint64_t submitted_tasks, uint64_t invocation_id
    );
    // One host-side JSON section this run produced. `recording_key` is the
    // publication's identity: a retaining collector keeps one bucket per open
    // run and the section goes into this run's, because a predecessor publishes
    // after its successor has been admitted and no shared slot belongs to
    // either of them then.
    bool (*publish_chip_swimlane_extension)(
        void *runner_ctx, uint64_t recording_key, ChipSwimlaneExtensionSection section, const char *json_value,
        size_t json_size
    );
    // The run declares its writable device arguments separately from the lane's storage references.
    // Failure to publish a producer must stop the run before orchestration.
    int (*declare_caller_device_writes)(
        void *runner_ctx, uint64_t run_id, const struct CallerBufferSpan *spans, uint32_t count
    );
    // Whether [addr, addr + bytes) has no readable content for this run yet. A host-side
    // orchestrator asks before reading a caller device tensor's bytes while building its graph: a
    // declared producer's output has no defined content until that run finishes, and neither does
    // an allocation a declared producer left without being proven finished. A shared immutable
    // input has no declared producer and stays readable. Zero for a runner with no such
    // allocation, no other declaring run, or no table at all.
    int (*caller_device_span_written_by_other_run)(void *runner_ctx, uint64_t run_id, uint64_t addr, uint64_t bytes);
    // Appending entries preserves existing offsets. All providers and consumers
    // must be built with the same table definition; null fallback applies only
    // to optional callbacks zero-initialized within that definition. An older,
    // shorter binary table cannot safely expose these fields.
    // Host-only runtime scratch, isolated by pipeline slot and released with
    // the slot's retained mirrors. No pointer in this object travels to device.
    std::shared_ptr<void> (*get_orchestration_scratch)(void *runner_ctx, uint32_t pipeline_slot);
    void (*set_orchestration_scratch)(void *runner_ctx, uint32_t pipeline_slot, std::shared_ptr<void> scratch);
    // An unpublished host plan survives native prepare attempts on the same slot.
    // Optional: only automatic onboard admission can park a managed commit.
    std::shared_ptr<void> (*get_prepare_plan)(void *runner_ctx, uint32_t pipeline_slot);
    void (*set_prepare_plan)(void *runner_ctx, uint32_t pipeline_slot, std::shared_ptr<void> plan);
    // Replaces this slot's pending launch metadata with owned immutable values.
    // Ordinary caller buffers are copied. A platform-owned final-packet image
    // acquired above, as well as platform-owned scheduler state host generations
    // acquired via acquire_scheduler_state_storage or
    // acquire_calendar_sample_storage, may instead transfer shared ownership and
    // are then sealed: callers must reacquire storage rather than mutating the
    // previous pointer after staging. An empty batch clears a previous
    // unpublished batch. No device work is submitted here; the onboard launch
    // owns publication and source lifetime.
    int (*stage_launch_metadata)(
        void *runner_ctx, uint32_t pipeline_slot, const HostMetadataRegion *regions, size_t count
    );
    int (*acquire_scheduler_notifications)(
        void *runner_ctx, uint32_t pipeline_slot, SchedulerNotificationPurpose purpose, size_t count,
        SchedulerDoneNotifications *out
    ) = nullptr;
    bool launch_owns_execution_image{false};
    int (*stage_owned_references)(
        void *, uint32_t, const HostMetadataRegion *, size_t, std::vector<HbgImageReference> *
    ) = nullptr;
    std::shared_ptr<void> (*acquire_callable_host_state)(
        void *runner_ctx, int32_t callable_id, CallableHostStateKind kind, HostCallableStateFactory factory
    ) = nullptr;
    // A cold eager sample needs its own device generation through background readback.
    int (*acquire_calendar_sample_storage)(
        void *, uint32_t, size_t, size_t, void **, void **, std::shared_ptr<void> *
    ) = nullptr;
    // Optional exclusive checkout of per-slot pinned storage for synchronous
    // transfers. A5 HBG can coalesce H2D or use direct copies if unavailable.
    // The onboard runner reserves staging for asynchronous D2H separately.
    int (*acquire_host_transfer_staging)(
        void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **host_out
    ) = nullptr;
    void (*release_host_transfer_staging)(void *runner_ctx, uint32_t pipeline_slot) = nullptr;
    int (*reserve_calendar_sample)(void *, uint32_t, size_t, void **, std::shared_ptr<void> *) = nullptr;
    void (*submit_calendar_sample)(void *, std::shared_ptr<void>, std::function<void(const void *)>) = nullptr;
    // Optional extended arena setup passing both exact required GM heap bytes
    // (`gm_heap_size`) and quantized growth target (`gm_heap_alloc_size`).
    int (*setup_static_arena_with_heap_target)(
        void *runner_ctx, uint32_t pipeline_slot, RegionBanks banks, size_t gm_heap_size, size_t gm_heap_alloc_size,
        size_t gm_sm_size, size_t runtime_arena_size
    ) = nullptr;
};

/**
 * One run's binding of the immutable function table to a runner and that run's
 * slot and bank selection. Constructed per run and passed by const
 * pointer into the runtime impls; a callback reaches its runner and resources
 * through the bound members instead of a thread-local.
 */
struct HostApi {
public:
    using AcquireSplitStaging = int (*)(
        void *runner_ctx, uint32_t slot, size_t input_bytes, size_t retained_bytes, void **input, void **retained
    );

    void set_calendar_pgo_mode(CalendarPgoMode mode) { calendar_pgo_mode_ = mode; }
    CalendarPgoMode calendar_pgo_mode() const { return calendar_pgo_mode_; }

    UrmaRunLease urma;

    bool launch_owns_execution_image() const { return ops_->launch_owns_execution_image; }
    CalendarFeedbackMode calendar_feedback_mode() const { return calendar_feedback_mode_; }
    bool can_split_staging() const { return acquire_split_staging_ != nullptr; }

    // This preparation owns the input until the execution proof or cancellation.
    int acquire_split_staging(size_t input_bytes, size_t retained_bytes, void **input, void **retained) const {
        return acquire_split_staging_(runner_ctx_, pipeline_slot_, input_bytes, retained_bytes, input, retained);
    }

    int stage_launch_metadata(const HostMetadataRegion *regions, size_t count) const {
        if (ops_->stage_launch_metadata != nullptr)
            return ops_->stage_launch_metadata(runner_ctx_, pipeline_slot_, regions, count);
        // CPU transports publish during prepare and have no asynchronous reader.
        for (size_t i = 0; i < count; ++i) {
            const auto &region = regions[i];
            const int rc = copy_to_device(region.device_target, region.host_source, region.bytes);
            if (rc != 0) return rc;
        }
        return 0;
    }

    int stage_metadata_with_references(
        const HostMetadataRegion *regions, size_t count, std::vector<HbgImageReference> &owner
    ) const {
        if (!owner.empty() && ops_->stage_owned_references)
            return ops_->stage_owned_references(runner_ctx_, pipeline_slot_, regions, count, &owner);
        return stage_launch_metadata(regions, count);
    }

    struct DiagnosticConfig {
        uint32_t chip_swimlane_level;
        bool pmu_enabled;
    };

    // Native runs supply their own selection before bind. Registration
    // without a run queries the runner.
    HostApi(
        void *runner_ctx, uint32_t pipeline_slot, RegionBanks banks, const HostApiOps *ops,
        std::optional<DiagnosticConfig> diagnostics = std::nullopt, AcquireSplitStaging split_staging = nullptr,
        CalendarFeedbackMode feedback_mode = CalendarFeedbackMode::Synchronous,
        CalendarPgoMode pgo_mode = CalendarPgoMode::Default
    ) noexcept :
        runner_ctx_(runner_ctx),
        pipeline_slot_(pipeline_slot),
        banks_(banks),
        ops_(ops),
        diagnostics_(diagnostics),
        acquire_split_staging_(split_staging),
        calendar_feedback_mode_(feedback_mode),
        calendar_pgo_mode_(pgo_mode) {}

    // All regions share the same bank.
    HostApi(
        void *runner_ctx, uint32_t pipeline_slot, uint32_t arena_bank, const HostApiOps *ops,
        std::optional<DiagnosticConfig> diagnostics = std::nullopt
    ) noexcept :
        HostApi(runner_ctx, pipeline_slot, RegionBanks{arena_bank, arena_bank, arena_bank}, ops, diagnostics) {}

    int acquire_scheduler_notifications(
        SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
    ) const {
        if (out == nullptr) return -1;
        if (ops_->acquire_scheduler_notifications != nullptr)
            return ops_->acquire_scheduler_notifications(runner_ctx_, pipeline_slot_, purpose, count, out);
        // CPU and simulator backends use the canonical GM protocol.
        *out = {std::vector<uint64_t>(count, 0), {}};
        return 0;
    }

    void *device_malloc(size_t size) const { return ops_->device_malloc(runner_ctx_, size); }
    void device_free(void *dev_ptr) const { ops_->device_free(runner_ctx_, dev_ptr); }
    int copy_to_device(void *dev_ptr, const void *host_ptr, size_t size) const {
        return ops_->copy_to_device(runner_ctx_, dev_ptr, host_ptr, size);
    }
    // Indexed by tensor position. Writable destinations stay in the original arguments.
    void set_program_inputs(const void *const *inputs) { program_inputs_ = inputs; }
    bool has_program_input_plan() const { return program_inputs_ != nullptr; }
    const void *program_input(size_t index) const { return program_inputs_ ? program_inputs_[index] : nullptr; }

    using RetainProgramInput = std::shared_ptr<const void> (*)(void *, const void *, size_t);
    void defer_program_inputs(RetainProgramInput retain) { retain_program_input_ = retain; }
    int copy_program_input(void *dst, const void *src, size_t bytes) const {
        if (retain_program_input_) {
            if (auto lease = retain_program_input_(runner_ctx_, src, bytes)) {
                program_uploads_.push_back({dst, std::move(lease), bytes});
                return 0;
            }
        }
        return copy_to_device(dst, src, bytes);
    }
    void swap_program_uploads(std::vector<ProgramInputUpload> &uploads) const { program_uploads_.swap(uploads); }

    int copy_from_device(void *host_ptr, const void *dev_ptr, size_t size) const {
        return ops_->copy_from_device(runner_ctx_, host_ptr, dev_ptr, size);
    }
    void *register_device_memory_to_host(void *dev_ptr, size_t bytes) const {
        return ops_->register_device_memory_to_host(runner_ctx_, dev_ptr, bytes);
    }
    void unregister_device_memory_from_host(void *dev_ptr) const {
        ops_->unregister_device_memory_from_host(runner_ctx_, dev_ptr);
    }
    void *acquire_child_memory_host_view(void *dev_ptr, size_t bytes) const {
        if (ops_->acquire_child_memory_host_view == nullptr) return nullptr;
        return ops_->acquire_child_memory_host_view(runner_ctx_, dev_ptr, bytes);
    }
    int device_memset(void *dev_ptr, int value, size_t size) const {
        return ops_->device_memset(runner_ctx_, dev_ptr, value, size);
    }
    void get_retained_temp_buffer(void **addr, size_t *size) const {
        ops_->get_retained_temp_buffer(runner_ctx_, pipeline_slot_, addr, size);
    }
    int acquire_retained_temp(size_t bytes, void **addr_out, size_t *size_out) const {
        return ops_->acquire_retained_temp(runner_ctx_, pipeline_slot_, bytes, addr_out, size_out);
    }
    int acquire_graph_staging(size_t bytes, size_t alignment, void **staging_out) const {
        if (ops_->acquire_graph_staging == nullptr) return -1;
        return ops_->acquire_graph_staging(runner_ctx_, pipeline_slot_, bytes, alignment, staging_out);
    }

    bool has_host_transfer_staging() const { return ops_->acquire_host_transfer_staging != nullptr; }

    int acquire_host_transfer_staging(size_t bytes, size_t alignment, void **host_out) const {
        if (host_out != nullptr) *host_out = nullptr;
        if (ops_->acquire_host_transfer_staging == nullptr) return -1;
        return ops_->acquire_host_transfer_staging(runner_ctx_, pipeline_slot_, bytes, alignment, host_out);
    }

    void release_host_transfer_staging() const noexcept {
        if (ops_->release_host_transfer_staging != nullptr) {
            ops_->release_host_transfer_staging(runner_ctx_, pipeline_slot_);
        }
    }
    int publish_graph_section(const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out) const {
        if (source_out != nullptr) *source_out = 0;
        if (base_out != nullptr) *base_out = 0;
        if (ops_->publish_graph_section == nullptr) return -1;
        return ops_->publish_graph_section(runner_ctx_, pipeline_slot_, bytes, length, source_out, base_out);
    }
    void get_graph_staging(void **addr, size_t *size) const {
        if (ops_->get_graph_staging == nullptr) {
            if (addr != nullptr) *addr = nullptr;
            if (size != nullptr) *size = 0;
            return;
        }
        ops_->get_graph_staging(runner_ctx_, pipeline_slot_, addr, size);
    }
    int acquire_scheduler_state_storage(
        size_t bytes, size_t alignment, void **device_out, void **host_out,
        SchedulerStorageKind kind = SchedulerStorageKind::Execution
    ) const {
        if (ops_->acquire_scheduler_state_storage == nullptr) {
            if (device_out != nullptr) *device_out = nullptr;
            if (host_out != nullptr) *host_out = nullptr;
            return -1;
        }
        return ops_->acquire_scheduler_state_storage(
            runner_ctx_, pipeline_slot_, bytes, alignment, device_out, host_out, kind
        );
    }
    int acquire_calendar_sample_storage(
        size_t bytes, size_t alignment, void **device, void **host, std::shared_ptr<void> &owner
    ) const {
        if (ops_->acquire_calendar_sample_storage == nullptr) return -1;
        return ops_->acquire_calendar_sample_storage(
            runner_ctx_, pipeline_slot_, bytes, alignment, device, host, &owner
        );
    }
    int reserve_calendar_sample(size_t bytes, void **device, std::shared_ptr<void> &owner) const {
        if (calendar_feedback_mode_ == CalendarFeedbackMode::Disabled || !bytes || !device) return -1;
        if (ops_->reserve_calendar_sample && ops_->submit_calendar_sample)
            return ops_->reserve_calendar_sample(runner_ctx_, pipeline_slot_, bytes, device, &owner);
        if (calendar_feedback_mode_ != CalendarFeedbackMode::Synchronous) return -1;
        // In simulation the host and device address spaces coincide.
        void *block = ::operator new(bytes, std::align_val_t{64}, std::nothrow);
        if (!block) return -1;
        owner.reset(block, [](void *p) {
            ::operator delete(p, std::align_val_t{64});
        });
        *device = std::memset(block, 0, bytes);
        return 0;
    }
    void submit_calendar_sample(std::shared_ptr<void> owner, std::function<void(const void *)> train) const {
        if (ops_->submit_calendar_sample) {
            ops_->submit_calendar_sample(runner_ctx_, std::move(owner), std::move(train));
        } else if (owner && train && calendar_feedback_mode_ == CalendarFeedbackMode::Synchronous) {
            train(owner.get());
        }
    }
    std::shared_ptr<void> get_orchestration_scratch() const {
        return ops_->get_orchestration_scratch == nullptr ?
                   std::shared_ptr<void>{} :
                   ops_->get_orchestration_scratch(runner_ctx_, pipeline_slot_);
    }
    void set_orchestration_scratch(std::shared_ptr<void> scratch) const {
        if (ops_->set_orchestration_scratch != nullptr)
            ops_->set_orchestration_scratch(runner_ctx_, pipeline_slot_, std::move(scratch));
    }
    std::shared_ptr<void> get_prepare_plan() const {
        return ops_->get_prepare_plan == nullptr ? std::shared_ptr<void>{} :
                                                   ops_->get_prepare_plan(runner_ctx_, pipeline_slot_);
    }
    void set_prepare_plan(std::shared_ptr<void> plan) const {
        if (ops_->set_prepare_plan != nullptr) ops_->set_prepare_plan(runner_ctx_, pipeline_slot_, std::move(plan));
    }
    std::shared_ptr<void> acquire_callable_host_state(
        int32_t callable_id, CallableHostStateKind kind, HostCallableStateFactory factory
    ) const {
        if (ops_->acquire_callable_host_state == nullptr) return {};
        return ops_->acquire_callable_host_state(runner_ctx_, callable_id, kind, factory);
    }
    int acquire_sm_mirror(size_t bytes, size_t alignment, void **addr_out) const {
        if (ops_->acquire_sm_mirror == nullptr) {
            if (addr_out != nullptr) *addr_out = nullptr;
            return -1;
        }
        return ops_->acquire_sm_mirror(runner_ctx_, pipeline_slot_, bytes, alignment, addr_out);
    }
    int
    acquire_run_image_staging(size_t bytes, size_t alignment, void **addr_out, size_t image_reference_count = 0) const {
        if (ops_->acquire_run_image_staging == nullptr) {
            if (addr_out != nullptr) *addr_out = nullptr;
            return -1;
        }
        return ops_->acquire_run_image_staging(
            runner_ctx_, pipeline_slot_, bytes, alignment, addr_out, image_reference_count
        );
    }
    int setup_static_arena(
        size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size, size_t gm_heap_alloc_size = 0
    ) const {
        if (ops_->setup_static_arena_with_heap_target != nullptr) {
            return ops_->setup_static_arena_with_heap_target(
                runner_ctx_, pipeline_slot_, banks_, gm_heap_size, gm_heap_alloc_size, gm_sm_size, runtime_arena_size
            );
        }
        return ops_->setup_static_arena(
            runner_ctx_, pipeline_slot_, banks_, gm_heap_size, gm_sm_size, runtime_arena_size
        );
    }
    void *acquire_pooled_gm_heap() const {
        return ops_->acquire_pooled_gm_heap(runner_ctx_, pipeline_slot_, banks_.heap);
    }
    void *acquire_pooled_gm_sm() const { return ops_->acquire_pooled_gm_sm(runner_ctx_, banks_.sm); }
    void *acquire_pooled_runtime_arena() const { return ops_->acquire_pooled_runtime_arena(runner_ctx_, banks_.image); }
    int initialize_runtime_arena(const void *args, size_t size) const {
        return ops_->initialize_runtime_arena(runner_ctx_, banks_.image, args, size);
    }
    uint64_t upload_chip_callable_buffer(const void *callable) const {
        return ops_->upload_chip_callable_buffer(runner_ctx_, callable);
    }
    uint32_t chip_swimlane_level() const {
        if (diagnostics_) return diagnostics_->chip_swimlane_level;
        return ops_->get_chip_swimlane_level != nullptr ? ops_->get_chip_swimlane_level(runner_ctx_) : 0;
    }
    /**
     * Whether this bind's run collects PMU.
     *
     * A runtime that reserves per-run storage for an owner asks this so a run
     * with the owner off does not pay for it. Absent means "assume it does":
     * a platform that cannot answer must not be told an owner is off.
     */
    bool pmu_enabled() const {
        if (diagnostics_) return diagnostics_->pmu_enabled;
        return ops_->get_pmu_enabled == nullptr || ops_->get_pmu_enabled(runner_ctx_) != 0;
    }
    /**
     * Arm this pass's host phase pool.
     *
     * The pool is one per pipeline slot, not one per runner: a host-orchestrating
     * bind is preparation, and a prepared successor prepares while its
     * predecessor is still executing. `pipeline_slot_` is this run's, so the
     * hook needs no argument for it.
     *
     * @param producer_wants_records  the producer's own enabling condition; the
     *                                runner ORs it with the chip-swimlane level
     * @return HostPhaseRecordPool* to record into, or nullptr when this pass
     *         collects no records (typed void* to keep the profiling headers out
     *         of this one)
     */
    void *host_phase_pool_arm(bool producer_wants_records) const noexcept {
        if (ops_->host_phase_pool_arm == nullptr) return nullptr;
        return ops_->host_phase_pool_arm(runner_ctx_, pipeline_slot_, producer_wants_records ? 1 : 0);
    }
    void host_phase_pool_finish(uint64_t submitted_tasks, uint64_t invocation_id) const noexcept {
        if (ops_->host_phase_pool_finish != nullptr) {
            ops_->host_phase_pool_finish(runner_ctx_, pipeline_slot_, submitted_tasks, invocation_id);
        }
    }
    void record_scheduler_runtime_mode(uint32_t mode) const noexcept {
        if (ops_->record_scheduler_runtime_mode != nullptr) {
            ops_->record_scheduler_runtime_mode(runner_ctx_, pipeline_slot_, mode);
        }
    }
    /**
     * Publish one host-side JSON section as this run's.
     *
     * The recording key identifies the owner even when a successor has been
     * admitted before this section is copied.
     */
    bool publish_chip_swimlane_extension(
        ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size, uint64_t recording_key
    ) const noexcept {
        if (recording_key == 0 || ops_->publish_chip_swimlane_extension == nullptr ||
            !chip_swimlane_extension_section_is_valid(section) || json_value == nullptr)
            return false;
        try {
            return ops_->publish_chip_swimlane_extension(runner_ctx_, recording_key, section, json_value, json_size);
        } catch (...) {
            return false;
        }
    }
    /**
     * What this run's device side published for the host to read, or nullptr
     * when it published nothing. `*bytes_out` receives the payload length.
     *
     * Absent is not "succeeded": a producer publishes only what it wants
     * preserved, so a run with nothing to report and a run that never reached
     * its publish point both read as absent. A caller decides that a run failed
     * from the execution error channel and comes here for the detail.
     */
    void set_observed_run_status(int32_t code) noexcept { observed_run_status_ = code; }
    std::optional<int32_t> observed_run_status() const noexcept { return observed_run_status_; }

    // Runtime validation observes a const API. Keep the diagnostic local to
    // this run until the platform copies it out during finalization.
    void record_orch_error(const char (&detail)[96]) const noexcept {
        std::memcpy(orch_error_, detail, sizeof(orch_error_) - 1);
    }
    void copy_orch_error(char *out, size_t capacity) const noexcept {
        if (out != nullptr && capacity >= sizeof(orch_error_)) std::memcpy(out, orch_error_, sizeof(orch_error_));
    }

    // Directly mapped results remain owned by the execution through its last host observation.
    void bind_run_result(const DeviceRunResultRegion &region) noexcept { result_region_ = &region; }

    const void *run_result(size_t *bytes_out) const noexcept {
        const bool published = result_region_ != nullptr && device_run_result_published(*result_region_);
        if (bytes_out != nullptr) *bytes_out = published ? result_region_->payload_bytes : 0;
        return published ? result_region_->payload : nullptr;
    }

    /**
     * Declare which caller device allocations this run produces.
     *
     * The bind uses the directions of this call's device arguments.
     *
     * @return true when the statement stands — including on a platform that publishes no such
     *         entry, where there is nothing to record and no other run can be reading one. False
     *         means the platform has the entry and could not make it, which the caller has to
     *         treat as this run's failure rather than proceeding with an undeclared output.
     */
    [[nodiscard]] bool
    declare_caller_device_writes(const struct CallerBufferSpan *spans, uint32_t count) const noexcept {
        if (ops_->declare_caller_device_writes == nullptr) return true;
        return ops_->declare_caller_device_writes(runner_ctx_, run_identity(), spans, count) == 0;
    }

    /**
     * Whether `[addr, addr + bytes)` has no readable content for this run yet.
     *
     * Asked before reading a caller device tensor's bytes on the host while building this run's
     * graph. True means those bytes have no defined content yet, because a *declared producer* is
     * still live or ended unproven — not merely because another run also names the allocation,
     * which is legal and common for a shared immutable input.
     *
     * False when the platform has no such query, so a backend without it behaves exactly as it
     * did.
     */
    bool caller_device_span_written_by_other_run(uint64_t addr, uint64_t bytes) const noexcept {
        if (ops_->caller_device_span_written_by_other_run == nullptr) return false;
        return ops_->caller_device_span_written_by_other_run(runner_ctx_, run_identity(), addr, bytes) != 0;
    }

private:
    std::optional<int32_t> observed_run_status_;
    mutable char orch_error_[96]{};
    const DeviceRunResultRegion *result_region_{nullptr};
    /**
     * This run's identity for the caller-buffer table: its pipeline slot, offset so it is never
     * zero. The lane ends its declarations and device borrows after physical
     * last use, before that slot can name another execution. A late host-output
     * observer holds separate call-owned staging and never clears this identity.
     */
    uint64_t run_identity() const noexcept { return static_cast<uint64_t>(pipeline_slot_) + 1; }

    void *runner_ctx_{nullptr};
    uint32_t pipeline_slot_{0};
    RegionBanks banks_{};
    const HostApiOps *ops_{nullptr};
    const void *const *program_inputs_{nullptr};
    RetainProgramInput retain_program_input_{nullptr};
    mutable std::vector<ProgramInputUpload> program_uploads_;
    std::optional<DiagnosticConfig> diagnostics_;
    AcquireSplitStaging acquire_split_staging_;
    CalendarFeedbackMode calendar_feedback_mode_;
    CalendarPgoMode calendar_pgo_mode_{CalendarPgoMode::Default};
};
