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

#include <memory>
#include <stdbool.h>
#include <stdint.h>

#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "host_build_graph/device_runtime.h"
#include "common/core_type.h"
#include "common/launch_entry_args.h"
#include "aicore_teardown.h"
#include "common/host_phase_kind.h"
#include "callable_limits.h"
#include "core_input_cache_proof.h"
#include "task_args.h"
#include "host_build_graph/entry_args.h"  // EntryArgsStorage
#include "utils/tensor_lease.h"
#include "host/scope_stats_capacity.h"

// Only the descriptor at offset zero is copied into device launch storage.
class Runtime {
public:
    // The device-copied half. First member, so the copy starts at offset 0.
    DeviceRuntimeLaunchDesc dev;
    RuntimeSharedState host_shared_state_;

private:
    // Everything the host keeps to itself. Outside `dev`, so it cannot travel:
    // a new host-only field belongs in here, which is what keeps the boundary
    // from drifting.
    struct HostOnlyState {
        // Entry args, adopted on the host. The host orchestrator is the only
        // reader (runtime_maker.cpp builds its ChipTaskArgs from
        // get_orch_args()); unlike tensormap_and_ringbuffer, no AICPU entry
        // touches them, which is why they can stay off the device entirely.
        simpler::hbg::EntryArgsStorage orch_args_storage_;

        // The callable this runtime is stamped with, and the only orchestration
        // metadata it holds: host_build_graph resolves the orchestration .so and
        // its entry symbols on the host, where the platform's
        // `CallableArtifacts` owns them for the callable's lifetime, so neither
        // the SO bytes nor the symbol names have a home in here.
        int32_t active_callable_id_;
        uint64_t callable_content_hash_{0};

        // Host view of the active callable's registration-owned object-address
        // table, borrowed for as long as that callable stays registered, plus
        // the device address of its resolved-entry sibling. Host-only because
        // the first is a host pointer, and because the host lookup must not
        // reach for the device address `dev` carries.
        const uint64_t *callable_table_host_;
        uint64_t callable_entry_table_addr_;

        // Host-side tensor ledger for the run's H2D and D2H transfers.
        // Populated by runtime_maker.cpp from orch_args at bind time, iterated
        // by copy_back_run_outputs_impl and released by
        // release_run_bindings_impl. No fixed cap — grows with the chip-level
        // entry-tensor count, and its std::vector control block holds host heap
        // addresses, which is a second reason this struct cannot travel.
        std::vector<TensorLease> tensor_leases_;

        // The launch shape's AIC/AIV rule, one entry per active worker, sized to
        // this run's worker count. This is host state with host readers only —
        // the DFX swimlane collector, the sim's per-core thread start, and the
        // a5 scheduler-context build all need the rule before any core has
        // reported, and `get_workers()[i].core_type` cannot serve them: it is
        // outside the per-run uploaded prefix and the device overwrites it with
        // each core's own report.
        std::vector<CoreType> core_type_rule_;

        // Sources for one synchronous publication. Graph and execution-image
        // staging belong to the exclusive slot; scheduler staging is owned here.
        // Destinations remain owned by their existing slot/bank or scheduler owner.
        struct MetadataRegion {
            void *device_target;
            const void *source;
            size_t bytes;
            HostPhaseKind phase;
            std::string attributes;
            std::vector<uint8_t> storage;
        };
        struct RunImagePublication {
            void *device_target;
            const void *source;
            uint64_t bytes;
            uint64_t fanin_elems;
            uint64_t tensor_elems;
            uint64_t scalar_elems;
            uint64_t mutable_prefix_bytes{UINT64_MAX};
            std::vector<HbgImageReference> image_references;
            std::vector<MetadataRegion> prerequisites;
            std::vector<std::shared_ptr<const void>> resources;
            std::function<void(const struct HostApi &)> on_execution_complete;
        };
        RunImagePublication pending_publication_;
        std::shared_ptr<const RunImagePublication> prepared_publication_;
        const CoreInputCacheProof *callable_input_cache_proofs_{nullptr};
    };
    HostOnlyState host_;

public:
    static size_t device_image_bytes();
    static size_t device_initialized_prefix_bytes();
    static size_t device_extent_bytes();

    /**
     * One bind's metadata. A nonzero image byte count seals the record after
     * its prerequisites are prepared. Consumption empties it on success or
     * failure; a partial bind is cleared by the bind's failure guard.
     */
    const HostOnlyState::RunImagePublication &pending_publication() const { return host_.pending_publication_; }
    void set_pending_publication(
        void *device_target, const void *source, uint64_t bytes, uint64_t fanin_elems, uint64_t tensor_elems,
        uint64_t scalar_elems
    ) {
        host_.prepared_publication_.reset();
        auto &pending = host_.pending_publication_;
        pending.device_target = device_target;
        pending.source = source;
        pending.bytes = bytes;
        pending.fanin_elems = fanin_elems;
        pending.tensor_elems = tensor_elems;
        pending.scalar_elems = scalar_elems;
    }
    void set_execution_image_binding(uint64_t mutable_prefix_bytes, std::vector<HbgImageReference> references) {
        auto &publication = host_.pending_publication_;
        publication.mutable_prefix_bytes = mutable_prefix_bytes;
        publication.image_references = std::move(references);
    }
    void add_pending_metadata(
        void *target, const void *source, size_t bytes, HostPhaseKind phase, std::string attributes,
        std::vector<uint8_t> storage = {}
    ) {
        host_.pending_publication_.prerequisites.push_back(
            {target, source, bytes, phase, std::move(attributes), std::move(storage)}
        );
    }
    void retain_pending_resource(std::shared_ptr<const void> resource) {
        host_.pending_publication_.resources.push_back(std::move(resource));
    }
    void on_pending_execution_complete(std::function<void(const struct HostApi &)> callback) {
        host_.pending_publication_.on_execution_complete = std::move(callback);
    }
    using RunImagePublication = HostOnlyState::RunImagePublication;
    void restore_pending_publication(RunImagePublication publication) {
        host_.pending_publication_ = std::move(publication);
    }
    auto take_pending_publication() { return std::exchange(host_.pending_publication_, {}); }
    void clear_pending_publication() { host_.pending_publication_ = {}; }

    // Large image bytes remain in their leased backing. Prerequisite values
    // already belong to staged launch metadata; retain no duplicate sources.
    void retain_prepared_publication(RunImagePublication publication) {
        publication.prerequisites.clear();
        std::vector<HbgImageReference>().swap(publication.image_references);
        host_.prepared_publication_ = std::make_shared<const RunImagePublication>(std::move(publication));
    }
    std::shared_ptr<const RunImagePublication> prepared_publication() const { return host_.prepared_publication_; }
    std::vector<std::shared_ptr<const void>> prepared_shared_resources() const {
        if (!host_.prepared_publication_) return {};
        return host_.prepared_publication_->resources;
    }
    void clear_prepared_publication() { host_.prepared_publication_.reset(); }

    /**
     * Constructor - zero-initialize all arrays
     */
    Runtime();
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;
    Runtime(Runtime &&) = delete;
    Runtime &operator=(Runtime &&) = delete;

    simpler::dfx::scope_stats_runs::CapacityMetadata scope_stats_capacity() const { return {false, std::nullopt}; }

    // =========================================================================
    // Accessors for the execution-parameter fields
    //
    // These exist with identical signatures on the tensormap_and_ringbuffer
    // Runtime so the shared platform layer (device_runner*.cpp, kernel.cpp) can
    // compile against either variant. Both runtimes keep the fields in a `dev`
    // sub-struct; the accessors keep that out of the callers.
    // =========================================================================

    int get_worker_count() const { return dev.worker_count; }
    void set_worker_count(int n) { dev.worker_count = n; }
    bool has_recorded_graphs() const { return dev.graph_section_bytes != 0; }
    int get_aicpu_thread_num() const { return dev.aicpu_thread_num; }
    void set_aicpu_thread_num(int n) { dev.aicpu_thread_num = n; }
    Handshake *get_workers() { return reinterpret_cast<RuntimeSharedState *>(dev.shared_state_addr)->workers; }
    const Handshake *get_workers() const {
        return reinterpret_cast<const RuntimeSharedState *>(dev.shared_state_addr)->workers;
    }

    // Publish or clear the mode and its backing allocation together.
    void publish_scheduler_bootstrap(
        uint32_t mode, uint64_t worker_context_base, uint64_t lifecycle_notify_address = 0,
        uint64_t rejected_exit_address = 0
    ) {
        dev.scheduler_bootstrap.runtime_mode = mode;
        dev.scheduler_bootstrap.calendar_worker_limits = 0;
        dev.scheduler_bootstrap.worker_context_base = worker_context_base;
        dev.scheduler_bootstrap.lifecycle_notify_address = lifecycle_notify_address;
        dev.scheduler_bootstrap.rejected_exit_address = rejected_exit_address;
    }
    AicoreTeardownControl *get_teardown_gates() {
        return reinterpret_cast<RuntimeSharedState *>(dev.shared_state_addr)->teardown_gates;
    }
    int32_t get_aicpu_allowed_cpu_count() const { return dev.aicpu_allowed_cpu_count; }
    void set_aicpu_allowed_cpu_count(int32_t n) { dev.aicpu_allowed_cpu_count = n; }
    int32_t get_aicpu_launch_count() const { return dev.aicpu_launch_count; }
    void set_aicpu_launch_count(int32_t n) { dev.aicpu_launch_count = n; }
    int32_t *get_aicpu_allowed_cpus() { return dev.aicpu_allowed_cpus; }
    size_t aicpu_allowed_cpus_capacity() const {
        return sizeof(dev.aicpu_allowed_cpus) / sizeof(dev.aicpu_allowed_cpus[0]);
    }

    /**
     * Name this run's recorded Graph section.
     *
     * Called once per bind, before publication, and with `base` zero for the
     * launch carrier: that section's address is each reading thread's own and is
     * never published anywhere a peer could read it. A run with no Graph task
     * publishes `None` and zero bytes, which is what makes a stale reading
     * refusable rather than plausible.
     */
    void publish_graph_section(GraphSectionSource source, uint64_t base, uint32_t bytes) {
        dev.graph_section_source = static_cast<uint32_t>(source);
        dev.graph_section_base = base;
        dev.graph_section_bytes = bytes;
    }
    GraphSectionSource get_graph_section_source() const {
        return static_cast<GraphSectionSource>(dev.graph_section_source);
    }
    uint64_t get_graph_section_base() const { return dev.graph_section_base; }
    uint32_t get_graph_section_bytes() const { return dev.graph_section_bytes; }

    // =========================================================================
    // Performance Profiling
    // =========================================================================

    // =========================================================================
    // Shared-memory / orchestration argument plumbing
    // =========================================================================

    void *get_gm_sm_ptr() const;
    const simpler::hbg::EntryArgsStorage &get_orch_args() const;
    void set_gm_sm_ptr(void *p);
    void set_orch_args(const ChipStorageTaskArgs &args);

    // Prebuilt-arena fast path (trb only). Set by host's
    // bind_callable_to_runtime_impl; consumed by AICPU at boot to attach a
    // DeviceArena to `prebuilt_arena_base_` and pick up the RuntimeContext at
    // `prebuilt_arena_base_ + prebuilt_runtime_offset_`. Both stay zero on
    // first construction (Runtime() ctor zeros them) so a non-prebuilt boot
    // path can still detect "no prebuilt image set" via nullptr.
    void set_prebuilt_arena(void *arena_base, size_t runtime_off);
    void *get_prebuilt_arena_base() const;
    size_t get_prebuilt_runtime_offset() const;

    // The callable this runtime is stamped with. The platform stores it once the
    // id is known to be registered, and reads it back on the prepare path to
    // resolve that callable again.
    void set_active_callable_id(int32_t callable_id, uint64_t content_hash = 0);
    int32_t get_active_callable_id() const;
    uint64_t callable_content_hash() const { return host_.callable_content_hash_; }

    /**
     * The active callable's CoreCallable object address for `func_id`, read
     * through the host view of the registration-owned table.
     *
     * Returns 0 for a func_id at or past the table's length, and for every
     * func_id while no callable is bound. Reads host memory: the device address
     * the descriptor carries is never dereferenced here.
     */
    uint64_t get_function_bin_addr(int func_id) const;
    const CoreInputCacheProof *get_function_input_cache_proof(int func_id) const;
    friend void bind_registered_input_cache_proofs(Runtime &runtime, const std::vector<CoreInputCacheProof> &proofs);

    /**
     * Bind this run to one registration-owned function-table pair.
     *
     * `host_view` addresses `len` object-address entries the registration owns
     * for as long as the callable stays registered; `object_table_addr` is that
     * same table's device address, and `entry_table_addr` names its
     * resolved-entry sibling — zero on a runtime whose device scheduler reads
     * no such view.
     */
    void
    set_callable_tables(const uint64_t *host_view, uint64_t object_table_addr, uint64_t entry_table_addr, uint32_t len);

    /**
     * Drop the function-table reference.
     *
     * A bind installs the reference, and a bind that fails afterwards must not
     * leave the previous callable's standing: unregistering that callable frees
     * the block these addresses point into, the scheduler dereferences them,
     * and the AICore calls what it finds there.
     */
    void clear_callable_tables();

    /** Device address of the bound resolved-entry table, 0 when none is bound. */
    uint64_t callable_entry_table_addr() const;

    /** Entries in the bound function tables, 0 when none is bound. */
    uint32_t callable_table_len() const;

    // Host-side tensor ledger for the run's H2D and D2H transfers. Populated by
    // runtime_maker.cpp from orch_args at bind time, iterated by
    // copy_back_run_outputs_impl and released by release_run_bindings_impl.
    std::vector<TensorLease> &tensor_leases() { return host_.tensor_leases_; }
    const std::vector<TensorLease> &tensor_leases() const { return host_.tensor_leases_; }

    /**
     * Record this launch shape's AIC/AIV rule: the first `aic_count` of
     * `worker_count` workers are AIC and the rest AIV.
     *
     * Set wherever `worker_count` is, and read by every host consumer of the
     * rule. Callers must not read `get_workers()[i].core_type` for it — that word
     * belongs to the core's own report.
     */
    void set_core_type_rule(int worker_count, int aic_count) {
        host_.core_type_rule_.assign(static_cast<size_t>(worker_count < 0 ? 0 : worker_count), CoreType::AIV);
        for (size_t i = 0; i < host_.core_type_rule_.size() && i < static_cast<size_t>(aic_count < 0 ? 0 : aic_count);
             ++i) {
            host_.core_type_rule_[i] = CoreType::AIC;
        }
    }

    /** This launch shape's rule for worker `i`; AIV for an index it never covered. */
    CoreType core_type_rule(int i) const {
        if (i < 0 || static_cast<size_t>(i) >= host_.core_type_rule_.size()) return CoreType::AIV;
        return host_.core_type_rule_[static_cast<size_t>(i)];
    }

    size_t core_type_rule_count() const { return host_.core_type_rule_.size(); }
};

// `dev` must be the first member so the narrowed H2D copy starts at offset 0,
// and the host-only tail must begin no earlier than the descriptor ends — the
// two together are what keep a field from crossing because of where it was
// declared. Runtime is not standard-layout (std::vector member + mixed access),
// so guard the offsetof against -Winvalid-offsetof; offsetof on such a class is
// conditionally-supported, and both GCC and Clang document that they support it.
// Mirrors the guard tensormap_and_ringbuffer uses for the same assertion.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
inline size_t Runtime::device_image_bytes() {
    // Only the descriptor crosses the launch boundary; host-owned state follows it.
    static_assert(offsetof(Runtime, dev) == 0, "DeviceRuntimeLaunchDesc must be the first member of Runtime");
    static_assert(
        offsetof(Runtime, host_) >= sizeof(DeviceRuntimeLaunchDesc),
        "the host-only tail must start at or after the end of the device image"
    );
    return sizeof(DeviceRuntimeLaunchDesc);
}

inline size_t Runtime::device_initialized_prefix_bytes() { return sizeof(DeviceRuntimeLaunchDesc); }

inline size_t Runtime::device_extent_bytes() { return sizeof(DeviceRuntimeLaunchDesc); }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// Descriptor upload length; TMR bounds entry storage by the current tensor count.
size_t runtime_device_copy_size(const Runtime &rt);

// Fully initialized descriptor bytes. Shared worker state has a separate publication.
size_t runtime_device_initialized_prefix_size(const Runtime &rt);
size_t runtime_device_extent_size(const Runtime &rt);

// Bytes carried in a Kernel invocation launch package.
size_t runtime_device_launch_size(const Runtime &rt);

// HBG keeps orchestration arguments on the host and carries recorded Graphs
// in their own launch section; it has no TMR entry-argument route.
LaunchEntryArgsPlan runtime_launch_entry_args_plan(const Runtime &rt);

// How many bytes of recorded Graph section this run's descriptor names, or 0
// when it names none. Read by the shared host launch path to check the length a
// bind staged against the one the run publishes, so the two cannot disagree; a
// runtime with no Graph concept answers 0.
uint32_t runtime_graph_section_bytes(const Runtime &rt);
