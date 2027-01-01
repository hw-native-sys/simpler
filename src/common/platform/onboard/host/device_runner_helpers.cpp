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
 * Onboard host common helpers — `KernelArgsHelper` implementation.
 *
 * Linked into both a2a3 and a5 `libhost_runtime.so`. The arch-specific
 * `KernelArgs` layout is brought in via `common/kernel_args.h` on the
 * include path (each arch CMake adds the right one).
 */

#include "device_runner_helpers.h"

#include <runtime/rt.h>

#include <cstring>
#include <type_traits>

#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "common/launch_entry_args.h"
#include "common/unified_log.h"
#include "host/acl_error_log.h"
#include "host/runtime_image_storage.h"

namespace {

int query_stream_nonblocking(rtStream_t stream, const char *name) {
    if (stream == nullptr) {
        LOG_ERROR("rtStreamQuery (%s) received a null stream", name);
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }

    const rtError_t rc = rtStreamQuery(stream);
    if (rc == RT_ERROR_NONE) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    if (rc == ACL_ERROR_RT_STREAM_NOT_COMPLETE) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;

    LOG_ERROR("rtStreamQuery (%s) failed: %d", name, static_cast<int>(rc));
    ACL_LOG_ERROR_DETAIL(rc);
    return SIMPLER_NATIVE_RUN_POLL_ERROR;
}

int query_stream_error(rtStream_t stream, const char *name) {
    if (stream == nullptr) {
        LOG_ERROR("rtStreamQuery (%s) received a null stream", name);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    const rtError_t rc = rtStreamQuery(stream);
    if (rc == RT_ERROR_NONE || rc == ACL_ERROR_RT_STREAM_NOT_COMPLETE) return 0;

    LOG_ERROR("rtStreamQuery (%s) reports a device error: %d", name, static_cast<int>(rc));
    ACL_LOG_ERROR_DETAIL(rc);
    return static_cast<int>(rc);
}

}  // namespace

int query_stream_pair_nonblocking(rtStream_t aicpu_stream, rtStream_t aicore_stream) {
    // Query both even when the first is pending. Besides making completion a
    // true pair fence, this preserves an error from either device queue.
    const int aicpu_rc = query_stream_nonblocking(aicpu_stream, "AICPU");
    const int aicore_rc = query_stream_nonblocking(aicore_stream, "AICore");
    if (aicpu_rc == SIMPLER_NATIVE_RUN_POLL_ERROR || aicore_rc == SIMPLER_NATIVE_RUN_POLL_ERROR) {
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
    if (aicpu_rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE && aicore_rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }
    return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
}

int query_stream_pair_error(rtStream_t aicpu_stream, rtStream_t aicore_stream) {
    const int aicpu_rc = query_stream_error(aicpu_stream, "AICPU");
    if (aicpu_rc != 0) return aicpu_rc;
    return query_stream_error(aicore_stream, "AICore");
}

int publish_for_launch(KernelArgsHelper &kernel_args, rtStream_t aicpu_stream, LaunchProgressSink &sink) {
    if (kernel_args.runtime_args_published()) return 0;
    const int rc = kernel_args.publish_runtime_args(aicpu_stream, sink);
    if (rc != 0) LOG_ERROR("publish_for_launch: launch metadata publication failed: %d", rc);
    return rc;
}

static int release_upload_source(void *&source, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr) {
    if (!source) return 0;
    if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
    const int rc = rtFreeHost(source);
    if (rc == 0) source = nullptr;
    return rc;
}

static int reserve_upload_source(
    SlotPersistentArgs &slot, size_t upload_bytes, const PinnedHostAllocator &allocate_host, bool optional,
    bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
) {
    if (int rc = release_upload_source(slot.pending_upload_release, should_stop, stop_ctx); rc != 0) return rc;
    if (slot.runtime_upload_bytes >= upload_bytes) return 0;
    // Keep the prerequisites available if optional snapshot growth fails.
    if (!optional) {
        if (int rc = release_upload_source(slot.runtime_upload_source, should_stop, stop_ctx); rc != 0) return rc;
        slot.runtime_upload_bytes = 0;
    }
    if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
    void *source = nullptr;
    const int rc = allocate_host(&source, upload_bytes);
    if (rc != 0 || !source) {
        slot.pending_upload_release = source;
        if (acl_error_requires_device_reset(rc)) return rc;
        if (should_stop != nullptr && should_stop(stop_ctx)) return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
        if (int free_rc = release_upload_source(slot.pending_upload_release, should_stop, stop_ctx); free_rc != 0)
            return free_rc;
        if (optional) return 0;
        return rc != 0 ? rc : PTO_RUNTIME_ERR_INTERNAL;
    }
    slot.pending_upload_release = std::exchange(slot.runtime_upload_source, source);
    slot.runtime_upload_bytes = upload_bytes;
    return release_upload_source(slot.pending_upload_release, should_stop, stop_ctx);
}

int reserve_slot_runtime_args(
    const Runtime &host_runtime, MemoryAllocator &allocator, SlotPersistentArgs &slot, uint64_t metadata_bytes,
    const PinnedHostAllocator &allocate_host, bool (*should_stop)(void *), void *stop_ctx
) {
    if (slot.private_initialization_pending) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (slot.shared_state == nullptr) {
        if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
        int alloc_rc = 0;
        auto *allocated = static_cast<RuntimeSharedState *>(allocator.alloc(sizeof(RuntimeSharedState), &alloc_rc));
        if (acl_error_requires_device_reset(alloc_rc)) return alloc_rc;
        if (alloc_rc != 0) {
            if (allocated != nullptr && (should_stop == nullptr || !should_stop(stop_ctx))) {
                const int free_rc = allocator.free(allocated);
                if (acl_error_requires_device_reset(free_rc)) return free_rc;
            }
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (allocated == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        slot.shared_state = allocated;
        slot.shared_state_generation = next_shared_state_generation();
        slot.workers_initialized = false;
    }
    if (!slot.workers_initialized) {
        if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
        // AICPU owns the teardown gates beyond the host-initialized prefix.
        constexpr size_t bytes = offsetof(RuntimeSharedState, teardown_gates);
        const auto *source = reinterpret_cast<const RuntimeSharedState *>(host_runtime.dev.shared_state_addr);
        const int copy_rc = rtMemcpy(slot.shared_state, bytes, source, bytes, RT_MEMCPY_HOST_TO_DEVICE);
        if (copy_rc != 0) return copy_rc;
        slot.workers_initialized = true;
    }
    return reserve_upload_source(slot, metadata_bytes, allocate_host, /*optional=*/false, should_stop, stop_ctx);
}

int KernelArgsHelper::prepare_runtime_args(
    const Runtime &host_runtime, MemoryAllocator &allocator, SlotPersistentArgs &slot,
    const PinnedHostAllocator &allocate_host, bool (*should_stop)(void *), void *stop_ctx
) {
    if (runtime_args_state_ == RuntimeArgsState::Prepared) return PTO_RUNTIME_ERR_INVALID_STATE;
    // Ahead of the allocation and of the snapshot, so a descriptor carrying
    // counts no consumer may believe fails the run here: nothing is allocated,
    // nothing is copied, and the caller's prepare returns the error rather than
    // publishing lengths the device would trust.
    const LaunchEntryArgsPlan plan = runtime_launch_entry_args_plan(host_runtime);
    if (!plan.counts_valid) {
        LOG_ERROR("prepare_runtime_args: this run's entry-argument counts are outside capacity");
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    release_run_view();
    allocator_ = &allocator;

    const int reserve_rc = reserve_slot_runtime_args(
        host_runtime, allocator, slot, slot.staged_launch_metadata.non_pinned_size(), allocate_host, should_stop,
        stop_ctx
    );
    if (reserve_rc != 0) return reserve_rc;
    runtime_image_.prepare(host_runtime, plan);
    const uint64_t shared_address = reinterpret_cast<uint64_t>(slot.shared_state);
    if (!runtime_image_.patch(
            offsetof(DeviceRuntimeLaunchDesc, shared_state_addr), &shared_address, sizeof(shared_address)
        ))
        return PTO_RUNTIME_ERR_INTERNAL;
    runtime_launch_bytes_ = runtime_device_launch_size(host_runtime);
    args.runtime_descriptor_bytes = static_cast<uint32_t>(runtime_launch_bytes_);
    slot_ = &slot;
    plan_ = plan;
    // Captured with the snapshot: the length this run's descriptor names for its
    // Graph section, which the publication compares against what the bind
    // staged on the slot.
    graph_section_bytes_ = runtime_graph_section_bytes(host_runtime);
    launch_metadata_ = std::move(slot.staged_launch_metadata);
    runtime_args_state_ = RuntimeArgsState::Prepared;
    return 0;
}

int KernelArgsHelper::prepare_entry_args(const simpler::tmr::EntryCallableIdentity &identity) {
    if (runtime_args_state_ != RuntimeArgsState::Prepared || !plan_.supported || slot_ == nullptr)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    // A failed attempt must not authorize publication of a predecessor's tail.
    entry_args_prepared_ = false;
    if (!simpler::tmr::registered_entry_counts_match(identity, plan_.tensor_count, plan_.scalar_count))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    using RuntimeTensor = std::decay_t<decltype(std::declval<const Runtime &>().get_orch_args().tensor(0))>;
    const size_t bytes = simpler::tmr::entry_payload_bytes(plan_.tensor_count, plan_.scalar_count);
    const size_t offset = runtime_launch_payload_offset(runtime_launch_bytes_);
    if (offset > UINT32_MAX || bytes > UINT32_MAX - offset) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (slot_->launch_package.size() < offset + bytes) slot_->launch_package.resize(offset + bytes);
    auto *payload = slot_->launch_package.data() + offset;
    // The slot is unpublished until this entire tail succeeds. Normalize each
    // captured tensor once, without constructing a full-capacity EntryArgsStorage
    // or repeatedly reading the caller's mutable Runtime.
    for (uint32_t i = 0; i < plan_.tensor_count; ++i) {
        RuntimeTensor tensor{};
        ChipTensor normalized{};
        if (!runtime_image_.read(plan_.tensor_offset() + i * sizeof(tensor), &tensor, sizeof(tensor)) ||
            !simpler::tmr::normalize_entry_tensor(tensor.to_boundary(), &normalized))
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        std::memcpy(payload + i * sizeof(normalized), &normalized, sizeof(normalized));
    }
    const size_t scalar_bytes = plan_.scalar_bytes();
    if ((scalar_bytes != 0 &&
         !runtime_image_.read(plan_.scalar_offset(), payload + bytes - scalar_bytes, scalar_bytes)) ||
        !runtime_image_.patch(plan_.generation_offset, &identity.generation, sizeof(identity.generation)))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    entry_args_prepared_ = true;
    return 0;
}

int stage_graph_section(SlotPersistentArgs &slot, const void *bytes, size_t length) {
    if (bytes == nullptr || length == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    // `argsSize` is a uint32 at the launch boundary, so the whole package —
    // header included — has to be representable there. Checked before the
    // addition that would wrap, and no smaller limit is imposed: a graph is not
    // refused for being large, only for being unrepresentable.
    const size_t offset = runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    if (length > UINT32_MAX - offset) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const size_t package_bytes = offset + length;
    if (slot.launch_package.size() < package_bytes) slot.launch_package.resize(package_bytes);
    std::memcpy(slot.launch_package.data() + offset, bytes, length);
    slot.graph_section_bytes = static_cast<uint32_t>(length);
    return 0;
}

void *KernelArgsHelper::launch_payload() {
    if (launch_payload_ == nullptr) return nullptr;
    {
        // The header, as of this submission. Arming runs between publication
        // and here and writes into `args`, so copying it earlier would send the
        // device a run's stale bases. The entry region behind it is not
        // rewritten: it holds the prepare snapshot's values.
        std::memcpy(launch_payload_, &args, sizeof(KernelArgs));
    }
    return launch_payload_;
}

// Only the runtime that owns Graph/Image sections has those fields.
// The descriptor snapshot sent to AICore and AICPU remains identical.
template <typename Desc, typename Slot>
static void
set_hbg_launch_fields(std::byte *descriptor, uint32_t graph_offset, LaunchImageSection image, const Slot &slot) {
    if constexpr (sizeof(Desc) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
        auto *data = descriptor + offsetof(Desc, scheduler_bootstrap);
        decltype(Desc::scheduler_bootstrap) bootstrap;
        std::memcpy(&bootstrap, data, sizeof(bootstrap));
        bootstrap.shared_state_generation = slot.shared_state_generation;
        if (bootstrap.packet_calendar_offset != 0) {
            bootstrap.packet_timeout_ms = slot.scheduler_timeout_ms;
            using Shared = std::remove_pointer_t<decltype(slot.shared_state)>;
            bootstrap.rejected_exit_address =
                reinterpret_cast<uint64_t>(slot.shared_state) + offsetof(Shared, rejected_exit);
        }
        std::memcpy(data, &bootstrap, sizeof(bootstrap));
        std::memcpy(descriptor + offsetof(Desc, graph_section_offset), &graph_offset, sizeof(graph_offset));
        std::memcpy(descriptor + offsetof(Desc, image_section), &image, sizeof(image));
    }
}

static int release_device_snapshot(SlotPersistentArgs &slot, MemoryAllocator &allocator) {
    if (!slot.device_snapshot) return 0;
    const int rc = allocator.free(slot.device_snapshot);
    if (rc != 0) return rc;
    slot.device_snapshot = nullptr;
    slot.snapshot_capacity = 0;
    return 0;
}

int KernelArgsHelper::prepare_device_snapshot(
    const SnapshotUpload &upload, bool (*should_stop)(void *), void *stop_ctx
) {
    if (!runtime_args_prepared() || snapshot_source_ || slot_->private_initialization_pending)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    const size_t bytes = launch_metadata_.snapshot_bytes();
    if (bytes == 0) return 0;
    auto stopped = [&]() {
        return should_stop != nullptr && should_stop(stop_ctx);
    };
    if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;

    auto &slot = *slot_;
    const int reserve_rc =
        reserve_upload_source(slot, bytes, allocate_rt_pinned_host, /*optional=*/true, should_stop, stop_ctx);
    if (reserve_rc != 0 || slot.runtime_upload_bytes < bytes) return reserve_rc;
    if (slot.snapshot_capacity < bytes) {
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int release_rc = release_device_snapshot(slot, *allocator_);
        if (release_rc != 0) return release_rc;
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        int alloc_rc = 0;
        slot.device_snapshot = allocator_->alloc(bytes, &alloc_rc);
        // An error output can still own storage but cannot back a device copy.
        // On a device-reset fault or concurrent poison, stop immediately without
        // follow-up rtFree so the caller poisons admission and retains ownership
        // for fatal teardown.
        if (alloc_rc != 0) {
            if (acl_error_requires_device_reset(alloc_rc)) return alloc_rc;
            if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
            if (slot.device_snapshot != nullptr) {
                const int free_rc = release_device_snapshot(slot, *allocator_);
                if (free_rc != 0) return free_rc;
            }
            return 0;
        }
        if (!slot.device_snapshot) return 0;
        slot.snapshot_capacity = bytes;
    }
    if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto *host = static_cast<std::byte *>(slot.runtime_upload_source);
    size_t written = 0;
    const int pack_rc =
        launch_metadata_.visit_snapshot_regions([&](void *, const void *source, size_t size, size_t offset) {
            std::memset(host + written, 0, offset - written);
            std::memcpy(host + offset, source, size);
            written = offset + size;
            return 0;
        });
    if (pack_rc != 0) return pack_rc;
    if (written < bytes) std::memset(host + written, 0, bytes - written);
    // Draining a failed upload permits storage reuse, never publication of this run.
    runtime_args_state_ = RuntimeArgsState::Empty;
    const int rc = upload(slot.device_snapshot, host, bytes, slot.private_initialization_pending);
    if (rc != 0) return rc;
    if (slot.private_initialization_pending) return PTO_RUNTIME_ERR_INVALID_STATE;
    snapshot_source_ = static_cast<const std::byte *>(slot.device_snapshot);
    runtime_args_state_ = RuntimeArgsState::Prepared;
    return 0;
}

int KernelArgsHelper::publish_runtime_args(rtStream_t stream, LaunchProgressSink &sink) {
    if (runtime_args_state_ != RuntimeArgsState::Prepared || stream == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (slot_ == nullptr || slot_->shared_state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    if (plan_.supported && !entry_args_prepared_) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (slot_->private_initialization_pending) return PTO_RUNTIME_ERR_INVALID_STATE;
    const uint32_t staged_graph_bytes = std::exchange(slot_->graph_section_bytes, 0);
    if (graph_section_bytes_ != 0 && graph_section_bytes_ != staged_graph_bytes) return PTO_RUNTIME_ERR_INTERNAL;
    const auto graph_bytes = graph_section_bytes_;
    auto image = launch_metadata_.execution_image();
    const bool snapshot_body = snapshot_source_ && launch_metadata_.snapshot_includes_image_body();
    if (snapshot_body) image.bytes = image.mutable_prefix_bytes = HBG_SNAPSHOT_HEADER_BYTES;
    if (plan_.supported && (graph_bytes != 0 || image.bytes != 0)) return PTO_RUNTIME_ERR_INTERNAL;

    const size_t descriptor_offset = LAUNCH_ENVELOPE_HEADER_BYTES;
    const size_t payload_offset = runtime_launch_payload_offset(runtime_launch_bytes_);
    const size_t entry_bytes =
        plan_.supported ? simpler::tmr::entry_payload_bytes(plan_.tensor_count, plan_.scalar_count) : 0;
    if (payload_offset > UINT32_MAX || graph_bytes > UINT32_MAX - payload_offset ||
        entry_bytes > UINT32_MAX - payload_offset)
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if ((graph_bytes != 0 || plan_.supported) &&
        slot_->launch_package.size() < payload_offset + graph_bytes + entry_bytes)
        return PTO_RUNTIME_ERR_INTERNAL;
    const uint32_t control[3] = {
        plan_.tensor_count, plan_.scalar_count, static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch)
    };
    if (plan_.supported && !runtime_image_.patch(plan_.control_offset, control, sizeof(control)))
        return PTO_RUNTIME_ERR_INTERNAL;
    runtime_launch_image_.resize(runtime_launch_bytes_);
    if (!runtime_image_.read(0, runtime_launch_image_.data(), runtime_launch_image_.size()))
        return PTO_RUNTIME_ERR_INTERNAL;

    const size_t payload_end = payload_offset + (plan_.supported ? entry_bytes : graph_bytes);
    RuntimeImagePacketLayout layout{};
    if (!RuntimeImagePacketLayout::make(
            runtime_launch_bytes_, plan_.supported ? entry_bytes : graph_bytes, image.bytes, image.reference_count,
            layout
        ))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const size_t package_bytes = layout.packet_bytes;
    const size_t image_offset = layout.image_offset;
    const size_t image_section_bytes = layout.image_section_bytes;
    // RTS patches the submitted packet. The final Graph section determines where its image starts.
    if (image.relocation_count != 0) {
        const auto base = static_cast<uint32_t>(layout.data_offset);
        launch_relocations_.reserve(image.relocation_count);
        for (size_t i = 0; i < image.relocation_count; ++i) {
            const auto &rel = image.relocations[i];
            launch_relocations_.push_back({base + rel.addr_offset, base + rel.data_offset});
        }
    }
    set_hbg_launch_fields<DeviceRuntimeLaunchDesc>(
        runtime_launch_image_.data(), graph_bytes == 0 ? 0 : static_cast<uint32_t>(payload_offset),
        {static_cast<uint32_t>(image_offset), static_cast<uint32_t>(image_section_bytes)}, *slot_
    );

    const auto image_owner = launch_metadata_.execution_image_owner();
    const bool in_place = !snapshot_body && image.bytes != 0 && image_owner &&
                          image_owner->holds_packet(layout, image.host_source, image.bytes);
    std::byte *package = nullptr;
    if (in_place) {
        execution_image_owner_ = image_owner;
        package = image_owner->packet_base;
        if (graph_bytes != 0)
            std::memcpy(package + payload_offset, slot_->launch_package.data() + payload_offset, graph_bytes);
    } else {
        slot_->launch_package.resize(package_bytes);
        package = slot_->launch_package.data();
    }
    std::memset(package + sizeof(KernelArgs), 0, payload_offset - sizeof(KernelArgs));
    std::memcpy(package + descriptor_offset, runtime_launch_image_.data(), runtime_launch_bytes_);
    launch_payload_ = package;
    launch_payload_bytes_ = package_bytes;
    args.runtime_section = {static_cast<uint32_t>(descriptor_offset), static_cast<uint32_t>(package_bytes)};
    if (image.bytes != 0) {
        const HbgExecutionImage binding{
            reinterpret_cast<uint64_t>(image.device_target), image.bytes, image.mutable_prefix_bytes,
            image.reference_count
        };
        auto *section = package + image_offset;
        std::memcpy(section, &binding, sizeof(binding));
        if (!in_place) std::memcpy(section + sizeof(binding), image.host_source, image.bytes);
        if (image.reference_count != 0)
            std::memcpy(
                section + sizeof(binding) + image.bytes, image.image_references,
                image.reference_count * sizeof(HbgImageReference)
            );
        std::memset(package + payload_end, 0, image_offset - payload_end);
        std::memset(section + image_section_bytes, 0, package_bytes - image_offset - image_section_bytes);
        if (!in_place) {
            execution_image_package_ = std::move(slot_->launch_package);
            launch_payload_ = execution_image_package_.data();
        }
    }
    runtime_args_state_ = RuntimeArgsState::Empty;
    int rc = 0;
    if (const auto *source = std::exchange(snapshot_source_, nullptr)) {
        rc = launch_metadata_.visit_snapshot_regions([&](void *target, const void *, size_t length, size_t offset) {
            sink.mark_submitted();
            return rtMemcpyAsync(target, length, source + offset, length, RT_MEMCPY_DEVICE_TO_DEVICE, stream);
        });
        launch_metadata_.clear();
    } else {
        rc = launch_metadata_.publish(
            slot_->runtime_upload_source, slot_->runtime_upload_bytes,
            [stream, &sink](void *target, const void *metadata, size_t length) {
                sink.mark_submitted();
                return rtMemcpyAsync(target, length, metadata, length, RT_MEMCPY_HOST_TO_DEVICE, stream);
            },
            &published_pinned_owners_
        );
    }
    runtime_image_.clear();
    if (rc != 0) {
        launch_relocations_.clear();
        launch_payload_ = nullptr;
        launch_payload_bytes_ = 0;
        return rc;
    }
    runtime_args_state_ = RuntimeArgsState::Published;
    return 0;
}

int release_slot_persistent_args(
    SlotPersistentArgs &slot, MemoryAllocator &allocator, simpler::DeviceReleaseOutcome *outcome_out,
    bool (*should_stop)(void *), void *stop_ctx
) {
    if (slot.private_initialization_pending) {
        if (outcome_out != nullptr) (void)outcome_out->record(PTO_RUNTIME_ERR_INVALID_STATE);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    simpler::DeviceReleaseOutcome local;
    bool cut_off = false;
    auto has_unreleased = [&]() {
        return slot.device_snapshot != nullptr || slot.shared_state != nullptr ||
               slot.pending_upload_release != nullptr || slot.runtime_upload_source != nullptr;
    };
    auto finish = [&]() {
        if (outcome_out != nullptr) (void)outcome_out->merge(local);
        const int rc = local.error_or_reset();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    };
    auto stopped = [&]() {
        return should_stop != nullptr && should_stop(stop_ctx);
    };
    if (stopped()) {
        cut_off = has_unreleased();
        return finish();
    }
    if (!local.record(release_device_snapshot(slot, allocator))) return finish();
    if (slot.shared_state != nullptr) {
        if (stopped()) {
            cut_off = true;
            return finish();
        }
        const int rc = allocator.free(slot.shared_state);
        if (rc == 0) {
            slot.shared_state = nullptr;
            slot.shared_state_generation = 0;
            slot.workers_initialized = false;
        } else if (!local.record(rc)) {
            return finish();
        }
    }
    if (slot.pending_upload_release != nullptr) {
        if (stopped()) {
            cut_off = true;
            return finish();
        }
        if (!local.record(release_upload_source(slot.pending_upload_release))) return finish();
    }
    if (slot.runtime_upload_source != nullptr) {
        if (stopped()) {
            cut_off = true;
            return finish();
        }
        const int source_rc = release_upload_source(slot.runtime_upload_source);
        if (source_rc == 0) slot.runtime_upload_bytes = 0;
        (void)local.record(source_rc);
    }
    if (local.first_error == 0 && !local.has_reset() && !stopped()) slot = SlotPersistentArgs{};
    return finish();
}

// No release calls: the generation has ended or completion is unproven, so a
// queued DMA may still read the pinned source as well as name the device block.
// Freeing that source before a reader stops is a host-memory use-after-free;
// abandonment leaves it allocated for the rest of this process.
void abandon_slot_persistent_args(SlotPersistentArgs &slot) { slot = SlotPersistentArgs{}; }
