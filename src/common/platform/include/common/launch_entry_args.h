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
 * Entry arguments for TMR and recorded Graph bytes for HBG.
 * Onboard RTS delivery uses KernelArgs, the runtime descriptor, then the
 * runtime-specific tail. The descriptor owns the counts and section ranges.
 * Simulation can still consume its own resident Runtime/HostSnapshot.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

/** The carrier and format of this run's entry-argument values. */
enum class EntryArgsSource : uint32_t {
    Descriptor = 0,     // resident Runtime entry storage (simulation)
    RuntimeLaunch = 2,  // compact tensor/scalar tail after an RTS-owned Runtime descriptor
};

/**
 * Which carrier delivered this run's recorded Graph section.
 *
 * The section is the whole of the run's Graph bytes — every framed object,
 * as the bind packed them — and a task names its own object by an offset inside
 * it. `LaunchEnvelope` is the onboard carrier: the section is appended to the
 * AICPU launch arguments and RTS copies it, so each launched thread receives its
 * own copy and no address in it may be shared. `HostSnapshot` is simulation's,
 * where there is no launch package: the runner publishes a host snapshot it owns
 * until the run's last consumer ends. The two are alternatives, not fallbacks
 * for one another — a reader accepts exactly the one its platform uses, so a
 * simulated run cannot decode a stale onboard view or the reverse.
 */
enum class GraphSectionSource : uint32_t {
    None = 0,            // this run submitted no Graph task
    LaunchEnvelope = 1,  // recorded Graph appended to the onboard RTS packet
    HostSnapshot = 2,    // a run-owned host snapshot, simulation only
};

/** Fixed cache-line-multiple header span and control-prefix offset. */
inline constexpr size_t LAUNCH_ENVELOPE_HEADER_BYTES = 256;

// The descriptor is at a fixed offset in every RTS-owned runtime packet.
// The runtime-specific bytes follow its cache-line-aligned prefix.
inline constexpr size_t runtime_launch_payload_offset(size_t descriptor_bytes) {
    return (LAUNCH_ENVELOPE_HEADER_BYTES + descriptor_bytes + 63) & ~size_t(63);
}

// Byte ranges in the RTS-owned launch packet. Offsets are relative to KernelArgs.
struct LaunchImageSection {
    uint32_t offset;
    uint32_t bytes;
};
static_assert(sizeof(LaunchImageSection) == 8);

struct alignas(8) RuntimeDescriptorSection {
    uint32_t descriptor_offset;
    uint32_t packet_bytes;
};
static_assert(sizeof(RuntimeDescriptorSection) == 8);

// Prepared by the runtime for a pointer field in mutable device storage.
// image_offset is relative to the first image byte after HbgExecutionImage.
struct HbgImageReference {
    uint64_t device_field_address;
    uint64_t image_offset;
};

// Host-only RTS fixup. Both byte offsets start at the first image byte after HbgExecutionImage.
struct HbgImageRelocation {
    uint32_t addr_offset;
    uint32_t data_offset;
};

// The snapshot and then reference_count HbgImageReference records follow this header.
struct HbgExecutionImage {
    uint64_t working_address;
    uint64_t bytes;
    uint64_t mutable_prefix_bytes;
    uint64_t reference_count;
};
static_assert(std::is_trivially_copyable_v<HbgExecutionImage> && std::is_standard_layout_v<HbgExecutionImage>);
static_assert(sizeof(HbgExecutionImage) == 32 && sizeof(HbgImageReference) == 16);

inline constexpr uint64_t HBG_IMAGE_ALIGNMENT = 64;
// Keep both cache lines of SharedMemoryHeader together under AICPU ownership.
inline constexpr size_t HBG_SNAPSHOT_HEADER_BYTES = 2 * HBG_IMAGE_ALIGNMENT;
// Direct references require cache-line-aligned data. On ARM RTS pools copies up to
// 4 KiB at 8-byte alignment; larger packets use a cache-line-aligned allocation.
inline constexpr uint64_t HBG_DIRECT_IMAGE_MIN_PACKET_BYTES = 4096 + HBG_IMAGE_ALIGNMENT;

// Keep the first image byte cache-line aligned relative to the RTS packet.
inline constexpr uint64_t hbg_execution_image_offset(uint64_t descriptor_end) {
    return ((descriptor_end + sizeof(HbgExecutionImage) + HBG_IMAGE_ALIGNMENT - 1) & ~(HBG_IMAGE_ALIGNMENT - 1)) -
           sizeof(HbgExecutionImage);
}

/**
 * Host snapshot layout for one launch. HBG captures only its descriptor.
 * TMR also captures the arguments for device orchestration (supported=true).
 * Invalid counts are rejected before allocation.
 */
struct LaunchEntryArgsPlan {
    bool supported{false};
    bool counts_valid{true};
    uint32_t tensor_count{0};
    uint32_t scalar_count{0};
    // Offset of the three descriptor control words — tensor count, scalar count,
    // source — which publication patches in place. They sit inside every
    // publication length, including the shortest.
    size_t control_offset{0};
    size_t generation_offset{0};
    // Occupied runtime tensors and scalars follow the descriptor in the Host
    // snapshot. The RTS packet uses smaller boundary tensors and its own offsets.
    size_t descriptor_bytes{0};
    size_t tensor_bytes{0};

    size_t tensor_offset() const { return descriptor_bytes; }
    size_t scalar_offset() const { return descriptor_bytes + tensor_bytes; }
    size_t scalar_bytes() const { return size_t{scalar_count} * sizeof(uint64_t); }
    size_t snapshot_bytes() const { return scalar_offset() + scalar_bytes(); }
};
