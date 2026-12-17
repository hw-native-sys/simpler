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

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "common/host_api.h"
#include "host/runtime_image_storage.h"
#include "runtime_c_api.h"

// One invocation's metadata values. Ordinary DMA sources belong to the slot's
// upload buffer and are copied there on publication before any asynchronous
// reader is queued; platform-owned pinned prerequisite generations may instead
// be DMA'd directly without copying and are kept alive via `retained_pinned`.
class RuntimeLaunchMetadata {
public:
    RuntimeLaunchMetadata() = default;
    RuntimeLaunchMetadata(const RuntimeLaunchMetadata &) = delete;
    RuntimeLaunchMetadata &operator=(const RuntimeLaunchMetadata &) = delete;
    RuntimeLaunchMetadata(RuntimeLaunchMetadata &&other) noexcept :
        regions_(std::move(other.regions_)),
        execution_image_(std::move(other.execution_image_)),
        bytes_(std::exchange(other.bytes_, 0)) {
        other.clear();
    }
    RuntimeLaunchMetadata &operator=(RuntimeLaunchMetadata &&other) noexcept {
        if (this != &other) {
            regions_ = std::move(other.regions_);
            execution_image_ = std::move(other.execution_image_);
            bytes_ = std::exchange(other.bytes_, 0);
            other.clear();
        }
        return *this;
    }

    int prepare(
        const HostMetadataRegion *regions, size_t count, bool deliver_execution_image = false,
        std::vector<HbgImageReference> *owner = nullptr, std::shared_ptr<const RuntimeImageStorage> image_owner = {},
        const std::shared_ptr<const AlignedImageStorage> *prerequisite_owners = nullptr,
        size_t prerequisite_owner_count = 0
    ) {
        if (count != 0 && regions == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        size_t total = 0;
        bool image_seen = false;
        for (size_t i = 0; i < count; ++i) {
            const auto &region = regions[i];
            if (region.device_target == nullptr || region.host_source == nullptr || region.bytes == 0)
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            if (deliver_execution_image && region.execution_image) {
                if (image_seen || region.bytes > UINT32_MAX ||
                    (region.mutable_prefix_bytes != UINT64_MAX && region.mutable_prefix_bytes > region.bytes) ||
                    region.reference_count > (UINT32_MAX - region.bytes) / sizeof(HbgImageReference) ||
                    (region.reference_count != 0 && region.image_references == nullptr))
                    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                for (size_t j = 0; j < region.reference_count; ++j) {
                    const auto &ref = region.image_references[j];
                    if (ref.device_field_address == 0 || ref.device_field_address % alignof(uint64_t) != 0 ||
                        ref.image_offset >= region.bytes)
                        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                }
                if (owner && (owner->data() != region.image_references || owner->size() != region.reference_count))
                    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                if (image_owner) {
                    const auto base = reinterpret_cast<uintptr_t>(image_owner->storage.get());
                    const auto source = reinterpret_cast<uintptr_t>(region.host_source);
                    if (base == 0 || source < base || source - base > image_owner->capacity ||
                        region.bytes > image_owner->capacity - (source - base))
                        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                }
                image_seen = true;
                continue;
            }
            if (region.bytes > std::numeric_limits<size_t>::max() - total) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            total += region.bytes;
        }
        if (owner && !image_seen) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        std::vector<Region> captured;
        captured.reserve(count);
        Region image{};
        for (size_t i = 0; i < count; ++i) {
            const auto *source = static_cast<const std::byte *>(regions[i].host_source);
            Region region{regions[i].device_target, {}};
            if (deliver_execution_image && regions[i].execution_image && image_owner) {
                // The slot detaches its staging before a later prepare can write it.
                region.image_owner = image_owner;
                region.image_source = source;
                region.image_bytes = regions[i].bytes;
            } else {
                std::shared_ptr<const AlignedImageStorage> borrowed_owner;
                if (!(deliver_execution_image && regions[i].execution_image) && prerequisite_owners != nullptr) {
                    for (size_t k = 0; k < prerequisite_owner_count; ++k) {
                        if (prerequisite_owners[k] && prerequisite_owners[k]->holds_region(source, regions[i].bytes)) {
                            borrowed_owner = prerequisite_owners[k];
                            break;
                        }
                    }
                }
                if (borrowed_owner) {
                    // The slot detaches its host generation before a later bind can overwrite it.
                    region.storage_owner = std::move(borrowed_owner);
                    region.image_source = source;
                    region.image_bytes = regions[i].bytes;
                } else {
                    region.bytes.assign(source, source + regions[i].bytes);
                }
            }
            if (deliver_execution_image && regions[i].execution_image) {
                region.mutable_prefix_bytes =
                    regions[i].mutable_prefix_bytes == UINT64_MAX ? regions[i].bytes : regions[i].mutable_prefix_bytes;
                if (regions[i].reference_count != 0 && !owner)
                    region.references.assign(
                        regions[i].image_references, regions[i].image_references + regions[i].reference_count
                    );
                image = std::move(region);
            } else captured.push_back(std::move(region));
        }
        if (owner) image.references = std::move(*owner);
        regions_ = std::move(captured);
        execution_image_ = std::move(image);
        bytes_ = total;
        return 0;
    }

    int append(const HostMetadataRegion &region) {
        if (region.device_target == nullptr || region.host_source == nullptr || region.bytes == 0 ||
            region.bytes > std::numeric_limits<size_t>::max() - bytes_)
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        const auto *source = static_cast<const std::byte *>(region.host_source);
        regions_.push_back({region.device_target, {source, source + region.bytes}});
        bytes_ += region.bytes;
        return 0;
    }

    size_t size() const { return bytes_; }
    size_t non_pinned_size() const {
        size_t total = 0;
        for (const auto &region : regions_) {
            if (!region.is_pinned()) total += region.size();
        }
        return total;
    }
    bool has_execution_image() const { return execution_image_.size() != 0; }
    HostMetadataRegion execution_image() const {
        return {
            execution_image_.target,
            execution_image_.data(),
            execution_image_.size(),
            true,
            execution_image_.mutable_prefix_bytes,
            execution_image_.references.data(),
            execution_image_.references.size()
        };
    }
    const std::shared_ptr<const RuntimeImageStorage> &execution_image_owner() const {
        return execution_image_.image_owner;
    }
    // A private HBG snapshot leaves only the control header in the packet.
    // A partial reset, a patched reference or an alias with a prerequisite
    // requires the original image and its AICPU restoration order.
    size_t snapshot_bytes() const {
        const auto &image = execution_image_;
        constexpr size_t header = HBG_SNAPSHOT_HEADER_BYTES;
        const auto base = reinterpret_cast<uintptr_t>(image.target);
        if (image.size() <= header || image.size() % header != 0 || base % header != 0 ||
            image.size() > UINTPTR_MAX - base || image.mutable_prefix_bytes != image.size() ||
            !image.references.empty())
            return 0;
        size_t total = 0;
        for (const auto &region : regions_) {
            const auto dst = reinterpret_cast<uintptr_t>(region.target);
            if (region.size() > UINTPTR_MAX - dst || (dst < base + image.size() && base < dst + region.size()))
                return 0;
            if (region.size() > SIZE_MAX - (header - 1) - total) return 0;
            total += snapshot_stride(region.size());
        }
        const size_t body = image.size() - header;
        return body > SIZE_MAX - total ? 0 : total + body;
    }

    // Packing the immutable source and recording its copies must use identical
    // offsets. The image body is the last write before the launch fork.
    template <typename Visit>
    int visit_snapshot_regions(Visit &&visit) const {
        if (execution_image_.size() <= HBG_SNAPSHOT_HEADER_BYTES) return PTO_RUNTIME_ERR_INVALID_STATE;
        size_t offset = 0;
        for (const auto &region : regions_) {
            const int rc = visit(region.target, region.data(), region.size(), offset);
            if (rc != 0) return rc;
            offset += snapshot_stride(region.size());
        }
        constexpr size_t header = HBG_SNAPSHOT_HEADER_BYTES;
        const auto &image = execution_image_;
        return visit(
            static_cast<std::byte *>(image.target) + header, image.data() + header, image.size() - header, offset
        );
    }

    void clear() {
        regions_.clear();
        execution_image_ = {};
        bytes_ = 0;
    }

    template <typename Copy>
    int publish(
        void *pinned, size_t capacity, Copy &&copy,
        std::vector<std::shared_ptr<const AlignedImageStorage>> *retained_pinned = nullptr
    ) {
        const bool direct_pinned = retained_pinned != nullptr;
        const size_t staging_bytes = direct_pinned ? non_pinned_size() : bytes_;
        if (staging_bytes > capacity || (staging_bytes != 0 && pinned == nullptr)) return PTO_RUNTIME_ERR_INVALID_STATE;
        auto captured = std::move(regions_);
        clear();

        auto *source = static_cast<std::byte *>(pinned);
        size_t offset = 0;
        if (direct_pinned) {
            for (const auto &region : captured) {
                if (!region.is_pinned()) continue;
                bool seen = false;
                for (const auto &existing : *retained_pinned) {
                    if (existing.get() == region.storage_owner.get()) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) retained_pinned->push_back(region.storage_owner);
            }
        }
        for (const auto &region : captured) {
            if (direct_pinned && region.is_pinned()) continue;
            std::memcpy(source + offset, region.data(), region.size());
            offset += region.size();
        }
        offset = 0;
        for (const auto &region : captured) {
            const void *src_ptr = nullptr;
            if (direct_pinned && region.is_pinned()) {
                src_ptr = region.data();
            } else {
                src_ptr = source + offset;
                offset += region.size();
            }
            const int rc = copy(region.target, src_ptr, region.size());
            if (rc != 0) return rc;
        }
        return 0;
    }

private:
    static size_t snapshot_stride(size_t bytes) {
        constexpr size_t align = HBG_SNAPSHOT_HEADER_BYTES;
        return (bytes + align - 1) & ~(align - 1);
    }

    struct Region {
        void *target;
        std::vector<std::byte> bytes;
        uint64_t mutable_prefix_bytes{0};
        std::vector<HbgImageReference> references{};
        std::shared_ptr<const RuntimeImageStorage> image_owner{};
        std::shared_ptr<const AlignedImageStorage> storage_owner{};
        const std::byte *image_source{nullptr};
        size_t image_bytes{0};

        const std::byte *data() const { return (image_owner || storage_owner) ? image_source : bytes.data(); }
        size_t size() const { return (image_owner || storage_owner) ? image_bytes : bytes.size(); }
        bool is_pinned() const { return storage_owner && storage_owner->is_pinned(); }
    };
    std::vector<Region> regions_;
    Region execution_image_{};
    size_t bytes_{0};
};
