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

#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "common/host_api.h"
#include "runtime_c_api.h"

// Metadata values are snapshots or owned immutable pinned sources. The slot
// retains asynchronous sources until completion or explicit abandonment.
class RuntimeLaunchMetadata {
public:
    RuntimeLaunchMetadata() = default;
    RuntimeLaunchMetadata(const RuntimeLaunchMetadata &) = delete;
    RuntimeLaunchMetadata &operator=(const RuntimeLaunchMetadata &) = delete;
    RuntimeLaunchMetadata(RuntimeLaunchMetadata &&other) noexcept :
        regions_(std::move(other.regions_)),
        bytes_(std::exchange(other.bytes_, 0)) {
        other.regions_.clear();
    }
    RuntimeLaunchMetadata &operator=(RuntimeLaunchMetadata &&other) noexcept {
        if (this != &other) {
            regions_ = std::move(other.regions_);
            bytes_ = std::exchange(other.bytes_, 0);
            other.regions_.clear();
        }
        return *this;
    }

    int prepare(const HostMetadataRegion *regions, size_t count) {
        if (count != 0 && regions == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto &region = regions[i];
            if (region.device_target == nullptr || region.host_source == nullptr || region.bytes == 0 ||
                region.bytes > std::numeric_limits<size_t>::max() - total)
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            total += region.bytes;
        }
        std::vector<Region> captured;
        captured.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto *source = static_cast<const std::byte *>(regions[i].host_source);
            captured.push_back({regions[i].device_target, {source, source + regions[i].bytes}});
        }
        regions_ = std::move(captured);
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

    int prepare_pinned(void *target, size_t bytes, std::shared_ptr<const void> source) {
        if (!target || !source || !bytes) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        std::vector<Region> captured;
        captured.push_back({target, {}, std::move(source), bytes});
        regions_ = std::move(captured);
        bytes_ = bytes;
        return 0;
    }

    std::vector<std::shared_ptr<const void>> pinned_sources() const {
        std::vector<std::shared_ptr<const void>> sources;
        for (const auto &region : regions_) {
            if (region.pinned) sources.push_back(region.pinned);
        }
        return sources;
    }

    size_t staging_size() const {
        size_t bytes = 0;
        for (const auto &region : regions_)
            bytes += region.bytes.size();
        return bytes;
    }

    template <typename Copy>
    int copy_region(void *target, size_t bytes, Copy &&copy, bool *copied) const {
        *copied = false;
        for (const auto &region : regions_) {
            const size_t length = region.pinned ? region.pinned_bytes : region.bytes.size();
            if (region.target != target || length != bytes) continue;
            const void *source = region.pinned ? region.pinned.get() : region.bytes.data();
            const int rc = copy(target, source, length);
            if (rc == 0) *copied = true;
            return rc;
        }
        return 0;
    }

    void discard_region(void *target, size_t bytes) {
        for (auto it = regions_.begin(); it != regions_.end(); ++it) {
            const size_t length = it->pinned ? it->pinned_bytes : it->bytes.size();
            if (it->target != target || length != bytes) continue;
            bytes_ -= length;
            regions_.erase(it);
            return;
        }
    }

    size_t size() const { return bytes_; }
    void clear() {
        regions_.clear();
        bytes_ = 0;
    }

    template <typename Copy>
    int publish(void *pinned, size_t capacity, Copy &&copy) {
        const size_t staging = staging_size();
        if (staging > capacity || (staging != 0 && pinned == nullptr)) return PTO_RUNTIME_ERR_INVALID_STATE;
        auto captured = std::move(regions_);
        clear();
        auto *source = static_cast<std::byte *>(pinned);
        size_t offset = 0;
        for (const auto &region : captured) {
            if (region.pinned) continue;
            std::memcpy(source + offset, region.bytes.data(), region.bytes.size());
            offset += region.bytes.size();
        }
        offset = 0;
        for (const auto &region : captured) {
            const void *data = region.pinned ? region.pinned.get() : source + offset;
            const size_t length = region.pinned ? region.pinned_bytes : region.bytes.size();
            const int rc = copy(region.target, data, length);
            if (rc != 0) return rc;
            offset += region.bytes.size();
        }
        return 0;
    }

private:
    struct Region {
        void *target;
        std::vector<std::byte> bytes;
        std::shared_ptr<const void> pinned;
        size_t pinned_bytes{0};
    };
    std::vector<Region> regions_;
    size_t bytes_{0};
};
