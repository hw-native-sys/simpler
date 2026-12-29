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

#include "common/hardware_spec.h"
#include "hardware_defaults.h"
#include "host/raii_scope_guard.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace wse {
// Batcher backing is separate from ordinary application GM/SRAM mappings.
// SramStorage provides the logical geometry and serializes these operations.
class BatcherStorage {
public:
    using AliasTracker = void (*)(const std::shared_ptr<std::byte> &, size_t);

    BatcherStorage(size_t mapping_bytes, uint64_t logical_base, AliasTracker track_alias) :
        batcher_mapping_bytes_(mapping_bytes),
        batcher_logical_base_(logical_base),
        track_alias_(track_alias) {}

    void initialize_private() { batcher_ = map_batcher(-1, batcher_mapping_bytes_); }

    void initialize_group(const std::string &directory, const std::vector<int32_t> &devices, uint32_t device_id) {
        const int dir = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (dir < 0) throw std::system_error(errno, std::generic_category(), "open WSE Batcher session directory");
        const auto close_dir = RAIIScopeGuard([dir] {
            close(dir);
        });
        const auto agreement = batcher_agreement(dir, devices, batcher_logical_base_, batcher_mapping_bytes_);
        const int meta = openat(dir, "batcher-space", O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (meta < 0) throw std::system_error(errno, std::generic_category(), "open WSE Batcher session agreement");
        const auto close_meta = RAIIScopeGuard([meta] {
            close(meta);
        });
        if (flock(meta, LOCK_EX))
            throw std::system_error(errno, std::generic_category(), "lock WSE Batcher session agreement");
        struct stat metadata{};
        if (fstat(meta, &metadata) || !S_ISREG(metadata.st_mode))
            throw std::invalid_argument("invalid WSE Batcher session agreement");
        if (!metadata.st_size) {
            if (ftruncate(meta, batcher_metadata_bytes(agreement)) ||
                pwrite(meta, &agreement, sizeof(agreement), 0) != sizeof(agreement))
                throw std::runtime_error("publish WSE Batcher session agreement");
        } else {
            check_batcher_agreement(meta, agreement, metadata);
        }
        const auto slot = batcher_slot(devices, device_id);
        if (read_batcher_backing(meta, slot).mapping_bytes)
            throw std::invalid_argument("duplicate WSE Batcher GM owner");
        const auto path = batcher_file(device_id);
        const int fd = openat(dir, path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create WSE Batcher GM backing");
        const auto close_fd = RAIIScopeGuard([fd] {
            close(fd);
        });
        bool published = false;
        const auto rollback = RAIIScopeGuard([&] {
            if (!published) unlinkat(dir, path.c_str(), 0);
        });
        if (ftruncate(fd, batcher_mapping_bytes_))
            throw std::system_error(errno, std::generic_category(), "size WSE Batcher GM backing");
        struct stat info{};
        if (fstat(fd, &info) || !S_ISREG(info.st_mode) || uint64_t(info.st_size) != batcher_mapping_bytes_)
            throw std::invalid_argument("invalid WSE Batcher GM backing");
        auto mapping = map_batcher(fd, batcher_mapping_bytes_);
        const BatcherBacking entry{device_id, uint64_t(info.st_dev), uint64_t(info.st_ino), batcher_mapping_bytes_};
        if (pwrite(meta, &entry, sizeof(entry), slot) != sizeof(entry))
            throw std::runtime_error("publish WSE Batcher GM owner identity");
        batcher_agreement_identity_ = {metadata.st_dev, metadata.st_ino};
        batcher_ = std::move(mapping);
        published = true;
    }

    void prepare_peers(const std::string &directory, const std::vector<int32_t> &devices, uint32_t device_id) {
        if (devices.size() < 2 || peer_batchers_.size() == devices.size() - 1) return;
        const int dir = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (dir < 0) throw std::system_error(errno, std::generic_category(), "open WSE Batcher peer session directory");
        const auto close_dir = RAIIScopeGuard([dir] {
            close(dir);
        });
        const auto agreement = batcher_agreement(dir, devices, batcher_logical_base_, batcher_mapping_bytes_);
        const int meta = openat(dir, "batcher-space", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (meta < 0) throw std::system_error(errno, std::generic_category(), "open WSE Batcher peer agreement");
        const auto close_meta = RAIIScopeGuard([meta] {
            close(meta);
        });
        if (flock(meta, LOCK_SH))
            throw std::system_error(errno, std::generic_category(), "lock WSE Batcher peer agreement");
        struct stat metadata{};
        if (fstat(meta, &metadata) || uint64_t(metadata.st_dev) != batcher_agreement_identity_.first ||
            uint64_t(metadata.st_ino) != batcher_agreement_identity_.second)
            throw std::invalid_argument("WSE Batcher session agreement was replaced");
        check_batcher_agreement(meta, agreement, metadata);
        std::map<uint32_t, Mapping> peers;
        for (const auto id : devices) {
            const auto device = static_cast<uint32_t>(id);
            if (device == device_id) continue;
            const auto entry = read_batcher_backing(meta, batcher_slot(devices, device));
            if (entry.owner != device || entry.mapping_bytes != batcher_mapping_bytes_)
                throw std::invalid_argument("WSE Batcher peer has not published its backing");
            const int fd = openat(dir, batcher_file(device).c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "open WSE Batcher peer backing");
            const auto close_fd = RAIIScopeGuard([fd] {
                close(fd);
            });
            struct stat info{};
            if (fstat(fd, &info) || !S_ISREG(info.st_mode) || uint64_t(info.st_size) != entry.mapping_bytes ||
                uint64_t(info.st_dev) != entry.file_device || uint64_t(info.st_ino) != entry.file_inode)
                throw std::invalid_argument("WSE Batcher peer backing was replaced or truncated");
            peers.emplace(device, map_batcher(fd, batcher_mapping_bytes_));
        }
        peer_batchers_ = std::move(peers);
    }

    MemoryWindow window() const { return {reinterpret_cast<uint64_t>(batcher_.get()), DEFAULT_BATCHER_GM_BYTES}; }

    MemoryWindow peer_window(uint32_t device) const {
        const auto it = peer_batchers_.find(device);
        if (it == peer_batchers_.end()) throw std::invalid_argument("WSE Batcher peer mapping is not prepared");
        return {reinterpret_cast<uint64_t>(it->second.get()), DEFAULT_BATCHER_GM_BYTES};
    }

private:
    using Mapping = std::shared_ptr<std::byte>;
    static constexpr uint64_t BATCHER_MAGIC = 0x574245474d000001ULL;
    struct BatcherAgreement {
        uint64_t magic, dir_device, dir_inode, geometry, member_count, logical_base, capacity, mapping_bytes;
    };
    struct BatcherBacking {
        uint64_t owner, file_device, file_inode, mapping_bytes;
    };
    static_assert(std::is_standard_layout_v<BatcherAgreement> && std::is_trivially_copyable_v<BatcherAgreement>);
    static_assert(std::is_standard_layout_v<BatcherBacking> && std::is_trivially_copyable_v<BatcherBacking>);
    static_assert(sizeof(BatcherAgreement) == 8 * sizeof(uint64_t) && sizeof(BatcherBacking) == 4 * sizeof(uint64_t));

    static std::string batcher_file(uint32_t device) { return "batcher-" + std::to_string(device); }

    std::shared_ptr<std::byte> map_batcher(int fd, size_t bytes) {
        void *base =
            mmap(nullptr, bytes, PROT_READ | PROT_WRITE, fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE Batcher GM");
        std::shared_ptr<std::byte> mapping(
            static_cast<std::byte *>(base), [process = getpid(), bytes](std::byte *address) {
                if (process == getpid()) munmap(address, bytes);
            }
        );
        track_alias_(mapping, bytes);
        return mapping;
    }

    static BatcherAgreement
    batcher_agreement(int dir, const std::vector<int32_t> &devices, uint64_t logical_base, uint64_t mapping_bytes) {
        struct stat info{};
        if (fstat(dir, &info) || !S_ISDIR(info.st_mode))
            throw std::invalid_argument("invalid WSE Batcher session directory");
        uint64_t geometry = 14695981039346656037ULL;
        const auto include = [&](uint64_t value) {
            geometry = (geometry ^ value) * 1099511628211ULL;
        };
        for (const auto device : devices) {
            if (device < 0 || device > UINT16_MAX)
                throw std::invalid_argument("WSE Batcher member Device does not fit 16 bits");
            include(device);
        }
        // Include the compiled local geometry, including reserved SRAM and sync ranges.
        include(DEFAULT_GLOBAL_MEMORY_BYTES);
        include(DEFAULT_KERNEL_SYNC_BYTES);
        include(DEFAULT_CALENDAR_SYNC_BYTES);
        for (size_t core = 0; core < DEFAULT_CORES; ++core) {
            include(DEFAULT_CAPACITIES[core]);
            include(DEFAULT_RESERVES[core]);
        }
        return {BATCHER_MAGIC,  uint64_t(info.st_dev), uint64_t(info.st_ino),    geometry,
                devices.size(), logical_base,          DEFAULT_BATCHER_GM_BYTES, mapping_bytes};
    }

    static off_t batcher_metadata_bytes(const BatcherAgreement &agreement) {
        if (agreement.member_count >
            (uint64_t(std::numeric_limits<off_t>::max()) - sizeof(agreement)) / sizeof(BatcherBacking))
            throw std::length_error("WSE Batcher agreement extent overflow");
        return sizeof(agreement) + agreement.member_count * sizeof(BatcherBacking);
    }
    static off_t batcher_slot(const std::vector<int32_t> &devices, uint32_t device) {
        if (device > UINT16_MAX) throw std::invalid_argument("invalid WSE Batcher Device");
        const auto it = std::lower_bound(devices.begin(), devices.end(), int32_t(device));
        if (it == devices.end() || *it != int32_t(device))
            throw std::invalid_argument("WSE Batcher Device is outside this session");
        return sizeof(BatcherAgreement) + (it - devices.begin()) * sizeof(BatcherBacking);
    }
    static BatcherBacking read_batcher_backing(int fd, off_t slot) {
        BatcherBacking entry{};
        if (pread(fd, &entry, sizeof(entry), slot) != sizeof(entry))
            throw std::runtime_error("read WSE Batcher backing identity");
        return entry;
    }

    static void check_batcher_agreement(int meta, const BatcherAgreement &expected, const struct stat &info) {
        BatcherAgreement published{};
        if (!S_ISREG(info.st_mode) || info.st_size != batcher_metadata_bytes(expected) ||
            pread(meta, &published, sizeof(published), 0) != sizeof(published) ||
            std::memcmp(&published, &expected, sizeof(expected)) != 0)
            throw std::invalid_argument("incompatible WSE Batcher session agreement");
    }

    size_t batcher_mapping_bytes_;
    uint64_t batcher_logical_base_;
    AliasTracker track_alias_;
    std::pair<uint64_t, uint64_t> batcher_agreement_identity_{};
    Mapping batcher_;
    std::map<uint32_t, Mapping> peer_batchers_;
};
}  // namespace wse
