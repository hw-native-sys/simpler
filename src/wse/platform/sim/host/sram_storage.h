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
#include <cstddef>
#include <memory>
#include <mutex>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace wse {
class BatcherStorage;
// Local SRAM belongs to each Core, sync SRAM to the device and global memory to its sharing domain.
class SramStorage {
public:
    struct GlobalMemoryBacking {
        uint32_t domain_id;
        uint64_t file_device;
        uint64_t file_inode;
        bool charge_capacity;
    };
    struct DeviceGroup {
        enum class Role { Attachment, Owner };
        std::string directory;
        std::vector<int32_t> devices;
        int32_t device_id;
        Role role{Role::Attachment};
    };
    SramStorage();
    explicit SramStorage(DeviceGroup group);
    ~SramStorage();
    void bind_group_memory(int32_t device_id);
    std::vector<GlobalMemoryWindow> global_memory_windows() const;
    GlobalMemoryBacking global_memory_backing() const;
    void initialize(uint32_t device_id);
    MemoryWindow window(int32_t core, int32_t device = -1) const;
    SramRegion sync_region() const;
    MemoryWindow kernel_sync_window(int32_t device = -1) const;
    std::vector<KernelSyncWindow> kernel_sync_windows() const;
    uint32_t core_count() const;
    std::optional<DeviceGroup> device_group() const { return group_; }
    std::vector<uint64_t> configuration() const;
    std::vector<uint64_t> info(uint32_t core) const;
    void check_application(uint64_t address, uint64_t bytes, bool write = false) const;
    MemoryWindow import_gm(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes);
    void unmap_gm(uint64_t token);
    MemoryWindow logical_window(int32_t core) const;
    MemoryWindow batcher_logical_window() const;
    MemoryWindow batcher_window() const;
    void prepare_peer_batchers();
    MemoryWindow peer_batcher_window(uint32_t device) const;
    std::vector<SramAllocation> allocations() const;
    std::vector<SramRegion> regions() const;
    void set_runtime_used(const std::vector<uint64_t> &used);
    void reset_runtime_used() noexcept;
    void clear();
    size_t committed_bytes() const;

private:
    struct Unmap {
        size_t bytes;
        void operator()(std::byte *p) const noexcept;
    };
    mutable std::mutex mutex_;
    using Mapping = std::shared_ptr<std::byte>;
    static Mapping map(size_t bytes, int shared_fd = -1);
    static Mapping map_shared(
        size_t bytes, int fd, const std::string &path, uint64_t layout, uint64_t file_bytes, uint64_t file_offset,
        uint64_t session_bytes, uint64_t session_offset, uint64_t backing_slot,
        const std::vector<MemoryWindow> &private_ranges = {}
    );
    struct ImportedGm {
        Mapping mapping;
        GlobalMemoryWindow window;
        uint32_t source_device;
    };
    std::map<uint64_t, ImportedGm> imported_gm_;
    std::optional<DeviceGroup> group_;
    std::optional<GlobalMemoryBacking> global_backing_;
    std::vector<GlobalMemoryWindow> global_windows_;
    size_t home_slot_{0};
    Mapping local_, global_, sync_, domain_sram_, domain_sync_;
    std::unique_ptr<BatcherStorage> batcher_;
    uint64_t gm_logical_base_{0}, sram_logical_base_{0}, batcher_logical_base_{0};
    size_t batcher_mapping_bytes_{0};
    bool has_logical_addressing_locked() const noexcept;
    void initialize_batcher_locked();
    uint32_t device_id_{0};
    uint64_t domain_stride_{0};
    bool active_device_locked(uint32_t device) const;
    MemoryWindow device_window_locked(uint32_t device, uint32_t core) const;
    std::vector<uint64_t> capacities_, reserves_, runtime_used_;
    std::vector<uint64_t> starts_;
    uint64_t total_bytes_{0};
    MemoryWindow local_window_locked(uint32_t core) const;
};
}  // namespace wse
