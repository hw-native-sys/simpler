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
#include "sram_storage.h"
#include "batcher_storage.h"
#include "hardware_defaults.h"
#include "wse/global_address.h"
#include "host/raii_scope_guard.h"
#include <fcntl.h>
#include <sys/file.h>
#include <map>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits>
#include <system_error>
#include <algorithm>
#include <stdexcept>

namespace wse {
namespace {
void track_process_alias(const std::shared_ptr<std::byte> &mapping = {}, size_t bytes = 0) {
    static std::mutex mutex;
    static pid_t process = getpid();
    static std::vector<std::pair<std::weak_ptr<std::byte>, size_t>> aliases;
    std::scoped_lock lock(mutex);
    if (process != getpid()) {
        for (const auto &[weak, extent] : aliases)
            if (const auto inherited = weak.lock()) munmap(inherited.get(), extent);
        aliases.clear();
        process = getpid();
    }
    aliases.erase(
        std::remove_if(
            aliases.begin(), aliases.end(),
            [](const auto &entry) {
                return entry.first.expired();
            }
        ),
        aliases.end()
    );
    if (mapping) aliases.emplace_back(mapping, bytes);
}

constexpr uint64_t L2_LOGICAL_EXTENT = L2AddressMask + uint64_t{1};
uint64_t logical_add(uint64_t base, uint64_t bytes) {
    if (base > L2_LOGICAL_EXTENT || bytes > L2_LOGICAL_EXTENT - base)
        throw std::length_error("WSE L2 logical address extent overflow");
    return base + bytes;
}
uint64_t logical_align(uint64_t value, uint64_t alignment) {
    const auto remainder = value % alignment;
    return remainder ? logical_add(value, alignment - remainder) : value;
}

}  // namespace
void SramStorage::Unmap::operator()(std::byte *p) const noexcept { munmap(p, bytes); }

SramStorage::Mapping SramStorage::map(size_t bytes, int shared_fd) {
    if (!bytes) return {};
    void *base = mmap(
        nullptr, bytes, PROT_READ | PROT_WRITE, shared_fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, shared_fd, 0
    );
    if (base == MAP_FAILED) throw std::bad_alloc();
    return {static_cast<std::byte *>(base), Unmap{bytes}};
}

SramStorage::Mapping SramStorage::map_shared(
    size_t bytes, int fd, const std::string &path, uint64_t layout, uint64_t file_bytes, uint64_t file_offset,
    uint64_t session_bytes, uint64_t session_offset, uint64_t backing_slot,
    const std::vector<MemoryWindow> &private_ranges
) {
    struct Address {
        uint64_t base, bytes, layout;
    };
    static_assert(std::is_standard_layout_v<Address> && std::is_trivially_copyable_v<Address>);
    static_assert(sizeof(Address) == 24 && offsetof(Address, layout) == 16);
    struct Space {
        Mapping mapping;
        pid_t pid;
        std::map<std::tuple<uint64_t, uint64_t, uint64_t>, uint64_t> slices;
    };
    static std::mutex registry_mutex;
    static std::map<std::pair<uint64_t, uint64_t>, std::weak_ptr<Space>> registry;
    if (!bytes || session_offset > session_bytes || bytes > session_bytes - session_offset ||
        file_offset > file_bytes || bytes > file_bytes - file_offset)
        throw std::invalid_argument("invalid WSE session mapping extent");
    std::scoped_lock registry_lock(registry_mutex);
    const auto agreement = path.substr(0, path.find_last_of('/')) + "/address-space";
    const int meta = open(agreement.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (meta < 0) throw std::system_error(errno, std::generic_category(), "open WSE session address agreement");
    const auto close_meta = RAIIScopeGuard([meta] {
        close(meta);
    });
    if (flock(meta, LOCK_EX)) throw std::system_error(errno, std::generic_category(), "lock WSE session mapping");
    struct stat backing{}, metadata{};
    if (fstat(fd, &backing) || fstat(meta, &metadata))
        throw std::system_error(errno, std::generic_category(), "stat WSE session mapping");
    if (!S_ISREG(backing.st_mode) || !S_ISREG(metadata.st_mode) ||
        (backing.st_size && uint64_t(backing.st_size) != file_bytes))
        throw std::invalid_argument("incompatible WSE domain backing extent");
    // One file identity for GM, then one SRAM and one sync file per domain.
    // The session lock protects both first publication and subsequent attachment.
    struct BackingId {
        uint64_t device, inode, bytes;
    };
    static_assert(std::is_trivially_copyable_v<BackingId> && sizeof(BackingId) == 24);
    Address address{};
    if (metadata.st_size && ((metadata.st_size < static_cast<off_t>(sizeof(address)) ||
                              (metadata.st_size - sizeof(address)) % sizeof(BackingId)) ||
                             pread(meta, &address, sizeof(address), 0) != sizeof(address) || !address.base ||
                             address.bytes != session_bytes || address.layout != layout))
        throw std::invalid_argument("incompatible WSE session address agreement");
    const off_t slot = sizeof(address) + backing_slot * sizeof(BackingId);
    BackingId previous{};
    if (metadata.st_size > slot && pread(meta, &previous, sizeof(previous), slot) != sizeof(previous))
        throw std::runtime_error("cannot read WSE session backing identity");
    const BackingId current{uint64_t(backing.st_dev), uint64_t(backing.st_ino), file_bytes};
    if (previous.bytes && (previous.device != current.device || previous.inode != current.inode ||
                           previous.bytes != file_bytes || !backing.st_size))
        throw std::invalid_argument("WSE session backing was replaced or truncated");
    if (!backing.st_size && ftruncate(fd, file_bytes))
        throw std::system_error(errno, std::generic_category(), "size WSE session backing");
    auto &entry = registry[{metadata.st_dev, metadata.st_ino}];
    auto space = entry.lock();
    if (space) {
        if (reinterpret_cast<uint64_t>(space->mapping.get()) != address.base)
            throw std::invalid_argument("WSE session mapping identity mismatch");
        if (space->pid != getpid()) {
            if (mmap(space->mapping.get(), session_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) ==
                MAP_FAILED)
                throw std::system_error(errno, std::generic_category(), "reset inherited WSE session reservation");
            space->slices.clear();
            space->pid = getpid();
        }
    } else {
        void *base =
            mmap(reinterpret_cast<void *>(address.base), session_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED)
            throw std::system_error(errno, std::generic_category(), "reserve WSE session address space");
        Mapping reservation(static_cast<std::byte *>(base), Unmap{size_t(session_bytes)});
        if (address.base && reinterpret_cast<uint64_t>(base) != address.base)
            throw std::runtime_error("WSE session virtual address is occupied");
        if (!address.base) {
            address = {reinterpret_cast<uint64_t>(base), session_bytes, layout};
            if (pwrite(meta, &address, sizeof(address), 0) != sizeof(address))
                throw std::system_error(errno, std::generic_category(), "publish WSE session address agreement");
        }
        space = std::make_shared<Space>();
        space->mapping = std::move(reservation);
        space->pid = getpid();
        entry = space;
    }
    if (!previous.bytes) {
        if (pwrite(meta, &current, sizeof(current), slot) != sizeof(current))
            throw std::runtime_error("cannot publish WSE session backing identity");
    }
    const auto key = std::make_tuple(current.device, current.inode, file_offset);
    auto *base = space->mapping.get() + session_offset;
    const auto existing = space->slices.find(key);
    if (existing == space->slices.end()) {
        if (mmap(base, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, file_offset) == MAP_FAILED)
            throw std::system_error(errno, std::generic_category(), "map admitted WSE session slice");
        for (const auto &range : private_ranges) {
            if (range.base > bytes || range.bytes > bytes - range.base ||
                mmap(base + range.base, range.bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) ==
                    MAP_FAILED)
                throw std::runtime_error("cannot protect WSE private runtime range");
        }
        space->slices.emplace(key, session_offset);
    } else if (existing->second != session_offset) throw std::invalid_argument("inconsistent WSE session slice");
    return {space, base};
}

SramStorage::SramStorage() :
    capacities_(DEFAULT_CAPACITIES, DEFAULT_CAPACITIES + DEFAULT_CORES),
    reserves_(DEFAULT_RESERVES, DEFAULT_RESERVES + DEFAULT_CORES),
    runtime_used_(DEFAULT_CORES, 0) {
    if (!DEFAULT_CORES || DEFAULT_CORES > MAX_CORE_COUNT || DEFAULT_PES != PE_PER_CORE)
        throw std::invalid_argument("unsupported WSE Core/PE configuration");
    for (size_t i = 0; i < capacities_.size(); ++i) {
        if (!reserves_[i] || reserves_[i] >= capacities_[i] || capacities_[i] % SRAM_ALIGNMENT ||
            reserves_[i] % SRAM_ALIGNMENT || capacities_[i] > SIZE_MAX - total_bytes_)
            throw std::invalid_argument("invalid WSE SRAM capacity/reserve/alignment");
        starts_.push_back(total_bytes_);
        total_bytes_ += capacities_[i];
    }
    if (total_bytes_ > std::min<uint64_t>(SIZE_MAX, std::numeric_limits<off_t>::max()) / DEVICES_PER_GM_DOMAIN)
        throw std::invalid_argument("WSE domain SRAM extent overflow");
    if (DEFAULT_KERNEL_SYNC_BYTES % alignof(uint64_t) || DEFAULT_CALENDAR_SYNC_BYTES % alignof(uint64_t) ||
        DEFAULT_KERNEL_SYNC_BYTES > SIZE_MAX - total_bytes_ ||
        DEFAULT_CALENDAR_SYNC_BYTES > SIZE_MAX - total_bytes_ - DEFAULT_KERNEL_SYNC_BYTES ||
        DEFAULT_GLOBAL_MEMORY_BYTES > SIZE_MAX - total_bytes_ - DEFAULT_KERNEL_SYNC_BYTES - DEFAULT_CALENDAR_SYNC_BYTES)
        throw std::invalid_argument("invalid WSE chip memory capacities");
    if (DEVICES_PER_GM_DOMAIN == 1) {
        const auto page = sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("cannot determine WSE logical page size");
        gm_logical_base_ = page;
        sram_logical_base_ = logical_add(gm_logical_base_, logical_align(DEFAULT_GLOBAL_MEMORY_BYTES, page));
        const auto sync_base = logical_add(sram_logical_base_, total_bytes_);
        const auto old_end =
            logical_add(logical_add(sync_base, DEFAULT_KERNEL_SYNC_BYTES), DEFAULT_CALENDAR_SYNC_BYTES);
        if (DEFAULT_BATCHER_GM_BYTES) {
            if (DEFAULT_BATCHER_GM_BYTES > SIZE_MAX - total_bytes_ - DEFAULT_KERNEL_SYNC_BYTES -
                                               DEFAULT_CALENDAR_SYNC_BYTES - DEFAULT_GLOBAL_MEMORY_BYTES)
                throw std::length_error("WSE Batcher capacity accounting overflow");
            batcher_logical_base_ = logical_align(old_end, std::max<uint64_t>(page, SRAM_ALIGNMENT));
            logical_add(batcher_logical_base_, DEFAULT_BATCHER_GM_BYTES);
            const auto mapping_bytes = logical_align(DEFAULT_BATCHER_GM_BYTES, page);
            if (mapping_bytes > SIZE_MAX || mapping_bytes > uint64_t(std::numeric_limits<off_t>::max()))
                throw std::length_error("WSE Batcher backing extent overflow");
            batcher_mapping_bytes_ = mapping_bytes;
        }
    }
}
SramStorage::GlobalMemoryBacking SramStorage::global_memory_backing() const {
    std::scoped_lock lock(mutex_);
    if (!global_backing_) throw std::logic_error("WSE global memory is not initialized");
    return *global_backing_;
}

std::vector<GlobalMemoryWindow> SramStorage::global_memory_windows() const {
    std::scoped_lock lock(mutex_);
    if (!local_) return {};
    auto windows = global_windows_;
    for (const auto &[token, imported] : imported_gm_)
        windows.push_back(imported.window);
    return windows;
}

SramStorage::SramStorage(DeviceGroup group) :
    SramStorage() {
    group_ = std::move(group);
}

SramStorage::~SramStorage() = default;

void SramStorage::bind_group_memory(int32_t device_id) {
    std::scoped_lock lock(mutex_);
    if (!group_) return;
    const auto &group = *group_;
    if (device_id < 0 || group.device_id < 0 || device_id != group.device_id)
        throw std::invalid_argument(
            "WSE group expects device " + std::to_string(group.device_id) + ", got " + std::to_string(device_id)
        );
    if (global_backing_) return;
    const uint32_t domain_id = device_id / DEVICES_PER_GM_DOMAIN;
    const auto label = "WSE device " + std::to_string(device_id) + ", GM domain " + std::to_string(domain_id);
    if (group.directory.empty()) throw std::invalid_argument(label + ": missing worker group directory");
    auto &devices = group_->devices;
    std::sort(devices.begin(), devices.end());
    if (devices.empty() || devices.front() < 0 || std::adjacent_find(devices.begin(), devices.end()) != devices.end() ||
        !std::binary_search(devices.begin(), devices.end(), device_id))
        throw std::invalid_argument(label + ": expected unique nonnegative group members including this device");
    const auto first_in_domain = std::lower_bound(devices.begin(), devices.end(), domain_id * DEVICES_PER_GM_DOMAIN);
    const bool charge_capacity = *first_in_domain == device_id;

    // Only participating GM domains consume a slot. The same sorted physical IDs
    // produce identical file offsets in every child, including for sparse groups.
    std::vector<uint32_t> domains;
    for (int32_t member : devices) {
        const uint32_t domain = member / DEVICES_PER_GM_DOMAIN;
        if (domains.empty() || domains.back() != domain) domains.push_back(domain);
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error(label + ": cannot determine host page size");
    const uint64_t bytes = DEFAULT_GLOBAL_MEMORY_BYTES;
    const auto alignment = static_cast<size_t>(page);
    if (bytes > SIZE_MAX - (alignment - 1)) throw std::length_error(label + ": global memory stride overflow");
    const auto stride = (static_cast<size_t>(bytes) + alignment - 1) / alignment * alignment;
    const auto max_extent = std::min<uint64_t>(SIZE_MAX, std::numeric_limits<off_t>::max());
    if (stride && domains.size() > max_extent / stride) throw std::length_error(label + ": group GM extent overflow");
    const auto total = domains.size() * stride;

    const auto path = group.directory + "/gm";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), label + ": open " + path);
    const auto close_fd = RAIIScopeGuard([fd] {
        close(fd);
    });
    struct stat info{};
    if (fstat(fd, &info) != 0) throw std::system_error(errno, std::generic_category(), label + ": stat global memory");
    if (!S_ISREG(info.st_mode) || (info.st_size != 0 && static_cast<uint64_t>(info.st_size) != total))
        throw std::invalid_argument(label + ": incompatible global memory backing");
    const uint64_t sync_stride = DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES;
    const uint64_t domain_sram_bytes = total_bytes_ * DEVICES_PER_GM_DOMAIN;
    if (sync_stride > max_extent / DEVICES_PER_GM_DOMAIN)
        throw std::length_error("WSE domain synchronization extent overflow");
    const uint64_t domain_sync_bytes = sync_stride * DEVICES_PER_GM_DOMAIN;
    if (total_bytes_ % alignment || DEFAULT_KERNEL_SYNC_BYTES % alignment || DEFAULT_CALENDAR_SYNC_BYTES % alignment ||
        domain_sram_bytes > max_extent - stride || domain_sync_bytes > max_extent - stride - domain_sram_bytes)
        throw std::invalid_argument("WSE session layout must be page aligned and bounded");
    const uint64_t domain_bytes = stride + domain_sram_bytes + domain_sync_bytes;
    if (domains.size() > max_extent / domain_bytes) throw std::length_error("WSE session address extent overflow");
    const uint64_t session_bytes = domains.size() * domain_bytes;
    const uint64_t home_ordinal = std::lower_bound(domains.begin(), domains.end(), domain_id) - domains.begin();
    const uint64_t domain_offset = home_ordinal * domain_bytes;
    uint64_t session_layout = 14695981039346656037ULL;
    const auto include = [&](uint64_t value) {
        session_layout = (session_layout ^ value) * 1099511628211ULL;
    };
    include(DEVICES_PER_GM_DOMAIN);
    include(DEFAULT_GLOBAL_MEMORY_BYTES);
    include(DEFAULT_KERNEL_SYNC_BYTES);
    include(DEFAULT_CALENDAR_SYNC_BYTES);
    for (auto member : devices)
        include(member);
    for (size_t core = 0; core < capacities_.size(); ++core) {
        include(capacities_[core]);
        include(reserves_[core]);
    }
    global_ = stride ?
                  map_shared(
                      stride, fd, path, session_layout, total, home_ordinal * stride, session_bytes, domain_offset, 0
                  ) :
                  Mapping{};
    const auto base = reinterpret_cast<uint64_t>(global_.get());
    home_slot_ = 0;
    global_windows_ = {{domain_id, {base, bytes}, home_ordinal * stride}};
    device_id_ = device_id;
    if (total_bytes_ % alignment) throw std::invalid_argument("WSE SRAM Device stride must be page aligned");
    domain_stride_ = total_bytes_;
    const auto sram_path = group.directory + "/sram-" + std::to_string(domain_id);
    const int sram_fd = open(sram_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (sram_fd < 0) throw std::system_error(errno, std::generic_category(), "open WSE domain SRAM");
    const auto close_sram = RAIIScopeGuard([sram_fd] {
        close(sram_fd);
    });
    for (size_t core = 0; core < capacities_.size(); ++core)
        if (capacities_[core] % alignment || reserves_[core] % alignment)
            throw std::invalid_argument("shared WSE SRAM regions must be page aligned");
    std::vector<MemoryWindow> private_ranges;
    for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot) {
        const auto physical = domain_id * DEVICES_PER_GM_DOMAIN + slot;
        if (!active_device_locked(physical)) {
            private_ranges.push_back({slot * domain_stride_, domain_stride_});
            continue;
        }
        for (size_t core = 0; core < capacities_.size(); ++core)
            private_ranges.push_back(
                {slot * domain_stride_ + starts_[core] + capacities_[core] - reserves_[core], reserves_[core]}
            );
    }
    domain_sram_ = map_shared(
        domain_sram_bytes, sram_fd, sram_path, session_layout, domain_sram_bytes, 0, session_bytes,
        domain_offset + stride, 1 + 2 * home_ordinal, private_ranges
    );
    if (DEFAULT_KERNEL_SYNC_BYTES % alignment || DEFAULT_CALENDAR_SYNC_BYTES % alignment ||
        sync_stride > max_extent / DEVICES_PER_GM_DOMAIN)
        throw std::invalid_argument("shared WSE synchronization regions must be page aligned and bounded");
    const auto sync_path = group.directory + "/sync-" + std::to_string(domain_id);
    const int sync_fd = open(sync_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (sync_fd < 0) throw std::system_error(errno, std::generic_category(), "open WSE domain synchronization");
    const auto close_sync = RAIIScopeGuard([sync_fd] {
        close(sync_fd);
    });
    std::vector<MemoryWindow> private_sync;
    for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot) {
        if (!active_device_locked(domain_id * DEVICES_PER_GM_DOMAIN + slot))
            private_sync.push_back({slot * sync_stride, sync_stride});
        else if (DEFAULT_CALENDAR_SYNC_BYTES)
            private_sync.push_back({slot * sync_stride + DEFAULT_KERNEL_SYNC_BYTES, DEFAULT_CALENDAR_SYNC_BYTES});
    }
    domain_sync_ = map_shared(
        domain_sync_bytes, sync_fd, sync_path, session_layout, domain_sync_bytes, 0, session_bytes,
        domain_offset + stride + domain_sram_bytes, 2 + 2 * home_ordinal, private_sync
    );
    global_backing_ = GlobalMemoryBacking{domain_id, uint64_t(info.st_dev), uint64_t(info.st_ino), charge_capacity};
}

void SramStorage::initialize(uint32_t device_id) {
    std::scoped_lock lock(mutex_);
    track_process_alias();
    if (group_ && (!global_backing_ || device_id != static_cast<uint32_t>(group_->device_id)))
        throw std::logic_error("WSE device group memory must be bound before initialization");
    if (local_) return;
    device_id_ = device_id;
    if (!domain_sram_) {
        domain_stride_ = total_bytes_;
        auto mapping = map(domain_stride_ * DEVICES_PER_GM_DOMAIN);
        for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot) {
            if (slot != device_id % DEVICES_PER_GM_DOMAIN) {
                if (mprotect(mapping.get() + slot * domain_stride_, domain_stride_, PROT_NONE))
                    throw std::system_error(errno, std::generic_category(), "protect inactive WSE Device");
                continue;
            }
            for (size_t core = 0; core < capacities_.size(); ++core) {
                auto *reserved =
                    mapping.get() + slot * domain_stride_ + starts_[core] + capacities_[core] - reserves_[core];
                if (mprotect(reserved, reserves_[core], PROT_NONE))
                    throw std::system_error(errno, std::generic_category(), "protect WSE runtime reserve");
            }
        }
        domain_sram_ = std::move(mapping);
    }
    auto local = Mapping(domain_sram_, domain_sram_.get() + (device_id % DEVICES_PER_GM_DOMAIN) * domain_stride_);
    for (size_t core = 0; core < capacities_.size(); ++core) {
        auto *reserved = local.get() + starts_[core] + capacities_[core] - reserves_[core];
        if (mprotect(reserved, reserves_[core], PROT_READ | PROT_WRITE))
            throw std::system_error(errno, std::generic_category(), "enable private WSE runtime reserve");
    }
    const uint64_t sync_stride = DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES;
    auto sync = domain_sync_ ?
                    Mapping(domain_sync_, domain_sync_.get() + (device_id % DEVICES_PER_GM_DOMAIN) * sync_stride) :
                    map(sync_stride);
    if (domain_sync_ && DEFAULT_CALENDAR_SYNC_BYTES &&
        mprotect(sync.get() + DEFAULT_KERNEL_SYNC_BYTES, DEFAULT_CALENDAR_SYNC_BYTES, PROT_READ | PROT_WRITE))
        throw std::system_error(errno, std::generic_category(), "enable private WSE calendar synchronization");
    if (!global_backing_) {
        const auto domain = device_id / DEVICES_PER_GM_DOMAIN;
        auto mapping = map(DEFAULT_GLOBAL_MEMORY_BYTES);
        global_windows_ = {{domain, {reinterpret_cast<uint64_t>(mapping.get()), DEFAULT_GLOBAL_MEMORY_BYTES}, 0}};
        global_ = std::move(mapping);
        global_backing_ = GlobalMemoryBacking{domain, 0, 0, true};
    }
    initialize_batcher_locked();
    sync_ = std::move(sync);
    local_ = std::move(local);
}
bool SramStorage::has_logical_addressing_locked() const noexcept {
    // Group members have been sorted and validated by bind_group_memory.
    return DEVICES_PER_GM_DOMAIN == 1 && device_id_ <= UINT16_MAX &&
           (!group_ || uint32_t(group_->devices.back()) <= UINT16_MAX);
}

void SramStorage::initialize_batcher_locked() {
    if (!batcher_mapping_bytes_ || batcher_ || !has_logical_addressing_locked() ||
        (group_ && group_->role != DeviceGroup::Role::Owner))
        return;
    auto batcher = std::make_unique<BatcherStorage>(batcher_mapping_bytes_, batcher_logical_base_, track_process_alias);
    if (group_) batcher->initialize_group(group_->directory, group_->devices, device_id_);
    else batcher->initialize_private();
    batcher_ = std::move(batcher);
}

void SramStorage::prepare_peer_batchers() {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (batcher_ && group_) batcher_->prepare_peers(group_->directory, group_->devices, device_id_);
}

MemoryWindow SramStorage::logical_window(int32_t core) const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (core != GLOBAL_MEMORY && (core < 0 || static_cast<size_t>(core) >= capacities_.size()))
        throw std::invalid_argument("invalid SRAM Core");
    if (!has_logical_addressing_locked()) return {};
    if (core == GLOBAL_MEMORY)
        return DEFAULT_GLOBAL_MEMORY_BYTES ? MemoryWindow{gm_logical_base_, DEFAULT_GLOBAL_MEMORY_BYTES} :
                                             MemoryWindow{};
    return {sram_logical_base_ + starts_[core], capacities_[core] - reserves_[core]};
}
MemoryWindow SramStorage::batcher_logical_window() const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    return batcher_ ? MemoryWindow{batcher_logical_base_, DEFAULT_BATCHER_GM_BYTES} : MemoryWindow{};
}
MemoryWindow SramStorage::batcher_window() const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    return batcher_ ? batcher_->window() : MemoryWindow{};
}
MemoryWindow SramStorage::peer_batcher_window(uint32_t device) const {
    std::scoped_lock lock(mutex_);
    if (!local_ || !batcher_) throw std::logic_error("WSE Batcher GM is not initialized");
    return batcher_->peer_window(device);
}

MemoryWindow SramStorage::local_window_locked(uint32_t core) const {
    return {reinterpret_cast<uint64_t>(local_.get()) + starts_[core], capacities_[core] - reserves_[core]};
}
SramRegion SramStorage::sync_region() const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    const auto base = reinterpret_cast<uint64_t>(sync_.get());
    return {
        base, DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES, DEFAULT_CALENDAR_SYNC_BYTES,
        base + DEFAULT_KERNEL_SYNC_BYTES
    };
}
MemoryWindow SramStorage::kernel_sync_window(int32_t device) const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (device < -1) throw std::invalid_argument("invalid physical synchronization Device");
    const auto source = device < 0 ? device_id_ : static_cast<uint32_t>(device);
    if (!active_device_locked(source) || (!domain_sync_ && source != device_id_))
        throw std::invalid_argument("Kernel Sync Device is outside this memory domain/session");
    const auto base = domain_sync_ ? reinterpret_cast<uint64_t>(domain_sync_.get()) +
                                         (source % DEVICES_PER_GM_DOMAIN) *
                                             (DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES) :
                                     reinterpret_cast<uint64_t>(sync_.get());
    return {base, DEFAULT_KERNEL_SYNC_BYTES};
}
std::vector<KernelSyncWindow> SramStorage::kernel_sync_windows() const {
    std::scoped_lock lock(mutex_);
    std::vector<KernelSyncWindow> result;
    if (!sync_) return result;
    if (!domain_sync_) return {{device_id_, {reinterpret_cast<uint64_t>(sync_.get()), DEFAULT_KERNEL_SYNC_BYTES}}};
    result.reserve(DEVICES_PER_GM_DOMAIN);
    for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot) {
        const auto device = device_id_ / DEVICES_PER_GM_DOMAIN * DEVICES_PER_GM_DOMAIN + slot;
        if (!active_device_locked(device)) continue;
        result.push_back(
            {device,
             {reinterpret_cast<uint64_t>(domain_sync_.get()) +
                  slot * (DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES),
              DEFAULT_KERNEL_SYNC_BYTES}}
        );
    }
    return result;
}
bool SramStorage::active_device_locked(uint32_t device) const {
    return device / DEVICES_PER_GM_DOMAIN == device_id_ / DEVICES_PER_GM_DOMAIN &&
           (group_ ? std::binary_search(group_->devices.begin(), group_->devices.end(), int32_t(device)) :
                     device == device_id_);
}
MemoryWindow SramStorage::device_window_locked(uint32_t device, uint32_t core) const {
    if (!active_device_locked(device) || (!domain_sram_ && device != device_id_))
        throw std::invalid_argument("SRAM Device is outside this memory domain/session");
    const auto base = domain_sram_ ? reinterpret_cast<uint64_t>(domain_sram_.get()) +
                                         (device % DEVICES_PER_GM_DOMAIN) * domain_stride_ :
                                     reinterpret_cast<uint64_t>(local_.get());
    return {base + starts_[core], capacities_[core] - reserves_[core]};
}
MemoryWindow SramStorage::window(int32_t core, int32_t device) const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (device < -1) throw std::invalid_argument("invalid physical SRAM Device");
    if (device >= 0 && static_cast<uint32_t>(device) / DEVICES_PER_GM_DOMAIN != device_id_ / DEVICES_PER_GM_DOMAIN)
        throw std::invalid_argument("memory Device is outside this domain");
    if (core == GLOBAL_MEMORY) return global_windows_[home_slot_].window;
    if (core < 0 || static_cast<size_t>(core) >= capacities_.size()) throw std::invalid_argument("invalid SRAM Core");
    return device_window_locked(device < 0 ? device_id_ : static_cast<uint32_t>(device), core);
}
uint32_t SramStorage::core_count() const { return capacities_.size(); }
std::vector<uint64_t> SramStorage::configuration() const {
    std::scoped_lock lock(mutex_);
    std::vector<uint64_t> values{capacities_.size(), PE_PER_CORE, MAX_CORE_COUNT, 1};
    for (size_t core = 0; core < capacities_.size(); ++core) {
        values.push_back(capacities_[core]);
        values.push_back(reserves_[core]);
    }
    return values;
}
std::vector<uint64_t> SramStorage::info(uint32_t core) const {
    std::scoped_lock lock(mutex_);
    if (core >= capacities_.size()) throw std::invalid_argument("invalid SRAM Core");
    const uint64_t base = local_ ? local_window_locked(core).base : 0;
    const uint64_t available = capacities_[core] - reserves_[core];
    return {
        base,
        capacities_[core],
        reserves_[core],
        local_ ? available : 0,
        local_ ? 0 : available,
        local_ ? 0 : available,
        runtime_used_[core]
    };
}
void SramStorage::check_application(uint64_t address, uint64_t bytes, bool write) const {
    std::scoped_lock lock(mutex_);
    const auto contains = [&](MemoryWindow window) {
        return window.base && address >= window.base && address - window.base <= window.bytes &&
               bytes <= window.bytes - (address - window.base);
    };
    if (local_) {
        for (const auto &[token, imported] : imported_gm_)
            if (contains(imported.window.window)) {
                if (write) throw std::invalid_argument("imported GM range is read-only");
                return;
            }
        if (contains(global_windows_[home_slot_].window)) return;
        const uint32_t slots = domain_sram_ ? DEVICES_PER_GM_DOMAIN : 1;
        for (uint32_t slot = 0; slot < slots; ++slot) {
            const auto device =
                domain_sram_ ? device_id_ / DEVICES_PER_GM_DOMAIN * DEVICES_PER_GM_DOMAIN + slot : device_id_;
            if (!active_device_locked(device)) continue;
            for (uint32_t core = 0; core < capacities_.size(); ++core)
                if (contains(device_window_locked(device, core))) return;
        }
    }
    throw std::invalid_argument("WSE copy range exceeds a fixed application memory window");
}
MemoryWindow SramStorage::import_gm(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes) {
    std::scoped_lock lock(mutex_);
    if (!local_ || !group_) throw std::logic_error("GM import requires an initialized Worker session");
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) throw std::runtime_error("cannot determine GM import page size");
    const auto page = uint64_t(page_size);
    if (!token || !bytes || offset % page || bytes % page || offset > DEFAULT_GLOBAL_MEMORY_BYTES ||
        bytes > DEFAULT_GLOBAL_MEMORY_BYTES - offset || source_device > INT32_MAX ||
        !std::binary_search(group_->devices.begin(), group_->devices.end(), int32_t(source_device)))
        throw std::invalid_argument("GM import requires an exact page-aligned source range in this Worker");
    if (const auto found = imported_gm_.find(token); found != imported_gm_.end()) {
        const auto &old = found->second;
        if (old.source_device != source_device || old.window.source_byte_origin != offset ||
            old.window.window.bytes != bytes)
            throw std::invalid_argument("conflicting GM import token");
        return old.window.window;
    }
    std::vector<uint32_t> domains;
    for (const auto physical : group_->devices) {
        const auto domain = uint32_t(physical) / DEVICES_PER_GM_DOMAIN;
        if (domains.empty() || domains.back() != domain) domains.push_back(domain);
    }
    const auto domain = source_device / DEVICES_PER_GM_DOMAIN;
    const auto ordinal = std::distance(domains.begin(), std::find(domains.begin(), domains.end(), domain));
    const uint64_t stride = (DEFAULT_GLOBAL_MEMORY_BYTES + page - 1) / page * page;
    const uint64_t file_offset = uint64_t(ordinal) * stride + offset;
    const int fd = open((group_->directory + "/gm").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open source GM for import");
    const auto close_fd = RAIIScopeGuard([fd] {
        close(fd);
    });
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || uint64_t(info.st_size) != domains.size() * stride ||
        !global_backing_ || uint64_t(info.st_dev) != global_backing_->file_device ||
        uint64_t(info.st_ino) != global_backing_->file_inode)
        throw std::invalid_argument("source GM backing differs from Worker topology or session identity");
    void *address = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, file_offset);
    if (address == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map bounded source GM");
    Mapping mapping(static_cast<std::byte *>(address), [process = getpid(), bytes](std::byte *base) {
        if (process == getpid()) munmap(base, bytes);
    });
    track_process_alias(mapping, bytes);
    const MemoryWindow window{reinterpret_cast<uint64_t>(address), bytes};
    imported_gm_.emplace(
        token, ImportedGm{std::move(mapping), {domain, window, file_offset, 1, token, offset}, source_device}
    );
    return window;
}
void SramStorage::unmap_gm(uint64_t token) {
    std::scoped_lock lock(mutex_);
    imported_gm_.erase(token);
}

std::vector<SramAllocation> SramStorage::allocations() const {
    std::scoped_lock lock(mutex_);
    std::vector<SramAllocation> result;
    if (!local_) return result;
    const uint32_t slots = domain_sram_ ? DEVICES_PER_GM_DOMAIN : 1;
    for (uint32_t delta = 0; delta < slots; ++delta)
        for (uint32_t core = 0; core < capacities_.size(); ++core) {
            const auto device = domain_sram_ ? device_id_ / DEVICES_PER_GM_DOMAIN * DEVICES_PER_GM_DOMAIN +
                                                   (device_id_ + delta) % DEVICES_PER_GM_DOMAIN :
                                               device_id_;
            if (!active_device_locked(device)) continue;
            const auto application = device_window_locked(device, core);
            result.push_back({application.base, application.bytes, static_cast<uint32_t>(result.size()), device});
        }
    return result;
}
std::vector<SramRegion> SramStorage::regions() const {
    std::scoped_lock lock(mutex_);
    std::vector<SramRegion> result;
    if (!local_) return result;
    const uint32_t slots = domain_sram_ ? DEVICES_PER_GM_DOMAIN : 1;
    for (uint32_t delta = 0; delta < slots; ++delta)
        for (uint32_t core = 0; core < capacities_.size(); ++core) {
            const auto device = domain_sram_ ? device_id_ / DEVICES_PER_GM_DOMAIN * DEVICES_PER_GM_DOMAIN +
                                                   (device_id_ + delta) % DEVICES_PER_GM_DOMAIN :
                                               device_id_;
            if (!active_device_locked(device)) continue;
            const auto application = device_window_locked(device, core);
            result.push_back(
                {application.base, capacities_[core], reserves_[core], application.base + application.bytes}
            );
        }
    return result;
}
void SramStorage::set_runtime_used(const std::vector<uint64_t> &used) {
    std::scoped_lock lock(mutex_);
    if (used.size() != capacities_.size()) throw std::invalid_argument("SRAM runtime accounting shape");
    for (size_t i = 0; i < used.size(); ++i)
        if (used[i] > reserves_[i]) throw std::invalid_argument("SRAM runtime accounting overflow");
    runtime_used_ = used;
}
void SramStorage::reset_runtime_used() noexcept {
    std::scoped_lock lock(mutex_);
    for (auto &used : runtime_used_)
        used = 0;
}
size_t SramStorage::committed_bytes() const {
    std::scoped_lock lock(mutex_);
    if (!local_ || !global_backing_) return 0;
    return total_bytes_ + (global_backing_->charge_capacity ? DEFAULT_GLOBAL_MEMORY_BYTES : 0) +
           DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES + (batcher_ ? DEFAULT_BATCHER_GM_BYTES : 0);
}
void SramStorage::clear() {
    std::scoped_lock lock(mutex_);
    imported_gm_.clear();
    sync_.reset();
    // The L3 group directory may already be unlinked when this context is reinitialized.
    if (!group_) {
        batcher_.reset();
        global_.reset();
        domain_sram_.reset();
        domain_sync_.reset();
        global_backing_.reset();
        global_windows_.clear();
    }
    local_.reset();
    for (auto &used : runtime_used_)
        used = 0;
}
}  // namespace wse
