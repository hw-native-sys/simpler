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
#include "hardware_defaults.h"
#include "host/raii_scope_guard.h"
#include <fcntl.h>
#include <sys/file.h>
#include <map>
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
    size_t bytes, int fd, const std::string &path, uint64_t layout, const std::vector<MemoryWindow> &private_ranges
) {
    if (!bytes) return {};
    struct Address {
        uint64_t base, bytes, layout;
    };
    static_assert(std::is_standard_layout_v<Address> && std::is_trivially_copyable_v<Address>);
    static_assert(sizeof(Address) == 24 && offsetof(Address, layout) == 16);
    // The registry also covers auxiliary contexts in this process and inherited mappings after fork.
    static std::mutex registry_mutex;
    static std::map<std::pair<uint64_t, uint64_t>, std::weak_ptr<std::byte>> registry;
    std::scoped_lock registry_lock(registry_mutex);
    const int meta = open((path + ".address").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (meta < 0) throw std::system_error(errno, std::generic_category(), "open WSE address agreement");
    const auto close_meta = RAIIScopeGuard([meta] {
        close(meta);
    });
    if (flock(meta, LOCK_EX) != 0)
        throw std::system_error(errno, std::generic_category(), "lock WSE address agreement");
    struct stat file{}, metadata{};
    if (fstat(fd, &file) || fstat(meta, &metadata))
        throw std::system_error(errno, std::generic_category(), "stat WSE domain backing");
    if (!S_ISREG(file.st_mode) || !S_ISREG(metadata.st_mode) ||
        (file.st_size && static_cast<uint64_t>(file.st_size) != bytes))
        throw std::invalid_argument("incompatible WSE domain backing extent");
    if (!file.st_size && ftruncate(fd, bytes))
        throw std::system_error(errno, std::generic_category(), "size WSE domain backing");
    Address address{};
    if (metadata.st_size) {
        if (metadata.st_size != sizeof(address) || pread(meta, &address, sizeof(address), 0) != sizeof(address) ||
            address.bytes != bytes || address.layout != layout || !address.base)
            throw std::invalid_argument("incompatible WSE domain address agreement");
    }
    auto &entry = registry[{file.st_dev, file.st_ino}];
    if (auto existing = entry.lock()) {
        if (reinterpret_cast<uint64_t>(existing.get()) != address.base)
            throw std::invalid_argument("WSE domain mapping identity mismatch");
        return existing;
    }
    void *base = mmap(reinterpret_cast<void *>(address.base), bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE domain");
    Mapping mapping(static_cast<std::byte *>(base), Unmap{bytes});
    // A hint never replaces an unrelated mapping. A different result is a startup failure.
    if (address.base && reinterpret_cast<uint64_t>(base) != address.base)
        throw std::runtime_error("WSE domain virtual address is occupied");
    for (const auto &range : private_ranges) {
        if (range.base > bytes || range.bytes > bytes - range.base ||
            mmap(mapping.get() + range.base, range.bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) ==
                MAP_FAILED)
            throw std::runtime_error("cannot protect WSE private runtime range");
    }
    if (!address.base) {
        address = {reinterpret_cast<uint64_t>(base), bytes, layout};
        if (pwrite(meta, &address, sizeof(address), 0) != sizeof(address))
            throw std::system_error(errno, std::generic_category(), "publish WSE domain address");
    }
    entry = mapping;
    return mapping;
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
}
SramStorage::GlobalMemoryBacking SramStorage::global_memory_backing() const {
    std::scoped_lock lock(mutex_);
    if (!global_backing_) throw std::logic_error("WSE global memory is not initialized");
    return *global_backing_;
}

std::vector<GlobalMemoryWindow> SramStorage::global_memory_windows() const {
    std::scoped_lock lock(mutex_);
    return local_ ? global_windows_ : std::vector<GlobalMemoryWindow>{};
}

SramStorage::SramStorage(DeviceGroup group) :
    SramStorage() {
    group_ = std::move(group);
}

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
    // All participants load the same platform spec. Concurrent first attachments
    // can extend the empty file to that same size without discarding peer data.
    if (info.st_size == 0 && ftruncate(fd, static_cast<off_t>(total)) != 0)
        throw std::system_error(errno, std::generic_category(), label + ": size global memory");
    uint64_t global_layout = DEFAULT_GLOBAL_MEMORY_BYTES;
    for (uint32_t domain : domains)
        global_layout = (global_layout ^ domain) * 1099511628211ULL;
    auto mapping = map_shared(total, fd, path, global_layout);
    const auto base = reinterpret_cast<uint64_t>(mapping.get());
    std::vector<GlobalMemoryWindow> windows;
    windows.reserve(domains.size());
    for (size_t i = 0; i < domains.size(); ++i) {
        const auto offset = i * stride;
        windows.push_back({domains[i], {base + offset, bytes}, offset});
    }
    home_slot_ = std::lower_bound(domains.begin(), domains.end(), domain_id) - domains.begin();
    global_windows_ = std::move(windows);
    global_ = std::move(mapping);
    device_id_ = device_id;
    if (total_bytes_ % alignment) throw std::invalid_argument("WSE SRAM Device stride must be page aligned");
    domain_stride_ = total_bytes_;
    const auto sram_path = group.directory + "/sram-" + std::to_string(domain_id);
    const int sram_fd = open(sram_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (sram_fd < 0) throw std::system_error(errno, std::generic_category(), "open WSE domain SRAM");
    const auto close_sram = RAIIScopeGuard([sram_fd] {
        close(sram_fd);
    });
    uint64_t layout = 14695981039346656037ULL;
    for (size_t core = 0; core < capacities_.size(); ++core) {
        if (capacities_[core] % alignment || reserves_[core] % alignment)
            throw std::invalid_argument("shared WSE SRAM regions must be page aligned");
        layout = (layout ^ capacities_[core]) * 1099511628211ULL;
        layout = (layout ^ reserves_[core]) * 1099511628211ULL;
    }
    std::vector<MemoryWindow> private_ranges;
    for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot)
        for (size_t core = 0; core < capacities_.size(); ++core)
            private_ranges.push_back(
                {slot * domain_stride_ + starts_[core] + capacities_[core] - reserves_[core], reserves_[core]}
            );
    domain_sram_ = map_shared(domain_stride_ * DEVICES_PER_GM_DOMAIN, sram_fd, sram_path, layout, private_ranges);
    global_backing_ = GlobalMemoryBacking{domain_id, info.st_dev, info.st_ino, charge_capacity};
}

void SramStorage::initialize(uint32_t device_id) {
    std::scoped_lock lock(mutex_);
    if (group_ && (!global_backing_ || device_id != static_cast<uint32_t>(group_->device_id)))
        throw std::logic_error("WSE device group memory must be bound before initialization");
    if (local_) return;
    device_id_ = device_id;
    if (!domain_sram_) {
        domain_stride_ = total_bytes_;
        auto mapping = map(domain_stride_ * DEVICES_PER_GM_DOMAIN);
        for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot)
            for (size_t core = 0; core < capacities_.size(); ++core) {
                auto *reserved =
                    mapping.get() + slot * domain_stride_ + starts_[core] + capacities_[core] - reserves_[core];
                if (mprotect(reserved, reserves_[core], PROT_NONE))
                    throw std::system_error(errno, std::generic_category(), "protect WSE runtime reserve");
            }
        domain_sram_ = std::move(mapping);
    }
    auto local = Mapping(domain_sram_, domain_sram_.get() + (device_id % DEVICES_PER_GM_DOMAIN) * domain_stride_);
    for (size_t core = 0; core < capacities_.size(); ++core) {
        auto *reserved = local.get() + starts_[core] + capacities_[core] - reserves_[core];
        if (mprotect(reserved, reserves_[core], PROT_READ | PROT_WRITE))
            throw std::system_error(errno, std::generic_category(), "enable private WSE runtime reserve");
    }
    auto sync = map((DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES));
    if (!global_backing_) {
        const auto domain = device_id / DEVICES_PER_GM_DOMAIN;
        auto mapping = map(DEFAULT_GLOBAL_MEMORY_BYTES);
        global_windows_ = {{domain, {reinterpret_cast<uint64_t>(mapping.get()), DEFAULT_GLOBAL_MEMORY_BYTES}, 0}};
        global_ = std::move(mapping);
        global_backing_ = GlobalMemoryBacking{domain, 0, 0, true};
    }
    sync_ = std::move(sync);
    local_ = std::move(local);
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
MemoryWindow SramStorage::device_window_locked(uint32_t device, uint32_t core) const {
    if (device / DEVICES_PER_GM_DOMAIN != device_id_ / DEVICES_PER_GM_DOMAIN || (!domain_sram_ && device != device_id_))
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
void SramStorage::check_application(uint64_t address, uint64_t bytes) const {
    std::scoped_lock lock(mutex_);
    const auto contains = [&](MemoryWindow window) {
        return window.base && address >= window.base && address - window.base <= window.bytes &&
               bytes <= window.bytes - (address - window.base);
    };
    if (local_) {
        if (contains(global_windows_[home_slot_].window)) return;
        const uint32_t slots = domain_sram_ ? DEVICES_PER_GM_DOMAIN : 1;
        for (uint32_t slot = 0; slot < slots; ++slot)
            for (uint32_t core = 0; core < capacities_.size(); ++core)
                if (contains(device_window_locked(
                        domain_sram_ ? device_id_ / DEVICES_PER_GM_DOMAIN * DEVICES_PER_GM_DOMAIN + slot : device_id_,
                        core
                    )))
                    return;
    }
    throw std::invalid_argument("WSE copy range exceeds a fixed application memory window");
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
            const auto application = device_window_locked(device, core);
            result.push_back(
                {application.base, application.bytes, static_cast<uint32_t>(delta * capacities_.size() + core), device}
            );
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
           DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES;
}
void SramStorage::clear() {
    std::scoped_lock lock(mutex_);
    sync_.reset();
    // The L3 group directory may already be unlinked when this context is reinitialized.
    if (!group_) {
        global_.reset();
        domain_sram_.reset();
        global_backing_.reset();
        global_windows_.clear();
    }
    local_.reset();
    for (auto &used : runtime_used_)
        used = 0;
}
}  // namespace wse
