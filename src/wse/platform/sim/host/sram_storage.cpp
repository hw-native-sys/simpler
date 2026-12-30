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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace wse {
namespace {
void track_gm_alias(const std::shared_ptr<std::byte> &mapping = {}, size_t bytes = 0) {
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
}  // namespace

void SramStorage::Unmap::operator()(std::byte *p) const noexcept { munmap(p, bytes); }

SramStorage::Mapping SramStorage::map(size_t bytes) {
    if (!bytes) return {};
    void *base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) throw std::bad_alloc();
    return {static_cast<std::byte *>(base), Unmap{bytes}};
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

void SramStorage::bind_group_memory(int32_t device_id) {
    std::scoped_lock lock(mutex_);
    track_gm_alias();
    if (!group_) return;
    const auto &group = *group_;
    if (device_id < 0 || group.device_id < 0 || device_id != group.device_id)
        throw std::invalid_argument(
            "WSE group expects device " + std::to_string(group.device_id) + ", got " + std::to_string(device_id)
        );
    if (global_backing_) return;
    const uint32_t domain_id = static_cast<uint32_t>(device_id);
    const auto label = "WSE device " + std::to_string(device_id) + ", GM domain " + std::to_string(domain_id);
    if (group.directory.empty()) throw std::invalid_argument(label + ": missing worker group directory");
    auto &devices = group_->devices;
    std::sort(devices.begin(), devices.end());
    if (devices.empty() || devices.front() < 0 || std::adjacent_find(devices.begin(), devices.end()) != devices.end() ||
        !std::binary_search(devices.begin(), devices.end(), device_id))
        throw std::invalid_argument(label + ": expected unique nonnegative group members including this device");

    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error(label + ": cannot determine host page size");
    const uint64_t bytes = DEFAULT_GLOBAL_MEMORY_BYTES;
    const auto alignment = static_cast<size_t>(page);
    if (bytes > SIZE_MAX - (alignment - 1)) throw std::length_error(label + ": global memory stride overflow");
    const auto stride = (static_cast<size_t>(bytes) + alignment - 1) / alignment * alignment;
    const auto max_extent = std::min<uint64_t>(SIZE_MAX, std::numeric_limits<off_t>::max());
    if (stride && devices.size() > max_extent / stride) throw std::length_error(label + ": group GM extent overflow");
    const auto total = devices.size() * stride;

    const auto path = group.directory + "/gm";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), label + ": open " + path);
    const auto close_fd = RAIIScopeGuard([fd] {
        flock(fd, LOCK_UN);
        close(fd);
    });
    if (flock(fd, LOCK_EX)) throw std::system_error(errno, std::generic_category(), label + ": lock global memory");
    struct stat info{};
    if (fstat(fd, &info) != 0) throw std::system_error(errno, std::generic_category(), label + ": stat global memory");
    if (!S_ISREG(info.st_mode) || (info.st_size != 0 && static_cast<uint64_t>(info.st_size) != total))
        throw std::invalid_argument(label + ": incompatible global memory backing");
    if (!info.st_size && total && ftruncate(fd, static_cast<off_t>(total)))
        throw std::system_error(errno, std::generic_category(), label + ": size global memory");
    const uint64_t home_ordinal = std::lower_bound(devices.begin(), devices.end(), device_id) - devices.begin();
    const uint64_t file_offset = home_ordinal * stride;
    if (stride) {
        void *mapped = mmap(nullptr, stride, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(file_offset));
        if (mapped == MAP_FAILED) throw std::bad_alloc();
        global_ = Mapping(static_cast<std::byte *>(mapped), [process = getpid(), stride](std::byte *base) {
            if (process == getpid()) munmap(base, stride);
        });
        track_gm_alias(global_, stride);
    } else {
        global_ = {};
    }
    const auto base = reinterpret_cast<uint64_t>(global_.get());
    home_slot_ = 0;
    global_windows_ = {{domain_id, {base, bytes}, file_offset}};
    global_backing_ = GlobalMemoryBacking{domain_id, uint64_t(info.st_dev), uint64_t(info.st_ino)};
}

void SramStorage::initialize(uint32_t device_id) {
    std::scoped_lock lock(mutex_);
    track_gm_alias();
    if (group_ && (!global_backing_ || device_id != static_cast<uint32_t>(group_->device_id)))
        throw std::logic_error("WSE device group memory must be bound before initialization");
    if (local_) return;
    auto local = map(total_bytes_);
    auto sync = map(DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES);
    if (!global_backing_) {
        auto mapping = map(DEFAULT_GLOBAL_MEMORY_BYTES);
        global_windows_ = {{device_id, {reinterpret_cast<uint64_t>(mapping.get()), DEFAULT_GLOBAL_MEMORY_BYTES}, 0}};
        global_ = std::move(mapping);
        global_backing_ = GlobalMemoryBacking{device_id, 0, 0};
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

MemoryWindow SramStorage::kernel_sync_window() const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    return {reinterpret_cast<uint64_t>(sync_.get()), DEFAULT_KERNEL_SYNC_BYTES};
}

MemoryWindow SramStorage::window(int32_t core) const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (core == GLOBAL_MEMORY) return global_windows_[home_slot_].window;
    if (core < 0 || static_cast<size_t>(core) >= capacities_.size()) throw std::invalid_argument("invalid SRAM Core");
    return local_window_locked(static_cast<uint32_t>(core));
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
        for (uint32_t core = 0; core < capacities_.size(); ++core)
            if (contains(local_window_locked(core))) return;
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
    const auto ordinal = std::distance(
        group_->devices.begin(),
        std::lower_bound(group_->devices.begin(), group_->devices.end(), int32_t(source_device))
    );
    const uint64_t stride = (DEFAULT_GLOBAL_MEMORY_BYTES + page - 1) / page * page;
    const uint64_t file_offset = uint64_t(ordinal) * stride + offset;
    const int fd = open((group_->directory + "/gm").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open source GM for import");
    const auto close_fd = RAIIScopeGuard([fd] {
        close(fd);
    });
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || uint64_t(info.st_size) != group_->devices.size() * stride ||
        !global_backing_ || uint64_t(info.st_dev) != global_backing_->file_device ||
        uint64_t(info.st_ino) != global_backing_->file_inode)
        throw std::invalid_argument("source GM backing differs from Worker topology or session identity");
    void *address = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(file_offset));
    if (address == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map bounded source GM");
    Mapping mapping(static_cast<std::byte *>(address), [process = getpid(), bytes](std::byte *base) {
        if (process == getpid()) munmap(base, bytes);
    });
    track_gm_alias(mapping, bytes);
    const MemoryWindow window{reinterpret_cast<uint64_t>(address), bytes};
    imported_gm_.emplace(
        token, ImportedGm{std::move(mapping), {source_device, window, file_offset, 1, token, offset}, source_device}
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
    result.reserve(capacities_.size());
    for (uint32_t core = 0; core < capacities_.size(); ++core) {
        const auto application = local_window_locked(core);
        result.push_back({application.base, application.bytes, core});
    }
    return result;
}

std::vector<SramRegion> SramStorage::regions() const {
    std::scoped_lock lock(mutex_);
    std::vector<SramRegion> result;
    if (!local_) return result;
    result.reserve(capacities_.size());
    for (uint32_t core = 0; core < capacities_.size(); ++core) {
        const auto application = local_window_locked(core);
        result.push_back({application.base, capacities_[core], reserves_[core], application.base + application.bytes});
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
    return total_bytes_ + DEFAULT_GLOBAL_MEMORY_BYTES + DEFAULT_KERNEL_SYNC_BYTES + DEFAULT_CALENDAR_SYNC_BYTES;
}

void SramStorage::clear() {
    std::scoped_lock lock(mutex_);
    imported_gm_.clear();
    sync_.reset();
    // The L3 group directory may already be unlinked when this context is reinitialized.
    if (!group_) {
        global_.reset();
        global_backing_.reset();
        global_windows_.clear();
    }
    local_.reset();
    for (auto &used : runtime_used_)
        used = 0;
}
}  // namespace wse
