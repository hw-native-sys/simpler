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
#include "wse/global_address.h"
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
#include <utility>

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

// Batcher mappings and imported GM aliases are process-local views.
std::shared_ptr<std::byte> map_process_alias(size_t bytes, int fd, off_t offset, int protection, const char *error) {
    void *address = mmap(nullptr, bytes, protection, fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, offset);
    if (address == MAP_FAILED) throw std::system_error(errno, std::generic_category(), error);
    std::shared_ptr<std::byte> mapping(static_cast<std::byte *>(address), [process = getpid(), bytes](std::byte *base) {
        if (process == getpid()) munmap(base, bytes);
    });
    track_process_alias(mapping, bytes);
    return mapping;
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

struct File {
    const int fd;
    File(int parent, const std::string &path, int flags, const std::string &action) :
        fd(openat(parent, path.c_str(), flags | O_CLOEXEC | O_NOFOLLOW, 0600)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), action);
    }
    File(const File &) = delete;
    ~File() { close(fd); }
    struct stat info() const {
        struct stat info{};
        if (fstat(fd, &info)) throw std::system_error(errno, std::generic_category(), "stat WSE session file");
        return info;
    }
};

}  // namespace

// The agreement lock covers each complete binding, owner publication or peer attachment.
struct SramStorage::Session {
    struct BackingId {
        uint64_t device, inode, bytes;
    };
    static_assert(std::is_standard_layout_v<Address> && std::is_trivially_copyable_v<Address>);
    static_assert(sizeof(Address) == 24 && offsetof(Address, layout) == 16);
    static_assert(std::is_standard_layout_v<BackingId> && std::is_trivially_copyable_v<BackingId>);
    static_assert(sizeof(BackingId) == 24);

    enum class Mode { Bind, Owner, Peer };
    File dir, meta;
    const Mode mode;
    const size_t count;
    Address &address;
    std::pair<uint64_t, uint64_t> identity;

    Session(SramStorage &s, const DeviceGroup &group, Mode access, const std::string &label = "WSE Batcher") :
        dir(AT_FDCWD, group.directory, O_RDONLY | O_DIRECTORY, label + ": open session directory"),
        meta(
            dir.fd, "address-space",
            access == Mode::Bind  ? O_RDWR | O_CREAT :
            access == Mode::Owner ? O_RDWR :
                                    O_RDONLY,
            "open WSE session address agreement"
        ),
        mode(access),
        count(s.batcher_slot_ + group.devices.size() + 1),
        address(s.address_) {
        const int lock = mode == Mode::Peer ? LOCK_SH : LOCK_EX;
        if (flock(meta.fd, lock)) throw std::system_error(errno, std::generic_category(), "lock WSE session mapping");
        const auto info = meta.info();
        const auto directory = dir.info();
        identity = {info.st_dev, info.st_ino};
        const std::pair<uint64_t, uint64_t> directory_id{directory.st_dev, directory.st_ino};
        if (!S_ISREG(info.st_mode)) throw std::invalid_argument("invalid WSE session agreement");
        if (mode == Mode::Bind) {
            s.session_id_ = identity;
            s.directory_id_ = directory_id;
            if (!info.st_size) return;
        } else if (identity != s.session_id_ || s.directory_id_ != directory_id) {
            throw std::invalid_argument("replaced WSE session agreement");
        }
        Address published{};
        if (info.st_size != slot(count) || pread(meta.fd, &published, sizeof(published), 0) != sizeof(published) ||
            !published.base || (address.base && address.base != published.base) || address.bytes != published.bytes ||
            address.layout != published.layout)
            throw std::invalid_argument("incompatible WSE session address agreement");
        address.base = published.base;
        // Only Batcher participants agree on capacity. Ordinary GM attachments can use a different Batcher profile.
        if (mode != Mode::Bind) {
            const auto geometry = record(count - 1);
            if (!geometry.bytes && mode == Mode::Owner)
                publish(count - 1, {directory_id.first, directory_id.second, DEFAULT_BATCHER_GM_BYTES});
            else if (geometry.device != directory_id.first || geometry.inode != directory_id.second ||
                     geometry.bytes != DEFAULT_BATCHER_GM_BYTES)
                throw std::invalid_argument("incompatible WSE Batcher geometry");
        }
    }

    static off_t slot(size_t index) { return sizeof(Address) + index * sizeof(BackingId); }

    BackingId record(size_t index) const {
        BackingId entry{};
        if (pread(meta.fd, &entry, sizeof(entry), slot(index)) != sizeof(entry))
            throw std::runtime_error("cannot read WSE session backing identity");
        return entry;
    }

    void publish(size_t index, const BackingId &entry) const {
        const auto offset = slot(index);
        const auto written = pwrite(meta.fd, &entry, sizeof(entry), offset);
        if (written == sizeof(entry)) return;
        const BackingId empty{};
        if (written > 0 && pwrite(meta.fd, &empty, sizeof(empty), offset) != sizeof(empty))
            throw std::runtime_error("cannot roll back WSE session backing identity");
        throw std::runtime_error("cannot publish WSE session backing identity");
    }

    BackingId backing(const File &file, size_t index, uint64_t bytes) const {
        const auto info = file.info();
        // The Owner checked this slot under the same lock before exclusive creation.
        const auto previous = mode == Mode::Owner ? BackingId{} : record(index);
        const BackingId current{uint64_t(info.st_dev), uint64_t(info.st_ino), bytes};
        if (!S_ISREG(info.st_mode) || ((info.st_size || mode != Mode::Bind) && uint64_t(info.st_size) != bytes))
            throw std::invalid_argument("incompatible WSE domain backing extent");
        if (previous.bytes) {
            if (previous.device != current.device || previous.inode != current.inode || previous.bytes != bytes ||
                !info.st_size)
                throw std::invalid_argument("WSE session backing was replaced or truncated");
        } else {
            if (mode == Mode::Peer) throw std::invalid_argument("WSE Batcher peer has not published its backing");
            if (!info.st_size && ftruncate(file.fd, bytes))
                throw std::system_error(errno, std::generic_category(), "size WSE session backing");
            publish(index, current);
        }
        return current;
    }

    Mapping map_shared(
        const File &file, size_t index, uint64_t session_offset, size_t bytes, uint64_t file_bytes,
        uint64_t file_offset = 0, const std::vector<MemoryWindow> &private_ranges = {}
    );
};

void SramStorage::Unmap::operator()(std::byte *p) const noexcept { munmap(p, bytes); }

SramStorage::Mapping SramStorage::map(size_t bytes, int shared_fd) {
    if (!bytes) return {};
    void *base = mmap(
        nullptr, bytes, PROT_READ | PROT_WRITE, shared_fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, shared_fd, 0
    );
    if (base == MAP_FAILED) throw std::bad_alloc();
    return {static_cast<std::byte *>(base), Unmap{bytes}};
}

SramStorage::Mapping SramStorage::Session::map_shared(
    const File &file, size_t index, uint64_t session_offset, size_t bytes, uint64_t file_bytes, uint64_t file_offset,
    const std::vector<MemoryWindow> &private_ranges
) {
    struct Space {
        Mapping mapping;
        pid_t pid;
        std::map<std::tuple<uint64_t, uint64_t, uint64_t>, uint64_t> slices;
    };
    static std::mutex registry_mutex;
    static std::map<std::pair<uint64_t, uint64_t>, std::weak_ptr<Space>> registry;
    const uint64_t session_bytes = address.bytes;
    if (!bytes || session_offset > session_bytes || bytes > session_bytes - session_offset ||
        file_offset > file_bytes || bytes > file_bytes - file_offset)
        throw std::invalid_argument("invalid WSE session mapping extent");
    std::scoped_lock registry_lock(registry_mutex);
    auto &entry = registry[identity];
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
            address.base = reinterpret_cast<uint64_t>(base);
            if (ftruncate(meta.fd, slot(count)) || pwrite(meta.fd, &address, sizeof(address), 0) != sizeof(address)) {
                if (ftruncate(meta.fd, 0))
                    throw std::system_error(errno, std::generic_category(), "roll back WSE session address agreement");
                throw std::runtime_error("cannot publish WSE session address agreement");
            }
        }
        space = std::make_shared<Space>();
        space->mapping = std::move(reservation);
        space->pid = getpid();
        entry = space;
    }
    const auto current = backing(file, index, file_bytes);
    const auto key = std::make_tuple(current.device, current.inode, file_offset);
    auto *base = space->mapping.get() + session_offset;
    const auto existing = space->slices.find(key);
    if (existing == space->slices.end()) {
        if (mmap(base, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, file.fd, file_offset) == MAP_FAILED)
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
            const auto batcher_base = logical_align(old_end, std::max<uint64_t>(page, SRAM_ALIGNMENT));
            logical_add(batcher_base, DEFAULT_BATCHER_GM_BYTES);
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
    // GM, SRAM/sync per domain, Batcher per sorted Device, then the Batcher directory and logical capacity.
    address_ = {0, session_bytes, session_layout};
    batcher_slot_ = 1 + 2 * domains.size();
    Session session(*this, group, Session::Mode::Bind, label);
    const File gm(session.dir.fd, "gm", O_RDWR | O_CREAT, label + ": open GM");
    const auto info = gm.info();
    if (!S_ISREG(info.st_mode) || (info.st_size && uint64_t(info.st_size) != total))
        throw std::invalid_argument(label + ": incompatible global memory backing");
    global_ = stride ? session.map_shared(gm, 0, domain_offset, stride, total, home_ordinal * stride) : Mapping{};
    const auto base = reinterpret_cast<uint64_t>(global_.get());
    home_slot_ = 0;
    global_windows_ = {{domain_id, {base, bytes}, home_ordinal * stride}};
    device_id_ = device_id;
    domain_stride_ = total_bytes_;
    const File sram(session.dir.fd, "sram-" + std::to_string(domain_id), O_RDWR | O_CREAT, "open WSE domain SRAM");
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
    domain_sram_ = session.map_shared(
        sram, 1 + 2 * home_ordinal, domain_offset + stride, domain_sram_bytes, domain_sram_bytes, 0, private_ranges
    );
    const File sync(
        session.dir.fd, "sync-" + std::to_string(domain_id), O_RDWR | O_CREAT, "open WSE domain synchronization"
    );
    std::vector<MemoryWindow> private_sync;
    for (uint32_t slot = 0; slot < DEVICES_PER_GM_DOMAIN; ++slot) {
        if (!active_device_locked(domain_id * DEVICES_PER_GM_DOMAIN + slot))
            private_sync.push_back({slot * sync_stride, sync_stride});
        else if (DEFAULT_CALENDAR_SYNC_BYTES)
            private_sync.push_back({slot * sync_stride + DEFAULT_KERNEL_SYNC_BYTES, DEFAULT_CALENDAR_SYNC_BYTES});
    }
    domain_sync_ = session.map_shared(
        sync, 2 + 2 * home_ordinal, domain_offset + stride + domain_sram_bytes, domain_sync_bytes, domain_sync_bytes, 0,
        private_sync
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

SramStorage::Mapping SramStorage::map_batcher(int fd) const {
    return map_process_alias(batcher_mapping_bytes_, fd, 0, PROT_READ | PROT_WRITE, "map WSE Batcher GM");
}

void SramStorage::initialize_batcher_locked() {
    if (!batcher_mapping_bytes_ || batcher_ || !has_logical_addressing_locked() ||
        (group_ && group_->role != DeviceGroup::Role::Owner))
        return;
    if (!group_) {
        batcher_ = map_batcher(-1);
        return;
    }
    const Session session(*this, *group_, Session::Mode::Owner);
    const auto &devices = group_->devices;
    const auto index = std::lower_bound(devices.begin(), devices.end(), group_->device_id) - devices.begin();
    const auto slot = batcher_slot_ + index;
    if (session.record(slot).bytes) throw std::invalid_argument("duplicate WSE Batcher GM owner");
    const auto path = "batcher-" + std::to_string(device_id_);
    const File file(session.dir.fd, path, O_RDWR | O_CREAT | O_EXCL, "create WSE Batcher GM backing");
    auto rollback = RAIIScopeGuard([&] {
        unlinkat(session.dir.fd, path.c_str(), 0);
    });
    if (ftruncate(file.fd, batcher_mapping_bytes_))
        throw std::system_error(errno, std::generic_category(), "size WSE Batcher GM backing");
    auto mapping = map_batcher(file.fd);
    session.backing(file, slot, batcher_mapping_bytes_);
    batcher_ = std::move(mapping);
    rollback.dismiss();
}

void SramStorage::prepare_peer_batchers() {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    if (!batcher_ || !group_ || peer_batchers_.size() + 1 == group_->devices.size()) return;
    const Session session(*this, *group_, Session::Mode::Peer);
    const auto &devices = group_->devices;
    std::map<uint32_t, Mapping> peers;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == group_->device_id) continue;
        const File file(
            session.dir.fd, "batcher-" + std::to_string(devices[i]), O_RDWR, "open WSE Batcher peer backing"
        );
        session.backing(file, batcher_slot_ + i, batcher_mapping_bytes_);
        peers.emplace(devices[i], map_batcher(file.fd));
    }
    peer_batchers_ = std::move(peers);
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
MemoryWindow SramStorage::batcher_window() const {
    std::scoped_lock lock(mutex_);
    if (!local_) throw std::logic_error("WSE fixed memory is not initialized");
    return batcher_ ? MemoryWindow{reinterpret_cast<uint64_t>(batcher_.get()), DEFAULT_BATCHER_GM_BYTES} :
                      MemoryWindow{};
}
MemoryWindow SramStorage::peer_batcher_window(uint32_t device) const {
    std::scoped_lock lock(mutex_);
    if (!local_ || !batcher_) throw std::logic_error("WSE Batcher GM is not initialized");
    const auto peer = peer_batchers_.find(device);
    if (peer == peer_batchers_.end()) throw std::invalid_argument("WSE Batcher peer mapping is not prepared");
    return {reinterpret_cast<uint64_t>(peer->second.get()), DEFAULT_BATCHER_GM_BYTES};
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
    const File gm(AT_FDCWD, group_->directory + "/gm", O_RDONLY, "open source GM for import");
    const auto info = gm.info();
    if (!S_ISREG(info.st_mode) || uint64_t(info.st_size) != domains.size() * stride || !global_backing_ ||
        uint64_t(info.st_dev) != global_backing_->file_device || uint64_t(info.st_ino) != global_backing_->file_inode)
        throw std::invalid_argument("source GM backing differs from Worker topology or session identity");
    auto mapping = map_process_alias(bytes, gm.fd, file_offset, PROT_READ, "map bounded source GM");
    const MemoryWindow window{reinterpret_cast<uint64_t>(mapping.get()), bytes};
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
