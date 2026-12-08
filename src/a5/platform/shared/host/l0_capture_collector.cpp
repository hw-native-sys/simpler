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

#include "host/l0_capture_collector.h"

#include <dlfcn.h>
#include <unistd.h>

#include <driver/ascend_hal_base.h>
#include <runtime/rt.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <utility>

#include "call_config.h"
#include "common/acl_hal_device.h"
#include "common/unified_log.h"
#include "host/profiling_copy.h"
#include "host/aligned_allocation.h"
#include "host/raii_scope_guard.h"

static_assert(
    (static_cast<uint64_t>(CallConfig::kMaxCoreSwimlaneRingSizeMiB) << 20) + L0_DFX_TAIL_HEADROOM_BYTES <= UINT32_MAX
);

bool L0RingSize::valid() const { return mib > 0 && mib <= CallConfig::kMaxCoreSwimlaneRingSizeMiB; }

static constexpr std::array<unsigned int, 6> kL0MonitoredClusters = {0, 9, 17, 18, 27, 35};
static constexpr unsigned int kL0ChannelFirst = 11;
static constexpr unsigned int kL0SubCoresPerCluster = 3;

struct L0BiuPerfUserData {
    uint32_t header_size;
    uint32_t mode;
    uint32_t sub_core;
    uint32_t cluster;
};
static_assert(sizeof(L0BiuPerfUserData) == 16);

L0CaptureSession::~L0CaptureSession() { reset(); }

int L0CaptureChannels::open(int device_id) {
    if (device_id < 0 || channels_unresolved_) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (active()) return logical_device_id_ == device_id ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
    logical_device_id_ = device_id;
    hal_device_id_ = static_cast<int>(pto::acl_to_hal_device_id(device_id));
    const int rc = start_channels();
    if (rc == 0) return 0;
    const int stop_rc = close();
    return stop_rc == 0 ? rc : stop_rc;
}

int L0CaptureChannels::start_channels() {
    channels_started_.reserve(kL0MonitoredClusters.size() * kL0SubCoresPerCluster);
    hal_handle_ = dlopen("libascend_hal.so", RTLD_NOW | RTLD_LOCAL);
    if (hal_handle_ == nullptr) {
        LOG_ERROR("Core Swimlane: dlopen(libascend_hal.so) failed: %s", dlerror());
        return -1;
    }
    prof_start_ = reinterpret_cast<decltype(prof_start_)>(dlsym(hal_handle_, "prof_drv_start"));
    prof_stop_ = reinterpret_cast<decltype(prof_stop_)>(dlsym(hal_handle_, "prof_stop"));
    if (prof_start_ == nullptr || prof_stop_ == nullptr) {
        LOG_ERROR("Core Swimlane: driver profiling symbols are unavailable");
        return -1;
    }
    // Match the CANN BIU parser: ordinary word deltas are AI core cycles,
    // while START_STAMP is in the system-counter domain. HAL reports rated
    // AI core frequencies in MHz. Missing metadata must not drop raw bytes.
    auto get_info = reinterpret_cast<decltype(&halGetDeviceInfo)>(dlsym(hal_handle_, "halGetDeviceInfo"));
    if (get_info != nullptr) {
        const auto frequency_hz = [&](int32_t module) -> uint64_t {
            int64_t mhz = 0;
            if (get_info(static_cast<uint32_t>(hal_device_id_), module, INFO_TYPE_FREQUE, &mhz) != 0 || mhz < 100 ||
                mhz > 10000)
                return 0;
            return static_cast<uint64_t>(mhz) * 1000000ull;
        };
        aic_frequency_hz_ = frequency_hz(MODULE_TYPE_AICORE);
        aiv_frequency_hz_ = frequency_hz(MODULE_TYPE_VECTOR_CORE);
    }
    for (size_t group = 0; group < kL0MonitoredClusters.size(); ++group) {
        for (unsigned int sub = 0; sub < kL0SubCoresPerCluster; ++sub) {
            L0BiuPerfUserData user{sizeof(L0BiuPerfUserData), 0, sub, kL0MonitoredClusters[group]};
            prof_start_para para{};
            para.channel_type = static_cast<PROF_CHANNEL_TYPE>(0);
            para.sample_period = 0;
            para.real_time = 1;
            para.user_data = &user;
            para.user_data_size = sizeof(user);
            const unsigned int channel = kL0ChannelFirst + group * kL0SubCoresPerCluster + sub;
            const int rc = prof_start_(static_cast<unsigned int>(hal_device_id_), channel, &para);
            if (rc != 0) {
                LOG_ERROR("Core Swimlane: prof_drv_start channel=%u failed: %d", channel, rc);
                return rc;
            }
            channels_started_.push_back(channel);
        }
    }
    return 0;
}

int L0CaptureChannels::close(bool abandon) noexcept {
    int result = 0;
    if (abandon && !channels_started_.empty()) channels_unresolved_ = true;
    if (!channels_unresolved_ && prof_stop_ != nullptr) {
        for (auto it = channels_started_.rbegin(); it != channels_started_.rend(); ++it) {
            const int rc = prof_stop_(static_cast<unsigned int>(hal_device_id_), *it);
            if (rc != 0) {
                LOG_ERROR("Core Swimlane: prof_stop channel=%u failed: %d", *it, rc);
                result = rc;
                // A failed stop may mean the device is poisoned; leave the
                // remaining channels for the device reset.
                break;
            }
        }
    }
    if (result != 0) channels_unresolved_ = true;
    channels_started_.clear();
    prof_start_ = nullptr;
    prof_stop_ = nullptr;
    if (hal_handle_ != nullptr) dlclose(hal_handle_);
    hal_handle_ = nullptr;
    hal_device_id_ = logical_device_id_ = -1;
    aic_frequency_hz_ = aiv_frequency_hz_ = 0;
    return result;
}

int L0CaptureSession::reset(bool abandon) noexcept {
    int rc = 0;
    if (!abandon && !device_io_failed_ && free_) {
        const auto release = [&](void *ptr) {
            if (ptr != nullptr && rc == 0) rc = free_(ptr);
        };
        release(snapshots_);
        release(end_snapshots_);
        release(addr_table_);
        if (owns_rings_) {
            for (void *buffer : buffers_)
                release(buffer);
        }
    }
    snapshots_ = nullptr;
    end_snapshots_ = nullptr;
    addr_table_ = nullptr;
    buffers_.clear();
    if (rc != 0) device_io_failed_ = true;
    configured_snapshots_.clear();
    terminal_snapshots_.clear();
    device_id_ = -1;
    run_epoch_ = 0;
    reg_addr_table_ = 0;
    free_ = {};
    return rc;
}

int L0CaptureSession::reserve(
    int device_id, int core_count, L0RingSize size, Alloc alloc, Free free, const std::vector<void *> *paired_rings
) {
    if (!size.valid() || (paired_rings && paired_rings->size() != static_cast<size_t>(core_count)))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (active() || device_io_failed_ || device_id < 0 || core_count <= 0 || core_count > PLATFORM_MAX_CORES ||
        !alloc || !free) {
        return -1;
    }
    device_id_ = device_id;
    ring_size_ = size;
    owns_rings_ = paired_rings == nullptr;
    free_ = std::move(free);
    buffers_.reserve(static_cast<size_t>(core_count));
    const auto allocation_failed = [&](int rc) {
        device_io_failed_ = rc != SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        const int release_rc = reset(device_io_failed_);
        return release_rc != 0 ? release_rc : rc;
    };
    for (int i = 0; i < core_count; ++i) {
        void *buffer = nullptr;
        if (paired_rings) {
            buffer = (*paired_rings)[i];
            if (!buffer) return allocation_failed(PTO_RUNTIME_ERR_INVALID_STATE);
        } else if (const int rc = alloc(size.capacity(), buffer); rc != 0) {
            LOG_ERROR(
                "Core Swimlane: allocation of %u bytes for GM ring %d/%d failed: %d", size.capacity(), i + 1,
                core_count, rc
            );
            return allocation_failed(rc);
        }
        buffers_.push_back(buffer);
        if (const int rc = rtMemset(buffer, size.capacity(), 0xDD, size.capacity()); rc != 0) {
            LOG_ERROR("Core Swimlane: rtMemset GM buffer %d/%d failed: %d", i, core_count, rc);
            device_io_failed_ = true;
            reset(/*abandon_device_resources=*/true);
            return rc;
        }
    }

    const size_t table_bytes = buffers_.size() * sizeof(uint64_t);
    int rc = alloc(table_bytes, addr_table_);
    if (rc == 0) rc = alloc(buffers_.size() * sizeof(L0CoreRegSnapshot), snapshots_);
    if (rc == 0) rc = alloc(buffers_.size() * sizeof(L0CoreEndSnapshot), end_snapshots_);
    if (rc != 0) return allocation_failed(rc);
    std::vector<uint64_t> addresses;
    addresses.reserve(buffers_.size());
    for (void *buffer : buffers_)
        addresses.push_back(reinterpret_cast<uint64_t>(buffer));
    const int io_rc = profiling_copy_to_device(addr_table_, addresses.data(), table_bytes);
    if (io_rc != 0) {
        device_io_failed_ = true;
        return io_rc;
    }
    return 0;
}

int L0CaptureSession::reset_epoch(uint64_t run_epoch, uint64_t register_table) {
    if (!active() || device_io_failed_ || register_table == 0) return PTO_RUNTIME_ERR_INVALID_STATE;
    reg_addr_table_ = register_table;
    run_epoch_ = run_epoch;
    configured_snapshots_.clear();
    terminal_snapshots_.clear();
    int io_rc = rtMemset(
        snapshots_, buffers_.size() * sizeof(L0CoreRegSnapshot), 0, buffers_.size() * sizeof(L0CoreRegSnapshot)
    );
    if (io_rc == 0) {
        io_rc = rtMemset(
            end_snapshots_, buffers_.size() * sizeof(L0CoreEndSnapshot), 0, buffers_.size() * sizeof(L0CoreEndSnapshot)
        );
    }
    if (io_rc != 0) {
        LOG_ERROR("Core Swimlane: device initialization I/O failed: %d", io_rc);
        device_io_failed_ = true;
        reset(/*abandon_device_resources=*/true);
        return io_rc;
    }
    return 0;
}

L0ConfigArgs L0CaptureSession::config_args(uint64_t dfx_shm) const {
    return L0ConfigArgs{
        reg_addr_table_,
        reinterpret_cast<uint64_t>(addr_table_),
        reinterpret_cast<uint64_t>(snapshots_),
        reinterpret_cast<uint64_t>(end_snapshots_),
        dfx_shm,
        run_epoch_,
        static_cast<uint32_t>(buffers_.size()),
        ring_size_.length(),
        ring_size_.capacity(),
        0
    };
}

int L0CaptureSession::read_terminal_snapshot(const std::atomic<bool> *abandon) {
    if (!active() || device_io_failed_ || end_snapshots_ == nullptr || snapshots_ == nullptr) return -1;
    // The config snapshot is read back here, at terminal time, so the config
    // launch itself needs no sync: the config payload has long finished by now.
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    configured_snapshots_.resize(buffers_.size());
    const int config_rc = profiling_copy_from_device(
        configured_snapshots_.data(), snapshots_, configured_snapshots_.size() * sizeof(L0CoreRegSnapshot)
    );
    if (config_rc != 0) {
        device_io_failed_ = true;
        return config_rc;
    }
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    terminal_snapshots_.resize(buffers_.size());
    const int terminal_rc = profiling_copy_from_device(
        terminal_snapshots_.data(), end_snapshots_, terminal_snapshots_.size() * sizeof(L0CoreEndSnapshot)
    );
    if (terminal_rc != 0) {
        terminal_snapshots_.clear();
        device_io_failed_ = true;
    }
    return terminal_rc;
}

bool L0CaptureSession::copied_snapshots(size_t core, L0CoreRegSnapshot &start, L0CoreEndSnapshot &end) const {
    if (core >= configured_snapshots_.size() || core >= terminal_snapshots_.size()) return false;
    start = configured_snapshots_[core];
    end = terminal_snapshots_[core];
    return true;
}

bool L0CaptureSession::terminal_range(size_t core, L0RingRange *range) const {
    if (range == nullptr || core >= configured_snapshots_.size() || core >= terminal_snapshots_.size()) return false;
    const auto &start = configured_snapshots_[core];
    const auto &end = terminal_snapshots_[core];
    *range = {};
    const bool unavailable = l0_slot_unavailable(start);
    const uint32_t expected = unavailable ? L0_DFX_STATUS_UNAVAILABLE : L0_DFX_STATUS_STAGED;
    if (end.reserved != expected) {
        LOG_ERROR("Core Swimlane terminal core=%zu status=%u expected=%u", core, end.reserved, expected);
        return false;
    }
    if (unavailable) return true;
    if (start.preflight_status == L0_DFX_PREFLIGHT_LIVE_MEASURED) {
        *range = l0_continuous_ring_range(start, end, ring_size_.length(), ring_size_.capacity());
    } else {
        *range = l0_plan_ring_range(
            start.initial_wptr, start.initial_samp_wrt, end.samp_wrt, end.wptr, ring_size_.length(),
            ring_size_.capacity()
        );
    }
    return range->trustworthy();
}

// Device address from a device base pointer plus a byte offset, without
// dereferencing device memory on the host.
static inline const volatile void *l0_device_offset(const void *base, size_t off) {
    return reinterpret_cast<const volatile void *>(reinterpret_cast<uintptr_t>(base) + off);
}

int L0CaptureCollector::reserve_slot(
    int device_id, int core_count, L0RingSize size, Alloc alloc_cb, Free free_cb,
    const std::vector<void *> *paired_rings
) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (device_io_failed() || !alloc_cb || !free_cb) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (session_.active()) {
        return session_.device_id() == device_id && session_.buffers().size() == static_cast<size_t>(core_count) &&
                       session_.ring_size().mib == size.mib ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    }
    int rc;
    try {
        free_ = std::move(free_cb);
        rc = session_.reserve(device_id, core_count, size, alloc_cb, free_, paired_rings);
        if (rc == 0) {
            shm_size_ = l0_dfx_data_size(static_cast<uint32_t>(core_count));
            shm_host_.reset(static_cast<uint8_t *>(simpler::platform::aligned_host_alloc(shm_size_)));
            rc = shm_host_ ? alloc_cb(shm_size_, shm_dev_) : SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
            if (rc == 0) return 0;
            if (rc != SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE) device_io_failed_.store(true);
        }
    } catch (const std::bad_alloc &) {
        rc = SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    } catch (const std::exception &error) {
        LOG_WARN("Core Swimlane allocation failed: %s", error.what());
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    const int release_rc = release_capture(false);
    return release_rc != 0 ? release_rc : rc;
}

int L0CaptureCollector::prepare_slot(const NativeRunIdentity &identity, uint64_t register_table) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (capture_owner_ || !session_.active() || device_io_failed()) return PTO_RUNTIME_ERR_INVALID_STATE;
    int rc = session_.reset_epoch(identity.run_epoch, register_table);
    if (session_.device_io_failed()) device_io_failed_.store(true);
    if (rc == 0) rc = reset_shm();
    if (rc == 0) capture_owner_ = identity;
    return rc;
}

int L0CaptureCollector::configure_run(
    const NativeRunIdentity &identity, const std::function<int(L0ConfigArgs &)> &launch
) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (!capture_owner_ || *capture_owner_ != identity || output_dir_.empty()) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto config = session_.config_args(reinterpret_cast<uint64_t>(shm_dev_));
    // Paired backing stays pinned to session stop, even after this run retires.
    // A callback that throws after submitting the config leaves its producer unconfirmed.
    const bool previously_submitted = terminal_pending_;
    terminal_pending_ = true;
    const int rc = launch(config);
    if (rc != 0) terminal_pending_ = previously_submitted;
    else
        continuous_ =
            config.reuse_l0_layout == L0_CONFIG_CONTINUOUS_FIRST || config.reuse_l0_layout == L0_CONFIG_CONTINUOUS_NEXT;
    return rc;
}

int L0CaptureCollector::start_slot(
    const NativeRunIdentity &identity, const std::string &output_prefix, const L0CaptureChannels &channels
) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (!capture_owner_ || *capture_owner_ != identity || !channels.active()) return PTO_RUNTIME_ERR_INVALID_STATE;
    output_dir_ =
        std::filesystem::path(output_prefix) / "core_swimlane" / "raw" / ("run_" + std::to_string(identity.run_epoch));
    aic_frequency_hz_ = channels.aic_frequency_hz();
    aiv_frequency_hz_ = channels.aiv_frequency_hz();
    return 0;
}

int L0CaptureCollector::collect_slot(const NativeRunIdentity &identity, const std::atomic<bool> *abandon) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (!capture_owner_ || *capture_owner_ != identity || !terminal_pending_) return PTO_RUNTIME_ERR_INVALID_STATE;
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        if (!abandon || !abandon->load()) rc = collect_retired_buffers(abandon);
    } catch (const std::exception &error) {
        LOG_WARN("Core Swimlane collection failed: %s", error.what());
        rc = PTO_RUNTIME_ERR_INTERNAL;
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (terminal_pending_ || session_.device_io_failed() || (abandon && abandon->load())) {
        device_io_failed_.store(true);
        if (rc == 0) rc = PTO_RUNTIME_ERR_INVALID_STATE;
    }
    end_epoch();
    return rc;
}

bool L0CaptureCollector::terminal_observed(const L0BufferState &state) const {
    return continuous_ ? state.run_retired == 1 : state.producer_stopped == 1;
}

int L0CaptureCollector::collect_retired_buffers(const std::atomic<bool> *abandon) {
    int rc = copy_from_device(shm_host_.get(), shm_dev_, shm_size_);
    if (rc != 0) return rc;
    // Each fresh per-core terminal belongs to the current metadata slot.
    terminal_pending_ = false;
    for (uint32_t core = 0; core < session_.buffers().size(); ++core) {
        auto *state = l0_dfx_state(shm_host_.get(), core);
        if (!terminal_observed(*state)) terminal_pending_ = true;
        if (state->core_type != L0_DFX_CORE_TYPE_AIC && state->core_type != L0_DFX_CORE_TYPE_AIV)
            state->core_type = L0_DFX_CORE_TYPE_UNKNOWN;
    }
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    std::error_code ec;
    std::filesystem::create_directories(output_dir_, ec);
    if (ec) return PTO_RUNTIME_ERR_INTERNAL;
    auto staged_path = (output_dir_ / ".core_swimlane.bin.XXXXXX").string();
    const int fd = ::mkstemp(staged_path.data());
    if (fd < 0) return PTO_RUNTIME_ERR_INTERNAL;
    const RAIIScopeGuard discard_staged([&] {
        std::error_code ignored;
        std::filesystem::remove(staged_path, ignored);
    });
    if (::close(fd) != 0) return PTO_RUNTIME_ERR_INTERNAL;
    std::ofstream output(staged_path, std::ios::binary | std::ios::trunc);
    if (!output) return PTO_RUNTIME_ERR_INTERNAL;
    outputs_.resize(session_.buffers().size());
    rc = terminal_pending_ ? PTO_RUNTIME_ERR_INVALID_STATE : session_.read_terminal_snapshot(abandon);
    if (rc == 0) rc = copy_terminal_ranges(output, abandon);
    const bool complete = write_capture_metadata(output, rc == 0);
    output.close();
    if (output) std::filesystem::rename(staged_path, output_dir_ / "core_swimlane.bin", ec);
    if (rc != 0) return rc;
    return output && !ec && complete ? 0 : PTO_RUNTIME_ERR_INTERNAL;
}

int L0CaptureCollector::withdraw_slot(const NativeRunIdentity &identity, bool session_stopped) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (!capture_owner_ || *capture_owner_ != identity) return 0;
    // A submitted config may have enabled DMA even if the run itself failed.
    if (terminal_pending_ && !session_stopped) device_io_failed_.store(true);
    end_epoch();
    return device_io_failed() ? PTO_RUNTIME_ERR_INVALID_STATE : 0;
}

void L0CaptureCollector::end_epoch() {
    outputs_.clear();
    output_dir_.clear();
    output_failed_ = false;
    terminal_pending_ = false;
    continuous_ = false;
    capture_owner_.reset();
}

void L0CaptureCollector::finalize_capture(bool abandon_device_resources) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (session_.active() || shm_dev_ != nullptr) release_capture(abandon_device_resources);
}

int L0CaptureCollector::release_capture(bool abandon_device_resources) {
    const bool abandon =
        abandon_device_resources || terminal_pending_ || device_io_failed() || session_.device_io_failed();
    int rc = session_.reset(abandon);
    if (shm_dev_ != nullptr && !abandon && rc == 0) rc = free_(shm_dev_);
    if (rc != 0 || abandon) device_io_failed_.store(true);
    shm_dev_ = nullptr;
    shm_host_.reset();
    free_ = {};
    end_epoch();
    return rc;
}

int L0CaptureCollector::copy_to_device(volatile void *destination, const void *source, size_t bytes) {
    if (device_io_failed()) return -1;
    const int rc = profiling_copy_to_device(destination, source, bytes);
    if (rc != 0) {
        device_io_failed_.store(true, std::memory_order_release);
        output_failed_ = true;
    }
    return rc;
}

int L0CaptureCollector::copy_from_device(volatile void *destination, const volatile void *source, size_t bytes) {
    if (device_io_failed()) return -1;
    const int rc = profiling_copy_from_device(destination, source, bytes);
    if (rc != 0) {
        device_io_failed_.store(true, std::memory_order_release);
        output_failed_ = true;
    }
    return rc;
}

int L0CaptureCollector::reset_shm() {
    const auto num_cores = static_cast<uint32_t>(session_.buffers().size());
    std::memset(shm_host_.get(), 0, shm_size_);
    auto *header = reinterpret_cast<L0DataHeader *>(shm_host_.get());
    header->config = session_.config_args(reinterpret_cast<uint64_t>(shm_dev_));
    for (uint32_t core = 0; core < num_cores; ++core)
        l0_dfx_state(shm_host_.get(), core)->physical_core_id = core;
    return copy_to_device(shm_dev_, shm_host_.get(), shm_size_);
}

int L0CaptureCollector::copy_terminal_ranges(std::ostream &output, const std::atomic<bool> *abandon) {
    std::vector<uint8_t> bytes;
    for (uint32_t core = 0; core < outputs_.size(); ++core) {
        auto *state = l0_dfx_state(shm_host_.get(), core);
        L0RingRange range{};
        if (!session_.terminal_range(core, &range) || !terminal_observed(*state) ||
            state->capture_error != L0_DFX_CAPTURE_OK) {
            output_failed_ = true;
            LOG_WARN(
                "Core Swimlane data missing for physical core %u: stopped=%u capture_error=%u", core,
                state->producer_stopped, state->capture_error
            );
            continue;
        }
        if (range.bytes != 0 && state->core_type == L0_DFX_CORE_TYPE_UNKNOWN) {
            output_failed_ = true;
            LOG_WARN("Core Swimlane data missing for physical core %u: unknown core type", core);
            continue;
        }
        bytes.resize(range.bytes);
        const auto *ring = session_.buffers()[core];
        if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (range.first_bytes != 0) {
            const int rc = copy_from_device(bytes.data(), l0_device_offset(ring, range.start), range.first_bytes);
            if (rc != 0) return rc;
        }
        if (range.second_bytes != 0) {
            if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
            const int rc =
                copy_from_device(bytes.data() + range.first_bytes, l0_device_offset(ring, 0), range.second_bytes);
            if (rc != 0) return rc;
        }
        if (continuous_ && state->core_type != L0_DFX_CORE_TYPE_UNKNOWN) {
            // This slot cannot be reused until publication. If the producer
            // revisited the captured bytes, it crossed the guard in the gap.
            const uint32_t guard = l0_readback_guard_offset(range.start, session_.ring_size().length());
            uint32_t observed = 0;
            if (guard != UINT32_MAX && guard >= range.second_bytes &&
                (guard < range.start || guard - range.start >= range.first_bytes)) {
                if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
                const int rc = copy_from_device(&observed, l0_device_offset(ring, guard), sizeof(observed));
                if (rc != 0) return rc;
            }
            if (observed != L0_DFX_READBACK_GUARD) {
                state->capture_error = L0_DFX_CAPTURE_READBACK_UNVERIFIED;
                output_failed_ = true;
                continue;
            }
        }
        if (range.bytes != 0) {
            output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(range.bytes));
            if (!output) return PTO_RUNTIME_ERR_INTERNAL;
        }
        outputs_[core] = {range.bytes, true};
    }
    return 0;
}

bool L0CaptureCollector::write_capture_metadata(std::ostream &output, bool copy_ok) const {
    if (!output) return false;
    bool complete = !output_failed_ && copy_ok;
    uint64_t raw_bytes = 0;
    for (const auto &out : outputs_) {
        if (!out.complete) complete = false;
        raw_bytes += out.bytes;
    }
    std::ostringstream manifest;
    manifest << "{\n  \"run_epoch\": " << session_.run_epoch() << ",\n  \"capture_mode\": \""
             << (continuous_ ? "continuous" : "stopped") << "\""
             << ",\n  \"range_semantics\": \"" << (continuous_ ? "best_effort" : "stopped") << "\""
             << ",\n  \"system_counter_frequency_hz\": " << PLATFORM_PROF_SYS_CNT_FREQ
             << ",\n  \"aic_frequency_hz\": " << aic_frequency_hz_ << ",\n  \"aiv_frequency_hz\": " << aiv_frequency_hz_
             << ",\n  \"cores\": [\n";
    for (size_t core = 0; core < outputs_.size(); ++core) {
        const auto *state = l0_dfx_state(shm_host_.get(), static_cast<uint32_t>(core));
        if (core != 0) manifest << ",\n";
        manifest << "    {\"physical_core_id\": " << core << ", \"raw_bytes\": " << outputs_[core].bytes
                 << ", \"core_type\": " << state->core_type << ", \"producer_stopped\": " << state->producer_stopped
                 << ", \"run_retired\": " << state->run_retired << ", \"capture_error\": " << state->capture_error;
        L0CoreRegSnapshot start;
        L0CoreEndSnapshot end;
        if (continuous_ && session_.copied_snapshots(core, start, end)) {
            manifest << ", \"preflight_status\": " << start.preflight_status
                     << ", \"terminal_status\": " << end.reserved;
            if (start.preflight_status == L0_DFX_PREFLIGHT_LIVE_MEASURED ||
                start.preflight_status == L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED) {
                manifest << ", \"initial_wptr\": " << start.initial_wptr
                         << ", \"initial_samp_wrt\": " << start.initial_samp_wrt
                         << ", \"initial_samp_wrt_after\": " << start.initial_samp_wrt_after
                         << ", \"end_wptr\": " << end.wptr << ", \"end_samp_wrt_before\": " << end.samp_wrt_before
                         << ", \"end_samp_wrt\": " << end.samp_wrt;
                if (!outputs_[core].complete) {
                    LOG_WARN(
                        "Core Swimlane run=%llu core=%zu incomplete live window: preflight=%u terminal=%u "
                        "initial_wptr=%u "
                        "initial_samp_wrt=%u..%u end_wptr=%u end_samp_wrt=%u..%u",
                        static_cast<unsigned long long>(session_.run_epoch()), core, start.preflight_status,
                        end.reserved, start.initial_wptr, start.initial_samp_wrt, start.initial_samp_wrt_after,
                        end.wptr, end.samp_wrt_before, end.samp_wrt
                    );
                }
            }
        }
        manifest << ", \"capture_complete\": " << (outputs_[core].complete ? "true" : "false") << "}";
    }
    const bool capture_complete = complete && raw_bytes != 0;
    manifest << "\n  ],\n  \"capture_complete\": " << (capture_complete ? "true" : "false")
             << ",\n  \"raw_transport_complete\": " << (complete ? "true" : "false") << "\n}\n";
    // Core payloads follow the order of the metadata array. The trailer locates
    // the JSON without scanning past the potentially large hardware samples.
    const std::string metadata = manifest.str();
    uint64_t size = metadata.size();
    std::array<char, sizeof(size)> length{};
    for (auto &byte : length) {
        byte = static_cast<char>(size & 0xff);
        size >>= 8;
    }
    output.write(metadata.data(), static_cast<std::streamsize>(metadata.size()));
    output.write(length.data(), length.size());
    output.write("CSWIM001", 8);
    return capture_complete;
}
