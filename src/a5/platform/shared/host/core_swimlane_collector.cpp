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

#include "host/dfx_execution_publish.h"
#include "host/core_swimlane_collector.h"

#include "common/dfx_execution.h"

#include <dlfcn.h>
#include <unistd.h>

#include <driver/ascend_hal_base.h>
#include <runtime/rt.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <future>
#include <new>
#include <sstream>
#include <utility>

#include "call_config.h"
#include "common/acl_hal_device.h"
#include "common/unified_log.h"
#include "host/profiling_copy.h"
#include "runtime_status/error_codes.h"
#include "host/aligned_allocation.h"
#include "host/raii_scope_guard.h"

static_assert(
    (static_cast<uint64_t>(CallConfig::kMaxCoreSwimlaneRingSizeMiB) << 20) + CORE_SWIMLANE_TAIL_HEADROOM_BYTES <=
    UINT32_MAX
);

bool CoreSwimlaneRingSize::valid() const { return mib > 0 && mib <= CallConfig::kMaxCoreSwimlaneRingSizeMiB; }

static constexpr std::array<unsigned int, 6> kCoreSwimlaneMonitoredClusters = {0, 9, 17, 18, 27, 35};
static constexpr unsigned int kCoreSwimlaneChannelFirst = 11;
static constexpr unsigned int kCoreSwimlaneSubCoresPerCluster = 3;

struct CoreSwimlaneBiuPerfUserData {
    uint32_t header_size;
    uint32_t mode;
    uint32_t sub_core;
    uint32_t cluster;
};
static_assert(sizeof(CoreSwimlaneBiuPerfUserData) == 16);

CoreSwimlaneSession::~CoreSwimlaneSession() { reset(); }

int CoreSwimlaneChannels::open(int device_id) {
    if (device_id < 0 || channels_unresolved_) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (active()) return logical_device_id_ == device_id ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
    logical_device_id_ = device_id;
    hal_device_id_ = static_cast<int>(pto::acl_to_hal_device_id(device_id));
    const int rc = start_channels();
    if (rc == 0) return 0;
    const int stop_rc = close();
    return stop_rc == 0 ? rc : stop_rc;
}

int CoreSwimlaneChannels::start_channels() {
    channels_started_.reserve(kCoreSwimlaneMonitoredClusters.size() * kCoreSwimlaneSubCoresPerCluster);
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
    for (size_t group = 0; group < kCoreSwimlaneMonitoredClusters.size(); ++group) {
        for (unsigned int sub = 0; sub < kCoreSwimlaneSubCoresPerCluster; ++sub) {
            CoreSwimlaneBiuPerfUserData user{
                sizeof(CoreSwimlaneBiuPerfUserData), 0, sub, kCoreSwimlaneMonitoredClusters[group]
            };
            prof_start_para para{};
            para.channel_type = static_cast<PROF_CHANNEL_TYPE>(0);
            para.sample_period = 0;
            para.real_time = 1;
            para.user_data = &user;
            para.user_data_size = sizeof(user);
            const unsigned int channel = kCoreSwimlaneChannelFirst + group * kCoreSwimlaneSubCoresPerCluster + sub;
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

int CoreSwimlaneChannels::close(bool abandon) noexcept {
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

int CoreSwimlaneSession::reset(bool abandon) noexcept {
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
    reg_addr_table_ = 0;
    free_ = {};
    return rc;
}

int CoreSwimlaneSession::reserve(
    int device_id, int core_count, CoreSwimlaneRingSize size, Alloc alloc, Free free,
    const std::vector<void *> *paired_rings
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
    if (rc == 0) rc = alloc(buffers_.size() * sizeof(CoreSwimlaneStartSnapshot), snapshots_);
    if (rc == 0) rc = alloc(buffers_.size() * sizeof(CoreSwimlaneEndSnapshot), end_snapshots_);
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

CoreSwimlaneConfigArgs CoreSwimlaneSession::config_args(uint64_t dfx_shm) const {
    return CoreSwimlaneConfigArgs{
        reg_addr_table_,
        reinterpret_cast<uint64_t>(addr_table_),
        reinterpret_cast<uint64_t>(snapshots_),
        reinterpret_cast<uint64_t>(end_snapshots_),
        dfx_shm,
        0,
        static_cast<uint32_t>(buffers_.size()),
        ring_size_.length(),
        ring_size_.capacity(),
        CORE_SWIMLANE_CONFIG_INITIAL
    };
}

int CoreSwimlaneSession::read_terminal_snapshot(const std::atomic<bool> *abandon) {
    if (!active() || device_io_failed_ || end_snapshots_ == nullptr || snapshots_ == nullptr) return -1;
    // The config snapshot is read back here, at terminal time, so the config
    // launch itself needs no sync: the config payload has long finished by now.
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    configured_snapshots_.resize(buffers_.size());
    const int config_rc = profiling_copy_from_device(
        configured_snapshots_.data(), snapshots_, configured_snapshots_.size() * sizeof(CoreSwimlaneStartSnapshot)
    );
    if (config_rc != 0) {
        device_io_failed_ = true;
        return config_rc;
    }
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    terminal_snapshots_.resize(buffers_.size());
    const int terminal_rc = profiling_copy_from_device(
        terminal_snapshots_.data(), end_snapshots_, terminal_snapshots_.size() * sizeof(CoreSwimlaneEndSnapshot)
    );
    if (terminal_rc != 0) {
        terminal_snapshots_.clear();
        device_io_failed_ = true;
    }
    return terminal_rc;
}

bool CoreSwimlaneSession::copied_snapshots(
    size_t core, CoreSwimlaneStartSnapshot &start, CoreSwimlaneEndSnapshot &end
) const {
    if (core >= configured_snapshots_.size() || core >= terminal_snapshots_.size()) return false;
    start = configured_snapshots_[core];
    end = terminal_snapshots_[core];
    return true;
}

bool CoreSwimlaneSession::terminal_range(
    size_t core, CoreSwimlaneRingRange *range, const CoreSwimlaneCursor *consumed
) const {
    if (range == nullptr || core >= configured_snapshots_.size() || core >= terminal_snapshots_.size()) return false;
    const auto &start = configured_snapshots_[core];
    const auto &end = terminal_snapshots_[core];
    *range = {};
    const bool unavailable = core_swimlane_slot_unavailable(start);
    const uint32_t expected = unavailable ? CORE_SWIMLANE_STATUS_UNAVAILABLE : CORE_SWIMLANE_STATUS_STAGED;
    if (end.reserved != expected) {
        LOG_ERROR("Core Swimlane terminal core=%zu status=%u expected=%u", core, end.reserved, expected);
        return false;
    }
    if (unavailable) return true;
    if (consumed != nullptr) {
        *range = core_swimlane_gm_ring_range(consumed->wptr, end.wptr, ring_size_.length(), ring_size_.capacity());
    } else if (start.preflight_status == CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED) {
        *range = core_swimlane_gm_ring_range(start.initial_wptr, end.wptr, ring_size_.length(), ring_size_.capacity());
    } else {
        *range = core_swimlane_plan_ring_range(
            start.initial_wptr, start.initial_samp_wrt, end.samp_wrt, end.wptr, ring_size_.length(),
            ring_size_.capacity()
        );
    }
    return range->trustworthy();
}

// Device address from a device base pointer plus a byte offset, without
// dereferencing device memory on the host.
static inline const volatile void *core_swimlane_device_offset(const void *base, size_t off) {
    return reinterpret_cast<const volatile void *>(reinterpret_cast<uintptr_t>(base) + off);
}

int CoreSwimlaneCollector::reserve_slot(
    int device_id, int core_count, CoreSwimlaneRingSize size, Alloc alloc_cb, Free free_cb,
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
            shm_size_ = core_swimlane_data_size(static_cast<uint32_t>(core_count));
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

int CoreSwimlaneCollector::initialize_device_slot(uint64_t register_table, CoreSwimlaneConfigArgs &config) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (!session_.active() || device_io_failed()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (register_table == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    session_.set_register_table(register_table);
    config = session_.config_args(reinterpret_cast<uint64_t>(shm_dev_));
    return reset_shm();
}

int CoreSwimlaneCollector::collect_device_slot(
    uint64_t execution_sequence, uint64_t recording_key, const std::string &output_prefix,
    const CoreSwimlaneChannels &channels, bool continuous, const std::atomic<bool> *abandon
) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (execution_sequence == 0 || recording_key == 0 || !channels.active() || device_io_failed() ||
        terminal_pending_) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    terminal_pending_ = true;
    execution_sequence_ = execution_sequence;
    recording_key_ = recording_key;
    continuous_ = continuous;
    aic_frequency_hz_ = channels.aic_frequency_hz();
    aiv_frequency_hz_ = channels.aiv_frequency_hz();
    pause_live_drain();
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        output_dir_ = simpler::dfx::execution_directory(output_prefix, execution_sequence);
        if (!output_dir_.empty()) output_dir_ /= "core_swimlane";
        if (!abandon || !abandon->load()) rc = collect_retired_buffers(abandon);
    } catch (const std::exception &error) {
        LOG_WARN("Core Swimlane collection failed: %s", error.what());
    } catch (...) {}
    if (terminal_pending_ || session_.device_io_failed() || (abandon && abandon->load())) {
        device_io_failed_.store(true);
        if (rc == 0) rc = PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // Clear offers and acknowledgments before releasing the slot for reuse.
    if (!device_io_failed() && !live_.empty() && reset_shm(abandon) != 0) device_io_failed_.store(true);
    clear_output();
    return device_io_failed() && rc == 0 ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
}

bool CoreSwimlaneCollector::terminal_observed(const CoreSwimlaneBufferState &state) const {
    return continuous_ ? state.run_retired == 1 : state.producer_stopped == 1;
}

int CoreSwimlaneCollector::collect_retired_buffers(const std::atomic<bool> *abandon) {
    int rc = copy_from_device(shm_host_.get(), shm_dev_, shm_size_, abandon);
    if (rc != 0) return rc;
    if (reinterpret_cast<const CoreSwimlaneDataHeader *>(shm_host_.get())->config.execution_sequence !=
        execution_sequence_) {
        LOG_ERROR("Core Swimlane slot terminal belongs to a different execution");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // Each fresh per-core terminal belongs to the current metadata slot.
    terminal_pending_ = false;
    for (uint32_t core = 0; core < session_.buffers().size(); ++core) {
        auto *state = core_swimlane_buffer_state(shm_host_.get(), core);
        if (!terminal_observed(*state)) terminal_pending_ = true;
        if (state->core_type != CORE_SWIMLANE_CORE_TYPE_AIC && state->core_type != CORE_SWIMLANE_CORE_TYPE_AIV)
            state->core_type = CORE_SWIMLANE_CORE_TYPE_UNKNOWN;
    }
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    std::error_code ec;
    if (output_dir_.empty()) return PTO_RUNTIME_ERR_INTERNAL;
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
    bool published = false;
    if (output) published = ::link(staged_path.c_str(), (output_dir_ / "core_swimlane.bin").c_str()) == 0;
    if (rc != 0) return rc;
    return published && complete ? 0 : PTO_RUNTIME_ERR_INTERNAL;
}

void CoreSwimlaneCollector::clear_output() {
    for (auto &prefix : live_)
        prefix = {};
    outputs_.clear();
    output_dir_.clear();
    output_failed_ = false;
    terminal_pending_ = false;
    recording_key_ = 0;
    continuous_ = false;
    execution_sequence_ = 0;
}

void CoreSwimlaneCollector::finalize_capture(bool abandon_device_resources) {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (session_.active() || shm_dev_ != nullptr) release_capture(abandon_device_resources);
}

int CoreSwimlaneCollector::release_capture(bool abandon_device_resources) {
    stop_live_drain();
    live_.clear();
    const bool abandon =
        abandon_device_resources || terminal_pending_ || device_io_failed() || session_.device_io_failed();
    int rc = session_.reset(abandon);
    if (shm_dev_ != nullptr && !abandon && rc == 0) rc = free_(shm_dev_);
    if (rc != 0 || abandon) device_io_failed_.store(true);
    shm_dev_ = nullptr;
    shm_host_.reset();
    free_ = {};
    clear_output();
    return rc;
}

int CoreSwimlaneCollector::copy_to_device(
    volatile void *destination, const void *source, size_t bytes, const std::atomic<bool> *abandon
) {
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (device_io_failed()) return -1;
    const int rc = profiling_copy_to_device(destination, source, bytes);
    if (rc != 0) {
        device_io_failed_.store(true, std::memory_order_release);
        output_failed_ = true;
    }
    return rc;
}

int CoreSwimlaneCollector::copy_from_device(
    volatile void *destination, const volatile void *source, size_t bytes, const std::atomic<bool> *abandon
) {
    if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (device_io_failed()) return -1;
    const int rc = profiling_copy_from_device(destination, source, bytes);
    if (rc != 0) {
        device_io_failed_.store(true, std::memory_order_release);
        output_failed_ = true;
    }
    return rc;
}

int CoreSwimlaneCollector::reset_shm(const std::atomic<bool> *abandon) {
    const auto num_cores = static_cast<uint32_t>(session_.buffers().size());
    std::memset(shm_host_.get(), 0, shm_size_);
    auto *header = reinterpret_cast<CoreSwimlaneDataHeader *>(shm_host_.get());
    header->config = session_.config_args(reinterpret_cast<uint64_t>(shm_dev_));
    for (uint32_t core = 0; core < num_cores; ++core)
        core_swimlane_buffer_state(shm_host_.get(), core)->physical_core_id = core;
    return copy_to_device(shm_dev_, shm_host_.get(), shm_size_, abandon);
}

int CoreSwimlaneCollector::initialize_live_drain(
    const std::function<int()> &bind_thread, const std::atomic<bool> *abandon,
    const std::function<void()> &on_device_failure
) {
    if (drain_thread_.joinable() || !session_.active() || !bind_thread || device_io_failed())
        return PTO_RUNTIME_ERR_INVALID_STATE;
    drain_state_.store(DrainState::Idle);
    auto reader = [this, abandon](
                      std::promise<int> bound, const std::function<int()> &bind,
                      const std::function<void()> &notify_failure
                  ) {
        int rc = PTO_RUNTIME_ERR_INTERNAL;
        try {
            rc = bind();
        } catch (...) {
            LOG_ERROR("%s", "Core Swimlane live reader could not bind the device context");
        }
        bound.set_value(rc);
        if (rc != 0) return;
        std::unique_lock<std::mutex> lock(drain_mutex_);
        for (;;) {
            drain_changed_.wait(lock, [this] {
                return drain_state_.load() != DrainState::Idle;
            });
            if (drain_state_.load() == DrainState::Stopping) return;
            // A short run can retire before the reader wakes up.
            if (drain_state_.load() == DrainState::Active) {
                lock.unlock();
                try {
                    drain_live(abandon);
                } catch (const std::exception &error) {
                    LOG_ERROR("Core Swimlane live copy failed: %s", error.what());
                    output_failed_ = true;
                } catch (...) {
                    output_failed_ = true;
                }
                if (device_io_failed() && notify_failure) notify_failure();
                lock.lock();
                if (drain_state_.load() == DrainState::Stopping) return;
                // A new run can resume a free slot after drain_live saw Pausing
                // but before this thread reacquired the lock.
                if (drain_state_.load() == DrainState::Active && !output_failed_ && !device_io_failed() &&
                    !(abandon && abandon->load()))
                    continue;
            }
            drain_state_.store(DrainState::Idle);
            drain_changed_.notify_all();
        }
    };
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        live_.resize(session_.buffers().size());
        std::promise<int> bound;
        auto result = bound.get_future();
        drain_thread_ = std::thread(reader, std::move(bound), bind_thread, on_device_failure);
        rc = result.get();
    } catch (const std::bad_alloc &) {
        rc = SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    } catch (const std::exception &error) {
        LOG_WARN("Core Swimlane live reader could not start: %s", error.what());
    } catch (...) {
        LOG_WARN("%s", "Core Swimlane live reader could not start");
    }
    if (rc != 0) {
        stop_live_drain();
        std::vector<LivePrefix>().swap(live_);
    }
    return rc;
}

void CoreSwimlaneCollector::resume_live_drain() {
    std::lock_guard<std::mutex> lock(drain_mutex_);
    if (!drain_thread_.joinable() || drain_state_.load() == DrainState::Stopping) return;
    if (drain_state_.load() == DrainState::Active) return;
    drain_state_.store(DrainState::Active);
    drain_changed_.notify_one();
}

void CoreSwimlaneCollector::request_live_drain_pause() {
    std::lock_guard<std::mutex> lock(drain_mutex_);
    if (drain_state_.load() != DrainState::Active) return;
    drain_state_.store(DrainState::Pausing);
    drain_changed_.notify_all();
}

void CoreSwimlaneCollector::pause_live_drain() {
    // Publication owns the slot until credit return. No run can resume it.
    request_live_drain_pause();
    std::unique_lock<std::mutex> lock(drain_mutex_);
    if (!drain_thread_.joinable()) return;
    drain_changed_.wait(lock, [this] {
        return drain_state_.load() == DrainState::Idle;
    });
}

void CoreSwimlaneCollector::stop_live_drain() {
    if (!drain_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(drain_mutex_);
        drain_state_.store(DrainState::Stopping);
        drain_changed_.notify_all();
    }
    drain_thread_.join();
}

static bool same_cursor(const CoreSwimlaneCursor &a, const CoreSwimlaneCursor &b) {
    return a.wptr == b.wptr && a.before == b.before && a.after == b.after;
}

void CoreSwimlaneCollector::drain_live(const std::atomic<bool> *abandon) {
    const auto stopping = [&] {
        return drain_state_.load() != DrainState::Active || (abandon && abandon->load()) || device_io_failed();
    };
    const auto wait_for_poll = [&](std::chrono::microseconds delay) {
        std::unique_lock<std::mutex> lock(drain_mutex_);
        drain_changed_.wait_for(lock, delay, stopping);
    };
    std::vector<uint8_t> bytes;
    // Retirement pauses the reader before reusing this host shadow.
    auto *observed = core_swimlane_buffer_state(shm_host_.get(), 0);
    bool warned = false;
    const auto *states = core_swimlane_device_offset(shm_dev_, sizeof(CoreSwimlaneDataHeader));
    while (!stopping()) {
        try {
            if (copy_from_device(observed, states, live_.size() * sizeof(CoreSwimlaneBufferState), abandon) != 0)
                return;
        } catch (...) {
            // A free retained slot can be polling without a run. No offer was
            // consumed, so retry without charging a future run for this failure.
            if (!warned) LOG_WARN("%s", "Core Swimlane status poll threw a host exception, retrying");
            warned = true;
            wait_for_poll(std::chrono::milliseconds(1));
            continue;
        }
        bool progressed = false;
        for (uint32_t core = 0; core < live_.size() && !stopping(); ++core) {
            const uint32_t sequence = observed[core].offered;
            auto &prefix = live_[core];
            if (sequence == prefix.sequence || prefix.error != CORE_SWIMLANE_CAPTURE_OK) continue;
            if (copy_offer(core, sequence, bytes, abandon) != 0) {
                if ((abandon && abandon->load()) || device_io_failed()) return;
                if (prefix.error == CORE_SWIMLANE_CAPTURE_OK) prefix.error = CORE_SWIMLANE_CAPTURE_RANGE_ERROR;
            }
            progressed = true;
        }
        if (!progressed) wait_for_poll(std::chrono::microseconds(50));
    }
}

// Generated bytes may be lost before reaching GM. Their excess over copied
// bytes can grow, but a decrease beyond the counter brackets proves overcopy.
void CoreSwimlaneCollector::CounterBounds::observe(const CoreSwimlaneCursor &cursor, uint64_t copied) {
    // Keep all bounds relative to the cycle of the current before read.
    // Observing the same accepted cursor twice must not count a wrap twice.
    constexpr int64_t modulus = int64_t{1} << 32;
    if (cursor.before < last_before) min_excess -= modulus;
    last_before = cursor.before;
    const auto delta = static_cast<int64_t>(copied);
    const int64_t upper = cursor.after + (cursor.after < cursor.before ? modulus : 0);
    min_excess = std::max(min_excess, cursor.before - delta);
    if (min_excess > upper - delta) overcopied = true;
}

int CoreSwimlaneCollector::copy_offer(
    uint32_t core, uint32_t sequence, std::vector<uint8_t> &bytes, const std::atomic<bool> *abandon
) {
    auto &prefix = live_[core];
    if (sequence == 0 || sequence != prefix.sequence + 1) return PTO_RUNTIME_ERR_INVALID_STATE;
    // The first DMA observed publication. The second reads the descriptor after
    // publication; the producer keeps it immutable until this reader acknowledges it.
    const size_t offset = sizeof(CoreSwimlaneDataHeader) + core * sizeof(CoreSwimlaneBufferState);
    CoreSwimlaneBufferState offer{};
    if (const int rc = copy_from_device(&offer, core_swimlane_device_offset(shm_dev_, offset), sizeof(offer), abandon);
        rc != 0)
        return rc;
    if (offer.offered != sequence || offer.accepted != prefix.sequence ||
        (prefix.sequence && !same_cursor(offer.begin, prefix.end)))
        return PTO_RUNTIME_ERR_INVALID_STATE;
    const auto size = session_.ring_size();
    const auto range = core_swimlane_gm_ring_range(offer.begin.wptr, offer.end.wptr, size.length(), size.capacity());
    if (!core_swimlane_copy_due(range, size.length())) return PTO_RUNTIME_ERR_INVALID_STATE;
    // The device has committed begin. Its acceptance of end can still race retirement.
    prefix.counts.observe(offer.begin, prefix.bytes);
    if (const int rc = read_range(core, range, bytes, abandon); rc != 0) return rc;
    bool intact = false;
    if (const int rc = verify_guard(core, range, intact, abandon); rc != 0) return rc;
    if (!intact) {
        prefix.error = CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED;
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (!prefix.file) {
        // Device chooses the slot. Its recording directory is unknown until END.
        errno = 0;
        prefix.file.reset(std::tmpfile());
        if (prefix.file) std::setbuf(prefix.file.get(), nullptr);
    }
    if (prefix.file) errno = 0;
    if (!prefix.file || std::fwrite(bytes.data(), 1, bytes.size(), prefix.file.get()) != bytes.size()) {
        prefix.staging_errno = errno ? errno : EIO;
        prefix.error = CORE_SWIMLANE_CAPTURE_HOST_IO_ERROR;
        LOG_WARN("Core Swimlane core=%u prefix staging failed: errno=%d", core, prefix.staging_errno);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (!prefix.sequence) prefix.first = offer.begin;
    prefix.begin = offer.begin;
    prefix.end = offer.end;
    prefix.sequence = sequence;
    prefix.bytes += range.bytes;
    prefix.last_bytes = range.bytes;
    auto *ack = const_cast<volatile void *>(
        core_swimlane_device_offset(shm_dev_, offset + offsetof(CoreSwimlaneBufferState, acknowledged))
    );
    return copy_to_device(ack, &sequence, sizeof(sequence), abandon);
}

int CoreSwimlaneCollector::read_range(
    uint32_t core, const CoreSwimlaneRingRange &range, std::vector<uint8_t> &bytes, const std::atomic<bool> *abandon
) {
    bytes.resize(range.bytes);
    const auto *ring = session_.buffers()[core];
    if (range.first_bytes != 0) {
        const int rc =
            copy_from_device(bytes.data(), core_swimlane_device_offset(ring, range.start), range.first_bytes, abandon);
        if (rc != 0) return rc;
    }
    if (range.second_bytes != 0)
        return copy_from_device(bytes.data() + range.first_bytes, ring, range.second_bytes, abandon);
    return 0;
}

int CoreSwimlaneCollector::verify_guard(
    uint32_t core, const CoreSwimlaneRingRange &range, bool &intact, const std::atomic<bool> *abandon
) {
    intact = false;
    const uint32_t guard = core_swimlane_readback_guard_offset(range.start, session_.ring_size().length());
    if (guard == UINT32_MAX || range.contains(guard)) return 0;
    uint32_t observed = 0;
    const int rc = copy_from_device(
        &observed, core_swimlane_device_offset(session_.buffers()[core], guard), sizeof(observed), abandon
    );
    intact = rc == 0 && observed == CORE_SWIMLANE_READBACK_GUARD;
    return rc;
}

// Append exactly the prefix accepted by the device. The last host copy can race
// retirement and remain unaccepted; the terminal range then includes those bytes.
static bool append_prefix(std::FILE *file, uint64_t bytes, std::ostream &output) {
    if (!bytes) return true;
    if (!file) return false;
    std::clearerr(file);
    if (std::fseek(file, 0, SEEK_SET) != 0) return false;
    std::array<char, 64 * 1024> buffer;
    while (bytes) {
        const size_t count = std::min<uint64_t>(bytes, buffer.size());
        if (std::fread(buffer.data(), 1, count, file) != count || !output.write(buffer.data(), count)) return false;
        bytes -= count;
    }
    return true;
}

int CoreSwimlaneCollector::copy_terminal_ranges(std::ostream &output, const std::atomic<bool> *abandon) {
    std::vector<uint8_t> bytes;
    for (uint32_t core = 0; core < outputs_.size(); ++core) {
        auto *state = core_swimlane_buffer_state(shm_host_.get(), core);
        CoreSwimlaneStartSnapshot start;
        CoreSwimlaneEndSnapshot end;
        if (!session_.copied_snapshots(core, start, end)) return PTO_RUNTIME_ERR_INVALID_STATE;
        const CoreSwimlaneCursor anchor = core_swimlane_committed_cursor(*state, start);
        CoreSwimlaneRingRange range{};
        const bool verified =
            terminal_observed(*state) && session_.terminal_range(core, &range, state->accepted ? &anchor : nullptr);
        if ((state->accepted != 0 || range.bytes != 0) && state->core_type == CORE_SWIMLANE_CORE_TYPE_UNKNOWN) {
            output_failed_ = true;
            LOG_WARN("Core Swimlane data missing for physical core %u: unknown core type", core);
            continue;
        }
        uint64_t accepted_bytes = 0;
        if (state->accepted) {
            if (live_.empty()) return PTO_RUNTIME_ERR_INVALID_STATE;
            auto &prefix = live_[core];
            if (!same_cursor(prefix.first, core_swimlane_cursor(start))) return PTO_RUNTIME_ERR_INVALID_STATE;
            if (state->accepted == prefix.sequence && same_cursor(anchor, prefix.end)) {
                accepted_bytes = prefix.bytes;
            } else if (prefix.sequence > 0 && state->accepted == prefix.sequence - 1 &&
                       same_cursor(anchor, prefix.begin)) {
                accepted_bytes = prefix.bytes - prefix.last_bytes;
            } else {
                state->capture_error = CORE_SWIMLANE_CAPTURE_RANGE_ERROR;
                output_failed_ = true;
                continue;
            }
        }
        if (state->accepted || (verified && start.preflight_status == CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED)) {
            // With no accepted batch, check the original window even if the
            // reader never started or the device retired before accepting the offer.
            auto counts = state->accepted ? live_[core].counts : CounterBounds{};
            counts.observe(anchor, accepted_bytes);
            if (verified) counts.observe(core_swimlane_cursor(end), accepted_bytes + range.bytes);
            if (counts.overcopied) {
                state->capture_error = CORE_SWIMLANE_CAPTURE_RANGE_ERROR;
                output_failed_ = true;
                LOG_WARN("Core Swimlane byte count mismatch on physical core %u", core);
                continue;
            }
        }
        if (accepted_bytes != 0) {
            if (!append_prefix(live_[core].file.get(), accepted_bytes, output)) {
                output.setstate(std::ios::badbit);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            outputs_[core].bytes = accepted_bytes;
        }
        if (!live_.empty() && state->capture_error == CORE_SWIMLANE_CAPTURE_OK) {
            const auto online_error = live_[core].error;
            // A stopped sampler can prove the entire tail from the last accepted
            // cursor. A failed staging write never acknowledged the next batch.
            const bool recoverable = online_error == CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED ||
                                     online_error == CORE_SWIMLANE_CAPTURE_HOST_IO_ERROR;
            if (continuous_ || !verified || !recoverable) state->capture_error = online_error;
        }
        if (!verified || state->capture_error != CORE_SWIMLANE_CAPTURE_OK) {
            output_failed_ = true;
            LOG_WARN(
                "Core Swimlane data missing for physical core %u: stopped=%u capture_error=%u", core,
                state->producer_stopped, state->capture_error
            );
            continue;
        }
        if (abandon && abandon->load()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (const int rc = read_range(core, range, bytes, abandon); rc != 0) return rc;
        bool intact = true;
        if (continuous_ && state->core_type != CORE_SWIMLANE_CORE_TYPE_UNKNOWN) {
            if (const int rc = verify_guard(core, range, intact, abandon); rc != 0) return rc;
        }
        if (!intact) {
            state->capture_error = CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED;
            output_failed_ = true;
            continue;
        }
        if (range.bytes != 0) {
            output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(range.bytes));
            if (!output) return PTO_RUNTIME_ERR_INTERNAL;
        }
        outputs_[core] = {accepted_bytes + range.bytes, true};
    }
    return 0;
}

bool CoreSwimlaneCollector::write_capture_metadata(std::ostream &output, bool copy_ok) const {
    if (!output) return false;
    bool complete = !output_failed_ && copy_ok;
    uint64_t raw_bytes = 0;
    for (const auto &out : outputs_) {
        if (!out.complete) complete = false;
        raw_bytes += out.bytes;
    }
    std::ostringstream manifest;
    manifest << "{\n  \"execution_sequence\": " << execution_sequence_
             << ",\n  \"recording_key\": " << (recording_key_ & ~DFX_RECORDING_KEY_TAG) << ",\n  \"capture_mode\": \""
             << (continuous_ ? "continuous" : "stopped") << "\""
             << ",\n  \"range_semantics\": \"" << (continuous_ ? "best_effort" : "stopped") << "\""
             << ",\n  \"system_counter_frequency_hz\": " << PLATFORM_PROF_SYS_CNT_FREQ
             << ",\n  \"aic_frequency_hz\": " << aic_frequency_hz_ << ",\n  \"aiv_frequency_hz\": " << aiv_frequency_hz_
             << ",\n  \"cores\": [\n";
    for (size_t core = 0; core < outputs_.size(); ++core) {
        const auto *state = core_swimlane_buffer_state(shm_host_.get(), static_cast<uint32_t>(core));
        if (core != 0) manifest << ",\n";
        const uint32_t worker_id_plus_one = state->worker_id_plus_one;
        manifest << "    {\"physical_core_id\": " << core << ", \"raw_bytes\": " << outputs_[core].bytes
                 << ", \"core_type\": " << state->core_type << ", \"worker_id\": ";
        if (state->core_type != CORE_SWIMLANE_CORE_TYPE_UNKNOWN && worker_id_plus_one > 0 &&
            worker_id_plus_one <= outputs_.size()) {
            manifest << worker_id_plus_one - 1;
        } else {
            manifest << "null";
        }
        manifest << ", \"task_marks\": " << (state->task_marks ? "true" : "false")
                 << ", \"producer_stopped\": " << state->producer_stopped
                 << ", \"live_batch_count\": " << state->accepted << ", \"run_retired\": " << state->run_retired
                 << ", \"capture_error\": " << state->capture_error;
        if (!live_.empty() && live_[core].staging_errno)
            manifest << ", \"host_staging_errno\": " << live_[core].staging_errno;
        CoreSwimlaneStartSnapshot start;
        CoreSwimlaneEndSnapshot end;
        if (continuous_ && session_.copied_snapshots(core, start, end)) {
            manifest << ", \"preflight_status\": " << start.preflight_status
                     << ", \"terminal_status\": " << end.reserved;
            if (start.preflight_status == CORE_SWIMLANE_PREFLIGHT_LIVE_MEASURED ||
                start.preflight_status == CORE_SWIMLANE_PREFLIGHT_LIVE_CURSOR_FAILED) {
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
                        static_cast<unsigned long long>(execution_sequence_), core, start.preflight_status,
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
    output.write("CSWIM002", 8);
    return capture_complete;
}
