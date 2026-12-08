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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <functional>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/l0_profiling.h"
#include "worker/native_run_execution.h"

// One set of BIU channels per device runner, shared by its TMR capture slots.
class L0CaptureChannels {
public:
    L0CaptureChannels() = default;
    ~L0CaptureChannels() { close(); }
    L0CaptureChannels(const L0CaptureChannels &) = delete;
    L0CaptureChannels &operator=(const L0CaptureChannels &) = delete;

    int open(int device_id);
    int close(bool abandon = false) noexcept;
    bool unresolved() const { return channels_unresolved_; }
    bool active() const { return hal_handle_ != nullptr && !channels_unresolved_; }
    uint64_t aic_frequency_hz() const { return aic_frequency_hz_; }
    uint64_t aiv_frequency_hz() const { return aiv_frequency_hz_; }

private:
    int start_channels();
    int hal_device_id_{-1};
    int logical_device_id_{-1};
    uint64_t aic_frequency_hz_{0};
    uint64_t aiv_frequency_hz_{0};
    void *hal_handle_{nullptr};
    int (*prof_start_)(unsigned int, unsigned int, struct prof_start_para *){nullptr};
    int (*prof_stop_)(unsigned int, unsigned int){nullptr};
    std::vector<unsigned int> channels_started_;
    bool channels_unresolved_{false};
};

// The programmed length excludes the DMA headroom for the last record.
struct L0RingSize {
    static constexpr uint32_t kDefaultMiB = 32;
    uint32_t mib{kDefaultMiB};
    bool valid() const;
    constexpr uint32_t length() const { return mib << 20; }
    constexpr uint32_t capacity() const { return length() + L0_DFX_TAIL_HEADROOM_BYTES; }
};

class L0CaptureSession {
public:
    // Returns zero with usable GM, RESOURCE_UNAVAILABLE for OOM, or the device error.
    using Alloc = std::function<int(size_t, void *&)>;
    using Free = std::function<int(void *)>;

    L0CaptureSession() = default;
    ~L0CaptureSession();
    L0CaptureSession(const L0CaptureSession &) = delete;
    L0CaptureSession &operator=(const L0CaptureSession &) = delete;

    int reserve(
        int device_id, int core_count, L0RingSize size, Alloc alloc, Free free,
        const std::vector<void *> *paired_rings = nullptr
    );
    L0RingSize ring_size() const { return ring_size_; }
    const std::vector<void *> &buffers() const { return buffers_; }
    L0ConfigArgs config_args(uint64_t dfx_shm) const;
    int reset_epoch(uint64_t run_epoch, uint64_t register_table);
    int read_terminal_snapshot(const std::atomic<bool> *abandon = nullptr);
    bool terminal_range(size_t core, L0RingRange *range) const;
    bool copied_snapshots(size_t core, L0CoreRegSnapshot &start, L0CoreEndSnapshot &end) const;
    int reset(bool abandon_device_resources = false) noexcept;
    bool active() const { return device_id_ >= 0; }
    int device_id() const { return device_id_; }
    bool device_io_failed() const { return device_io_failed_; }
    uint64_t run_epoch() const { return run_epoch_; }

private:
    int device_id_{-1};
    uint64_t run_epoch_{0};
    uint64_t reg_addr_table_{0};
    Free free_;
    L0RingSize ring_size_;
    bool owns_rings_{true};
    std::vector<void *> buffers_;
    std::vector<L0CoreRegSnapshot> configured_snapshots_;
    std::vector<L0CoreEndSnapshot> terminal_snapshots_;
    void *addr_table_{nullptr};
    void *snapshots_{nullptr};
    void *end_snapshots_{nullptr};
    bool device_io_failed_{false};
};

// Each slot retains one run-sized GM allocation until runner teardown.
class L0CaptureCollector {
public:
    using Alloc = L0CaptureSession::Alloc;
    using Free = L0CaptureSession::Free;

    L0CaptureCollector() = default;
    ~L0CaptureCollector() { finalize_capture(false); }
    L0CaptureCollector(const L0CaptureCollector &) = delete;
    L0CaptureCollector &operator=(const L0CaptureCollector &) = delete;

    int reserve_slot(
        int device_id, int core_count, L0RingSize size, Alloc alloc_cb, Free free_cb,
        const std::vector<void *> *paired_rings = nullptr
    );
    int prepare_slot(const NativeRunIdentity &identity, uint64_t register_table);
    int
    start_slot(const NativeRunIdentity &identity, const std::string &output_prefix, const L0CaptureChannels &channels);
    int collect_slot(const NativeRunIdentity &identity, const std::atomic<bool> *abandon = nullptr);
    int withdraw_slot(const NativeRunIdentity &identity, bool session_stopped = false);
    void finalize_capture(bool abandon_device_resources);
    int configure_run(const NativeRunIdentity &identity, const std::function<int(L0ConfigArgs &)> &launch);

    bool device_io_failed() const { return device_io_failed_.load(std::memory_order_acquire); }

private:
    int reset_shm();
    bool terminal_observed(const L0BufferState &state) const;
    int collect_retired_buffers(const std::atomic<bool> *abandon);
    int copy_terminal_ranges(std::ostream &output, const std::atomic<bool> *abandon);
    bool write_capture_metadata(std::ostream &output, bool copy_ok) const;
    // Caller holds capture_mutex_; release follows producer completion or abandonment.
    int release_capture(bool abandon_device_resources);
    void end_epoch();
    L0CaptureSession session_;
    Free free_;
    std::mutex capture_mutex_;
    std::optional<NativeRunIdentity> capture_owner_;
    uint64_t aic_frequency_hz_{0};
    uint64_t aiv_frequency_hz_{0};
    struct CoreOutput {
        uint64_t bytes{0};
        bool complete{false};
    };

    int copy_to_device(volatile void *destination, const void *source, size_t bytes);
    int copy_from_device(volatile void *destination, const volatile void *source, size_t bytes);

    void *shm_dev_{nullptr};
    std::unique_ptr<uint8_t, decltype(&std::free)> shm_host_{nullptr, &std::free};
    size_t shm_size_{0};
    std::vector<CoreOutput> outputs_;
    bool output_failed_{false};
    bool terminal_pending_{false};
    bool continuous_{false};
    std::filesystem::path output_dir_;
    std::atomic<bool> device_io_failed_{false};
};
