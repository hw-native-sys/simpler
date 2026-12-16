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
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iosfwd>
#include <functional>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/l0_profiling.h"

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
    static constexpr uint32_t kDefaultMiB = 4;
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
    void set_register_table(uint64_t register_table) { reg_addr_table_ = register_table; }
    int read_terminal_snapshot(const std::atomic<bool> *abandon = nullptr);
    bool terminal_range(size_t core, L0RingRange *range, const CoreSwimlaneCursor *consumed = nullptr) const;
    bool copied_snapshots(size_t core, L0CoreRegSnapshot &start, L0CoreEndSnapshot &end) const;
    int reset(bool abandon_device_resources = false) noexcept;
    bool active() const { return device_id_ >= 0; }
    int device_id() const { return device_id_; }
    bool device_io_failed() const { return device_io_failed_; }

private:
    int device_id_{-1};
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
    int initialize_device_slot(uint64_t register_table, L0ConfigArgs &config);
    int collect_device_slot(
        uint64_t execution_sequence, uint64_t recording_key, const std::string &output_prefix,
        const L0CaptureChannels &channels, bool continuous, const std::atomic<bool> *abandon
    );
    // Bind once per slot. Retirement requests a pause without waiting for I/O.
    int initialize_live_drain(
        const std::function<int()> &bind_thread, const std::atomic<bool> *abandon,
        const std::function<void()> &on_device_failure = {}
    );
    void resume_live_drain();
    void request_live_drain_pause();
    void stop_live_drain();
    void finalize_capture(bool abandon_device_resources);

    bool device_io_failed() const { return device_io_failed_.load(std::memory_order_acquire); }

private:
    friend class CoreSwimlaneReaderTestPeer;
    struct CounterBounds {
        int64_t min_excess{0};
        uint32_t last_before{0};
        bool overcopied{false};

        void observe(const CoreSwimlaneCursor &cursor, uint64_t copied);
    };

    struct LivePrefix {
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file{nullptr, std::fclose};
        CoreSwimlaneCursor first{}, begin{}, end{};
        uint64_t bytes{0};
        CounterBounds counts;
        uint32_t last_bytes{0};
        uint32_t sequence{0};
        uint32_t error{L0_DFX_CAPTURE_OK};
        int staging_errno{0};
    };

    void drain_live(const std::atomic<bool> *abandon);
    void pause_live_drain();
    int copy_offer(uint32_t core, uint32_t sequence, std::vector<uint8_t> &bytes, const std::atomic<bool> *abandon);
    int
    read_range(uint32_t core, const L0RingRange &range, std::vector<uint8_t> &bytes, const std::atomic<bool> *abandon);
    int verify_guard(uint32_t core, const L0RingRange &range, bool &intact, const std::atomic<bool> *abandon);
    int reset_shm(const std::atomic<bool> *abandon = nullptr);
    bool terminal_observed(const L0BufferState &state) const;
    int collect_retired_buffers(const std::atomic<bool> *abandon);
    int copy_terminal_ranges(std::ostream &output, const std::atomic<bool> *abandon);
    bool write_capture_metadata(std::ostream &output, bool copy_ok) const;
    // Caller holds capture_mutex_; release follows producer completion or abandonment.
    int release_capture(bool abandon_device_resources);
    void clear_output();
    L0CaptureSession session_;
    Free free_;
    std::mutex capture_mutex_;
    uint64_t execution_sequence_{0};
    uint64_t aic_frequency_hz_{0};
    uint64_t aiv_frequency_hz_{0};
    struct CoreOutput {
        uint64_t bytes{0};
        bool complete{false};
    };

    int copy_to_device(
        volatile void *destination, const void *source, size_t bytes, const std::atomic<bool> *abandon = nullptr
    );
    int copy_from_device(
        volatile void *destination, const volatile void *source, size_t bytes, const std::atomic<bool> *abandon
    );

    void *shm_dev_{nullptr};
    std::unique_ptr<uint8_t, decltype(&std::free)> shm_host_{nullptr, &std::free};
    size_t shm_size_{0};
    std::vector<CoreOutput> outputs_;
    std::vector<LivePrefix> live_;
    // State transitions hold drain_mutex_. The copy loop polls the state without the lock.
    enum class DrainState { Idle, Active, Pausing, Stopping };
    std::mutex drain_mutex_;
    std::condition_variable drain_changed_;
    std::atomic<DrainState> drain_state_{DrainState::Idle};
    std::thread drain_thread_;
    bool output_failed_{false};
    uint64_t recording_key_{0};
    bool terminal_pending_{false};
    bool continuous_{false};
    std::filesystem::path output_dir_;
    std::atomic<bool> device_io_failed_{false};
};
