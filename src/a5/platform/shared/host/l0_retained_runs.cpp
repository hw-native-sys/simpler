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

#include "host/l0_retained_runs.h"

#include <algorithm>
#include <chrono>

#include "common/unified_log.h"
#include "runtime_status/error_codes.h"

L0RetainedRuns::~L0RetainedRuns() {
    // The runner normally finishes while the ACL context and allocator are live.
    stop_for_device_failure();
    discard_backing();
}

int L0RetainedRuns::initialize(
    bool retain, int device_id, int core_count, uint64_t register_table, L0CaptureCollector::Alloc alloc,
    L0CaptureCollector::Free free, std::function<int()> bind_thread, std::function<void()> notify_credit,
    std::function<int(void *)> stop_live
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (channels_) {
        return retain == retained_ && device_id == device_id_ && core_count == core_count_ &&
                       register_table == register_table_ ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (core_count <= 0 || core_count > PLATFORM_MAX_CORES || register_table == 0 || !alloc || !free ||
        (retain && (!bind_thread || !stop_live))) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    channels_.emplace();
    device_id_ = device_id;
    core_count_ = core_count;
    register_table_ = register_table;
    retained_ = retain;
    alloc_ = std::move(alloc);
    free_ = std::move(free);
    bind_thread_ = std::move(bind_thread);
    notify_credit_ = std::move(notify_credit);
    stop_live_ = std::move(stop_live);
    try {
        if (retain) writer_ = std::thread(&L0RetainedRuns::writer_loop, this);
    } catch (const std::system_error &) {
        channels_.reset();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    enabled_.store(true);
    return 0;
}

void L0RetainedRuns::request_stop_for_device_failure() noexcept {
    if (enabled_.load()) {
        poisoned_.store(true);
        changed_.notify_all();
    }
}

bool L0RetainedRuns::can_admit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return channels_ && channels_->active() && retained_ && !stopping_ && !poisoned() &&
           slots_[next_gm_slot_].phase == Phase::Free;
}

L0RetainedRuns::Slot *L0RetainedRuns::find(uint64_t epoch) {
    for (auto &slot : slots_) {
        if (slot.phase != Phase::Free && slot.identity.run_epoch == epoch) return &slot;
    }
    return nullptr;
}

int L0RetainedRuns::validate_ring_size(uint32_t requested_mib) const {
    if (requested_mib == 0) return 0;
    const uint32_t resident_mib = ring_size_mib_.load();
    if (!L0RingSize{requested_mib}.valid() || (resident_mib != 0 && requested_mib != resident_mib)) {
        LOG_ERROR(
            "Core Swimlane ring size request %u MiB is invalid for the current session (resident size %u MiB)",
            requested_mib, resident_mib
        );
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

static constexpr uint64_t kBaseWindow = UINT64_C(1) << 32;

L0RingPairLayout::L0RingPairLayout(L0RingSize size, int core_count) :
    capacity_(size.capacity()),
    core_count_(core_count) {
    if (!size.valid() || core_count <= 0 || core_count > PLATFORM_MAX_CORES) return;
    const uint64_t bank = static_cast<uint64_t>(core_count) * capacity_;
    const uint64_t whole_windows = (bank + kBaseWindow - 1) & ~(kBaseWindow - 1);
    // Adjacent pairs usually fit in one high-word window. Each boundary
    // crossing costs at most one ring of padding; between two crossings at
    // least window - capacity bytes are occupied by rings.
    const uint64_t crossings = std::min<uint64_t>(core_count, 1 + 2 * bank / (kBaseWindow - capacity_));
    const uint64_t adjacent_padding = crossings * capacity_;
    // A whole-window stride shares the low word regardless of the allocator VA.
    if (whole_windows - bank <= adjacent_padding) stride_ = whole_windows;
    bytes_ = 2 * bank + (stride_ ? stride_ - bank : adjacent_padding);
}

bool L0RingPairLayout::place(uintptr_t base, Banks &rings) const {
    if (!bytes_ || bytes_ > UINTPTR_MAX || base > UINTPTR_MAX - bytes_) return false;
    uint64_t offset = 0;
    for (auto &bank : rings) {
        bank.clear();
        bank.reserve(core_count_);
    }
    for (int core = 0; core < core_count_; ++core) {
        if (!stride_ && ((base + offset) >> 32) != ((base + offset + capacity_) >> 32)) {
            offset += kBaseWindow - ((base + offset) & (kBaseWindow - 1));
        }
        const uint64_t other = offset + (stride_ ? stride_ : capacity_);
        if (other > bytes_ - capacity_) return false;
        rings[0].push_back(reinterpret_cast<void *>(base + offset));
        rings[1].push_back(reinterpret_cast<void *>(base + other));
        offset += stride_ ? capacity_ : 2 * capacity_;
    }
    return true;
}

int L0RetainedRuns::reserve_slots(L0RingSize size) {
    L0RingPairLayout::Banks rings;
    if (retained_) {
        const L0RingPairLayout layout(size, core_count_);
        if (!layout.bytes() || layout.bytes() > SIZE_MAX - sizeof(uint32_t))
            return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        // Reserve the STOP acknowledgement beyond both rings and their DMA headroom.
        const int rc = alloc_(static_cast<size_t>(layout.bytes()) + sizeof(uint32_t), ring_pair_arena_);
        if (rc != 0) {
            if (rc != SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE) poisoned_.store(true);
            return rc;
        }
        if (!layout.place(reinterpret_cast<uintptr_t>(ring_pair_arena_), rings)) {
            LOG_ERROR(
                "Core Swimlane: cannot reserve %llu bytes of GM for paired live rings",
                static_cast<unsigned long long>(layout.bytes())
            );
            return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        }
        stop_ack_ = static_cast<uint8_t *>(ring_pair_arena_) + layout.bytes();
    }
    const size_t count = retained_ ? slots_.size() : 1;
    for (size_t i = 0; i < count; ++i) {
        if (poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
        auto &collector = slots_[i].collector.emplace();
        const int rc =
            collector.reserve_slot(device_id_, core_count_, size, alloc_, free_, retained_ ? &rings[i] : nullptr);
        if (collector.device_io_failed()) poisoned_.store(true);
        if (rc != 0) return rc;
    }
    return 0;
}

void L0RetainedRuns::release_backing(bool abandon) {
    for (auto &slot : slots_) {
        if (!slot.collector) continue;
        if (!abandon && poisoned()) return;
        slot.collector->finalize_capture(abandon);
        if (!abandon && slot.collector->device_io_failed()) {
            poisoned_.store(true);
            return;
        }
        slot.collector.reset();
    }
    if (ring_pair_arena_ && !abandon) {
        if (poisoned()) return;
        if (free_(ring_pair_arena_) != 0) {
            poisoned_.store(true);
            return;
        }
    }
    ring_pair_arena_ = nullptr;
    stop_ack_ = nullptr;
}

void L0RetainedRuns::discard_backing() {
    if (channels_) channels_->close(true);
    release_backing(true);
}

int L0RetainedRuns::run_begin(
    const NativeRunIdentity &identity, const std::string &output_prefix, uint32_t requested_mib
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!channels_ || stopping_ || poisoned() || identity.run_epoch == 0 || find(identity.run_epoch)) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (int rc = validate_ring_size(requested_mib); rc != 0) return rc;
    Slot &slot = slots_[next_gm_slot_];
    if (slot.phase != Phase::Free) return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    const bool first_run = !channels_->active();
    const L0RingSize first_size{requested_mib == 0 ? L0RingSize::kDefaultMiB : requested_mib};
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    bool prepared = false;
    try {
        // An overlapping successor must only bind its epoch, never allocate or
        // initialize an entire ring set on its submission path.
        rc = first_run ? reserve_slots(first_size) : 0;
        if (rc == 0) rc = slot.collector->prepare_slot(identity, register_table_);
        if (rc == 0) {
            prepared = true;
            rc = first_run ? channels_->open(device_id_) : 0;
            if (rc == 0) rc = slot.collector->start_slot(identity, output_prefix, *channels_);
        }
    } catch (const std::bad_alloc &) {
        rc = SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        if (prepared && slot.collector->withdraw_slot(identity) != 0) poisoned_.store(true);
        if (channels_->unresolved() || (slot.collector && slot.collector->device_io_failed())) poisoned_.store(true);
        if (first_run && !poisoned()) {
            if (channels_->close() != 0) poisoned_.store(true);
            release_backing();
        }
        return rc;
    }
    if (first_run) ring_size_mib_.store(first_size.mib);
    slot.identity = identity;
    slot.phase = Phase::Admitted;
    return 0;
}

int L0RetainedRuns::configure_run(
    const NativeRunIdentity &identity, const std::function<int(L0ConfigArgs &)> &launch, bool *handoff_on_exec
) {
    std::lock_guard<std::mutex> lock(mutex_);
    Slot *slot = find(identity.run_epoch);
    if (stopping_ || poisoned() || !slot || slot->identity != identity || slot->phase != Phase::Admitted ||
        slot->configured) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (handoff_on_exec != nullptr) {
        *handoff_on_exec = retained_ && configured_layout_;
        if (*handoff_on_exec) return 0;
    }
    const int rc = slot->collector->configure_run(identity, [&](L0ConfigArgs &args) {
        if (retained_)
            args.reuse_l0_layout = configured_layout_ ? L0_CONFIG_CONTINUOUS_NEXT : L0_CONFIG_CONTINUOUS_FIRST;
        else args.reuse_l0_layout = configured_layout_ ? 1 : 0;
        const bool previous_stop_required = session_stop_required_;
        if (retained_) session_stop_required_ = true;
        slot->configured = true;
        const int launch_rc = launch(args);
        if (launch_rc != 0) {
            session_stop_required_ = previous_stop_required;
            slot->configured = false;
        }
        return launch_rc;
    });
    if (rc == 0) {
        configured_layout_ = true;
        if (retained_) next_gm_slot_ = slot == &slots_[0] ? 1 : 0;
    }
    if (slot->collector->device_io_failed()) poisoned_.store(true);
    return rc;
}

void L0RetainedRuns::release(Slot &slot) {
    slot.identity = {};
    slot.configured = false;
    slot.close_sequence = 0;
    slot.phase = Phase::Free;
    changed_.notify_all();
}

int L0RetainedRuns::withdraw(Slot &slot) {
    const int rc = slot.collector->withdraw_slot(slot.identity);
    if (slot.collector->device_io_failed()) poisoned_.store(true);
    if (rc == 0) release(slot);
    return rc;
}

bool L0RetainedRuns::withdraw(uint64_t epoch) {
    std::unique_lock<std::mutex> lock(mutex_);
    Slot *slot = find(epoch);
    if (!slot) return true;
    if (slot->phase != Phase::Admitted || stopping_ || poisoned()) return false;
    const bool ok = withdraw(*slot) == 0;
    auto notify = notify_credit_;
    lock.unlock();
    if (notify) notify();
    return ok;
}

int L0RetainedRuns::publish(Slot &slot) {
    try {
        if (!poisoned()) return slot.collector->collect_slot(slot.identity, &poisoned_);
    } catch (...) {
        // If collection unwinds without a stop proof its backing stays with reset.
        poisoned_.store(true);
    }
    return PTO_RUNTIME_ERR_INVALID_STATE;
}

int L0RetainedRuns::run_close(const NativeRunIdentity &identity, bool device_execution_complete) {
    std::unique_lock<std::mutex> lock(mutex_);
    Slot *slot = find(identity.run_epoch);
    if (!slot || slot->identity != identity || slot->phase != Phase::Admitted) return 0;
    if (stopping_ || poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!device_execution_complete || !slot->configured) {
        const int rc = withdraw(*slot);
        auto notify = notify_credit_;
        lock.unlock();
        if (notify) notify();
        return rc;
    }
    slot->close_sequence = ++close_sequence_;
    if (retained_) {
        slot->phase = Phase::Queued;
        changed_.notify_all();
        return 0;
    }
    const int rc = publish(*slot);
    if (slot->collector->device_io_failed()) poisoned_.store(true);
    release(*slot);
    return rc != 0 && !poisoned() ? SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION : rc;
}

L0RetainedRuns::Slot *L0RetainedRuns::next_job() {
    Slot *next = nullptr;
    for (auto &slot : slots_) {
        if (slot.phase == Phase::Queued && (!next || slot.close_sequence < next->close_sequence)) next = &slot;
    }
    return next;
}

void L0RetainedRuns::writer_loop() {
    bool bound = false;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        changed_.wait(lock, [&] {
            return stopping_ || poisoned() || next_job();
        });
        Slot *slot = next_job();
        if (!slot || poisoned()) return;
        slot->phase = Phase::Writing;
        lock.unlock();
        int rc = 0;
        if (!bound) {
            try {
                rc = bind_thread_();
            } catch (...) {
                rc = PTO_RUNTIME_ERR_INTERNAL;
            }
            bound = rc == 0;
            if (!bound) poisoned_.store(true);
        }
        if (rc == 0) rc = publish(*slot);
        lock.lock();
        if (slot->collector->device_io_failed()) poisoned_.store(true);
        if (rc != 0 && publish_error_ == 0) {
            publish_error_ = rc;
            failed_epoch_ = slot->identity.run_epoch;
        }
        release(*slot);
        lock.unlock();
        if (notify_credit_) notify_credit_();
        lock.lock();
    }
}

bool L0RetainedRuns::flush(int timeout_ms, std::string *error) {
    std::unique_lock<std::mutex> lock(mutex_);
    const uint64_t through = close_sequence_;
    const auto done = [&] {
        return poisoned() || std::none_of(slots_.begin(), slots_.end(), [through](const Slot &slot) {
                   return slot.close_sequence != 0 && slot.close_sequence <= through;
               });
    };
    if (!changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms), done)) {
        if (error) *error = "Core Swimlane flush timed out waiting for capture publication";
        return false;
    }
    if (poisoned() || publish_error_ != 0) {
        if (error) {
            *error = poisoned() ? "Core Swimlane device access failed" : "Core Swimlane capture publication failed";
            if (failed_epoch_ != 0)
                *error += " for run " + std::to_string(failed_epoch_) + " (" + std::to_string(publish_error_) + ")";
        }
        return false;
    }
    return true;
}

void L0RetainedRuns::stop_writer(std::unique_lock<std::mutex> &lock) {
    stopping_ = true;
    changed_.notify_all();
    lock.unlock();
    if (writer_.joinable()) writer_.join();
    lock.lock();
}

void L0RetainedRuns::stop_for_device_failure() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    poisoned_.store(true);
    stop_writer(lock);
}

void L0RetainedRuns::abandon_after_device_reset() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    // The runner joined the writer before reset. The old device addresses are now stale.
    discard_backing();
    clear_session();
    poisoned_.store(false);
    publish_error_ = 0;
    failed_epoch_ = 0;
}

int L0RetainedRuns::finish() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    stop_writer(lock);
    int rc = publish_error_;
    if (poisoned()) return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;

    bool session_stopped = false;
    if (session_stop_required_) {
        lock.unlock();
        int stop_rc;
        try {
            stop_rc = stop_live_(stop_ack_);
        } catch (...) {
            stop_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
        lock.lock();
        if (stop_rc != 0) {
            poisoned_.store(true);
            return stop_rc;
        }
        session_stopped = true;
    }
    for (auto &slot : slots_) {
        if (poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (slot.phase != Phase::Admitted) continue;
        if (slot.collector->withdraw_slot(slot.identity, session_stopped) != 0) {
            poisoned_.store(true);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        if (slot.configured && rc == 0) rc = PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (channels_) {
        const int stop_rc = channels_->close(poisoned());
        if (stop_rc != 0) {
            poisoned_.store(true);
            return stop_rc;
        }
    }
    release_backing();
    if (poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
    clear_session();
    return rc;
}

void L0RetainedRuns::clear_session() {
    channels_.reset();
    for (auto &slot : slots_)
        release(slot);
    stop_live_ = {};
    next_gm_slot_ = 0;
    bind_thread_ = {};
    notify_credit_ = {};
    alloc_ = {};
    free_ = {};
    enabled_.store(false);
    configured_layout_ = false;
    session_stop_required_ = false;
    register_table_ = 0;
    ring_size_mib_.store(0);
    stopping_ = false;
}
