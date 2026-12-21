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

#include "host/core_swimlane_retained_runs.h"

#include <algorithm>
#include <chrono>

#include "common/unified_log.h"
#include "runtime_status/error_codes.h"
#include "host/profiling_copy.h"

CoreSwimlaneRetainedRuns::~CoreSwimlaneRetainedRuns() {
    // The runner normally finishes while the ACL context and allocator are live.
    stop_for_device_failure();
    discard_backing();
}

int CoreSwimlaneRetainedRuns::initialize(
    bool retain, int device_id, int core_count, uint64_t register_table, CoreSwimlaneCollector::Alloc alloc,
    CoreSwimlaneCollector::Free free, std::function<int()> bind_thread, std::function<void()> notify_credit,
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
    if (core_count <= 0 || core_count > PLATFORM_MAX_CORES || register_table == 0 || !alloc || !free || !stop_live ||
        !bind_thread) {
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
        if (retain) writer_ = std::thread(&CoreSwimlaneRetainedRuns::writer_loop, this);
    } catch (const std::system_error &) {
        channels_.reset();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    enabled_.store(true);
    return 0;
}

void CoreSwimlaneRetainedRuns::request_stop_for_device_failure() noexcept {
    if (enabled_.load()) {
        poisoned_.store(true);
        changed_.notify_all();
    }
}

bool CoreSwimlaneRetainedRuns::can_admit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return channels_ && channels_->active() && retained_ && !stopping_ && !poisoned();
}

int CoreSwimlaneRetainedRuns::validate_ring_size(uint32_t requested_mib) const {
    if (requested_mib == 0) return 0;
    const uint32_t resident_mib = ring_size_mib_.load();
    if (!CoreSwimlaneRingSize{requested_mib}.valid() || (resident_mib != 0 && requested_mib != resident_mib)) {
        LOG_ERROR(
            "Core Swimlane ring size request %u MiB is invalid for the current session (resident size %u MiB)",
            requested_mib, resident_mib
        );
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

static constexpr uint64_t kBaseWindow = UINT64_C(1) << 32;

CoreSwimlaneRingPairLayout::CoreSwimlaneRingPairLayout(CoreSwimlaneRingSize size, int core_count) :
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

bool CoreSwimlaneRingPairLayout::place(uintptr_t base, Banks &rings) const {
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

int CoreSwimlaneRetainedRuns::reserve_slots(CoreSwimlaneRingSize size) {
    CoreSwimlaneRingPairLayout::Banks rings;
    if (retained_) {
        const CoreSwimlaneRingPairLayout layout(size, core_count_);
        if (!layout.bytes() || layout.bytes() > SIZE_MAX) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        const int rc = alloc_(static_cast<size_t>(layout.bytes()), ring_pair_arena_);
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
    }
    CoreSwimlaneExecutionControl control{};
    control.slot_count = retained_ ? static_cast<uint32_t>(slots_.size()) : 1;
    control.continuous = retained_;
    control.incremental_copy = 1;
    for (size_t i = 0; i < control.slot_count; ++i) {
        if (poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
        auto &collector = slots_[i].collector.emplace();
        int rc = collector.reserve_slot(device_id_, core_count_, size, alloc_, free_, retained_ ? &rings[i] : nullptr);
        if (rc == 0) rc = collector.initialize_device_slot(register_table_, control.configs[i]);
        if (rc == 0 && control.incremental_copy) {
            rc = collector.initialize_live_drain(bind_thread_, &poisoned_, [this] {
                request_stop_for_device_failure();
            });
            // Ordinary retirement uses the submitter's context. The control
            // copy below must still succeed before the device can start.
            if (rc != 0 && !retained_ && !collector.device_io_failed()) {
                LOG_WARN("Core Swimlane reader startup failed (%d), copying at retirement", rc);
                control.incremental_copy = 0;
                rc = 0;
            }
        }
        if (collector.device_io_failed()) poisoned_.store(true);
        if (rc != 0) return rc;
    }
    void *address = nullptr;
    int rc = alloc_(sizeof(control), address);
    control_ = static_cast<CoreSwimlaneExecutionControl *>(address);
    if (rc == 0) rc = profiling_copy_to_device(control_, &control, sizeof(control));
    if (rc != 0 && rc != SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE) poisoned_.store(true);
    return rc;
}

void CoreSwimlaneRetainedRuns::release_backing(bool abandon) {
    if (control_ && !abandon) {
        if (poisoned() || free_(control_) != 0) {
            poisoned_.store(true);
            return;
        }
    }
    control_ = nullptr;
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
}

void CoreSwimlaneRetainedRuns::discard_backing() {
    if (channels_) channels_->close(true);
    release_backing(true);
}

void CoreSwimlaneRetainedRuns::pause_idle_readers() {
    if (!pending_.empty()) return;
    for (auto &slot : slots_) {
        if (slot.collector && slot.phase == Phase::Free) slot.collector->request_live_drain_pause();
    }
}

int CoreSwimlaneRetainedRuns::run_begin(
    uint64_t recording_key, const std::string &output_prefix, uint32_t requested_mib, uint64_t *control_addr
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!channels_ || stopping_ || poisoned() || recording_key == 0 || !control_addr ||
        pending_.find(recording_key) != pending_.end()) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (int rc = validate_ring_size(requested_mib); rc != 0) return rc;
    const bool first_run = !channels_->active();
    const CoreSwimlaneRingSize first_size{requested_mib == 0 ? CoreSwimlaneRingSize::kDefaultMiB : requested_mib};
    int rc = 0;
    try {
        if (first_run) {
            rc = reserve_slots(first_size);
            if (rc == 0) rc = channels_->open(device_id_);
        }
        if (rc == 0) pending_.emplace(recording_key, output_prefix);
    } catch (const std::bad_alloc &) {
        rc = SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        if (channels_->unresolved()) poisoned_.store(true);
        if (first_run && !poisoned()) {
            if (channels_->close() != 0) poisoned_.store(true);
            release_backing();
        }
        return rc;
    }
    if (first_run) ring_size_mib_.store(first_size.mib);
    // Device selects the slot at execution entry. Watch all free slots
    // while recordings are pending, including slots returned by the writer.
    for (auto &slot : slots_) {
        if (slot.collector && slot.phase == Phase::Free) slot.collector->resume_live_drain();
    }
    *control_addr = reinterpret_cast<uint64_t>(control_);
    return 0;
}

int CoreSwimlaneRetainedRuns::submit_warmup(const std::function<int(uint64_t)> &submit, bool &submitted) {
    std::lock_guard<std::mutex> lock(mutex_);
    submitted = false;
    if (!control_ || stopping_ || poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (warmup_submitted_) return 0;
    const int rc = submit(reinterpret_cast<uint64_t>(control_));
    if (rc == 0) {
        warmup_submitted_ = true;
        submitted = true;
    }
    return rc;
}

void CoreSwimlaneRetainedRuns::release(Slot &slot) {
    slot.recording_key = 0;
    slot.execution_sequence = 0;
    slot.output_prefix.clear();
    slot.close_sequence = 0;
    slot.phase = Phase::Free;
    changed_.notify_all();
}

bool CoreSwimlaneRetainedRuns::withdraw(uint64_t recording_key) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.erase(recording_key);
    pause_idle_readers();
    return !poisoned();
}

int CoreSwimlaneRetainedRuns::publish(Slot &slot) {
    if (poisoned()) return PTO_RUNTIME_ERR_INVALID_STATE;
    return slot.collector->collect_device_slot(
        slot.execution_sequence, slot.recording_key, slot.output_prefix, *channels_, retained_, &poisoned_
    );
}

int CoreSwimlaneRetainedRuns::return_credit(Slot &slot) {
    if (!pending_.empty() && !stopping_) slot.collector->resume_live_drain();
    auto &credit = control_->credits[&slot - slots_.data()];
    const uint64_t sequence = slot.execution_sequence;
    const int rc = profiling_copy_to_device(&credit.host_release_sequence, &sequence, sizeof(sequence));
    if (rc != 0) poisoned_.store(true);
    return rc;
}

int CoreSwimlaneRetainedRuns::run_close(
    uint64_t recording_key, bool device_execution_complete, const DfxExecutionEndRecord *end
) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto pending = pending_.find(recording_key);
    if (pending == pending_.end()) return 0;
    if (stopping_ || poisoned() || !device_execution_complete || !end || end->recording_key != recording_key ||
        (end->enabled_features & dfx_feature_bit(DfxExecutionFeature::CoreSwimlane)) == 0 ||
        end->execution_sequence == 0) {
        poisoned_.store(true);
        changed_.notify_all();
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }

    const auto &terminal = dfx_feature_end(*end, DfxExecutionFeature::CoreSwimlane);
    if (terminal.resource == 0 && (terminal.status != 0 || end->status != 0)) {
        pending_.erase(pending);
        pause_idle_readers();
        return SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION;
    }
    if (terminal.resource == 0 || terminal.resource > (retained_ ? slots_.size() : 1) ||
        terminal.published_buffers != 1) {
        poisoned_.store(true);
        changed_.notify_all();
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }

    const auto index = terminal.resource - 1;
    auto &slot = slots_[index];
    uint64_t lease = 0;
    if (slot.phase != Phase::Free ||
        profiling_copy_from_device(&lease, &control_->credits[index].device_lease_sequence, sizeof(lease)) != 0 ||
        lease != end->execution_sequence) {
        poisoned_.store(true);
        changed_.notify_all();
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    slot.recording_key = recording_key;
    slot.execution_sequence = end->execution_sequence;
    slot.output_prefix = std::move(pending->second);
    pending_.erase(pending);
    slot.close_sequence = ++close_sequence_;
    pause_idle_readers();
    if (retained_) {
        slot.phase = Phase::Queued;
        changed_.notify_all();
        return 0;
    }
    int rc = publish(slot);
    if (slot.collector->device_io_failed()) poisoned_.store(true);
    if (!poisoned()) {
        const int credit_rc = return_credit(slot);
        if (rc == 0) rc = credit_rc;
    }
    release(slot);
    return rc != 0 && !poisoned() ? SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION : rc;
}

CoreSwimlaneRetainedRuns::Slot *CoreSwimlaneRetainedRuns::next_job() {
    Slot *next = nullptr;
    for (auto &slot : slots_) {
        if (slot.phase == Phase::Queued && (!next || slot.close_sequence < next->close_sequence)) next = &slot;
    }
    return next;
}

void CoreSwimlaneRetainedRuns::writer_loop() {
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
        if (!poisoned()) {
            const int credit_rc = return_credit(*slot);
            if (rc == 0) rc = credit_rc;
        }
        if (rc != 0 && publish_error_ == 0) {
            publish_error_ = rc;
            failed_sequence_ = slot->execution_sequence;
        }
        release(*slot);
        lock.unlock();
        if (notify_credit_) notify_credit_();
        lock.lock();
    }
}

bool CoreSwimlaneRetainedRuns::flush(int timeout_ms, std::string *error) {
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
            if (failed_sequence_ != 0)
                *error += " for run " + std::to_string(failed_sequence_) + " (" + std::to_string(publish_error_) + ")";
        }
        return false;
    }
    return true;
}

void CoreSwimlaneRetainedRuns::stop_workers(std::unique_lock<std::mutex> &lock) {
    stopping_ = true;
    changed_.notify_all();
    lock.unlock();
    if (writer_.joinable()) writer_.join();
    lock.lock();
    // The publication writer has finished using collectors, including dequeued slots.
    for (auto &slot : slots_) {
        if (slot.collector) slot.collector->stop_live_drain();
    }
}

void CoreSwimlaneRetainedRuns::stop_for_device_failure() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    poisoned_.store(true);
    stop_workers(lock);
}

void CoreSwimlaneRetainedRuns::abandon_after_device_reset() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    // The runner joined the publication writer and live readers before reset. The old device addresses are now stale.
    discard_backing();
    clear_session();
    poisoned_.store(false);
    publish_error_ = 0;
    failed_sequence_ = 0;
}

int CoreSwimlaneRetainedRuns::finish() {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    stop_workers(lock);
    int rc = publish_error_;
    if (poisoned()) return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;

    if (warmup_submitted_) {
        lock.unlock();
        int stop_rc;
        try {
            stop_rc = stop_live_(&control_->stop_ack);
        } catch (...) {
            stop_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
        lock.lock();
        if (stop_rc != 0) {
            poisoned_.store(true);
            return stop_rc;
        }
    }
    if (!pending_.empty() && rc == 0) rc = PTO_RUNTIME_ERR_INVALID_STATE;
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

void CoreSwimlaneRetainedRuns::clear_session() {
    channels_.reset();
    for (auto &slot : slots_)
        release(slot);
    stop_live_ = {};
    pending_.clear();
    warmup_submitted_ = false;
    bind_thread_ = {};
    notify_credit_ = {};
    alloc_ = {};
    free_ = {};
    enabled_.store(false);
    register_table_ = 0;
    ring_size_mib_.store(0);
    stopping_ = false;
}
