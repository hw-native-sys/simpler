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

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

#include "../worker/calendar_permit.h"
#include "scheduler_wake.h"

struct CalendarStorageUse {
    uint64_t owner, allocation, generation, slot;
    bool write;
    uint64_t epoch;
    auto key() const { return std::make_tuple(owner, allocation, slot); }
};

struct CalendarGroupSpec {
    uint32_t version;
    std::vector<int32_t> workers;
    uint64_t domain, generation;
    std::vector<CalendarStorageUse> storage;
    bool completion_covers_reset;
    uint32_t samples{1};
    static constexpr size_t max_storage_uses = 8192;

    void validate(const std::vector<int32_t> &targets) const {
        if (version != 1 || !domain || !generation || generation == UINT64_MAX || workers != targets ||
            workers.size() < 2 || workers.size() > CalendarExchange::max_ranks ||
            std::set<int32_t>(workers.begin(), workers.end()).size() != workers.size() ||
            *std::min_element(workers.begin(), workers.end()) < 0)
            throw std::invalid_argument("invalid Calendar group version, generation or ordered workers");
        if (samples != 0 && samples != 1 && samples != 3)
            throw std::invalid_argument("Calendar group samples must be 0, 1 or 3");
        if (storage.size() > max_storage_uses) throw std::length_error("Calendar group storage declaration too large");
        if (!completion_covers_reset || storage.empty())
            throw std::invalid_argument("Calendar group requires storage and retirement evidence");
        for (const auto &s : storage) {
            if (!s.owner || !s.allocation || !s.generation || s.generation == UINT64_MAX || !s.epoch ||
                s.epoch == UINT64_MAX)
                throw std::invalid_argument("invalid Calendar physical slot identity or epoch");
        }
    }
};

// Shared by all groups in this process. Neither domain nor logical epoch
// separates aliases. A generation identifies an allocator incarnation.
class CalendarStoragePool {
    friend class CalendarAttempt;
    struct Slot {
        uint64_t generation{0};
        size_t readers{0};
        bool writing{false};
        bool quarantined{false};
        std::set<std::weak_ptr<SchedulerWake>, std::owner_less<>> waiters{};
    };
    struct Plan {
        CalendarExchange::Publications plans{};
        uint64_t publication{0};
    };
    std::mutex mu_;
    // Only a sealed region with no outstanding reader can become idle.
    CalendarExchange::MappingCache idle_mapping_;
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, Slot> slots_;
    using Layout = std::vector<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, bool>>;
    using Entries = std::vector<std::array<uint8_t, 32>>;
    std::map<std::tuple<std::vector<int32_t>, Layout>, uint64_t> layouts_;
    std::map<std::tuple<uint64_t, uint64_t, uint64_t, uint32_t, Entries>, std::shared_ptr<Plan>> plans_;

    // Preserve generation tombstones and quarantines. Only cache entries can
    // be evicted. A fresh layout ID forces a collective cold preparation.
    static constexpr size_t max_slots = 1u << 20;
    static constexpr size_t max_layouts = 128;
    static constexpr size_t max_plans = 512;
    std::shared_ptr<Plan>
    publication(uint64_t domain, uint64_t generation, uint64_t layout, uint32_t samples, const Entries &entries) {
        auto key = std::make_tuple(domain, generation, layout, samples, entries);
        auto existing = plans_.find(key);
        if (existing != plans_.end()) return existing->second;
        if (plans_.size() >= max_plans) {
            auto idle = std::find_if(plans_.begin(), plans_.end(), [](const auto &item) {
                return item.second.use_count() == 1;
            });
            if (idle == plans_.end()) throw std::length_error("Calendar plan cache has no idle entry");
            plans_.erase(idle);
        }
        return plans_.emplace(std::move(key), std::make_shared<Plan>()).first->second;
    }

public:
    static CalendarStoragePool &shared() {
        static CalendarStoragePool pool;
        return pool;
    }
};

class CalendarAttempt {
    using Clock = CalendarExchange::Clock;
    using Plan = CalendarStoragePool::Plan;
    CalendarGroupSpec spec_;
    CalendarStoragePool &pool_;
    std::vector<CalendarPermit> reports_;
    std::unique_ptr<CalendarExchange> exchange_;
    mutable std::mutex mu_;
    const uint32_t coordinator_{static_cast<uint32_t>(getpid())};
    uint64_t id_{0};
    uint64_t mapping_id_{0};
    uint64_t storage_identity_{0};
    CalendarStoragePool::Layout layout_;
    CalendarStoragePool::Entries entries_;
    size_t ready_{0};
    bool committed_{false};
    bool failed_{false};
    bool uncertain_{false};
    bool reserved_{false};
    bool retired_{false};
    std::shared_ptr<Plan> published_;
    Plan previous_{};
    Plan next_{};
    Clock::time_point deadline_{};

    static uint64_t next_id() {
        static std::atomic<uint64_t> sequence{1};
        uint64_t value = sequence.load();
        while (value != UINT64_MAX) {
            if (sequence.compare_exchange_weak(value, value + 1)) return value;
        }
        throw std::overflow_error("Calendar attempt number exhausted");
    }

    void fail_locked() {
        failed_ = true;
        if (exchange_) exchange_->cancel();
    }

    // A cold proof belongs to this attempt. A previously certified proof
    // can advance exactly once when its own observation batch was complete.
    bool select_publication(const CalendarPermit &r) {
        auto &plans = next_.plans;
        auto selected = plans.end() - 1;
        if (r.template_id == id_) {
            if (r.plan != 1) return false;
        } else {
            selected = std::find_if(plans.begin(), plans.end(), [&](const auto &p) {
                return p.identity && p.identity == r.template_id;
            });
            if (selected == plans.end() || selected->version == UINT64_MAX ||
                r.plan != selected->version + selected->train)
                return false;
        }
        std::move_backward(plans.begin(), selected, selected + 1);
        plans.front() = {r.template_id, r.plan, 0};
        return true;
    }

    bool matches(size_t rank, const CalendarPermit &r) const {
        const auto &next = next_.plans.front();
        return rank < reports_.size() && r.same_request(member(rank)) && r.plan == next.version &&
               r.template_id == next.identity && (r.samples == 0 || r.samples == spec_.samples) &&
               !(r.flags & ~CALENDAR_PLAN_TRAIN_NEXT);
    }

public:
    CalendarAttempt(CalendarGroupSpec spec, CalendarStoragePool &pool, CalendarStoragePool::Entries entries = {}) :
        spec_(std::move(spec)),
        pool_(pool),
        reports_(spec_.workers.size()),
        entries_(std::move(entries)) {
        spec_.validate(spec_.workers);
        auto &uses = spec_.storage;
        std::sort(uses.begin(), uses.end(), [](auto &a, auto &b) {
            return a.key() < b.key();
        });
        size_t count = 0;
        for (const auto &s : uses) {
            if (count && uses[count - 1].key() == s.key()) {
                auto &prior = uses[count - 1];
                if (prior.generation != s.generation || prior.epoch != s.epoch)
                    throw std::invalid_argument("Calendar alias spans allocation generations or epochs");
                prior.write |= s.write;
            } else uses[count++] = s;
        }
        uses.resize(count);
        layout_.reserve(count);
        for (const auto &s : uses)
            layout_.emplace_back(s.owner, s.allocation, s.generation, s.slot, s.write);
    }
    ~CalendarAttempt() { retire(false); }

    Clock::time_point deadline() const {
        std::lock_guard<std::mutex> lock(mu_);
        return deadline_;
    }

    bool reserve(Clock::time_point now = Clock::now(), const std::shared_ptr<SchedulerWake> &wake = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        if (retired_ || failed_) throw std::runtime_error("Calendar attempt no longer live");
        if (reserved_) return true;
        if (deadline_ == Clock::time_point{}) deadline_ = now + CalendarExchange::timeout;
        if (now >= deadline_) {
            fail_locked();
            throw std::runtime_error("Calendar storage reservation timed out");
        }
        CalendarExchange::MappingCache mapping;
        {
            std::lock_guard<std::mutex> storage(pool_.mu_);
            size_t missing = 0;
            for (const auto &s : spec_.storage) {
                const auto existing = pool_.slots_.find(s.key());
                if (existing == pool_.slots_.end()) {
                    ++missing;
                    continue;
                }
                auto &slot = existing->second;
                if (slot.quarantined || s.generation < slot.generation)
                    throw std::runtime_error("Calendar slot quarantined or stale generation");
                if (slot.writing || (slot.readers && (s.write || s.generation != slot.generation))) {
                    // Check and subscribe under the same lock as retirement.
                    if (wake) slot.waiters.emplace(wake);
                    return false;
                }
            }
            if (missing > pool_.max_slots - pool_.slots_.size())
                throw std::length_error("Calendar physical slot registry full");
            if (missing)
                for (const auto &s : spec_.storage)
                    pool_.slots_.try_emplace(s.key());
            auto key = std::make_tuple(spec_.workers, layout_);
            auto layout = pool_.layouts_.find(key);
            if (layout == pool_.layouts_.end()) {
                if (pool_.layouts_.size() >= pool_.max_layouts) pool_.layouts_.erase(pool_.layouts_.begin());
                layout = pool_.layouts_.emplace(std::move(key), next_id()).first;
            }
            storage_identity_ = layout->second;
            published_ = pool_.publication(spec_.domain, spec_.generation, storage_identity_, spec_.samples, entries_);
            previous_ = *published_;
            next_ = previous_;
            id_ = next_id();
            if (pool_.idle_mapping_ && pool_.idle_mapping_->coordinator == coordinator_ &&
                pool_.idle_mapping_->size == reports_.size())
                mapping = std::move(pool_.idle_mapping_);
            mapping_id_ = mapping ? mapping->id : id_;
            next_.publication = id_;
            for (const auto &s : spec_.storage) {
                auto &slot = pool_.slots_.at(s.key());
                slot.generation = s.generation;
                if (s.write) slot.writing = true;
                else ++slot.readers;
            }
            reserved_ = true;
        }
        deadline_ = now + CalendarExchange::timeout;
        exchange_ = std::make_unique<CalendarExchange>(member(0), true, previous_.plans, &mapping);
        return true;
    }

    CalendarPermit member(size_t rank) const {
        const auto &previous = previous_.plans.front();
        CalendarPermit request{};
        request.domain = spec_.domain;
        request.generation = spec_.generation;
        request.attempt = id_;
        request.previous_plan = previous.version;
        request.coordinator = coordinator_;
        request.mapping_id = mapping_id_;
        request.rank = rank;
        request.size = reports_.size();
        request.train = previous.train;
        request.requested_samples = spec_.samples;
        request.storage_identity = storage_identity_;
        request.expected_identity = previous.identity;
        // Charge a new parent mapping once in the per-rank exchange counters.
        request.mappings = rank == 0 && mapping_id_ == id_;
        return request;
    }

    void prepared(size_t rank, const CalendarPermit &r) {
        std::lock_guard<std::mutex> lock(mu_);
        if (retired_ || failed_ || (r.attempt && r.attempt < id_)) return;
        // The first native report may start a new proof for this attempt.
        // All other reports must then carry exactly that identity and version.
        if (!reserved_ || (!ready_ && !select_publication(r)) || !matches(rank, r)) return fail_locked();
        auto &old = reports_[rank];
        if (old.attempt) {
            if (!old.same_binding(r)) fail_locked();
            return;
        }
        old = r;
        next_.plans.front().train |= (r.flags & CALENDAR_PLAN_TRAIN_NEXT) != 0;
        if (++ready_ != reports_.size()) return;
        std::lock_guard<std::mutex> storage(pool_.mu_);
        if (Clock::now() >= deadline_ || published_->publication != previous_.publication) return fail_locked();
        *published_ = next_;
        committed_ = true;
    }

    bool authorize(size_t rank, CalendarPermit &r) {
        std::lock_guard<std::mutex> lock(mu_);
        if (retired_ || failed_ || !committed_) return false;
        if (rank >= reports_.size() || reports_[rank].permit || !reports_[rank].same_binding(r)) {
            fail_locked();
            return false;
        }
        reports_[rank].permit = id_;
        __atomic_store_n(&r.permit, id_, __ATOMIC_RELEASE);
        return true;
    }

    void cancel(bool uncertain = false) {
        std::lock_guard<std::mutex> lock(mu_);
        uncertain_ |= uncertain;
        if (!retired_) fail_locked();
    }
    bool committed() const {
        std::lock_guard<std::mutex> lock(mu_);
        return committed_;
    }
    bool failed(Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!committed_ && reserved_ && now >= deadline_) fail_locked();
        return failed_;
    }

    void retire(bool confirmed) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!reserved_ || retired_) return;
        retired_ = true;
        auto idle = exchange_ ? exchange_->retire_mapping() : nullptr;
        exchange_.reset();
        std::lock_guard<std::mutex> storage(pool_.mu_);
        if (idle && confirmed && committed_ && !failed_) pool_.idle_mapping_ = std::move(idle);
        if (failed_ && published_->publication == (committed_ ? next_.publication : previous_.publication)) {
            *published_ = {};
            published_->publication = id_;
        }
        published_.reset();
        for (const auto &s : spec_.storage) {
            auto &slot = pool_.slots_.at(s.key());
            if (s.write) slot.writing = false;
            else --slot.readers;
            if (!confirmed || uncertain_) slot.quarantined = true;
            for (const auto &waiter : slot.waiters) {
                if (const auto wake = waiter.lock()) wake->signal();
            }
            slot.waiters.clear();
        }
    }
};
