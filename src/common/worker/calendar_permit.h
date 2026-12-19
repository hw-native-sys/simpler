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

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../utils/shared_word.h"
#include "common/calendar_phase_exchange.h"

// A mailbox entry is owned by one dispatch until terminal publication. Only
// the parent issues a permit, only the corresponding child can consume it.
struct CalendarPermit {
    uint64_t domain, generation, attempt, previous_plan, plan, template_id;
    uint64_t mapping_id, permit, storage_identity, expected_identity;
    uint64_t allgather_bytes, gather_bytes, exchange_ns;
    uint32_t coordinator, rank, size, samples, flags;
    uint32_t waits, sync_points;
    uint16_t mappings;
    uint8_t train, requested_samples;

    bool same_request(const CalendarPermit &other) const {
        return attempt == other.attempt && domain == other.domain && generation == other.generation &&
               storage_identity == other.storage_identity && rank == other.rank && coordinator == other.coordinator &&
               mapping_id == other.mapping_id && expected_identity == other.expected_identity &&
               previous_plan == other.previous_plan && train == other.train &&
               requested_samples == other.requested_samples && size == other.size;
    }

    bool same_binding(const CalendarPermit &other) const {
        return same_request(other) && plan == other.plan && template_id == other.template_id &&
               samples == other.samples && flags == other.flags;
    }

    void bind_template(uint64_t version, uint64_t identity) {
        plan = version;
        template_id = identity;
    }

    bool consume() {
        uint64_t expected = attempt;
        return attempt != 0 &&
               __atomic_compare_exchange_n(&permit, &expected, 0, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }
};

static_assert(std::is_trivially_copyable_v<CalendarPermit> && std::is_standard_layout_v<CalendarPermit>);
static_assert(sizeof(CalendarPermit) == 136, "Calendar metadata must fit the 512-byte mailbox entry");

// A version probe uses one byte per rank. Only cold verification touches
// the port payload. Claims prevent duplicate sends across retries.
class CalendarExchange {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr uint32_t max_ranks = 64;
    static constexpr size_t capacity = 512 * 1024;
    static constexpr auto timeout = std::chrono::seconds(60);

    using Publications = std::array<CalendarPublication, CALENDAR_MAX_PUBLICATIONS>;

private:
    struct alignas(64) Header {
        Publications plans;
        uint64_t attempt;
        uint32_t borrowers;
        uint32_t cancelled;
    };
    struct alignas(64) Slot {
        int32_t claimed, ready, consumed, presence;
        size_t bytes;
        bool root_only;
        uint8_t status;
    };

    static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
    static_assert(std::is_trivially_copyable_v<Slot> && std::is_standard_layout_v<Slot>);

    struct Mapping {
        uint32_t coordinator;
        uint64_t id;
        uint32_t size;
        bool owner;
        std::string name;
        Header *header;

        size_t bytes() const { return sizeof(Header) + (sizeof(Slot) + capacity) * size; }

        Mapping(const CalendarPermit &request, bool create) :
            coordinator(request.coordinator),
            id(request.mapping_id),
            size(request.size),
            owner(create),
            name("/simpler_cal_" + std::to_string(coordinator) + "_" + std::to_string(id)) {
            int fd = shm_open(name.c_str(), owner ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, 0600);
            if (fd < 0) throw std::runtime_error("Calendar exchange unavailable");
            struct stat info{};
            const auto length = static_cast<off_t>(bytes());
            if (owner ? ftruncate(fd, length) != 0 : fstat(fd, &info) != 0 || info.st_size != length) {
                close(fd);
                if (owner) shm_unlink(name.c_str());
                throw std::runtime_error("Calendar exchange size mismatch");
            }
            void *mapping = mmap(nullptr, bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (mapping == MAP_FAILED) {
                if (owner) shm_unlink(name.c_str());
                throw std::runtime_error("Calendar exchange mapping failed");
            }
            header = static_cast<Header *>(mapping);
        }

        Mapping(const Mapping &) = delete;
        Mapping &operator=(const Mapping &) = delete;
        ~Mapping() {
            munmap(header, bytes());
            if (owner && coordinator == static_cast<uint32_t>(getpid())) shm_unlink(name.c_str());
        }
    };

public:
    using MappingCache = std::shared_ptr<Mapping>;

    explicit CalendarExchange(
        const CalendarPermit &request, bool owner = false, const Publications &plans = {}, MappingCache *cache = nullptr
    ) :
        request_(request),
        owner_(owner),
        deadline_(Clock::now() + timeout) {
        if (!request.size || request.size > max_ranks || request.rank >= request.size || !request.attempt ||
            !request.mapping_id)
            throw std::invalid_argument("invalid Calendar exchange membership");
        if (cache && *cache && (*cache)->id == request.mapping_id && (*cache)->coordinator == request.coordinator &&
            (*cache)->size == request.size && (*cache)->owner == owner) {
            mapping_ = *cache;
        } else {
            mapping_ = std::make_shared<Mapping>(request, owner);
            if (!owner) ++request_.mappings;
        }
        shared_ = mapping_->header;
        slots_ = reinterpret_cast<Slot *>(shared_ + 1);
        if (owner) {
            shared_->attempt = request.attempt;
            shared_->cancelled = 0;
            shared_->plans = plans;
            shared_->plans.front() = {request.expected_identity, request.previous_plan, request.train};
            for (uint32_t i = 0; i < request.size; ++i) {
                slots_[i] = {};
                if (request.previous_plan) slots_[i].ready = slots_[i].consumed = 1;
            }
            __atomic_store_n(&shared_->borrowers, 0, __ATOMIC_RELEASE);
        } else {
            // Closing a generation and taking the first borrow race on one word.
            // No old attachment can access an attempt while its slots are reset.
            auto count = __atomic_load_n(&shared_->borrowers, __ATOMIC_ACQUIRE);
            do {
                if (count >= closed - 1) throw std::runtime_error("Calendar exchange closed");
            } while (!__atomic_compare_exchange_n(
                &shared_->borrowers, &count, count + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
            ));
            if (shared_->attempt != request.attempt) {
                __atomic_fetch_sub(&shared_->borrowers, 1, __ATOMIC_RELEASE);
                throw std::runtime_error("stale Calendar exchange attempt");
            }
            if (cache) *cache = mapping_;
        }
    }

    CalendarExchange(const CalendarPermit &request, MappingCache &cache) :
        CalendarExchange(request, false, {}, &cache) {}

    CalendarExchange(const CalendarExchange &) = delete;
    CalendarExchange &operator=(const CalendarExchange &) = delete;
    ~CalendarExchange() {
        if (!owner_) __atomic_fetch_sub(&shared_->borrowers, 1, __ATOMIC_RELEASE);
    }

    MappingCache retire_mapping() {
        if (!owner_) return {};
        if (__atomic_fetch_or(&shared_->borrowers, closed, __ATOMIC_ACQ_REL) == 0) return mapping_;
        cancel();
        return {};
    }

    // Optional one-shot notification after a reader has armed a shared wait.
    std::function<void()> on_first_wait;

    void cancel() noexcept {
        if (!shared_ || __atomic_exchange_n(&shared_->cancelled, 1u, __ATOMIC_ACQ_REL)) return;
        // Change the word before waking. A member about to sleep on its old
        // value then observes a mismatch even if it missed the wake itself.
        for (uint32_t r = 0; r < request_.size; ++r) {
            auto &slot = slots_[r];
            for (auto *word : {&slot.ready, &slot.consumed, &slot.presence}) {
                __atomic_store_n(word, cancelled, __ATOMIC_RELEASE);
                simpler::ipc::wake_word(word);
            }
        }
    }

    void report(CalendarPermit &result) const noexcept {
        result.allgather_bytes = request_.allgather_bytes;
        result.gather_bytes = request_.gather_bytes;
        result.exchange_ns = request_.exchange_ns;
        result.mappings = request_.mappings;
        result.waits = request_.waits;
        result.sync_points = request_.sync_points;
    }

    CalendarPhaseGroup descriptor(CalendarPreparedPlan &result) {
        uint32_t flags = CALENDAR_GROUP_CONTROLLED | CALENDAR_GROUP_STORAGE;
        if (request_.train) flags |= CALENDAR_GROUP_TRAIN;
        return {request_.domain,
                request_.rank,
                request_.size,
                this,
                allgather,
                request_.generation,
                request_.attempt,
                request_.previous_plan,
                flags,
                &result,
                gather,
                request_.requested_samples,
                request_.storage_identity,
                shared_->plans.data()};
    }

private:
    CalendarPermit request_;
    bool owner_;
    Clock::time_point deadline_;
    MappingCache mapping_;
    Header *shared_;
    Slot *slots_;
    static constexpr uint32_t closed = 1u << 31;
    static constexpr int32_t cancelled = INT32_MIN;
    int32_t round_{0};

    // A completed round is positive. The presence word is immutable after
    // publication. For reusable payloads, the opposing barrier fences reuse.
    // A waiter marks the preceding value as -round_ before parking.
    // Publication and cancellation replace that word before waking readers.
    bool wait(int32_t *counter) {
        for (;;) {
            int32_t observed = __atomic_load_n(counter, __ATOMIC_ACQUIRE);
            if (observed == cancelled || __atomic_load_n(&shared_->cancelled, __ATOMIC_ACQUIRE)) return false;
            if (observed == round_) return true;
            if (observed != round_ - 1 && observed != -round_) return false;
            if (observed != -round_ &&
                !__atomic_compare_exchange_n(counter, &observed, -round_, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                continue;
            if (on_first_wait) std::exchange(on_first_wait, {})();
            const auto left = std::chrono::duration<double>(deadline_ - Clock::now()).count();
            ++request_.waits;
            if (left <= 0 || simpler::ipc::wait_word(counter, -round_, left) == simpler::ipc::WaitWordResult::ERROR)
                return false;
        }
    }

    bool publish(int32_t *counter) const {
        int32_t previous = round_ - 1;
        if (__atomic_compare_exchange_n(counter, &previous, round_, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            return true;
        if (previous != -round_ ||
            !__atomic_compare_exchange_n(counter, &previous, round_, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            return false;
        simpler::ipc::wake_word(counter);
        return true;
    }

    static int allgather(void *context, const void *local, size_t bytes, void *peers, size_t peer_bytes) {
        auto &self = *static_cast<CalendarExchange *>(context);
        if (self.exchange(local, bytes, peers, peer_bytes, false)) return 0;
        self.cancel();
        return -1;
    }

    static int gather(void *context, const void *local, size_t bytes, void *peers, size_t peer_bytes) {
        auto &self = *static_cast<CalendarExchange *>(context);
        if (self.exchange(local, bytes, peers, peer_bytes, true)) return 0;
        self.cancel();
        return -1;
    }

    bool exchange(const void *local, size_t bytes, void *peers, size_t peer_bytes, bool root_only) {
        const bool receives = !root_only || request_.rank == 0;
        if (!shared_ || owner_ || !local || !bytes || bytes > capacity || round_ == INT32_MAX) return false;
        if (receives ? (!peers || bytes * request_.size != peer_bytes) : (peers || peer_bytes)) return false;
        const auto start = Clock::now();
        auto *base = reinterpret_cast<char *>(slots_ + request_.size);
        auto &mine = slots_[request_.rank];
        // Claim before writing. A second mapping starting at zero cannot
        // read a completed peer round or overwrite an active one.
        int32_t previous = round_++;
        if (!__atomic_compare_exchange_n(&mine.claimed, &previous, round_, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return false;
        if (request_.previous_plan && round_ == 1) {
            // Each member publishes once. The slot remains readable even when a
            // mismatch sends another member straight into the cold exchange.
            if (root_only || bytes != 1) return false;
            std::memcpy(&mine.status, local, 1);
            ++request_.sync_points;
            if (!publish(&mine.presence)) return false;
            for (uint32_t i = 0; i < request_.size; ++i) {
                auto &slot = slots_[i];
                if (!wait(&slot.presence)) return false;
                static_cast<uint8_t *>(peers)[i] = slot.status;
            }
        } else {
            std::memcpy(base + capacity * request_.rank, local, bytes);
            mine.bytes = bytes;
            mine.root_only = root_only;
            request_.sync_points += 2;
            if (!publish(&mine.ready)) return false;
            for (uint32_t i = 0; i < request_.size; ++i) {
                auto &slot = slots_[i];
                if (!wait(&slot.ready) || slot.bytes != bytes || slot.root_only != root_only) return false;
                if (receives) std::memcpy(static_cast<char *>(peers) + bytes * i, base + capacity * i, bytes);
            }
            if (!publish(&mine.consumed)) return false;
            for (uint32_t i = 0; i < request_.size; ++i) {
                if (!wait(&slots_[i].consumed)) return false;
            }
        }
        (root_only ? request_.gather_bytes : request_.allgather_bytes) += bytes;
        request_.exchange_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        return true;
    }
};
