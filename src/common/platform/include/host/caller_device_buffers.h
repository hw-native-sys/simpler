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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

/**
 * The device allocations a caller minted here, and which runs are still using them.
 *
 * "Caller" is a distinction inside this device context, not a layer boundary: it means whoever
 * allocated through `device_malloc_ctx` (for example, via `DynamicDeviceMemory.malloc`), as
 * opposed to the regions this context mints for itself through `allocate_tensor`. Nothing here is
 * an L3-to-L2 protocol: no control command, no mailbox field, no change to the arguments' wire
 * form. Host-space tensors do not appear either, in any form: they are copied into a
 * `RetainedTempBump` slice the runner owns for the run's whole lifetime, which is a lifetime this
 * table has no question about, and the slice is not a caller mint so it could not resolve anyway.
 *
 * A caller device buffer is allocated by this process on the caller's request and freed on the
 * caller's request: the allocator's right to release is the caller's throughout, and nothing here
 * takes it. What this holds is a *borrow* — the statement that a run may still read or write those
 * bytes — and a release the borrow outlives is refused rather than performed.
 *
 * **Only caller mints are recorded.** The entry is made by the caller-facing device-malloc path, so
 * an address this process allocated for itself — a workspace region, a retained temporary, an arena
 * bank — is absent, and `resolve` therefore refuses it. A caller has no business naming one, and the
 * absence is what makes that refusal automatic rather than a list to maintain.
 *
 * **A span resolves to its containing allocation, not to a key.** A tensor may sit at an offset
 * inside a larger buffer, so the unit of proof is the allocation that covers the whole span — the
 * same rule `MemoryAllocator::owning_allocation` applies for host mappings, and for the same reason:
 * release is per allocation, so a borrow must be too.
 *
 * **A borrow belongs to a run identity, not to a count.** `borrow` is keyed on the run's own
 * identity, so a release names the run that took it and cannot discharge another run's reference.
 * Re-borrowing under one identity replaces that identity's set, which is what a re-prepared run
 * needs. A caller-owned submission keeps these facts under the original run handle before
 * releasing the slot. Checked finalization ends that run's borrows.
 *
 * **A borrow is about lifetime, and says nothing about readability.** Holding an allocation is not
 * producing it: two runs may legitimately take the same immutable input, and neither makes the
 * other's bytes unreadable. So the borrow answers only "may this be released", and a second,
 * separate fact answers "may this be read on the host now".
 *
 * **That second fact is a declared write, made by whoever knows the direction.** The storage a
 * run's arguments reach the lane in carries no direction, so the lane cannot supply it — but the
 * runtime's own bind receives the orchestration signature, so it declares which of its caller
 * spans it will write. `written_by_other_run` is then exactly the question a host reader has:
 * whether a *different* live run has said it produces these bytes. A shared read-only input is
 * declared by nobody and stays readable, which is what keeps every path that does not produce a
 * device tensor on the behaviour it already had.
 *
 * A declaration shares the borrow's identity and lifetime. A caller-owned run keeps
 * both facts through its final stream use, even after its slot is reused. The two
 * facts are discharged independently, including when the call held no borrow. A span that resolves
 * to no recorded allocation is ignored: there is nothing to protect.
 *
 * **An unproven run's facts are permanent, and they belong to the allocation.** When a run ended
 * without its last consumer being proven finished, the device may still be reading those bytes and
 * may still be writing the ones it declared; no later event can prove otherwise. So the allocation
 * keeps both marks for the process's remaining life: `free` refuses from then on, and a host read
 * of those bytes is refused from then on. They sit on the allocation rather than on the run's
 * identity because the run is gone and its slot — and so its identity — is handed to the next run,
 * which must inherit neither its permissions nor its debts. In one sentence: every path that ends
 * a run unproven also poisons the lane, so what these marks actually guard is a `free` or a host
 * read arriving *after* that — the lane is gone, so the refusal has to live on the allocation.
 *
 * This table is not teardown's authority and makes no claim about it. What a retained reference
 * says is that *this* path must not release the allocation; what teardown then does with it — a
 * successful reset that ends the generation, a failed release it records, a quarantine — is
 * decided where those outcomes are known, not here.
 *
 * Release holds this table's mutex before the allocator lock; release callbacks
 * must not reenter this table. Other operations call no external code under the lock.
 */
class CallerDeviceBuffers {
    friend class CallerDeviceBufferRetentionTest;
    struct Identity {
        uint64_t active{0};
        const void *reference{nullptr};
        Identity(uint64_t value = 0) :
            active(value) {}
        static Identity retained(const void *value) {
            Identity key;
            key.reference = value;
            return key;
        }
        bool operator==(const Identity &other) const { return active == other.active && reference == other.reference; }
    };
    struct IdentityHash {
        size_t operator()(const Identity &key) const noexcept {
            return std::hash<uint64_t>{}(key.active) ^ std::hash<const void *>{}(key.reference);
        }
    };
    struct Records {
        std::vector<uint64_t> bases;
        uint64_t active_alias{0};
        Records() = default;
        Records(std::vector<uint64_t> values, uint64_t alias = 0) :
            bases(std::move(values)),
            active_alias(alias) {}
    };
    struct RetainedRecord {
        std::vector<uint64_t> borrow_bases;
        std::vector<uint64_t> write_bases;
    };
    struct RetainedKey {
        Identity identity{};
        uint64_t epoch{0};
        bool operator==(const RetainedKey &other) const { return identity == other.identity && epoch == other.epoch; }
    };
    struct RetainedKeyHash {
        size_t operator()(const RetainedKey &key) const noexcept {
            return IdentityHash{}(key.identity) ^ (std::hash<uint64_t>{}(key.epoch) * 0x9e3779b97f4a7c15ULL);
        }
    };

public:
    // Compute borrows use pipeline-slot IDs; external buffer leases use the high-bit namespace.
    static constexpr uint64_t EXTERNAL_BORROW_MIN_ID = uint64_t{1} << 63;

    /** One span of a caller allocation a run names. */
    struct Span {
        uint64_t addr{0};
        uint64_t bytes{0};
    };

    /** A recorded allocation's own extent. */
    struct Allocation {
        uint64_t base{0};
        uint64_t bytes{0};
    };

    /**
     * Record one caller mint. Replaces any stale entry at the same base.
     *
     * A replacement is not an error: the platform may hand back an address a previous allocation
     * released, and the previous entry can only still be here if it was never borrowed — a borrowed
     * one cannot be freed. The new entry carries neither of the old one's marks, which is the same
     * statement: an allocation whose release was refused was never handed back to be re-minted.
     */
    void record(void *base, std::size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        const uint64_t key = reinterpret_cast<uint64_t>(base);
        if (!valid_span(key, bytes)) throw std::runtime_error("invalid caller allocation extent");
        std::scoped_lock lk(mu_);
        for (const auto &[existing, entry] : allocations_) {
            if (overlaps(key, bytes, existing, entry.bytes) &&
                (existing != key || entry.domain_managed || used_locked(existing))) {
                throw std::runtime_error("caller allocation overlaps a live or retained owner");
            }
        }
        allocations_[key] = Entry{static_cast<uint64_t>(bytes)};
    }

    /** Whether `base` is a recorded caller mint. */
    bool recorded(void *base) const {
        if (base == nullptr) return false;
        std::scoped_lock lk(mu_);
        const auto found = allocations_.find(reinterpret_cast<uint64_t>(base));
        return found != allocations_.end() && !found->second.domain_managed;
    }

    /**
     * The recorded allocation covering `[addr, addr + bytes)`, if any.
     *
     * A zero-length span resolves to nothing: it names no bytes, so there is nothing to own and
     * nothing to borrow. An empty tensor therefore stays on the path it has today.
     */
    bool resolve(uint64_t addr, uint64_t bytes, Allocation *out) const {
        if (addr == 0 || bytes == 0) return false;
        std::scoped_lock lk(mu_);
        return resolve_locked(addr, bytes, out);
    }

    /**
     * Take `identity`'s borrow over every span's containing allocation.
     *
     * Known allocations stay borrowed even when another span is external. The result reports
     * full coverage for joined admission, not whether any lifetime references were acquired.
     * Re-borrowing replaces this identity's set only after the new set has been collected.
     *
     * @return true when every span resolved; false still requires release(identity, keep).
     */
    bool borrow(uint64_t identity, const Span *spans, std::size_t count) {
        if (identity == 0) return false;
        std::scoped_lock lk(mu_);
        std::vector<uint64_t> taken;
        taken.reserve(count);
        bool all_resolved = true;
        for (std::size_t i = 0; i < count; ++i) {
            Allocation allocation;
            if (resolve_locked(spans[i].addr, spans[i].bytes, &allocation)) {
                if (allocations_.at(allocation.base).revoked) {
                    throw std::runtime_error("device span belongs to a revoked native domain");
                }
                taken.push_back(allocation.base);
            } else {
                all_resolved = false;
            }
        }
        if (identity < EXTERNAL_BORROW_MIN_ID)
            last_retained_epoch_.try_emplace(Identity(identity), watermark_oom_floor_);
        if (taken.empty()) {
            borrows_.erase(identity);
        } else {
            borrows_[identity] = std::move(taken);
        }
        return all_resolved;
    }

    /**
     * Discharge everything `identity` established, or keep it for good.
     *
     * Both facts are discharged, and independently: the borrow over the allocations this run
     * named, and its declaration of which of them it produces. A run can hold either without the
     * other — a declaration may be recorded without an admission borrow — and a slot holds
     * exactly one run at a time, so a later run under this
     * identity must inherit neither.
     *
     * `keep` is for a run whose last consumer could not be proven finished. It does not merely
     * delay the drop: each allocation is marked instead, so the release stays refused and the
     * bytes this run had declared stay unreadable, because nothing later can establish what the
     * device no longer holds or no longer writes. Marking is an update in place, so this call
     * allocates nothing and cannot fail on a teardown path.
     */
    void release(uint64_t identity, bool keep) {
        std::scoped_lock lk(mu_);
        release_locked(Identity(identity), keep);
    }

    /** Retain active borrows and write declarations under an epoch while finalization is pending. */
    void retain_retryable(uint64_t identity, uint64_t epoch) {
        if (identity == 0 || identity >= EXTERNAL_BORROW_MIN_ID) return;
        if (epoch == 0) {
            release(identity, true);
            return;
        }
        std::scoped_lock lk(mu_);
        const Identity key(identity);
        const auto last_it = last_retained_epoch_.find(key);
        const bool stale_epoch =
            last_it != last_retained_epoch_.end() ? (epoch <= last_it->second) : (epoch <= watermark_oom_floor_);
        if (stale_epoch) {
            if (borrows_.find(key) != borrows_.end() || writes_.find(key) != writes_.end()) {
                release_locked(key, true);
            }
            return;
        }
        if (retained_records_.find(RetainedKey{key, epoch}) != retained_records_.end()) return;
        const auto borrowed = borrows_.find(key);
        const auto written = writes_.find(key);
        if (borrowed == borrows_.end() && written == writes_.end()) {
            record_watermark_locked(key, epoch);
            return;
        }
        RetainedRecord record;
        if (borrowed != borrows_.end()) {
            record.borrow_bases = std::move(borrowed->second.bases);
            borrows_.erase(borrowed);
        }
        if (written != writes_.end()) {
            record.write_bases = std::move(written->second.bases);
            writes_.erase(written);
        }
        if (record.borrow_bases.empty() && record.write_bases.empty()) {
            record_watermark_locked(key, epoch);
            return;
        }
        record_watermark_locked(key, epoch);
        try {
            auto [it, inserted] = retained_records_.try_emplace(RetainedKey{key, epoch});
            if (!inserted) {
                for (const uint64_t base : it->second.borrow_bases)
                    mark_release_refused(base);
                for (const uint64_t base : it->second.write_bases) {
                    mark_write_unproven(base);
                    mark_release_refused(base);
                }
            }
            it->second = std::move(record);
        } catch (...) {
            for (const uint64_t base : record.borrow_bases)
                mark_release_refused(base);
            for (const uint64_t base : record.write_bases) {
                mark_write_unproven(base);
                mark_release_refused(base);
            }
        }
    }

    /** Settle one epoch-bound retention: drop on proven completion, otherwise permanently quarantine. */
    void settle_retryable(uint64_t identity, uint64_t epoch, bool proven_done) {
        if (identity == 0 || identity >= EXTERNAL_BORROW_MIN_ID || epoch == 0) return;
        std::scoped_lock lk(mu_);
        const Identity key(identity);
        record_watermark_locked(key, epoch);
        const auto retained = retained_records_.find(RetainedKey{key, epoch});
        if (retained == retained_records_.end()) return;
        if (!proven_done) {
            for (const uint64_t base : retained->second.borrow_bases)
                mark_release_refused(base);
            for (const uint64_t base : retained->second.write_bases) {
                mark_write_unproven(base);
                mark_release_refused(base);
            }
        }
        retained_records_.erase(retained);
    }

    /** Keep the slot's current borrows and writes under the original run handle. */
    bool retain_reference(const void *reference, uint64_t active_identity) {
        if (reference == nullptr || active_identity == 0) return false;
        std::scoped_lock lk(mu_);
        const auto key = Identity::retained(reference);
        if (borrows_.count(key) != 0 || writes_.count(key) != 0) return false;
        const auto borrowed = borrows_.find(active_identity);
        const auto written = writes_.find(active_identity);
        Records retained_borrows(
            borrowed == borrows_.end() ? std::vector<uint64_t>{} : borrowed->second.bases, active_identity
        );
        Records retained_writes(
            written == writes_.end() ? std::vector<uint64_t>{} : written->second.bases, active_identity
        );
        borrows_.emplace(key, std::move(retained_borrows));
        try {
            writes_.emplace(key, std::move(retained_writes));
        } catch (...) {
            borrows_.erase(key);
            throw;
        }
        return true;
    }

    /** The run now owns the borrows independently of its reusable slot. */
    void detach_reference(const void *reference) {
        std::scoped_lock lk(mu_);
        const auto key = Identity::retained(reference);
        const auto borrowed = borrows_.find(key);
        const auto written = writes_.find(key);
        if (borrowed != borrows_.end()) borrowed->second.active_alias = 0;
        if (written != writes_.end()) written->second.active_alias = 0;
    }

    /** Release this run's borrows and writes without altering a later occupant of its slot. */
    void release_reference(const void *reference, bool keep) {
        std::scoped_lock lk(mu_);
        release_locked(Identity::retained(reference), keep);
    }

    /**
     * Whether the allocation based at `base` may not be released — because a run still holds it,
     * or because one ended while it may still have been reaching it.
     */
    bool borrowed(void *base) const {
        if (base == nullptr) return false;
        std::scoped_lock lk(mu_);
        return borrowed_locked(reinterpret_cast<uint64_t>(base));
    }

    /**
     * Declare that `identity` writes the allocations covering `spans`.
     *
     * Made by the run's own bind, which is where the orchestration signature says which arguments
     * are outputs. Replaces this identity's previous declaration, so a re-prepared run states its
     * writes again rather than accumulating them, and is discharged by `release`.
     *
     * A span resolving to no recorded allocation is skipped rather than refused: this is a
     * statement about caller buffers, and an address that is not one protects nothing. It is also
     * not *nothing* — it is an unknown — so `unresolved_out` reports how many spans were skipped.
     * A caller that named a span it believes is produced can tell "this run produces no caller
     * buffer" from "this run produces bytes whose owner this context cannot prove", and the
     * readability fence is exactly as wide as what was recorded: it says nothing about a span
     * that did not resolve, and no protection is claimed for one.
     *
     * @return true when the statement is recorded. False means it is not, and the caller must not
     *         proceed as if it were: an undeclared producer reads as no producer, so a run whose
     *         declaration failed has to fail before it can write anything. The only way to fail is
     *         the allocation this statement needs. What makes that safe is the caller's refusal,
     *         not the state left behind: the previous declaration stays, and it may well name
     *         spans disjoint from the new one, so it is no substitute — the bind that could not
     *         declare is rejected before it publishes anything, which is why nothing of this run's
     *         ever reaches the device for another run to read.
     */
    bool
    declare_writes(uint64_t identity, const Span *spans, std::size_t count, std::size_t *unresolved_out = nullptr) {
        if (unresolved_out != nullptr) *unresolved_out = 0;
        if (identity == 0) return false;
        std::scoped_lock lk(mu_);
        try {
            std::vector<uint64_t> written;
            written.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                Allocation allocation;
                if (!resolve_locked(spans[i].addr, spans[i].bytes, &allocation)) {
                    if (unresolved_out != nullptr) ++*unresolved_out;
                    continue;
                }
                if (allocations_.at(allocation.base).revoked) return false;
                written.push_back(allocation.base);
            }
            if (identity < EXTERNAL_BORROW_MIN_ID)
                last_retained_epoch_.try_emplace(Identity(identity), watermark_oom_floor_);
            if (written.empty()) {
                writes_.erase(identity);
                return true;
            }
            writes_[identity] = std::move(written);
        } catch (...) {
            return false;
        }
        return true;
    }

    /**
     * Whether `[addr, addr + bytes)` has no readable content for `identity` yet.
     *
     * The question a host reader inside this process asks before reading a caller device buffer's
     * bytes: those bytes have no defined content until their producer finishes. A shared immutable
     * input has no declared writer and so stays readable — holding an allocation is not producing
     * it, which is why this asks about declarations and not about borrows.
     *
     * True when another live run has declared it produces them, or when a run that had declared
     * them ended without being proven finished. `identity` is excluded from the first, because a
     * run's own output is its own business: it is building the graph that will write those bytes.
     * It is not excluded from the second — that mark belongs to the allocation, not to a run, so
     * the next run to occupy this slot is refused just the same.
     */
    bool written_by_other_run(uint64_t identity, uint64_t addr, uint64_t bytes) const {
        if (addr == 0 || bytes == 0) return false;
        std::scoped_lock lk(mu_);
        Allocation allocation;
        if (!resolve_locked(addr, bytes, &allocation)) return false;
        const auto entry = allocations_.find(allocation.base);
        if (entry != allocations_.end() &&
            (entry->second.write_unproven || entry->second.revoked || retained_writes_base_locked(allocation.base)))
            return true;
        for (const auto &[writer, written] : writes_) {
            if (writer == Identity(identity) || (identity != 0 && written.active_alias == identity)) continue;
            for (const uint64_t one : written.bases) {
                if (one == allocation.base) return true;
            }
        }
        return false;
    }

    /**
     * Forget `base` so the caller's release may proceed, or refuse.
     *
     * Check and forget are one step under this lock. The release overload runs
     * its callback under the same lock and forgets only a successful release.
     *
     * @return true when nothing holds it and the entry is now gone.
     */
    bool forget_if_unborrowed(void *base) {
        return forget_if_unborrowed(base, [] {
            return true;
        });
    }

    /** Keep the record until release succeeds, excluding new borrows throughout. */
    template <typename Release>
    bool forget_if_unborrowed(void *base, Release release) {
        if (base == nullptr) return false;
        const uint64_t key = reinterpret_cast<uint64_t>(base);
        std::scoped_lock lk(mu_);
        const auto entry = allocations_.find(key);
        if (entry != allocations_.end() && entry->second.domain_managed) return false;
        if (borrowed_locked(key)) return false;
        if (!release()) return false;
        allocations_.erase(key);
        return true;
    }

    /** How many runs have declared a write. */
    std::size_t write_declaration_count() const {
        std::scoped_lock lk(mu_);
        std::size_t count = 0;
        for (const auto &[key, records] : writes_)
            if (!records.bases.empty() && records.active_alias == 0) ++count;
        return count;
    }

    /** Count original borrows at or above minimum_identity; zero includes retained references. */
    std::size_t borrow_count(uint64_t minimum_identity = 0) const {
        std::scoped_lock lk(mu_);
        std::size_t count = 0;
        for (const auto &[key, records] : borrows_) {
            if (key.active >= minimum_identity && !records.bases.empty() && records.active_alias == 0) ++count;
        }
        return count;
    }

    /** How many allocations are currently retained, permanently or retryably. */
    std::size_t retained_count() const {
        std::scoped_lock lk(mu_);
        std::size_t count = 0;
        for (const auto &[base, entry] : allocations_) {
            if (entry.release_refused || retained_borrows_base_locked(base)) ++count;
        }
        return count;
    }

    /** All registered storage extents. */
    std::size_t allocation_count() const {
        std::scoped_lock lk(mu_);
        return allocations_.size();
    }

    std::size_t caller_allocation_count() const {
        std::scoped_lock lk(mu_);
        std::size_t count = 0;
        for (const auto &[base, entry] : allocations_) {
            (void)base;
            if (!entry.domain_managed) ++count;
        }
        return count;
    }

    /** Register all native views backed by one communication allocation. */
    bool register_domain_owner(uint64_t session, uint64_t allocation, const Span *spans, std::size_t count) {
        if (session == 0 || spans == nullptr || count == 0) return false;
        std::scoped_lock lk(mu_);
        if (domain_session_releases_.find(session) != domain_session_releases_.end()) return false;
        const auto key = std::make_pair(session, allocation);
        if (domain_owners_.find(key) != domain_owners_.end()) return false;
        try {
            DomainOwner owner;
            owner.bases.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto &span = spans[i];
                if (!valid_span(span.addr, span.bytes)) return false;
                for (const auto &[base, entry] : allocations_) {
                    if (overlaps(span.addr, span.bytes, base, entry.bytes)) return false;
                }
                for (std::size_t j = 0; j < i; ++j) {
                    if (overlaps(span.addr, span.bytes, spans[j].addr, spans[j].bytes)) return false;
                }
                owner.bases.push_back(span.addr);
            }
            auto allocations = allocations_;
            auto domains = domain_owners_;
            for (std::size_t i = 0; i < count; ++i) {
                Entry entry{spans[i].bytes};
                entry.domain_managed = true;
                allocations.emplace(spans[i].addr, entry);
            }
            domains.emplace(key, std::move(owner));
            allocations_.swap(allocations);
            domain_owners_.swap(domains);
        } catch (...) {
            return false;
        }
        return true;
    }

    /** Revoke new uses, then reserve the sole platform release when no consumer remains. */
    bool begin_domain_release(uint64_t session, uint64_t allocation) {
        std::scoped_lock lk(mu_);
        if (domain_session_releases_.find(session) != domain_session_releases_.end()) return false;
        const auto found = domain_owners_.find(std::make_pair(session, allocation));
        if (found == domain_owners_.end()) return false;
        auto &owner = found->second;
        if (owner.state == DomainReleaseState::RELEASING || owner.state == DomainReleaseState::UNCONFIRMED)
            return false;
        owner.state = DomainReleaseState::REVOKED;
        for (uint64_t base : owner.bases)
            allocations_.at(base).revoked = true;
        if (domain_busy_locked(owner)) return false;
        owner.state = DomainReleaseState::RELEASING;
        return true;
    }

    /** A backend refusal before release drops the reservation and keeps all views revoked. */
    bool defer_domain_release(uint64_t session, uint64_t allocation) {
        std::scoped_lock lk(mu_);
        if (domain_session_releases_.find(session) != domain_session_releases_.end()) return false;
        const auto found = domain_owners_.find(std::make_pair(session, allocation));
        if (found == domain_owners_.end() || found->second.state != DomainReleaseState::RELEASING) return false;
        found->second.state = DomainReleaseState::REVOKED;
        return true;
    }

    /** Forget only an owner whose reserved platform release was confirmed successful. */
    bool finish_domain_release(uint64_t session, uint64_t allocation) {
        std::scoped_lock lk(mu_);
        const auto found = domain_owners_.find(std::make_pair(session, allocation));
        if (found == domain_owners_.end() || found->second.state != DomainReleaseState::RELEASING) return false;
        if (domain_busy_locked(found->second)) return false;
        for (uint64_t base : found->second.bases)
            allocations_.erase(base);
        domain_owners_.erase(found);
        return true;
    }

    /** An ambiguous platform outcome cannot authorize a retry, new loan, or address reuse. */
    bool mark_domain_release_unconfirmed(uint64_t session, uint64_t allocation) {
        std::scoped_lock lk(mu_);
        const auto found = domain_owners_.find(std::make_pair(session, allocation));
        if (found == domain_owners_.end() || found->second.state != DomainReleaseState::RELEASING) return false;
        found->second.state = DomainReleaseState::UNCONFIRMED;
        for (uint64_t base : found->second.bases) {
            auto &entry = allocations_.at(base);
            entry.revoked = true;
            entry.release_refused = true;
            entry.write_unproven = true;
        }
        return true;
    }

    /** Whether an allocation was enrolled, including revoked or quarantined owners. */
    bool has_domain_owner(uint64_t session, uint64_t allocation) const {
        std::scoped_lock lk(mu_);
        return domain_owners_.find(std::make_pair(session, allocation)) != domain_owners_.end();
    }

    /** Revoke a whole session before one implicit backend destruction.
     * Reservation is all-or-none; a busy session remains revoked until its users retire.
     * An individually reserved or ambiguous release cannot be consumed a second time.
     */
    bool begin_domain_session_release(uint64_t session) {
        if (session == 0) return false;
        std::scoped_lock lk(mu_);
        const auto pending = domain_session_releases_.find(session);
        if (pending != domain_session_releases_.end() && pending->second != DomainReleaseState::REVOKED) return false;
        for (const auto &[key, owner] : domain_owners_) {
            if (key.first == session &&
                (owner.state == DomainReleaseState::RELEASING || owner.state == DomainReleaseState::UNCONFIRMED))
                return false;
        }
        // Allocate the reservation before changing any owner.
        domain_session_releases_[session] = DomainReleaseState::REVOKED;
        bool busy = false;
        for (auto &[key, owner] : domain_owners_) {
            if (key.first != session) continue;
            owner.state = DomainReleaseState::REVOKED;
            for (uint64_t base : owner.bases)
                allocations_.at(base).revoked = true;
            busy = domain_busy_locked(owner) || busy;
        }
        if (busy) return false;
        for (auto &[key, owner] : domain_owners_) {
            if (key.first == session) owner.state = DomainReleaseState::RELEASING;
        }
        domain_session_releases_.at(session) = DomainReleaseState::RELEASING;
        return true;
    }

    /** A backend refusal before close drops the session reservation and keeps every view revoked. */
    bool defer_domain_session_release(uint64_t session) {
        std::scoped_lock lk(mu_);
        const auto pending = domain_session_releases_.find(session);
        if (pending == domain_session_releases_.end() || pending->second != DomainReleaseState::RELEASING) return false;
        for (const auto &[key, owner] : domain_owners_) {
            if (key.first == session && owner.state != DomainReleaseState::RELEASING) return false;
        }
        for (auto &[key, owner] : domain_owners_) {
            if (key.first == session) owner.state = DomainReleaseState::REVOKED;
        }
        pending->second = DomainReleaseState::REVOKED;
        return true;
    }

    /** A failed/ambiguous backend close quarantines all grants without retry. */
    bool finish_domain_session_release(uint64_t session, bool confirmed) {
        std::scoped_lock lk(mu_);
        const auto pending = domain_session_releases_.find(session);
        if (pending == domain_session_releases_.end() || pending->second != DomainReleaseState::RELEASING) return false;
        for (const auto &[key, owner] : domain_owners_) {
            if (key.first == session && (owner.state != DomainReleaseState::RELEASING || domain_busy_locked(owner)))
                return false;
        }
        for (auto it = domain_owners_.begin(); it != domain_owners_.end();) {
            if (it->first.first != session) {
                ++it;
                continue;
            }
            if (confirmed) {
                for (uint64_t base : it->second.bases)
                    allocations_.erase(base);
                it = domain_owners_.erase(it);
            } else {
                it->second.state = DomainReleaseState::UNCONFIRMED;
                for (uint64_t base : it->second.bases) {
                    auto &entry = allocations_.at(base);
                    entry.revoked = entry.release_refused = entry.write_unproven = true;
                }
                ++it;
            }
        }
        if (confirmed) domain_session_releases_.erase(pending);
        else pending->second = DomainReleaseState::UNCONFIRMED;
        return true;
    }

private:
    void record_watermark_locked(const Identity &key, uint64_t epoch) noexcept {
        const auto last_it = last_retained_epoch_.find(key);
        if (last_it != last_retained_epoch_.end()) {
            if (epoch > last_it->second) last_it->second = epoch;
            return;
        }
        try {
            last_retained_epoch_.try_emplace(key, epoch);
        } catch (...) {
            if (epoch > watermark_oom_floor_) watermark_oom_floor_ = epoch;
        }
    }

    void release_locked(Identity identity, bool keep) {
        const auto borrowed = borrows_.find(identity);
        const auto written = writes_.find(identity);
        if (keep) {
            if (borrowed != borrows_.end()) {
                for (const uint64_t base : borrowed->second.bases)
                    mark_release_refused(base);
            }
            if (written != writes_.end()) {
                for (const uint64_t base : written->second.bases) {
                    mark_write_unproven(base);
                    mark_release_refused(base);
                }
            }
        }
        if (borrowed != borrows_.end()) borrows_.erase(borrowed);
        if (written != writes_.end()) writes_.erase(written);
    }

    static bool contains_base(const std::vector<uint64_t> &bases, uint64_t base) {
        for (const uint64_t one : bases) {
            if (one == base) return true;
        }
        return false;
    }

    bool retained_borrows_base_locked(uint64_t base) const {
        for (const auto &[key, retained] : retained_records_) {
            (void)key;
            if (contains_base(retained.borrow_bases, base) || contains_base(retained.write_bases, base)) return true;
        }
        return false;
    }

    bool retained_writes_base_locked(uint64_t base) const {
        for (const auto &[key, retained] : retained_records_) {
            (void)key;
            if (contains_base(retained.write_bases, base)) return true;
        }
        return false;
    }

    /** One registered extent, its owner kind and facts that can outlive every run. */
    struct Entry {
        uint64_t bytes{0};
        // The allocation may never be released: a run that could still reach it ended without its
        // last consumer being proven finished.
        bool release_refused{false};
        // Its bytes may never be read on the host: a run that had declared it produces them ended
        // the same way, so nothing can establish that the write completed.
        bool write_unproven{false};
        bool domain_managed{false};
        bool revoked{false};
    };

    enum class DomainReleaseState { ACTIVE, REVOKED, RELEASING, UNCONFIRMED };
    struct DomainOwner {
        std::vector<uint64_t> bases;
        DomainReleaseState state{DomainReleaseState::ACTIVE};
    };

    static bool valid_span(uint64_t addr, uint64_t bytes) {
        return addr != 0 && bytes != 0 && bytes <= std::numeric_limits<uint64_t>::max() - addr;
    }

    static bool overlaps(uint64_t a, uint64_t bytes_a, uint64_t b, uint64_t bytes_b) {
        return a <= b ? b - a < bytes_a : a - b < bytes_b;
    }

    bool used_locked(uint64_t base) const {
        if (borrowed_locked(base)) return true;
        for (const auto &[identity, written] : writes_) {
            (void)identity;
            for (uint64_t one : written.bases) {
                if (one == base) return true;
            }
        }
        return false;
    }

    bool domain_busy_locked(const DomainOwner &owner) const {
        for (uint64_t base : owner.bases) {
            if (used_locked(base)) return true;
        }
        return false;
    }

    // Linear over caller allocations and granted communication views, under the leaf mutex.
    bool resolve_locked(uint64_t addr, uint64_t bytes, Allocation *out) const {
        if (addr == 0 || bytes == 0) return false;
        for (const auto &[base, entry] : allocations_) {
            if (addr < base) continue;
            // Both halves matter: the span has to start inside the allocation and end inside it,
            // and the end test is written against the remaining extent so a caller-supplied length
            // cannot overflow the address into a pass.
            if (addr - base > entry.bytes || bytes > entry.bytes - (addr - base)) continue;
            if (out != nullptr) *out = Allocation{base, entry.bytes};
            return true;
        }
        return false;
    }

    void mark_release_refused(uint64_t base) {
        const auto entry = allocations_.find(base);
        if (entry != allocations_.end()) entry->second.release_refused = true;
    }

    void mark_write_unproven(uint64_t base) {
        const auto entry = allocations_.find(base);
        if (entry != allocations_.end()) entry->second.write_unproven = true;
    }

    bool borrowed_locked(uint64_t base) const {
        const auto entry = allocations_.find(base);
        if ((entry != allocations_.end() && entry->second.release_refused) || retained_borrows_base_locked(base))
            return true;
        for (const auto &[identity, held] : borrows_) {
            (void)identity;
            for (const uint64_t one : held.bases) {
                if (one == base) return true;
            }
        }
        return false;
    }

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Entry> allocations_;
    std::map<std::pair<uint64_t, uint64_t>, DomainOwner> domain_owners_;
    std::map<uint64_t, DomainReleaseState> domain_session_releases_;
    std::unordered_map<Identity, Records, IdentityHash> borrows_;
    std::unordered_map<RetainedKey, RetainedRecord, RetainedKeyHash> retained_records_;
    std::unordered_map<Identity, uint64_t, IdentityHash> last_retained_epoch_;
    uint64_t watermark_oom_floor_{0};
    // Which allocations each run has said it produces. Separate from `borrows_` because the two
    // answer different questions and are established at different moments: the borrow at
    // admission, the declaration at that run's own bind.
    std::unordered_map<Identity, Records, IdentityHash> writes_;
};
