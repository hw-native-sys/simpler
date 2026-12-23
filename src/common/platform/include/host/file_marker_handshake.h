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

#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>

namespace file_marker_handshake {

enum class Stage {
    COMPLETE,
    ARRIVAL_PUBLISH,
    ARRIVAL_WAIT,
    DEPARTURE_PUBLISH,
    DEPARTURE_WAIT,
    CONFIRMATION,
    CLEANUP,
    RELEASE_PUBLISH,
    RELEASE_WAIT,
    RELEASE_REMOVE,
};

enum class Error {
    NONE,
    MARKER_WRITE_FAILED,
    MARKER_READ_FAILED,
    MARKER_REMOVE_FAILED,
    CLEANUP_FAILED,
    TIMED_OUT,
    ABORTED,
};

struct Result {
    Error error{Error::NONE};
    Stage stage{Stage::COMPLETE};
    int rank{-1};
    std::string path;
    std::error_code system_error;
    size_t failure_count{0};
    bool rootinfo_retired{true};
    bool release_publish_failed{false};

    bool ok() const { return error == Error::NONE; }

    bool is_final_release_cleanup_only_error() const {
        if (error == Error::CLEANUP_FAILED && stage == Stage::CLEANUP) {
            return rootinfo_retired && !release_publish_failed;
        }
        return error == Error::MARKER_REMOVE_FAILED && stage == Stage::RELEASE_REMOVE;
    }
};

enum class TeardownVoteOutcome {
    READY,
    DEFERRED,
    FAILED,
};

enum class DestroyWait { ARRIVALS, ROOT_CONFIRMATION };

struct WaitOptions {
    std::chrono::milliseconds timeout{std::chrono::seconds(120)};
    std::chrono::milliseconds poll_interval{std::chrono::milliseconds(50)};
    std::string abort_path{};
};

inline const char *stage_name(Stage stage) {
    switch (stage) {
    case Stage::COMPLETE:
        return "complete";
    case Stage::ARRIVAL_PUBLISH:
        return "arrival publish";
    case Stage::ARRIVAL_WAIT:
        return "arrival wait";
    case Stage::DEPARTURE_PUBLISH:
        return "departure publish";
    case Stage::DEPARTURE_WAIT:
        return "departure wait";
    case Stage::CONFIRMATION:
        return "root confirmation";
    case Stage::CLEANUP:
        return "cleanup";
    case Stage::RELEASE_PUBLISH:
        return "release publish";
    case Stage::RELEASE_WAIT:
        return "release wait";
    case Stage::RELEASE_REMOVE:
        return "release remove";
    }
    return "unknown";
}

inline std::string handshake_dir(const std::string &rootinfo_path) {
    const auto last_slash = rootinfo_path.rfind('/');
    if (last_slash == std::string::npos) return ".";
    return rootinfo_path.substr(0, last_slash);
}

inline std::string handshake_prefix(const std::string &rootinfo_path) {
    const auto last_slash = rootinfo_path.rfind('/');
    return last_slash == std::string::npos ? rootinfo_path : rootinfo_path.substr(last_slash + 1);
}

inline std::string run_token_hex(uint64_t run_token) {
    std::ostringstream oss;
    oss << std::hex << run_token;
    return oss.str();
}

inline std::string marker_path(const std::string &rootinfo_path, uint64_t run_token, const std::string &tag, int rank) {
    return handshake_dir(rootinfo_path) + "/barrier_" + handshake_prefix(rootinfo_path) + "_" + tag + "_" +
           run_token_hex(run_token) + "_" + std::to_string(rank) + ".ready";
}

inline Result publish_marker(const std::string &path, Stage stage, int rank, const char *payload = "1") {
    // Waiters treat visibility as publication, so never expose a partial
    // marker. Each token/tag/rank path has exactly one serialized writer.
    const std::string tmp_path = path + ".tmp";
    const auto failure = [&](const std::string &failed_path, int code) {
        return Result{Error::MARKER_WRITE_FAILED, stage, rank, failed_path, {code, std::generic_category()}, 1};
    };
    auto *marker = std::fopen(tmp_path.c_str(), "w");
    if (!marker) return failure(tmp_path, errno);
    int error = std::fputs(payload, marker) == EOF ? errno : 0;
    if (std::fclose(marker) != 0 && !error) error = errno;
    if (!error && std::rename(tmp_path.c_str(), path.c_str()) == 0) return {};
    const int code = error ? error : errno;
    std::remove(tmp_path.c_str());
    return failure(error ? tmp_path : path, code);
}

inline bool publish_marker(const std::string &path, const char *payload = "1") {
    return publish_marker(path, Stage::COMPLETE, -1, payload).ok();
}

inline void record_cleanup_error(Result &result, const std::string &path, std::error_code ec) {
    if (!ec) return;
    if (result.ok()) {
        result.error = Error::CLEANUP_FAILED;
        result.stage = Stage::CLEANUP;
        result.path = path;
        result.system_error = ec;
    }
    ++result.failure_count;
}

inline Result cleanup(const std::string &rootinfo_path) {
    Result result;
    std::error_code ec;
    std::filesystem::remove(rootinfo_path, ec);
    result.rootinfo_retired = !ec;
    record_cleanup_error(result, rootinfo_path, ec);

    const std::string prefix = "barrier_" + handshake_prefix(rootinfo_path) + "_";
    const std::string dir = handshake_dir(rootinfo_path);
    std::filesystem::directory_iterator entry(dir, ec);
    const std::filesystem::directory_iterator end;
    while (!ec && entry != end) {
        const std::string name = entry->path().filename().string();
        if (name.rfind(prefix, 0) == 0 && name.size() >= 6 && name.substr(name.size() - 6) == ".ready") {
            std::error_code entry_ec;
            const auto status = entry->symlink_status(entry_ec);
            if (!entry_ec && !std::filesystem::is_regular_file(status)) {
                entry_ec = std::make_error_code(std::errc::invalid_argument);
            }
            if (!entry_ec) std::filesystem::remove(entry->path(), entry_ec);
            record_cleanup_error(result, entry->path().string(), entry_ec);
        }
        entry.increment(ec);
    }
    record_cleanup_error(result, dir, ec);
    return result;
}

inline Result wait_for_path(
    const std::string &path, Stage stage, int rank, std::chrono::steady_clock::time_point deadline,
    std::chrono::milliseconds poll_interval, const std::string &abort_path = {}
) {
    while (true) {
        if (!abort_path.empty() && std::ifstream(abort_path).good()) {
            return {Error::ABORTED, stage, rank, abort_path, {ECANCELED, std::generic_category()}};
        }
        std::ifstream marker(path);
        if (marker.good()) return {};
        if (std::chrono::steady_clock::now() >= deadline) {
            return {Error::TIMED_OUT, stage, rank, path, {ETIMEDOUT, std::generic_category()}};
        }
        std::this_thread::sleep_for(poll_interval);
    }
}

inline Result wait_for_marker(
    const std::string &rootinfo_path, uint64_t run_token, const char *tag, int rank, Stage stage,
    std::chrono::steady_clock::time_point deadline, const WaitOptions &options
) {
    return wait_for_path(
        marker_path(rootinfo_path, run_token, tag, rank), stage, rank, deadline, options.poll_interval,
        options.abort_path
    );
}

inline TeardownVoteOutcome coordinate_teardown_vote(
    const std::string &rootinfo_path, int rank, int nranks, uint64_t run_token, const std::string &vote_tag_prefix,
    uint64_t attempt, bool local_ready, WaitOptions options = {}
) {
    if (!options.abort_path.empty() && std::ifstream(options.abort_path).good()) {
        return TeardownVoteOutcome::FAILED;
    }
    if (nranks <= 0 || rank < 0 || rank >= nranks) return TeardownVoteOutcome::FAILED;
    if (nranks == 1) return local_ready ? TeardownVoteOutcome::READY : TeardownVoteOutcome::DEFERRED;
    const std::string tag = vote_tag_prefix + std::to_string(attempt);
    if (!publish_marker(marker_path(rootinfo_path, run_token, tag, rank), local_ready ? "R" : "D")) {
        return TeardownVoteOutcome::FAILED;
    }

    const auto deadline = std::chrono::steady_clock::now() + options.timeout;
    while (true) {
        if (!options.abort_path.empty() && std::ifstream(options.abort_path).good()) {
            return TeardownVoteOutcome::FAILED;
        }
        bool all_voted = true;
        bool any_deferred = !local_ready;
        for (int peer = 0; peer < nranks; ++peer) {
            std::ifstream vote_file(marker_path(rootinfo_path, run_token, tag, peer));
            char vote = 0;
            if (vote_file.good() && vote_file.get(vote)) {
                if (vote == 'D') {
                    any_deferred = true;
                    continue;
                }
                if (vote == 'R') continue;
            }
            all_voted = false;
        }
        if (all_voted) return any_deferred ? TeardownVoteOutcome::DEFERRED : TeardownVoteOutcome::READY;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return TeardownVoteOutcome::FAILED;
        const auto remaining = std::chrono::duration_cast<std::chrono::steady_clock::duration>(deadline - now);
        const auto interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(options.poll_interval);
        std::this_thread::sleep_for(interval < remaining ? interval : remaining);
    }
}

inline std::string release_path(const std::string &rootinfo_path, uint64_t run_token, int rank) {
    // Deliberately outside cleanup()'s barrier_<rootinfo>_*.ready namespace.
    // A subsequent rank-0 init must not remove this file before its follower
    // has observed and unlinked it. A crashed follower can leave one small,
    // token-scoped file; it may only be swept after every rank has joined a
    // newer generation, never by the init-entry cleanup.
    return rootinfo_path + ".destroy_released." + run_token_hex(run_token) + "." + std::to_string(rank);
}

inline std::string failure_path(const std::string &rootinfo_path, uint64_t run_token) {
    // Like final releases, failures must survive cleanup and the next init's sweep.
    return rootinfo_path + ".destroy_failed." + run_token_hex(run_token);
}

inline bool publish_failure(const std::string &path) {
    if (path.empty()) return true;
    // Existence is the entire message; multiple ranks can report the same failure.
    const int fd = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return errno == EEXIST;
    close(fd);
    return true;
}

// Rank zero publishes its one-byte arrival marker before anyone maps it.
// Each mapping stays valid across unlink. A stalled writer cannot prevent
// another rank from committing a timeout or overwrite that decision later.
class DestroyDecision {
public:
    DestroyDecision() = default;
    DestroyDecision(const DestroyDecision &) = delete;
    DestroyDecision &operator=(const DestroyDecision &) = delete;
    ~DestroyDecision() {
        if (state_) munmap(state_, 1);
    }

    int map(const std::string &path) {
        int fd;
        do {
            fd = open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) return errno;

        struct stat st{};
        int error = 0;
        if (fstat(fd, &st) != 0) error = errno;
        else if (!S_ISREG(st.st_mode) || st.st_size != 1) error = EINVAL;
        else {
            void *addr = mmap(nullptr, 1, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (addr == MAP_FAILED) error = errno;
            else state_ = static_cast<char *>(addr);
        }
        close(fd);
        return error;
    }

    // The exchange returns the winning byte even if a peer won between
    // our last observation and this vote. No second I/O can undo success.
    char decide(char vote) const {
        static_assert(__atomic_always_lock_free(1, nullptr), "decision must be atomic across processes");
        char expected = '1';
        return __atomic_compare_exchange_n(state_, &expected, vote, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) ?
                   vote :
                   expected;
    }

    Result wait(
        const std::string &path, int rank, std::chrono::steady_clock::time_point deadline, const WaitOptions &options
    ) const {
        while (true) {
            char state = __atomic_load_n(state_, __ATOMIC_ACQUIRE);
            if (state == 'C') return {};
            const bool aborted = !options.abort_path.empty() && std::ifstream(options.abort_path).good();
            const bool expired = std::chrono::steady_clock::now() >= deadline;
            if (state == '1') {
                if (rank != 0 && !aborted && !expired) {
                    std::this_thread::sleep_for(options.poll_interval);
                    continue;
                }
                state = decide(aborted || expired ? 'A' : 'C');
            }
            if (state == 'C') return {};
            if (state != 'A')
                return {Error::MARKER_READ_FAILED, Stage::CONFIRMATION, rank, path, {EIO, std::generic_category()}};
            const bool timeout = expired && !aborted;
            return {
                timeout ? Error::TIMED_OUT : Error::ABORTED,
                Stage::CONFIRMATION,
                rank,
                path,
                {timeout ? ETIMEDOUT : ECANCELED, std::generic_category()}
            };
        }
    }

private:
    char *state_ = nullptr;
};

inline Result destroy_barrier(
    const std::string &rootinfo_path, int rank, int nranks, uint64_t run_token, WaitOptions options = {},
    DestroyWait wait = DestroyWait::ARRIVALS
) {
    constexpr const char *kArrivalTag = "destroy";
    constexpr const char *kDepartureTag = "destroy_departed";
    const auto deadline = std::chrono::steady_clock::now() + options.timeout;

    const auto arrival =
        publish_marker(marker_path(rootinfo_path, run_token, kArrivalTag, rank), Stage::ARRIVAL_PUBLISH, rank);
    if (!arrival.ok()) return arrival;
    for (int peer_rank = 0; peer_rank < nranks; ++peer_rank) {
        Result result =
            wait_for_marker(rootinfo_path, run_token, kArrivalTag, peer_rank, Stage::ARRIVAL_WAIT, deadline, options);
        if (!result.ok()) return result;
    }

    // Publish departure only after acquiring the shared decision byte.
    const bool confirm = wait == DestroyWait::ROOT_CONFIRMATION && nranks > 1;
    DestroyDecision decision;
    std::string path;
    if (confirm) {
        path = marker_path(rootinfo_path, run_token, kArrivalTag, 0);
        const int error = decision.map(path);
        if (error)
            return {Error::MARKER_READ_FAILED, Stage::CONFIRMATION, rank, path, {error, std::generic_category()}};
    }
    const auto departure =
        publish_marker(marker_path(rootinfo_path, run_token, kDepartureTag, rank), Stage::DEPARTURE_PUBLISH, rank);
    if (!departure.ok()) return departure;
    if (rank == 0) {
        for (int follower = 1; follower < nranks; ++follower) {
            Result result = wait_for_marker(
                rootinfo_path, run_token, kDepartureTag, follower, Stage::DEPARTURE_WAIT, deadline, options
            );
            if (!result.ok()) return result;
        }
    }
    if (confirm) return decision.wait(path, rank, deadline, options);
    return {};
}

inline Result release_after_cleanup(
    const std::string &rootinfo_path, int rank, int nranks, uint64_t run_token, WaitOptions options = {}
) {
    if (rank == 0) {
        Result cleanup_result = cleanup(rootinfo_path);
        if (!cleanup_result.rootinfo_retired) {
            (void)publish_failure(options.abort_path);
            return cleanup_result;
        }

        Result first_error = cleanup_result;
        for (int follower_rank = 1; follower_rank < nranks; ++follower_rank) {
            const auto release = publish_marker(
                release_path(rootinfo_path, run_token, follower_rank), Stage::RELEASE_PUBLISH, follower_rank
            );
            if (!release.ok()) {
                (void)publish_failure(options.abort_path);
                if (first_error.ok()) first_error = release;
                first_error.release_publish_failed = true;
            }
        }
        return first_error;
    }

    const std::string path = release_path(rootinfo_path, run_token, rank);
    Result wait_result = wait_for_path(
        path, Stage::RELEASE_WAIT, rank, std::chrono::steady_clock::now() + options.timeout, options.poll_interval,
        options.abort_path
    );
    if (!wait_result.ok()) return wait_result;

    std::error_code ec;
    const bool removed = std::filesystem::remove(path, ec);
    if (ec || !removed) {
        if (!ec) ec = std::make_error_code(std::errc::no_such_file_or_directory);
        return {Error::MARKER_REMOVE_FAILED, Stage::RELEASE_REMOVE, rank, path, ec, 1};
    }
    return {};
}

// All callers have completed the allocation's release barrier before entry.
// A consumed marker is the last publication by that rank for this allocation.
inline Result retire_allocation(
    const std::string &rootinfo_path, int rank, int nranks, uint64_t run_token, uint64_t allocation_id,
    WaitOptions options = {}
) {
    const std::string prefix = "alloc_" + std::to_string(allocation_id) + "_";
    const std::string consumed = prefix + "release_consumed";
    const std::string own = marker_path(rootinfo_path, run_token, consumed, rank);
    const auto publication = publish_marker(own, Stage::DEPARTURE_PUBLISH, rank);
    if (!publication.ok()) return publication;
    if (rank != 0) return {};
    const auto deadline = std::chrono::steady_clock::now() + options.timeout;
    for (int peer = 0; peer < nranks; ++peer) {
        Result result =
            wait_for_marker(rootinfo_path, run_token, consumed.c_str(), peer, Stage::DEPARTURE_WAIT, deadline, options);
        if (!result.ok()) return result;
    }
    // Every release-barrier reader has departed; no rank reads consumed markers after publishing its own.
    constexpr std::array<const char *, 13> phases{"fabric_announce", "fabric_ready",     "ipc_announce",
                                                  "ipc_p2p_ready",   "p2p_ready",        "host_ready",
                                                  "host_failed",     "host_window",      "host_mapped",
                                                  "release",         "release_consumed", "rdma_failed",
                                                  "device_failed"};
    Result result;
    for (const auto *phase : phases) {
        for (int peer = 0; peer < nranks; ++peer) {
            const auto path = marker_path(rootinfo_path, run_token, prefix + phase, peer);
            std::error_code ec;
            std::filesystem::remove(path, ec);
            record_cleanup_error(result, path, ec);
        }
    }
    // RDMA all-gather rounds and teardown vote attempts vary in count by
    // allocation. Sweep only exact numeric-round names for this allocation, run and member.
    const auto rdma_prefix = "barrier_" + handshake_prefix(rootinfo_path) + "_" + prefix + "rdma_";
    const auto vote_prefix = "barrier_" + handshake_prefix(rootinfo_path) + "_" + prefix + "release_vote_";
    const auto dir = handshake_dir(rootinfo_path);
    std::error_code ec;
    std::filesystem::directory_iterator entry(dir, ec), end;
    while (!ec && entry != end) {
        const auto name = entry->path().filename().string();
        std::size_t round_start = 0;
        if (name.rfind(rdma_prefix, 0) == 0) round_start = rdma_prefix.size();
        else if (name.rfind(vote_prefix, 0) == 0) round_start = vote_prefix.size();
        if (round_start != 0) {
            for (int peer = 0; peer < nranks; ++peer) {
                const auto suffix = "_" + run_token_hex(run_token) + "_" + std::to_string(peer) + ".ready";
                if (name.size() <= round_start + suffix.size() ||
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
                    continue;
                const auto round = name.substr(round_start, name.size() - round_start - suffix.size());
                if (round.find_first_not_of("0123456789") != std::string::npos) continue;
                std::error_code entry_ec;
                if (!std::filesystem::is_regular_file(entry->symlink_status(entry_ec)) && !entry_ec)
                    entry_ec = std::make_error_code(std::errc::invalid_argument);
                if (!entry_ec) std::filesystem::remove(entry->path(), entry_ec);
                record_cleanup_error(result, entry->path().string(), entry_ec);
                break;
            }
        }
        entry.increment(ec);
    }
    record_cleanup_error(result, dir, ec);
    return result;
}

}  // namespace file_marker_handshake
