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

#include "urma_transport.h"
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace wse {
// Set SIMPLER_WSE_URMA_TRACE to a local JSON Lines file. One append per
// record, shared across processes. Order by monotonic_ns, not file position.
// Join submit to ipc_ready by (engine,ticket), sender to receiver by
// (run,op,src,dst,seq), and consume to notify by
// (run,dst,dst_core,notify,notify_generation,offset,epoch).
class UrmaTrace {
    using Clock = UrmaTransport::Clock;
    int fd_ = -1;
    const uint64_t engine_;
    std::string run_;

    template <class Fields>
    void emit(const char *event, Clock::time_point time, Fields fields) const noexcept {
        if (fd_ < 0) return;
        try {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
            std::ostringstream out;
            out << "{\"event\":\"" << event << "\",\"monotonic_ns\":" << ns << ",\"run\":" << std::quoted(run_)
                << ",\"engine\":" << engine_;
            fields(out);
            out << "}\n";
            const auto line = out.str();
            if (::write(fd_, line.data(), line.size()) != static_cast<ssize_t>(line.size()))
                std::fprintf(stderr, "WSE URMA: incomplete trace write\n");
        } catch (...) {
            std::fprintf(stderr, "WSE URMA: failed to encode trace event\n");
        }
    }

    static void notification(std::ostream &out, UrmaWindow key, uint64_t offset, uint32_t epoch) {
        out << ",\"notify\":" << key.id << ",\"notify_generation\":" << key.generation << ",\"offset\":" << offset
            << ",\"epoch\":" << epoch;
    }

public:
    UrmaTrace(const std::string &path, uint64_t engine) :
        engine_(engine) {
        const auto *file = std::getenv("SIMPLER_WSE_URMA_TRACE");
        if (!file || !*file) return;
        run_ = path.substr(path.find_last_of('/') + 1);
        fd_ = ::open(file, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (fd_ < 0) {
            std::perror("WSE URMA: open trace file");
            return;
        }
        struct stat info{};
        if (::fstat(fd_, &info) || !S_ISREG(info.st_mode)) {
            std::fprintf(stderr, "WSE URMA: trace destination must be a regular file\n");
            ::close(fd_);
            fd_ = -1;
        }
    }
    UrmaTrace(const UrmaTrace &) = delete;
    UrmaTrace &operator=(const UrmaTrace &) = delete;
    ~UrmaTrace() {
        if (fd_ >= 0) ::close(fd_);
    }

    Clock::time_point now() const noexcept { return fd_ < 0 ? Clock::time_point{} : Clock::now(); }

    void transfer(
        const char *event, const UrmaTransfer &t, uint64_t ticket, uint64_t sequence, Clock::time_point time = {}
    ) const noexcept {
        if (fd_ < 0) return;
        emit(event, time == Clock::time_point{} ? now() : time, [&](std::ostream &out) {
            out << ",\"src\":" << t.src.device << ",\"src_core\":" << t.src.core << ",\"src_window\":" << t.src.id
                << ",\"src_generation\":" << t.src.generation << ",\"dst\":" << t.dst.device
                << ",\"dst_core\":" << t.dst.core << ",\"dst_window\":" << t.dst.id
                << ",\"dst_generation\":" << t.dst.generation << ",\"bytes\":" << t.rows * t.row_bytes
                << ",\"src_offset\":" << t.src_offset << ",\"dst_offset\":" << t.dst_offset << ",\"rows\":" << t.rows
                << ",\"row_bytes\":" << t.row_bytes << ",\"src_stride_bytes\":" << t.src_stride_bytes
                << ",\"dst_stride_bytes\":" << t.dst_stride_bytes
                << ",\"op\":" << std::quoted(t.operation == UrmaOperation::Read ? "read" : "write")
                << ",\"src_memory\":" << std::quoted(t.src.memory == UrmaMemory::Global ? "gm" : "sram")
                << ",\"dst_memory\":" << std::quoted(t.dst.memory == UrmaMemory::Global ? "gm" : "sram");
            if (ticket) out << ",\"ticket\":" << ticket;
            if (sequence) out << ",\"seq\":" << sequence;
            if (t.notify.id) notification(out, t.notify, t.notify_offset, t.notify_value);
        });
    }

    void timeout(uint32_t worker, UrmaEvent event) const noexcept {
        emit("timeout", now(), [&](std::ostream &out) {
            out << ",\"worker\":" << worker << ",\"ticket\":" << event.id;
        });
    }

    void
    timeout(uint32_t worker, UrmaWindow key, uint64_t offset, uint32_t expected, uint32_t observed) const noexcept {
        emit("timeout", now(), [&](std::ostream &out) {
            out << ",\"worker\":" << worker << ",\"dst\":" << key.device << ",\"dst_core\":" << key.core
                << ",\"expected\":" << expected << ",\"observed\":" << observed;
            notification(out, key, offset, expected);
        });
    }

    void cancel(uint32_t device) const noexcept {
        emit("cancel", now(), [&](std::ostream &out) {
            out << ",\"device\":" << device;
        });
    }

    // The observable consumer event is a successful PE acquire, not an
    // assertion that the algorithm has finished reading the payload.
    void consume(UrmaWindow key, uint64_t offset, uint32_t epoch, uint32_t worker) const noexcept {
        emit("consume", now(), [&](std::ostream &out) {
            out << ",\"dst\":" << key.device << ",\"dst_core\":" << key.core << ",\"worker\":" << worker;
            notification(out, key, offset, epoch);
        });
    }
};
}  // namespace wse
