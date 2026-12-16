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
#include "wse/barrier_trace.h"
#include "runtime_c_api.h"
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>

namespace wse {
class BarrierTrace {
public:
    BarrierTrace(const char *directory, const NativeRunDescriptor &run, uint32_t device) noexcept :
        run_id_(run.run_id),
        dispatch_(run.dispatch_id),
        generation_(run.generation),
        slot_(run.pipeline_slot),
        provenance_(run.provenance),
        device_(device) {
        if (!directory || !*directory) return;
        try {
            for (size_t i = 0; i < sizeof(provenance_.owner_instance_id); ++i)
                std::snprintf(owner_ + 2 * i, 3, "%02x", provenance_.owner_instance_id[i]);
            std::filesystem::create_directories(directory);
            // A descriptor may be reused verbatim. The recording itself
            // provides the join to its PE trace, independent of lease values.
            auto path = (std::filesystem::path(directory) / "wse_barriers.XXXXXX.jsonl").string();
            const int fd = mkostemps(path.data(), 6, O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("cannot create exclusive dispatch barrier recording");
            file_ = fdopen(fd, "w");
            if (!file_) {
                close(fd);
                throw std::runtime_error("cannot open dispatch barrier recording");
            }
            path.erase(0, path.rfind('/') + 1);
            filename_ = std::move(path);
            std::fputs("{\"record\":\"header\",\"version\":1,\"clock\":\"CLOCK_MONOTONIC\",\"capture_id\":", file_);
            quoted(std::getenv("SIMPLER_WSE_MEMORY_CAPTURE_ID"));
            identity();
            std::fputs("}\n", file_);
            std::fflush(file_);
        } catch (...) {
            std::fprintf(stderr, "WSE barrier trace unavailable: %s\n", directory);
        }
    }
    ~BarrierTrace() {
        if (!file_) return;
        std::fprintf(file_, "{\"record\":\"footer\",\"events\":%llu}\n", static_cast<unsigned long long>(sequence_));
        std::fclose(file_);
    }
    BarrierTrace(const BarrierTrace &) = delete;
    BarrierTrace &operator=(const BarrierTrace &) = delete;
    const char *filename() const noexcept { return filename_.c_str(); }
    BarrierTracePort port() noexcept {
        if (!file_) return {};
        return {
            this,
            [](void *context, const BarrierRecord *record, const char *error) noexcept {
                static_cast<BarrierTrace *>(context)->write(*record, error);
            },
            [](void *context, const CounterRecord *record, const char *error) noexcept {
                static_cast<BarrierTrace *>(context)->write_counter(*record, error);
            }
        };
    }

private:
    void quoted(const char *value) noexcept {
        std::fputc('"', file_);
        if (value)
            for (const auto *c = reinterpret_cast<const unsigned char *>(value); *c; ++c) {
                if (*c == '"' || *c == '\\') std::fputc('\\', file_);
                std::fputc(*c < 32 ? ' ' : *c, file_);
            }
        std::fputc('"', file_);
    }
    void identity() noexcept {
        std::fprintf(
            file_,
            ",\"owner_instance_id\":\"%s\",\"host_pid\":%lld,\"run_id\":%llu,"
            "\"barrier_file\":\"%s\",\"endpoint_dispatch_id\":%llu,"
            "\"pipeline_generation\":%llu,\"pipeline_slot\":%u,\"chip_rank\":%u,\"local_capture_index\":%u,"
            "\"task_slot\":%u,\"group_index\":%u,\"group_size\":%u,\"device_id\":%u",
            owner_, static_cast<long long>(getpid()), static_cast<unsigned long long>(run_id_), filename_.c_str(),
            static_cast<unsigned long long>(dispatch_), static_cast<unsigned long long>(generation_), slot_,
            provenance_.chip_rank, provenance_.capture_index, provenance_.task_slot, provenance_.group_index,
            provenance_.group_size, device_
        );
    }
    void write(const BarrierRecord &r, const char *error) noexcept {
        try {
            std::lock_guard lock(mutex_);
            if (!file_) return;
            const char *kind = r.kind == BarrierKind::START ? "startup" :
                               r.kind == BarrierKind::BLOCK ? "block" :
                               r.kind == BarrierKind::GROUP ? "group" :
                                                              "kernel";
            const char *phase = r.phase == BarrierEventPhase::ARRIVE  ? "arrive" :
                                r.phase == BarrierEventPhase::READY   ? "ready" :
                                r.phase == BarrierEventPhase::RELEASE ? "release" :
                                r.phase == BarrierEventPhase::ABORT   ? "abort" :
                                r.phase == BarrierEventPhase::BEGIN   ? "begin" :
                                                                        "end";
            std::fprintf(
                file_, "{\"record\":\"event\",\"seq\":%llu,\"kind\":\"%s\",\"phase\":\"%s\"",
                static_cast<unsigned long long>(sequence_++), kind, phase
            );
            identity();
            std::fprintf(
                file_,
                ",\"monotonic_ns\":%llu,\"task_id\":%llu,\"block_idx\":%u,\"core_id\":%u,"
                "\"pe_id\":%u,\"group_id\":%u,\"group_generation\":%llu,\"epoch\":%llu,\"rank\":%u,\"member_count\":%u",
                static_cast<unsigned long long>(r.monotonic_ns), static_cast<unsigned long long>(r.task), r.block,
                r.core, r.pe, r.id, static_cast<unsigned long long>(r.group_generation),
                static_cast<unsigned long long>(r.epoch), r.rank, r.count
            );
            if (error) {
                std::fputs(",\"error\":", file_);
                quoted(error);
            }
            std::fputs("}\n", file_);
            if (std::fflush(file_) || std::ferror(file_)) {
                std::fprintf(stderr, "WSE barrier trace write failed\n");
                std::fclose(file_);
                file_ = nullptr;
            }
        } catch (...) {
            std::fprintf(stderr, "WSE barrier trace unavailable\n");
        }
    }
    void write_counter(const CounterRecord &r, const char *error) noexcept {
        try {
            std::lock_guard lock(mutex_);
            if (!file_) return;
            const char *phase = r.phase == CounterEventPhase::ARRIVE  ? "arrive" :
                                r.phase == CounterEventPhase::WAIT    ? "wait" :
                                r.phase == CounterEventPhase::RELEASE ? "release" :
                                                                        "abort";
            std::fprintf(
                file_, "{\"record\":\"event\",\"seq\":%llu,\"kind\":\"counter\",\"phase\":\"%s\"",
                static_cast<unsigned long long>(sequence_++), phase
            );
            identity();
            std::fprintf(
                file_,
                ",\"monotonic_ns\":%llu,\"task_id\":%llu,\"block_idx\":%u,\"core_id\":%u,\"pe_id\":%u,\"counter_key\":%"
                "llu,\"counter_generation\":%llu,\"value\":%llu,\"threshold\":%llu",
                static_cast<unsigned long long>(r.monotonic_ns), static_cast<unsigned long long>(r.endpoint.task),
                r.endpoint.block, r.endpoint.core, r.endpoint.pe, static_cast<unsigned long long>(r.key),
                static_cast<unsigned long long>(r.generation), static_cast<unsigned long long>(r.value),
                static_cast<unsigned long long>(r.threshold)
            );
            if (error) {
                std::fputs(",\"error\":", file_);
                quoted(error);
            }
            std::fputs("}\n", file_);
            if (std::fflush(file_) || std::ferror(file_)) {
                std::fprintf(stderr, "WSE counter trace write failed\n");
                std::fclose(file_);
                file_ = nullptr;
            }
        } catch (...) {
            std::fprintf(stderr, "WSE counter trace unavailable\n");
        }
    }
    std::string filename_;
    uint64_t run_id_, dispatch_, generation_, sequence_{};
    uint32_t slot_;
    NativeRunProvenance provenance_;
    uint32_t device_;
    char owner_[17]{};
    FILE *file_{};
    std::mutex mutex_;
};
}  // namespace wse
