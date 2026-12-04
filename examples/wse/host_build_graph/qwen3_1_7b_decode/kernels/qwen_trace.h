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

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

// Optional, case-local capture of completed SRAM transfers. One PE writes
// its own file; the worker joins all PE threads before a launch completes.
namespace qwen_trace {
inline uint64_t now_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) throw std::runtime_error("Qwen transfer clock unavailable");
    return uint64_t(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

inline const char *output_directory() { return std::getenv("QWEN_TRACE_DIR"); }

inline uint64_t begin() {
    const auto *dir = output_directory();
    return dir && *dir ? now_ns() : 0;
}

struct LaneFile {
    FILE *file{};
    FILE *open(int core, int pe, const char *kind) {
        if (!file) {
            const auto filename =
                std::string(kind) + "-core" + std::to_string(core) + "-pe" + std::to_string(pe) + ".tsv";
            const auto path = std::filesystem::path(output_directory()) / filename;
            file = std::fopen(path.c_str(), "a");
            if (!file) throw std::runtime_error("Cannot open " + path.string());
        }
        return file;
    }
    ~LaneFile() {
        if (file && std::fclose(file)) std::abort();
    }
};

inline void transfer(
    uint64_t begin_ns, int layer, int stage, int core, int pe, int source_core, uint64_t source_offset,
    int destination_core, uint64_t destination_offset, uint64_t bytes
) {
    if (!begin_ns || !bytes) return;
    const uint64_t end_ns = now_ns();
    thread_local LaneFile lane;
    if (std::fprintf(
            lane.open(core, pe, "transfer"),
            "%" PRIu64 "\t%" PRIu64 "\t%d\t%d\t%d\t%d\t%d\t%" PRIu64 "\t%d\t%" PRIu64 "\t%" PRIu64 "\n", begin_ns,
            end_ns, layer, stage, core, pe, source_core, source_offset, destination_core, destination_offset, bytes
        ) < 0) {
        throw std::runtime_error("Cannot write Qwen transfer record");
    }
}
struct SyncRecord {
    uint64_t begin_ns, end_ns, offset;
    int layer, stage;
    bool publish;
    uint32_t value;
};

struct BufferedSyncFile {
    LaneFile file;
    std::vector<SyncRecord> records;
    int core{}, pe{};

    void append(int core_id, int pe_id, const SyncRecord &record) {
        if (!file.file) {
            file.open(core_id, pe_id, "sync");
            core = core_id;
            pe = pe_id;
        }
        records.push_back(record);
    }

    ~BufferedSyncFile() {
        // A simulator launch joins these PE threads before the Host reads their traces.
        for (const auto &r : records) {
            if (std::fprintf(
                    file.file, "%" PRIu64 "\t%" PRIu64 "\t%d\t%d\t%d\t%d\t%" PRIu64 "\t%d\t%" PRIu32 "\n", r.begin_ns,
                    r.end_ns, r.layer, r.stage, core, pe, r.offset, static_cast<int>(r.publish), r.value
                ) < 0)
                std::abort();
        }
    }
};

inline void
sync(uint64_t begin_ns, int layer, int stage, int core, int pe, uint64_t offset, bool publish, uint32_t value) {
    if (!begin_ns) return;
    const uint64_t end_ns = now_ns();
    thread_local BufferedSyncFile lane;
    lane.append(core, pe, {begin_ns, end_ns, offset, layer, stage, publish, value});
}

inline void stage(uint64_t begin_ns, int layer, int phase, int core, int pe) {
    if (!begin_ns) return;
    const uint64_t end_ns = now_ns();
    thread_local LaneFile lane;
    if (std::fprintf(
            lane.open(core, pe, "stage"), "%" PRIu64 "\t%" PRIu64 "\t%d\t%d\t%d\t%d\n", begin_ns, end_ns, layer, phase,
            core, pe
        ) < 0) {
        throw std::runtime_error("Cannot write Qwen stage record");
    }
}
}  // namespace qwen_trace
