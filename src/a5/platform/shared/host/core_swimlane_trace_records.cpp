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

#include "host/core_swimlane_trace_records.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

#include "common/platform_config.h"
#include "common/core_type.h"

namespace {

void write_nullable_integer(std::ostream &out, std::optional<uint64_t> value) {
    if (value) out << *value;
    else out << "null";
}

void write_interval(std::ostream &out, const CoreSwimlaneBusyInterval &interval) {
    out << '[';
    write_nullable_integer(out, interval.anchor_syscnt);
    out << ',' << interval.start_cycles << ',' << interval.end_cycles << ',' << static_cast<unsigned int>(interval.lane)
        << ',';
    write_nullable_integer(out, interval.block_id);
    out << ',' << static_cast<unsigned int>(interval.clip_flags) << ']';
}

// START_STAMPs may repeat both counter and Block. Preserve the two table offsets at each
// boundary. On corruption, snapshot only the trusted prefix without changing Perfetto's
// diagnostic event stream. The next START_STAMP establishes a fresh time and state origin.
class SegmentIndex {
public:
    void check_gap(
        const CoreSwimlaneTraceStats &stats, const CoreSwimlaneBusyIntervalBuilder &intervals, uint64_t busy,
        size_t marks
    ) {
        const auto errors = stats.unknown + stats.unexpected_fillers + stats.malformed_start_groups +
                            stats.words_without_start + stats.incomplete_start_groups + stats.trailing_bytes;
        if (errors == errors_) return;
        errors_ = errors;
        if (clipped_) return;
        clipped_ = intervals;
        valid_busy_ = busy;
        valid_marks_ = marks;
    }

    void observe(const CoreSwimlaneTraceEvent &event) {
        if (clipped_) return;
        if (!first_cycles_) {
            first_cycles_ = event.elapsed_cycles;
            anchor_ = event.anchor_syscnt;
            block_ = event.block_id;
        }
        last_cycles_ = event.elapsed_cycles;
    }

    void close(uint64_t busy, size_t marks) {
        if (busy != busy_ || marks != marks_ || first_cycles_) {
            if (emitted_) out_ << ',';
            emitted_ = true;
            out_ << "{\"busy_end\":" << busy << ",\"mark_end\":" << marks;
            out_ << ",\"anchor_syscnt\":";
            write_nullable_integer(out_, anchor_);
            out_ << ",\"block_id\":";
            write_nullable_integer(out_, block_);
            out_ << ",\"cycle_range\":";
            if (first_cycles_ && last_cycles_ > *first_cycles_)
                out_ << '[' << *first_cycles_ << ',' << last_cycles_ << ']';
            else out_ << "null";
            if (clipped_) {
                out_ << ",\"valid_busy_end\":" << valid_busy_ << ",\"valid_mark_end\":" << valid_marks_
                     << ",\"clipped_tail\":[";
                bool first = true;
                clipped_->finish([&](const CoreSwimlaneBusyInterval &interval) {
                    if (!first) out_ << ',';
                    write_interval(out_, interval);
                    first = false;
                });
                out_ << ']';
            }
            out_ << '}';
            busy_ = busy;
            marks_ = marks;
        }
        first_cycles_.reset();
        clipped_.reset();
    }

    std::string json() const { return out_.str(); }

private:
    std::ostringstream out_;
    bool emitted_{false};
    std::optional<uint64_t> anchor_;
    std::optional<uint16_t> block_;
    std::optional<uint64_t> first_cycles_;
    uint64_t last_cycles_{0};
    std::optional<CoreSwimlaneBusyIntervalBuilder> clipped_;
    uint64_t busy_{0};
    size_t marks_{0};
    uint64_t valid_busy_{0};
    size_t valid_marks_{0};
    uint64_t errors_{0};
};

}  // namespace

static bool write_core_swimlane_events_json(
    const std::filesystem::path &run_dir, const std::filesystem::path &raw_path, uint32_t physical_core_id,
    uint64_t execution_sequence, uint64_t raw_bytes, uint64_t core_frequency_hz
) {
    const std::string stem = "core_" + std::to_string(physical_core_id);
    const auto json_path = run_dir / (stem + ".events.json");
    std::error_code ec;
    if (std::filesystem::file_size(raw_path, ec) != raw_bytes || ec) return false;
    const auto pattern = (run_dir / (stem + ".events.json.tmp.XXXXXX")).string();
    std::vector<char> temp_name(pattern.begin(), pattern.end());
    temp_name.push_back('\0');
    const int fd = ::mkstemp(temp_name.data());
    if (fd < 0) return false;
    struct TemporaryFile {
        std::filesystem::path path;
        ~TemporaryFile() {
            std::error_code cleanup_ec;
            std::filesystem::remove(path, cleanup_ec);
        }
    } temp{temp_name.data()};
    if (::close(fd) != 0) return false;
    std::ifstream raw(raw_path, std::ios::binary);
    std::ofstream out(temp.path, std::ios::trunc);
    if (!raw || !out) return false;

    out << "{\"format\":\"simpler_a5_l0_events_v5\",\"execution_sequence\":" << execution_sequence
        << ",\"physical_core_id\":" << physical_core_id << ",\"raw_file\":\"" << raw_path.filename().string()
        << "\",\"raw_bytes\":" << raw_bytes << ",\"system_counter_frequency_hz\":" << PLATFORM_PROF_SYS_CNT_FREQ
        << ",\"core_frequency_hz\":" << core_frequency_hz << ",\"core_frequency_source\":\""
        << (core_frequency_hz != 0 ? "hal_rated" : "unavailable") << '"'
        << ",\"busy_interval_columns\":[\"anchor_syscnt\",\"start_cycles\",\"end_cycles\",\"lane\",\"block_id\",\"clip_"
           "flags\"]"
           ",\"busy_intervals\":[";
    std::array<uint8_t, 64u << 10> bytes{};
    CoreSwimlaneBusyIntervalBuilder intervals;
    CoreSwimlaneTraceDecoder decoder;
    uint64_t interval_count = 0;
    const auto emit_interval = [&](const CoreSwimlaneBusyInterval &interval) {
        if (interval_count++ != 0) out << ',';
        write_interval(out, interval);
    };
    std::vector<CoreSwimlaneTraceEvent> marks;
    SegmentIndex segments;
    while (raw && out) {
        raw.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        const auto count = raw.gcount();
        if (count <= 0) break;
        decoder.feed(bytes.data(), static_cast<size_t>(count), [&](const CoreSwimlaneTraceEvent &event) {
            segments.check_gap(decoder.stats(), intervals, interval_count, marks.size());
            if (event.kind == CoreSwimlaneTraceKind::MarkStamp) marks.push_back(event);
            intervals.accept(event, emit_interval);
            if (event.kind == CoreSwimlaneTraceKind::StartStamp || event.kind == CoreSwimlaneTraceKind::EndFlag)
                segments.close(interval_count, marks.size());
            else segments.observe(event);
        });
    }
    if (!raw.eof() || !out) return false;
    const auto &stats = decoder.finish();
    segments.check_gap(stats, intervals, interval_count, marks.size());
    const auto &interval_stats = intervals.finish(emit_interval);
    segments.close(interval_count, marks.size());
    out << "],\"mark_columns\":[\"anchor_syscnt\",\"elapsed_cycles\",\"pipe\",\"mark_id\",\"block_id\"],"
           "\"marks\":[";
    bool first_mark = true;
    for (const auto &mark : marks) {
        if (!first_mark) out << ',';
        first_mark = false;
        out << '[';
        write_nullable_integer(out, mark.anchor_syscnt);
        out << ',' << mark.elapsed_cycles << ',' << static_cast<unsigned int>(mark.ctrl_type) << ',' << mark.payload
            << ',';
        write_nullable_integer(out, mark.block_id);
        out << ']';
    }
    out << "],\"segment_ends\":[" << segments.json();
    out << "],\"interval_count\":" << interval_count
        << ",\"interval_stats\":{\"clipped_start\":" << interval_stats.clipped_start
        << ",\"clipped_end\":" << interval_stats.clipped_end << "},\"stats\":{\"start_stamps\":" << stats.start_stamps
        << ",\"states\":" << stats.states << ",\"relative_states\":" << stats.relative_states
        << ",\"mark_stamps\":" << stats.mark_stamps << ",\"unknown\":" << stats.unknown
        << ",\"fillers\":" << stats.fillers << ",\"unexpected_fillers\":" << stats.unexpected_fillers
        << ",\"end_flags\":" << stats.end_flags << ",\"malformed_start_groups\":" << stats.malformed_start_groups
        << ",\"words_without_start\":" << stats.words_without_start << ",\"trailing_bytes\":" << stats.trailing_bytes
        << ",\"incomplete_start_groups\":" << stats.incomplete_start_groups
        << ",\"structurally_complete\":" << (stats.structurally_complete() ? "true" : "false") << "}}\n";
    out.close();
    if (!out) return false;
    std::filesystem::rename(temp.path, json_path, ec);
    return !ec;
}

static std::optional<uint32_t> core_swimlane_raw_core_id(const std::filesystem::path &path) {
    const std::string name = path.filename().string();
    if (name.size() <= 9 || name.compare(0, 5, "core_") != 0 || name.compare(name.size() - 4, 4, ".bin") != 0)
        return std::nullopt;
    const std::string digits = name.substr(5, name.size() - 9);
    if (digits.empty() || !std::all_of(digits.begin(), digits.end(), [](unsigned char c) {
            return std::isdigit(c);
        }))
        return std::nullopt;
    try {
        const unsigned long id = std::stoul(digits);
        if (id < PLATFORM_MAX_CORES && id <= std::numeric_limits<uint32_t>::max()) return static_cast<uint32_t>(id);
    } catch (const std::exception &) {}
    return std::nullopt;
}

bool export_core_swimlane_event_records(
    const std::filesystem::path &run_dir, uint64_t execution_sequence, uint64_t aic_frequency_hz,
    uint64_t aiv_frequency_hz, const std::vector<uint32_t> &physical_core_types
) {
    std::map<uint32_t, std::filesystem::path> cores;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(run_dir, ec)) {
        if (ec) break;
        const bool regular = entry.is_regular_file(ec);
        if (ec) break;
        if (!regular) continue;
        const auto id = core_swimlane_raw_core_id(entry.path());
        if (id && !cores.emplace(*id, entry.path()).second) return false;
    }
    if (ec) return false;
    // Raw-capture metadata reserves zero for unknown; known CoreType tags start at one.
    constexpr uint32_t aic_type = static_cast<uint32_t>(CoreType::AIC) + 1u;
    constexpr uint32_t aiv_type = static_cast<uint32_t>(CoreType::AIV) + 1u;
    bool ok = true;
    for (const auto &[core, raw_path] : cores) {
        const uint64_t bytes = std::filesystem::file_size(raw_path, ec);
        if (ec) return false;
        if (bytes == 0) continue;
        if (core >= physical_core_types.size()) return false;
        const uint32_t type = physical_core_types[core];
        if (type != aic_type && type != aiv_type) return false;
        const uint64_t hz = type == aic_type ? aic_frequency_hz : aiv_frequency_hz;
        if (!write_core_swimlane_events_json(run_dir, raw_path, core, execution_sequence, bytes, hz)) ok = false;
    }
    return ok;
}

extern "C" bool simpler_export_l0_event_records(
    const char *run_dir, uint64_t execution_sequence, uint64_t aic_frequency_hz, uint64_t aiv_frequency_hz,
    const uint32_t *physical_core_types, size_t core_count
) noexcept {
    if (run_dir == nullptr || physical_core_types == nullptr || core_count == 0 || core_count > PLATFORM_MAX_CORES)
        return false;
    try {
        return export_core_swimlane_event_records(
            run_dir, execution_sequence, aic_frequency_hz, aiv_frequency_hz,
            std::vector<uint32_t>(physical_core_types, physical_core_types + core_count)
        );
    } catch (...) {
        return false;
    }
}
