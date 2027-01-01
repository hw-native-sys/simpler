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
#include "swimlane_records.h"
#include "dma_trace.h"
#include "calendar_sync_records.h"
#include "host/raii_scope_guard.h"
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <fstream>
#include <map>
#include <tuple>
#include <ctime>
#include <unistd.h>

namespace wse {
namespace {
const char *record_kind(WseEventKind kind) {
    switch (kind) {
    case WseEventKind::THREAD_BEGIN:
        return "KERNEL_BEGIN";
    case WseEventKind::THREAD_END:
        return "KERNEL_END";
    case WseEventKind::CORE_KERNEL_BEGIN:
        return "CORE_KERNEL_BEGIN";
    case WseEventKind::CORE_KERNEL_END:
        return "CORE_KERNEL_END";
    case WseEventKind::DISPATCH:
        return "DISPATCH";
    case WseEventKind::WORKER_RETURN:
        return "WORKER_RETURN";
    case WseEventKind::BLOCK_SKIPPED:
        return "BLOCK_SKIPPED";
    case WseEventKind::TASK_DONE:
        return "TASK_DONE";
    case WseEventKind::INPUTS_READY:
        return "INPUTS_READY";
    case WseEventKind::GROUP_START_READY:
        return "GROUP_START_READY";
    case WseEventKind::ROW_BEGIN:
        return "ROW_BEGIN";
    case WseEventKind::READY:
        return "READY";
    case WseEventKind::ROW_RETIRED:
        return "ROW_RETIRED";
    case WseEventKind::READ_ROW:
        return "READ_ROW";
    case WseEventKind::CHECK_PREDECESSORS:
        return "CHECK_PREDECESSORS";
    case WseEventKind::WAIT_PREDECESSORS:
        return "WAIT_PREDECESSORS";
    case WseEventKind::WAIT_GROUP_START:
        return "WAIT_GROUP_START";
    case WseEventKind::PREPARE_ARGUMENTS:
        return "PREPARE_ARGUMENTS";
    case WseEventKind::RETIRE_ROW:
        return "RETIRE_ROW";
    default:
        return nullptr;
    }
}

// A counter can serve several outputs and later rounds on the same Core.
// Expand the logical waits even when row order elides a physical check.
void write_tensor_arrivals(
    std::ostream &out, const WseGraphDescriptor &d, const std::vector<const WseEvent *> &events
) {
    if (!d.notify_count) return;
    const auto *base = reinterpret_cast<const std::byte *>(&d);
    const auto *outputs = reinterpret_cast<const WseTensorNotify *>(base + d.notify_offset);
    const auto *waits = reinterpret_cast<const WseTensorWait *>(base + d.tensor_waits_offset);
    const auto *rows = reinterpret_cast<const CalendarRow *>(base + d.calendar_rows_offset);
    struct Delivery {
        std::vector<const WseTensorNotify *> sources;
        std::vector<const CalendarRow *> readers;
    };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, Delivery> deliveries;
    std::vector<Delivery *> by_output(d.notify_count);
    for (uint64_t i = 0; i < d.notify_count; ++i) {
        const auto &n = outputs[i];
        auto &delivery = deliveries[{n.counter.core, n.counter.id, outputs[n.leader].target}];
        delivery.sources.push_back(&n);
        by_output[i] = &delivery;
    }
    for (uint32_t i = 0; i < d.calendar_row_count; ++i) {
        WseTensorWait::for_row(waits, d.tensor_wait_count, rows[i], [&](uint32_t index) {
            auto &readers = by_output[index]->readers;
            if (readers.empty() || readers.back() != &rows[i]) readers.push_back(&rows[i]);
        });
    }
    out << ",\"tensor_arrivals\":[";
    bool first = true;
    for (const auto *e : events) {
        if (e->kind != WseEventKind::TENSOR_READY) continue;
        const auto &delivery = deliveries.at({e->core, e->block, static_cast<uint32_t>(e->value)});
        out << (first ? "" : ",") << "{\"seq\":" << e->sequence << ",\"monotonic_ns\":" << e->monotonic_ns
            << ",\"core_id\":" << e->core << ",\"counter_id\":" << e->block << ",\"target\":" << e->value
            << ",\"outputs\":[";
        first = false;
        for (const auto *n : delivery.sources)
            out << (n == delivery.sources.front() ? "" : ",") << "{\"task\":" << n->producer
                << ",\"block\":" << n->block << ",\"slot\":" << n->slot << ",\"bytes\":" << n->bytes << "}";
        out << "],\"readers\":[";
        for (const auto *row : delivery.readers)
            out << (row == delivery.readers.front() ? "" : ",") << "{\"task\":" << row->task
                << ",\"block\":" << row->block << "}";
        out << "]}";
    }
    out << "]";
}

void write_tasks(std::ostream &out, const WseGraphDescriptor &descriptor) {
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(descriptor.nodes_address);
    const auto *base = reinterpret_cast<const std::byte *>(&descriptor);
    for (uint64_t i = 0; i < descriptor.graph.task_count; ++i) {
        const auto &node = nodes[i];
        out << (i ? ",\n" : "") << "{\"task_id\":" << i << ",\"block_num\":" << node.blocks << ",\"mode\":\""
            << wse_kernel_mode_name(node.mode) << "\""
            << ",\"sync_start\":" << (node.sync_start ? "true" : "false") << ",\"waits\":[";
        const auto *waits = reinterpret_cast<const uint32_t *>(base + node.waits_offset);
        for (uint32_t j = 0; j < node.wait_count; ++j)
            out << (j ? "," : "") << waits[j];
        out << "]}";
    }
}
}  // namespace

// DynamoRIO wraps this completed transfer on the engine thread. That thread has no PE
// instruction scope, so the underlying CPU copy is never counted as kernel traffic.
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_dma(
    uint32_t core, uint32_t pe, uint64_t id, uint64_t dst, uint64_t src, uint64_t rows, uint64_t row_bytes,
    uint64_t src_stride, uint64_t dst_stride, uint64_t timestamp_ns
) {
    asm volatile(""
                 :
                 : "r"(core), "r"(pe), "r"(id), "r"(dst), "r"(src), "r"(rows), "r"(row_bytes), "r"(src_stride),
                   "r"(dst_stride), "r"(timestamp_ns)
                 : "memory");
}

OutputTracePort DmaTrace::output_port(uint32_t cores) {
    // One writer per physical PE plus the single-thread executor (pe = -1).
    // The receiver never takes a capture lock to publish a TSTORE.
    lanes_.resize(cores * (PE_PER_CORE + 1));
    return {this, [](void *state, const OutputWrite &write) noexcept {
                auto &trace = *static_cast<DmaTrace *>(state);
                auto &lane = trace.lanes_[write.core * (PE_PER_CORE + 1) + (write.pe + 1)];
                timespec now{};
                if (!write.request_id && clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
                    lane.failed = true;
                    return;
                }
                try {
                    lane.writes.emplace_back(uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec, write);
                } catch (const std::exception &) {
                    lane.failed = true;
                }
            }};
}

void DmaTrace::observe(const DmaTraceEntry &e) noexcept {
    const auto &t = e.transfer;
    if (e.phase == DmaPhase::Complete)
        wse_memory_dma(
            e.core, e.pe, e.event.id, t.dst, t.src, t.rows, t.row_bytes, t.src_stride_bytes, t.dst_stride_bytes,
            e.timestamp_ns
        );
    if (!swimlane) return;
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        records_.push_back(e);
    } catch (const std::bad_alloc &) {
        failed_ = true;
    }
}

bool DmaTrace::write(std::ostream &out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) return false;
    const auto output = [&](const OutputWrite &write) {
        out << ",\"task_id\":" << write.task << ",\"block_idx\":" << write.block << ",\"output_slot\":" << write.slot
            << ",\"output_offset\":" << write.offset;
    };
    // Completion can precede the return from submit. Join only after drain.
    std::map<std::pair<uint32_t, uint64_t>, const OutputWrite *> submissions;
    bool has_store = false;
    for (const auto &lane : lanes_) {
        if (lane.failed) return false;
        for (const auto &[timestamp, write] : lane.writes) {
            if (write.request_id) {
                if (!submissions.emplace(std::make_pair(write.core, write.request_id), &write).second) return false;
                continue;
            }
            out << (has_store ? "," : ",\"tstore_records\":[") << "{\"monotonic_ns\":" << timestamp
                << ",\"core_id\":" << write.core << ",\"pe_id\":" << (write.pe < 0 ? "null" : std::to_string(write.pe))
                << ",\"bytes\":" << write.bytes;
            output(write);
            out << "}";
            has_store = true;
        }
    }
    if (has_store) out << ']';
    if (records_.empty()) return submissions.empty();
    out << ",\"dma_records\":[";
    bool first = true;
    for (const auto &e : records_) {
        const char *phase = e.phase == DmaPhase::Submit ? "submit" : e.phase == DmaPhase::Begin ? "begin" : "complete";
        out << (first ? "" : ",") << "{\"phase\":\"" << phase << "\",\"request_id\":" << e.event.id
            << ",\"core_id\":" << e.core << ",\"pe_id\":" << e.pe << ",\"monotonic_ns\":" << e.timestamp_ns;
        if (e.last_write_ns) out << ",\"last_write_ns\":" << e.last_write_ns;
        if (e.phase == DmaPhase::Submit) {
            const auto &t = e.transfer;
            const auto found = submissions.find({e.core, e.event.id});
            if (found != submissions.end()) {
                const auto &write = *found->second;
                if (write.pe != static_cast<int32_t>(e.pe) || write.bytes != t.rows * t.row_bytes) return false;
                output(write);
                submissions.erase(found);
            }
            out << ",\"slot\":" << e.event.slot << ",\"completion_sync_offset\":" << e.completion_address - sync_base;
            if (e.src_core == GLOBAL_MEMORY) out << ",\"src_gm_domain_id\":" << gm_domain_id;
            else out << ",\"src_core\":" << e.src_core << ",\"src_device_id\":" << e.src_device;
            out << ",\"dst_core\":" << e.dst_core << ",\"dst_device_id\":" << e.dst_device;
            out << ",\"src_offset\":" << e.src_offset << ",\"dst_offset\":" << e.dst_offset << ",\"rows\":" << t.rows
                << ",\"row_bytes\":" << t.row_bytes << ",\"src_stride_bytes\":" << t.src_stride_bytes
                << ",\"dst_stride_bytes\":" << t.dst_stride_bytes;
            if (t.notify_address) {
                if (e.sa_notify) out << ",\"sa_key_offset\":" << t.notify_address - sync_base;
                else out << ",\"dst_counter_offset\":" << t.notify_address - (t.dst - e.dst_offset);
                out << ",\"notify_op\":\"add_bytes\",\"notify_bytes\":" << t.rows * t.row_bytes;
            }
        }
        out << '}';
        first = false;
    }
    out << ']';
    return submissions.empty() && static_cast<bool>(out);
}

// Events are merged by sequence after all threads join. For a multi-thread dispatch the
// last return and the end of the executor's wait bracket the wake-up delay.
static void write_core_timing(std::ostream &out, uint32_t cores, const std::vector<const WseEvent *> &events) {
    struct Timing {
        uint64_t startup{}, wall{}, wait{}, wake{}, rounds{}, last_return{};
    };
    std::vector<Timing> timing(cores);
    for (const auto *event : events) {
        if (event->core >= cores) continue;
        auto &t = timing[event->core];
        switch (event->kind) {
        case WseEventKind::CORE_STARTUP:
            t.startup = event->value;
            break;
        case WseEventKind::CORE_WALL:
            t.wall = event->value;
            break;
        case WseEventKind::WORKER_RETURN:
            t.last_return = event->monotonic_ns;
            break;
        case WseEventKind::CORE_WAIT:
            ++t.rounds;
            t.wait += event->value;
            if (t.last_return >= event->monotonic_ns && t.last_return <= event->monotonic_ns + event->value)
                t.wake += event->monotonic_ns + event->value - t.last_return;
            t.last_return = 0;
            break;
        default:
            break;
        }
    }
    out << ",\n\"core_timing\":[";
    for (uint32_t core = 0; core < cores; ++core) {
        const auto &t = timing[core];
        out << (core ? "," : "") << "{\"core_id\":" << core << ",\"startup_ns\":" << t.startup
            << ",\"wall_ns\":" << t.wall << ",\"worker_wait_ns\":" << t.wait << ",\"wake_ns\":" << t.wake
            << ",\"worker_rounds\":" << t.rounds << '}';
    }
    out << ']';
}

bool write_swimlane_records(
    const std::filesystem::path &output_dir, const WseGraphDescriptor &descriptor, uint64_t pe_start_ns, int32_t level,
    const WseRun *run, const std::vector<const WseEvent *> &events, decltype(&wse_sync_records) sync_records,
    const DmaTrace *dma, const char *barrier_file
) {
    const auto target = output_dir / "chip_swimlane_records.json";
    static std::atomic<uint64_t> next_file{0};
    const auto instance = std::to_string(getpid()) + "." + std::to_string(next_file++);
    const auto temp = target.string() + ".tmp." + instance;
    auto cleanup = RAIIScopeGuard([&] {
        std::error_code error;
        std::filesystem::remove(temp, error);
    });
    std::ofstream out(temp);
    if (!out) return false;
    const uint32_t cores = descriptor.calendar_core_count;
    out << "{\"chip_swimlane_level\":" << level << ",\"metadata\":{\"platform\":\"" << SIMPLER_PLATFORM_NAME
        << "\",\"runtime\":\"" << SIMPLER_RUNTIME_NAME
        << "\",\"scheduler_model\":\"calendar\",\"wse_swimlane_version\":3,"
           "\"device_clock_domain\":\"host_monotonic_ns\",\"pe_start_ns\":"
        << pe_start_ns << ",\"core_count\":" << cores << ",\"pes_per_core\":" << WSE_PE_PER_CORE;
    if (barrier_file && *barrier_file) out << ",\"barrier_files\":[\"" << barrier_file << "\"]";
    const char *id = std::getenv("SIMPLER_WSE_MEMORY_CAPTURE_ID");
    const std::string_view capture_id = id ? id : "";
    const bool native_capture =
        capture_id.size() == 32 && capture_id.find_first_not_of("0123456789abcdefABCDEF") == capture_id.npos;
    if (native_capture) out << ",\"memory_capture_id\":\"" << capture_id << '\"';
    out << "},\n\"tasks\":[";
    write_tasks(out, descriptor);
    out << "],\n\"pe_records\":[";
    bool first = true;
    for (const auto *event : events) {
        const auto &e = *event;
        const char *kind = record_kind(e.kind);
        if (!kind || !e.monotonic_ns) continue;
        if (level < 2 && e.kind != WseEventKind::THREAD_BEGIN && e.kind != WseEventKind::THREAD_END &&
            e.kind != WseEventKind::CORE_KERNEL_BEGIN && e.kind != WseEventKind::CORE_KERNEL_END)
            continue;
        out << (first ? "" : ",\n") << "{\"kind\":\"" << kind << "\",\"seq\":" << e.sequence
            << ",\"monotonic_ns\":" << e.monotonic_ns << ",\"task_id\":" << e.task;
        first = false;
        out << ",\"core_id\":" << (e.core == UINT32_MAX ? "null" : std::to_string(e.core))
            << ",\"pe_id\":" << (e.pe == UINT32_MAX ? "null" : std::to_string(e.pe));
        out << ",\"mode\":\"" << wse_kernel_mode_name(e.mode) << "\",\"tick\":" << e.tick
            << ",\"participants\":" << e.participants << ",\"generation\":" << e.generation;
        if (e.rank != UINT32_MAX) out << ",\"rank\":" << e.rank;
        if (e.kind >= WseEventKind::READ_ROW && e.kind <= WseEventKind::RETIRE_ROW)
            out << ",\"duration_ns\":" << e.value;
        if (e.kind != WseEventKind::TASK_DONE) out << ",\"block_idx\":" << e.block;
        out << '}';
    }
    out << ']';
    if (level >= 2) {
        write_core_timing(out, cores, events);
        write_tensor_arrivals(out, descriptor, events);
        out << ",\"calendar_sync\":[";
        bool first_record = true;
        const uint32_t workers = cores * WSE_PE_PER_CORE;
        for (uint32_t lane = 0; lane < workers + cores; ++lane) {
            uint64_t count = 0;
            const auto *records = sync_records(run, lane, &count);
            for (uint64_t i = 0; i < count; ++i) {
                const auto &r = records[i];
                const char *op = r.operation == WseSyncOperation::LOAD  ? "load" :
                                 r.operation == WseSyncOperation::STORE ? "store" :
                                                                          "add";
                out << (first_record ? "" : ",\n") << "{\"seq\":" << r.sequence
                    << ",\"monotonic_ns\":" << r.monotonic_ns
                    << ",\"core_id\":" << (lane < workers ? lane / WSE_PE_PER_CORE : lane - workers)
                    << ",\"pe_id\":" << (lane < workers ? std::to_string(lane % WSE_PE_PER_CORE) : "null")
                    << ",\"task_id\":" << r.task;
                if (r.block != UINT32_MAX) out << ",\"block_idx\":" << r.block;
                out << ",\"role\":\"" << sync_role_name(r.role) << "\",\"operation\":\"" << op
                    << "\",\"offset\":" << r.offset << ",\"bytes\":" << sizeof(uint32_t) << ",\"value\":" << r.value
                    << ",\"target\":" << r.target;
                if (r.operation == WseSyncOperation::ADD) out << ",\"previous\":" << r.previous;
                out << '}';
                first_record = false;
            }
        }
        out << ']';
    }
    if (dma && !dma->write(out)) return false;
    out << "}\n";
    out.close();
    if (out.fail()) return false;
    std::error_code error;
    // Local L2 submissions can share an output prefix. Keep their captured calendars
    // independently while publishing the most recent one at the usual filename.
    if (native_capture && !std::filesystem::exists(output_dir / "dispatch_identity.json", error)) {
        const auto snapshot = "chip_swimlane_records." + std::string(capture_id) + "." + instance + ".json";
        std::filesystem::create_hard_link(temp, output_dir / snapshot, error);
        if (error) return false;
    }
    std::filesystem::rename(temp, target, error);
    return !error;
}
}  // namespace wse
