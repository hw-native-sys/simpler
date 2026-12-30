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
    case WseEventKind::COMM_SUBMITTED:
        return "COMM_SUBMITTED";
    case WseEventKind::COMM_ARRIVED:
        return "COMM_ARRIVED";
    case WseEventKind::COMM_RELEASED:
        return "COMM_RELEASED";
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

void write_tasks(std::ostream &out, const WseGraphDescriptor &descriptor) {
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(descriptor.nodes_address);
    const auto *base = reinterpret_cast<const std::byte *>(&descriptor);
    const auto *notifications = reinterpret_cast<const WseTensorNotify *>(base + descriptor.notify_offset);
    const auto *inputs = reinterpret_cast<const WseTensorWait *>(base + descriptor.tensor_waits_offset);
    uint64_t input = 0;
    for (uint64_t i = 0; i < descriptor.graph.task_count; ++i) {
        const auto &node = nodes[i];
        out << (i ? ",\n" : "") << "{\"task_id\":" << i << ",\"block_num\":" << node.blocks << ",\"mode\":\""
            << wse_kernel_mode_name(node.mode) << "\""
            << ",\"sync_start\":" << (node.sync_start ? "true" : "false") << ",\"waits\":[";
        const auto *waits = reinterpret_cast<const uint32_t *>(base + node.waits_offset);
        for (uint32_t j = 0; j < node.wait_count; ++j)
            out << (j ? "," : "") << waits[j];
        out << "]";
        bool first = true;
        while (input < descriptor.tensor_wait_count && inputs[input].consumer == i) {
            const auto &wait = inputs[input++];
            for (uint32_t j = 0; j < wait.count; ++j) {
                const auto &n = notifications[wait.notify_index + j];
                if (!n.collective()) continue;
                out << (first ? ",\"output_waits\":[" : ",") << "{\"task\":" << n.producer << ",\"output\":" << n.slot;
                if (wait.block != WseTensorWait::ALL_BLOCKS) out << ",\"block\":" << wait.block;
                out << "}";
                first = false;
            }
        }
        if (!first) out << "]";
        out << "}";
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
    if (records_.empty()) return true;
    out << ",\"dma_records\":[";
    bool first = true;
    for (const auto &e : records_) {
        const char *phase = e.phase == DmaPhase::Submit ? "submit" : e.phase == DmaPhase::Begin ? "begin" : "complete";
        out << (first ? "" : ",") << "{\"phase\":\"" << phase << "\",\"request_id\":" << e.event.id
            << ",\"core_id\":" << e.core << ",\"pe_id\":" << e.pe << ",\"monotonic_ns\":" << e.timestamp_ns;
        if (e.last_write_ns) out << ",\"last_write_ns\":" << e.last_write_ns;
        if (e.phase == DmaPhase::Submit) {
            const auto &t = e.transfer;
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
    return static_cast<bool>(out);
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

void write_transfer_fields(std::ostream &out, const WseCommPlan &first, const WseEvent &e) {
    out << ",\"transfer_id\":" << e.task << ",\"generation\":" << first.generation;
    if (first.grouped()) {
        out << ",\"output\":" << (e.receiver ? e.block : e.transfer.output)
            << ",\"target\":" << (e.receiver ? e.value : e.transfer.target);
        if (!e.receiver) out << ",\"source_block\":" << e.transfer.block << ",\"move\":" << e.transfer.move;
    } else out << ",\"target\":" << first.target;
    if (e.receiver) out << ",\"bytes\":" << e.value;
    else out << ",\"segment\":" << e.block << ",\"request_id\":" << e.value;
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
    // A grouped task identifies a receiver by (task, output). Single-transfer
    // recordings use one receiver per task, even when the DMA has many rows.
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(descriptor.nodes_address);
    unsigned version = 3;
    for (uint64_t i = 0; i < descriptor.graph.task_count; ++i) {
        if (descriptor.communication(nodes[i]).grouped()) {
            version = 4;
            break;
        }
    }
    out << "{\"chip_swimlane_level\":" << level << ",\"metadata\":{\"platform\":\"" << SIMPLER_PLATFORM_NAME
        << "\",\"runtime\":\"" << SIMPLER_RUNTIME_NAME
        << "\",\"scheduler_model\":\"calendar\",\"wse_swimlane_version\":" << version
        << ",\"device_clock_domain\":\"host_monotonic_ns\",\"pe_start_ns\":" << pe_start_ns
        << ",\"core_count\":" << cores << ",\"pes_per_core\":" << WSE_PE_PER_CORE;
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
        if (e.receiver && e.kind == WseEventKind::TASK_DONE) continue;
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
        if (e.kind == WseEventKind::COMM_SUBMITTED || e.kind == WseEventKind::COMM_RELEASED ||
            e.kind == WseEventKind::COMM_ARRIVED) {
            write_transfer_fields(out, descriptor.communication(nodes[e.task]), e);
        } else {
            out << ",\"mode\":\"" << wse_kernel_mode_name(e.mode) << "\",\"tick\":" << e.tick
                << ",\"participants\":" << e.participants << ",\"generation\":" << e.generation;
            if (e.rank != UINT32_MAX) out << ",\"rank\":" << e.rank;
            if (e.kind >= WseEventKind::READ_ROW && e.kind <= WseEventKind::RETIRE_ROW)
                out << ",\"duration_ns\":" << e.value;
            if (e.kind != WseEventKind::TASK_DONE) out << ",\"block_idx\":" << e.block;
        }
        out << '}';
    }
    out << ']';
    if (level >= 2) {
        write_core_timing(out, cores, events);
        out << ",\"calendar_sync\":[";
        bool first_record = true;
        const uint32_t workers = cores * WSE_PE_PER_CORE;
        // The last set of lanes captures asynchronous receiver publications.
        for (uint32_t lane = 0; lane < workers + 2 * cores; ++lane) {
            uint64_t count = 0;
            const auto *records = sync_records(run, lane, &count);
            for (uint64_t i = 0; i < count; ++i) {
                const auto &r = records[i];
                const char *op = r.operation == WseSyncOperation::LOAD  ? "load" :
                                 r.operation == WseSyncOperation::STORE ? "store" :
                                                                          "add";
                out << (first_record ? "" : ",\n") << "{\"seq\":" << r.sequence
                    << ",\"monotonic_ns\":" << r.monotonic_ns
                    << ",\"core_id\":" << (lane < workers ? lane / WSE_PE_PER_CORE : (lane - workers) % cores)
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
