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
#include "device_runner.h"
#include "dma_trace.h"
#include "urma_engine.h"
#include "ordinary_boundary_access.h"
#include "hardware_defaults.h"
#include "sim_counter_bindings.h"
#include "barrier_trace.h"
#include <cstdlib>
#include "calendar_sync_records.h"
#include "host_build_graph/host/calendar_sync_layout.h"
#include "host_build_graph/tensor.h"
#include "swimlane_records.h"
#include "cpu_sim_context.h"
#include "host/raii_scope_guard.h"
#include "host/sim_thread_start_gate.h"
#include "host_log.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>

namespace {
constexpr int32_t SYNC_TRACE_WINDOW = -2;
// Reserve the tail of managed sync SRAM for per-request completion. Kernel
// sync addresses keep their configured base and extent across runs.
constexpr uint64_t DMA_WORD_BYTES = wse::DmaSlotsPerCore * sizeof(wse::DmaCompletionWord);
wse::SramRegion calendar_region(wse::SramRegion sync, uint32_t cores) {
    const uint64_t bytes = DMA_WORD_BYTES * cores;
    if (bytes > sync.reserve) throw std::invalid_argument("WSE sync SRAM reserve cannot hold DMA completion slots");
    sync.capacity -= bytes;
    sync.reserve -= bytes;
    return sync;
}
// Admission has validated these immutable tables. The pipeline slot retains
// its descriptor until drain finishes, including when another slot is bound.
bool write_calendar(
    const std::filesystem::path &directory, const WseGraphDescriptor &descriptor, uint64_t pe_start_ns,
    const WseSyncWord *words, uint64_t word_count, const std::vector<uint32_t> &ready_checks
) {
    const auto *base = reinterpret_cast<const std::byte *>(&descriptor);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + descriptor.calendar_indices_offset);
    const auto *rows = reinterpret_cast<const wse::CalendarRow *>(base + descriptor.calendar_rows_offset);
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(descriptor.nodes_address);
    std::vector<uint32_t> local_source(descriptor.graph.task_count);
    for (size_t task = 0; task < local_source.size(); ++task)
        local_source[task] = descriptor.serial_source_core(nodes[task]);
    std::vector<const WseSyncWord *> completions(descriptor.graph.task_count);
    for (uint64_t i = 0; i < word_count; ++i) {
        if (words[i].role == WseSyncRole::COMPLETION) completions[words[i].task] = &words[i];
    }
    std::ofstream out(directory / "calendar.json");
    const wse::SimCounterBindings counters(
        reinterpret_cast<const WsePoolPlan *>(base + descriptor.pool_offset), descriptor.pool_count,
        descriptor.calendar_core_count
    );
    const auto *notifications = reinterpret_cast<const WseTensorNotify *>(base + descriptor.notify_offset);
    const auto *tensor_waits = reinterpret_cast<const WseTensorWait *>(base + descriptor.tensor_waits_offset);
    auto write_waits = [&](uint64_t task) {
        const auto &node = nodes[task];
        const auto *waits = reinterpret_cast<const uint32_t *>(base + node.waits_offset);
        out << "[";
        for (uint32_t i = 0; i < node.wait_count; ++i)
            out << (i ? "," : "") << waits[i];
        out << "]";
    };
    out << "{\"pe_start_ns\":" << pe_start_ns
        << ",\"tensor_wait_bytes\":" << descriptor.tensor_wait_count * sizeof(WseTensorWait) << ",\"cores\":[";
    for (uint32_t core = 0; core < descriptor.calendar_core_count; ++core) {
        out << (core ? ",[" : "[");
        for (uint32_t i = indices[core]; i < indices[core + 1]; ++i) {
            const auto &row = rows[i];
            const auto &node = nodes[row.task];
            const auto &block = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset)[row.block];
            out << (i == indices[core] ? "" : ",") << "{\"task\":" << row.task << ",\"block\":" << row.block
                << ",\"tick\":" << row.tick << ",\"mode\":\"" << wse_kernel_mode_name(node.mode)
                << "\",\"thread_pes\":[";
            for (uint32_t rank = 0; rank < block.thread_num; ++rank)
                out << (rank ? "," : "") << block.thread_pes[rank];
            out << "],\"waits\":";
            write_waits(row.task);
            out << ",\"ready_checks\":" << ready_checks[i];
            out << ",\"sync_waits\":[";
            const auto *waits = reinterpret_cast<const uint32_t *>(base + node.waits_offset);
            bool first_sync = true;
            for (uint32_t j = 0; j < node.wait_count; ++j) {
                if (descriptor.communication(nodes[waits[j]]).kind == WseCommKind::WRITE_WITH_NOTIFY ||
                    local_source[waits[j]] == core)
                    continue;
                if (!completions[waits[j]]) return false;
                if (!first_sync) out << ',';
                first_sync = false;
                wse::write_sync_word(out, *completions[waits[j]]);
            }
            bool first_arrival = true;
            for (uint32_t j = 0; j < node.wait_count; ++j) {
                const auto &producer = descriptor.communication(nodes[waits[j]]);
                if (producer.kind != WseCommKind::WRITE_WITH_NOTIFY) continue;
                if (first_arrival) out << "],\"arrival_waits\":[";
                else out << ',';
                first_arrival = false;
                out << "{\"task\":" << waits[j] << ",\"core\":" << producer.dst_core
                    << ",\"counter_id\":" << producer.counter_id
                    << ",\"counter\":" << counters.address(producer.counter()) << ",\"target\":" << producer.target
                    << ",\"bytes\":" << producer.transfer.rows * producer.transfer.row_bytes << "}";
            }
            bool first_tensor = true;
            WseTensorWait::for_row(tensor_waits, descriptor.tensor_wait_count, row, [&](uint32_t index) {
                const auto &n = notifications[index];
                out << (first_tensor ? "],\"tensor_waits\":[" : ",") << "{\"task\":" << n.producer
                    << ",\"block\":" << n.block << ",\"slot\":" << n.slot << ",\"core\":" << n.counter.core
                    << ",\"counter_id\":" << n.counter.id << ",\"counter\":" << counters.address(n.counter)
                    << ",\"target\":" << notifications[n.leader].target << ",\"bytes\":" << n.bytes << "}";
                first_tensor = false;
            });
            out << "],\"sync_start\":" << (node.sync_start ? "true" : "false") << "}";
        }
        out << "]";
    }
    out << "],\"waits\":[";
    for (uint64_t task = 0; task < descriptor.graph.task_count; ++task) {
        if (task) out << ",";
        write_waits(task);
    }
    if (descriptor.release_count) {
        const auto *uses = reinterpret_cast<const WseReleaseUse *>(base + descriptor.releases_offset);
        uint64_t next_word = 0;
        out << "],\"releases\":[";
        for (uint64_t i = 0; i < descriptor.release_count;) {
            const auto storage = uses[i].storage_id;
            const auto task = uses[i].task;
            auto end = i;
            while (end < descriptor.release_count && uses[end].storage_id == storage && !uses[end].wait)
                ++end;
            if (task >= descriptor.graph.task_count || end == i) return false;
            const auto &transfer = descriptor.communication(nodes[task]);
            out << (i ? "," : "") << "{\"storage_id\":" << storage << ",\"word\":";
            if (end - i == 1 && transfer.kind == WseCommKind::WRITE_WITH_NOTIFY) {
                out << "{\"role\":\"arrival\",\"task\":" << task << ",\"core\":" << transfer.dst_core
                    << ",\"counter_id\":" << transfer.counter_id
                    << ",\"counter\":" << counters.address(transfer.counter()) << ",\"target\":" << transfer.target
                    << "}";
            } else {
                const auto *word =
                    wse_release_covers_task(uses + i, end - i, nodes[task]) ? completions[task] : nullptr;
                if (!word) {
                    while (next_word < word_count && words[next_word].role != WseSyncRole::RELEASE)
                        ++next_word;
                    if (next_word == word_count) return false;
                    word = &words[next_word++];
                }
                wse::write_sync_word(out, *word);
            }
            for (const auto wait : {false, true}) {
                out << (wait ? ",\"waiters\":[" : ",\"contributors\":[");
                const auto first = i;
                for (; i < descriptor.release_count && uses[i].storage_id == storage && uses[i].wait == wait; ++i)
                    out << (i == first ? "" : ",") << "{\"task\":" << uses[i].task << ",\"block\":" << uses[i].block
                        << "}";
                out << "]";
            }
            out << "}";
        }
    }
    if (descriptor.pool_count) {
        out << "],\"bindings\":[";
        for (uint64_t ref = 0; ref < descriptor.graph.task_count; ++ref) {
            const auto &node = nodes[ref];
            const char *kind = node.comm_index ? "communication" : node.entry ? "compute" : "control";
            out << (ref ? "," : "") << "{\"task\":" << ref << ",\"kind\":\"" << kind << "\",\"blocks\":[";
            const auto *blocks = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
            for (uint32_t b = 0; b < node.block_plan_count; ++b) {
                const auto &block = blocks[b];
                out << (b ? "," : "") << "{\"core\":" << block.core_id << ",\"views\":[";
                const auto *views = reinterpret_cast<const simpler::hbg::Tensor *>(base + block.tensors_offset);
                for (uint32_t i = 0; i < block.tensor_count; ++i) {
                    const auto &v = views[i];
                    const auto width = get_element_size(v.dtype);
                    out << (i ? "," : "") << "{\"base\":" << v.buffer.addr << ",\"offset\":" << v.start_offset * width
                        << ",\"span\":" << v.extent_elem() * width << ",\"bytes\":" << v.nbytes()
                        << ",\"version\":" << v.version << "}";
                }
                out << "]}";
            }
            out << "]}";
        }
    }
    out << "],\"transfers\":[";
    bool first_transfer = true;
    for (uint64_t ref = 0; ref < descriptor.graph.task_count; ++ref) {
        const auto &node = nodes[ref];
        if (!node.comm_index) continue;
        const auto comm = counters.bind(descriptor.communication(node));
        if (!first_transfer) out << ',';
        first_transfer = false;
        const auto &t = comm.transfer;
        const auto *block = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
        const char *kind = comm.kind == WseCommKind::ALIAS      ? "alias" :
                           comm.kind == WseCommKind::LOCAL_COPY ? "local_copy" :
                                                                  "write_with_notify";
        out << "{\"task\":" << ref << ",\"kind\":\"" << kind << "\",\"src_core\":" << block->core_id
            << ",\"pe\":" << block->thread_pes[0] << ",\"dst_core\":" << comm.dst_core << ",\"src\":" << t.src
            << ",\"dst\":" << t.dst << ",\"rows\":" << t.rows << ",\"row_bytes\":" << t.row_bytes
            << ",\"src_pitch\":" << t.src_stride_bytes << ",\"dst_pitch\":" << t.dst_stride_bytes;
        if (comm.kind == WseCommKind::WRITE_WITH_NOTIFY) out << ",\"counter_id\":" << comm.counter_id;
        out << ",\"counter\":" << t.notify_address << ",\"generation\":" << comm.generation
            << ",\"target\":" << comm.target << "}";
    }
    out << "],\"groups\":[";
    const auto *groups = reinterpret_cast<const WseGroupPlan *>(base + descriptor.groups_offset);
    bool first = true;
    for (uint64_t task = 0; task < descriptor.graph.task_count; ++task) {
        const auto &node = nodes[task];
        const auto *bindings = reinterpret_cast<const uint32_t *>(base + node.groups_offset);
        for (uint32_t i = 0; i < node.group_count; ++i) {
            const auto &group = groups[bindings[i]];
            if (!first) out << ',';
            first = false;
            out << "{\"task\":" << task << ",\"group_id\":" << group.id
                << wse::group_resource_fields(group.resource).data() << '}';
        }
    }
    out << "],\"sync_words\":";
    wse::write_sync_words(out, words, word_count);
    out << "}\n";
    out.close();
    return !out.fail();
}
}  // namespace

// Optional binary tracers observe these transitions at the exported function entry.
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_open(int device, int domain, uint64_t backing_device, uint64_t backing_inode) {
    asm volatile("" : : "r"(device), "r"(domain), "r"(backing_device), "r"(backing_inode) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_window(
    uint64_t owner, int32_t core, uint64_t address, uint64_t bytes, uint64_t application_bytes, uint64_t dma_bytes
) {
    asm volatile(""
                 :
                 : "r"(owner), "r"(core), "r"(address), "r"(bytes), "r"(application_bytes), "r"(dma_bytes)
                 : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_deploy(uint64_t owner, uint64_t address, uint64_t bytes, const char *section) {
    asm volatile("" : : "r"(owner), "r"(address), "r"(bytes), "r"(section) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_peer_window(uint64_t owner, uint32_t device, int32_t core, uint64_t base, uint64_t bytes) {
    asm volatile("" : : "r"(owner), "r"(device), "r"(core), "r"(base), "r"(bytes) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_gm_window(uint64_t owner, uint32_t domain, uint64_t base, uint64_t bytes, uint64_t file_offset) {
    asm volatile("" : : "r"(owner), "r"(domain), "r"(base), "r"(bytes), "r"(file_offset) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_gm_grant(
    uint64_t owner, uint32_t domain, uint64_t base, uint64_t bytes, uint64_t file_offset, uint64_t mapping_id,
    uint64_t source_byte_origin, uint64_t source_capacity
) {
    asm volatile(""
                 :
                 : "r"(owner), "r"(domain), "r"(base), "r"(bytes), "r"(file_offset), "r"(mapping_id),
                   "r"(source_byte_origin), "r"(source_capacity)
                 : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_gm_unmap(uint64_t owner, uint64_t mapping_id) {
    asm volatile("" : : "r"(owner), "r"(mapping_id) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_close(uint64_t owner) {
    asm volatile("" : : "r"(owner) : "memory");
}
extern "C" __attribute__((visibility("default"), noinline)) void
wse_memory_copy(bool write, const void *address, uint64_t bytes) {
    asm volatile("" : : "r"(write), "r"(address), "r"(bytes) : "memory");
}

// The collector uses this successful drain as independent evidence of the
// work expected from the calendar, including dispatches with no kernel.
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_dispatch(
    uint64_t start, uint64_t completed, uint64_t kernels, uint64_t copies, uint64_t aliases, uint64_t pushes,
    uint64_t requests, uint64_t bytes
) {
    asm volatile(""
                 :
                 : "r"(start), "r"(completed), "r"(kernels), "r"(copies), "r"(aliases), "r"(pushes), "r"(requests),
                   "r"(bytes)
                 : "memory");
}

static void record_dispatch(const WseGraphDescriptor &graph, uint64_t start) {
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(graph.nodes_address);
    const auto *base = reinterpret_cast<const std::byte *>(&graph);
    uint64_t kernels = 0, copies = 0, aliases = 0, pushes = 0, requests = 0, bytes = 0;
    for (uint64_t i = 0; i < graph.graph.task_count; ++i) {
        const auto &node = nodes[i];
        if (node.entry) {
            const auto *blocks = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
            for (uint32_t b = 0; b < node.block_plan_count; ++b)
                kernels += node.mode == WseKernelMode::SINGLE_THREAD ? 1u : blocks[b].thread_num;
        } else if (node.comm_index) {
            const auto &plan = graph.communication(node);
            if (plan.kind == WseCommKind::LOCAL_COPY) ++copies;
            else if (plan.kind == WseCommKind::ALIAS) ++aliases;
            else {
                ++pushes;
                requests += plan.transfer.rows;
                bytes += plan.transfer.rows * plan.transfer.row_bytes;
            }
        }
    }
    wse_memory_dispatch(start, graph.expected_tasks, kernels, copies, aliases, pushes, requests, bytes);
}

struct DeviceRunner::ActiveRun {
    std::vector<WseSyncWord> words;
    std::vector<uint32_t> ready_checks;
    wse::DmaTrace dma_trace;
    SimThreadStartGate startup;
    WseRun *state{nullptr};
    const PreparedExecution *owner{nullptr};
    uint64_t expected{0};
    std::chrono::steady_clock::time_point started;
    std::vector<std::thread> pe_threads, core_threads;
    std::unique_ptr<wse::BarrierTrace> trace;
    std::unique_ptr<wse::GroupRun> groups;
    wse::BatcherDmaEngine *batcher_dma{};
    std::unique_ptr<wse::UrmaEngine> urma;
    std::atomic<uint32_t> workers_left{0};
    ~ActiveRun() { shutdown_urma(); }
    void shutdown_urma() noexcept {
        // Detach the wake observer before destroying its engine. Engine
        // destruction drains accepted DMA and peer accesses before unbinding.
        if (batcher_dma) batcher_dma->clear_observer();
        urma.reset();
        if (batcher_dma) {
            batcher_dma->unbind();
            batcher_dma = nullptr;
        }
    }
    int finish_worker(int rc) noexcept {
        if (urma) {
            if (rc) urma->cancel();
            if (--workers_left == 0 && !urma->finish()) rc = PTO_RUNTIME_ERR_INTERNAL;
        }
        return rc;
    }
    void join() noexcept {
        for (auto *threads : {&pe_threads, &core_threads})
            for (auto &thread : *threads)
                if (thread.joinable()) thread.join();
    }
};

void DeviceRunner::bind_group_memory(int32_t id) {
    if (active_run_) throw std::logic_error("cannot rebind WSE group memory during a live run");
    group_service_.reset();
    sram_.bind_group_memory(id);
    const auto group = sram_.device_group();
    group_service_ = std::make_unique<wse::GroupService>(
        group ? group->directory : "", group ? group->devices : std::vector<int32_t>{id}, sram_.core_count(), id,
        wse::DEVICES_PER_GM_DOMAIN
    );
}
DeviceRunner::DeviceRunner() = default;
DeviceRunner::DeviceRunner(wse::SramStorage::DeviceGroup group) :
    sram_(std::move(group)) {}
DeviceRunner::~DeviceRunner() { finalize(); }
void *DeviceRunner::allocate_tensor(size_t bytes) { return host_graph_storage_.alloc(bytes); }
void DeviceRunner::initialize_fixed_memory() {
    if (sram_.committed_bytes()) return;
    sram_.initialize(device_id_);
    const auto owner = sram_.window(0).base;
    try {
        const auto cores = sram_.core_count();
        const auto sync = sram_.sync_region();
        const auto calendar = calendar_region(sync, cores);
        const auto regions = sram_.regions();
        const auto windows = sram_.allocations();
        dma_engines_.reserve(cores);
        const auto home_gm = sram_.window(wse::GLOBAL_MEMORY);
        for (uint32_t core = 0; core < cores; ++core)
            dma_engines_.push_back(
                std::make_unique<wse::DmaEngine>(core, windows, home_gm, wse::DEVICES_PER_GM_DOMAIN)
            );
        const auto batcher = sram_.batcher_window();
        const auto group = sram_.device_group();
        if (batcher.bytes && group && group->devices.size() > 1) {
            std::vector<wse::MemoryWindow> destinations;
            for (int32_t core = wse::GLOBAL_MEMORY; core < static_cast<int32_t>(cores); ++core) {
                const auto window = sram_.window(core);
                if (window.bytes) destinations.push_back(window);
            }
            batcher_dma_ = std::make_unique<wse::BatcherDmaEngine>(batcher, std::move(destinations));
            urma_service_ = std::make_unique<wse::UrmaService>();
        }
        const auto backing = sram_.global_memory_backing();
        wse_memory_open(device_id_, backing.domain_id, backing.file_device, backing.file_inode);
        for (int32_t core = wse::GLOBAL_MEMORY; core < static_cast<int32_t>(sram_.core_count()); ++core) {
            const auto window = sram_.window(core);
            if (window.bytes) caller_device_buffers_.record(reinterpret_cast<void *>(window.base), window.bytes);
            if (core >= 0) wse_memory_window(owner, core, window.base, regions[core].capacity, window.bytes, 0);
        }
        for (const auto &source : sram_.allocations())
            if (source.device_id != uint32_t(device_id_))
                wse_memory_peer_window(owner, source.device_id, source.owner % cores, source.base, source.bytes);
        for (const auto &source : sram_.kernel_sync_windows())
            if (source.device_id != uint32_t(device_id_))
                wse_memory_peer_window(
                    owner, source.device_id, SYNC_TRACE_WINDOW, source.window.base, source.window.bytes
                );
        for (const auto &gm : sram_.global_memory_windows()) {
            if (gm.window.bytes)
                wse_memory_gm_window(owner, gm.domain_id, gm.window.base, gm.window.bytes, gm.file_offset);
        }
        if (sync.capacity)
            wse_memory_window(
                owner, SYNC_TRACE_WINDOW, sync.base, sync.capacity, sync.capacity - sync.reserve,
                sync.capacity - calendar.capacity
            );
    } catch (...) {
        clear_fixed_memory();
        throw;
    }
}
void DeviceRunner::clear_fixed_memory() {
    urma_service_.reset();
    batcher_dma_.reset();
    dma_engines_.clear();
    if (!sram_.committed_bytes()) return;
    for (const auto &window : sram_.global_memory_windows())
        if (window.mapping_id) release_gm_range(window.mapping_id);
    for (int32_t core = wse::GLOBAL_MEMORY; core < static_cast<int32_t>(sram_.core_count()); ++core) {
        const auto window = sram_.window(core);
        if (window.bytes) caller_device_buffers_.forget_if_unborrowed(reinterpret_cast<void *>(window.base));
    }
    wse_memory_close(sram_.window(0).base);
    sram_.clear();
}

wse::MemoryWindow
DeviceRunner::import_gm_range(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes) {
    const auto previous = sram_.global_memory_windows();
    const auto result = sram_.import_gm(token, source_device, offset, bytes);
    const bool existed = std::any_of(previous.begin(), previous.end(), [token](const auto &window) {
        return window.mapping_id == token;
    });
    if (!existed)
        for (const auto &window : sram_.global_memory_windows())
            if (window.mapping_id == token)
                wse_memory_gm_grant(
                    sram_.window(0).base, window.domain_id, window.window.base, window.window.bytes, window.file_offset,
                    token, window.source_byte_origin, sram_.window(wse::GLOBAL_MEMORY).bytes
                );
    return result;
}

void DeviceRunner::release_gm_range(uint64_t token) {
    const auto previous = sram_.global_memory_windows();
    sram_.unmap_gm(token);
    if (std::any_of(previous.begin(), previous.end(), [token](const auto &window) {
            return window.mapping_id == token;
        }))
        wse_memory_gm_unmap(sram_.window(0).base, token);
}

void *DeviceRunner::allocate_graph_storage(size_t bytes) { return host_graph_storage_.alloc(bytes); }
void DeviceRunner::free_graph_storage(void *ptr) { host_graph_storage_.free(ptr); }
size_t DeviceRunner::committed_device_memory() const { return sram_.committed_bytes(); }
void *DeviceRunner::acquire_child_memory_host_view(void *ptr, size_t bytes) {
    sram_.check_application(reinterpret_cast<uint64_t>(ptr), bytes);
    return ptr;
}
int DeviceRunner::device_memset(void *ptr, int value, size_t bytes) {
    sram_.check_application(reinterpret_cast<uint64_t>(ptr), bytes, true);
    return WseHostRunner::device_memset(ptr, value, bytes);
}
void DeviceRunner::free_tensor(void *ptr) { host_graph_storage_.free(ptr); }
int DeviceRunner::copy_to_device(void *ptr, const void *host, size_t bytes) {
    sram_.check_application(reinterpret_cast<uint64_t>(ptr), bytes, true);
    const int rc = WseHostRunner::copy_to_device(ptr, host, bytes);
    if (!rc && bytes) wse_memory_copy(true, ptr, bytes);
    return rc;
}
int DeviceRunner::copy_from_device(void *host, const void *ptr, size_t bytes) {
    sram_.check_application(reinterpret_cast<uint64_t>(ptr), bytes);
    const int rc = WseHostRunner::copy_from_device(host, ptr, bytes);
    if (!rc && bytes) wse_memory_copy(false, ptr, bytes);
    return rc;
}

int DeviceRunner::prepare_launch_shape(Runtime &runtime, const CallConfig &config) {
    const uint32_t cores = sram_.core_count();
    if (cores < 1) {
        LOG_ERROR("WSE requires at least one configured Core (core_count=%u)", cores);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (config.enable_chip_swimlane < 0 ||
        config.enable_chip_swimlane > static_cast<int>(ChipSwimlaneLevel::ORCH_PHASES) || config.enable_dump_args ||
        config.enable_pmu || config.enable_scope_stats || config.enable_core_swimlane) {
        LOG_ERROR("WSE supports PE swimlane levels 1-4; the requested diagnostic collector is unsupported");
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    block_dim_ = cores;
    worker_count_ = cores * WSE_PE_PER_CORE;
    runtime.set_worker_count(worker_count_);
    runtime.set_aicpu_thread_num(0);
    // The common host callable interface retains a type vector; it does not route WSE execution.
    runtime.set_core_type_rule(worker_count_, worker_count_);
    // The shared device field enables AICPU profiling. WSE timestamps its own PE events.
    runtime.dev.chip_swimlane_level = 0;
    runtime.dev.dump_args_level = config.enable_dump_args;
    return 0;
}

int DeviceRunner::ensure_binaries_loaded() {
    if (aicore_so_handle_) return 0;
    if (!aicpu_so_binary_.empty() || aicore_kernel_binary_.empty()) return PTO_RUNTIME_ERR_INTERNAL;
    if (!simpler::common::sim_host::create_temp_so_file(
            "/tmp/wse_pe_XXXXXX", aicore_kernel_binary_.data(), aicore_kernel_binary_.size(), &aicore_so_path_
        ))
        return PTO_RUNTIME_ERR_INTERNAL;
    aicore_so_handle_ = dlopen(aicore_so_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!aicore_so_handle_) {
        LOG_ERROR("WSE PE runtime load failed: %s", dlerror());
        unload_executor();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    create_run_ = reinterpret_cast<decltype(create_run_)>(dlsym(aicore_so_handle_, "wse_create_run_with_gm_windows"));
    destroy_run_ = reinterpret_cast<decltype(destroy_run_)>(dlsym(aicore_so_handle_, "wse_destroy_run"));
    cancel_run_ = reinterpret_cast<decltype(cancel_run_)>(dlsym(aicore_so_handle_, "wse_cancel_run"));
    dma_visible_ = reinterpret_cast<decltype(dma_visible_)>(dlsym(aicore_so_handle_, "wse_dma_visible"));
    execute_pe_ = reinterpret_cast<decltype(execute_pe_)>(dlsym(aicore_so_handle_, "wse_execute_pe"));
    execute_core_ = reinterpret_cast<decltype(execute_core_)>(dlsym(aicore_so_handle_, "wse_execute_core"));
    run_events_ = reinterpret_cast<decltype(run_events_)>(dlsym(aicore_so_handle_, "wse_run_events"));
    completed_tasks_ = reinterpret_cast<decltype(completed_tasks_)>(dlsym(aicore_so_handle_, "wse_completed_tasks"));
    runtime_used_ = reinterpret_cast<decltype(runtime_used_)>(dlsym(aicore_so_handle_, "wse_runtime_used"));
    memory_sections_ = reinterpret_cast<decltype(memory_sections_)>(dlsym(aicore_so_handle_, "wse_memory_sections"));
    sync_records_ = reinterpret_cast<decltype(sync_records_)>(dlsym(aicore_so_handle_, "wse_sync_records"));
    control_address_ = reinterpret_cast<decltype(control_address_)>(dlsym(aicore_so_handle_, "wse_control_address"));
    if (!create_run_ || !destroy_run_ || !cancel_run_ || !dma_visible_ || !execute_pe_ || !execute_core_ ||
        !run_events_ || !completed_tasks_ || !runtime_used_ || !memory_sections_ || !control_address_ ||
        !sync_records_) {
        LOG_ERROR("Missing required WSE runtime entry point");
        unload_executor();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

int DeviceRunner::prepare_execution(
    Runtime &runtime, const CallConfig &config, const NativeRunIdentity &identity, const NativeRunDescriptor &native,
    std::unique_ptr<wse::GroupRun> admission, std::unique_ptr<PreparedExecution> *out
) {
    if (!out || *out || active_run_) return PTO_RUNTIME_ERR_INTERNAL;
    if (int rc = ensure_device_initialized(); rc != 0) return rc;
    if (int rc = ensure_binaries_loaded(); rc != 0) return rc;
    if (int rc = validate_active_callable(runtime); rc != 0) return rc;
    apply_call_config(config);
    auto prepared = std::make_unique<PreparedExecution>(identity, runtime, config);
    prepared->num_aicore = runtime.get_worker_count();
    prepared->launch_aicpu_num = 0;
    auto *descriptor =
        reinterpret_cast<const WseGraphDescriptor *>(runtime.dev.scheduler_bootstrap.worker_context_base);
    auto run = std::make_unique<ActiveRun>();
    run->pe_threads.reserve(prepared->num_aicore);
    run->core_threads.reserve(sram_.core_count());
    const auto regions = sram_.regions();
    const auto allocations = sram_.allocations();
    const auto global_windows = sram_.global_memory_windows();
    const auto sync = sram_.sync_region();
    const auto calendar = calendar_region(sync, sram_.core_count());
    wse::HostCalendarSyncLayout layout{calendar, run->words};
    std::vector<wse::DmaPort> ports;
    ports.reserve(dma_engines_.size());
    for (const auto &engine : dma_engines_)
        ports.push_back(engine->port());
    auto binding = layout.binding();
    binding.defer_leaves = !config.output_prefix[0] && !config.enable_chip_swimlane;
    if (config.output_prefix[0]) {
        run->ready_checks.resize(descriptor->calendar_row_count);
        binding.ready_checks = run->ready_checks.data();
    }
    wse::BarrierTracePort trace_port{};
    const char *sync_capture = std::getenv("SIMPLER_WSE_CAPTURE_SYNC");
    if (sync_capture && std::string_view(sync_capture) == "1" && std::getenv("SIMPLER_WSE_MEMORY_CAPTURE_ID")) {
        run->trace = std::make_unique<wse::BarrierTrace>(config.output_prefix, native, device_id_);
        trace_port = run->trace->port();
    }
    wse::UrmaPort urma_port{};
    try {
        run->groups =
            group_service_->prepare(*descriptor, native, config.output_prefix, &trace_port, std::move(admission));
        // Backing and logical mappings are initialized once with the Worker.
        // A grouped run owns only its command namespace and ordinary bindings.
        if (native.provenance.group_size > 1 && urma_service_) {
            const auto group = sram_.device_group();
            uint64_t owner = 0;
            static_assert(sizeof(owner) == sizeof(native.provenance.owner_instance_id));
            std::memcpy(&owner, native.provenance.owner_instance_id, sizeof(owner));
            if (!group || !run->groups || !owner)
                throw std::invalid_argument("WSE URMA requires a grouped Worker submission");
            std::vector<wse::UrmaRegion> local_regions;
            for (int32_t core = wse::GLOBAL_MEMORY; core < static_cast<int32_t>(sram_.core_count()); ++core) {
                const auto native_window = sram_.window(core);
                const auto logical = sram_.logical_window(core);
                if (native_window.bytes != logical.bytes)
                    throw std::logic_error("WSE URMA native and logical memory extents differ");
                if (logical.bytes) local_regions.push_back({core, logical.base, native_window.base, logical.bytes});
            }
            const auto path = group->directory + "/urma-" + std::to_string(owner) + "-" +
                              std::to_string(native.run_id) + "-" + std::to_string(native.provenance.task_slot);
            auto *dma = batcher_dma_.get();
            run->urma = std::make_unique<wse::UrmaEngine>(
                *urma_service_, path, group->devices, device_id_, sram_.core_count(), local_regions,
                sram_.batcher_window(),
                [this](uint32_t device) {
                    return sram_.peer_batcher_window(device);
                },
                wse::UrmaDmaPort{
                    [dma](const wse::DmaTransfer &transfer) {
                        return dma->submit(transfer);
                    },
                    [dma](wse::DmaEvent event) {
                        return dma->test(event);
                    },
                    [dma](wse::DmaEvent event) {
                        dma->release(event);
                    },
                    [dma] {
                        dma->drain();
                    }
                },
                wse::ordinary_access(*descriptor)
            );
            dma->bind([engine = run->urma.get()] {
                engine->wake();
            });
            run->batcher_dma = dma;
            urma_port = run->urma->port();
            run->workers_left = prepared->num_aicore + sram_.core_count();
        }
    } catch (const std::exception &error) {
        if (run->groups) run->groups->abort(error.what());
        LOG_ERROR("WSE group admission rejected: %s", error.what());
        if (config.output_prefix[0]) {
            std::filesystem::create_directories(config.output_prefix);
            std::ofstream(std::filesystem::path(config.output_prefix) / "wse_group_error.txt") << error.what() << "\n";
        }
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto group_port = run->groups ? run->groups->port() : wse::GroupPort{};
    char error[512]{};
    run->state = create_run_(
        descriptor, prepared->num_aicore / WSE_PE_PER_CORE, regions.data(), regions.size(), wse::DEVICES_PER_GM_DOMAIN,
        allocations.data(), allocations.size(), &binding, config.enable_chip_swimlane, error, sizeof(error),
        ports.data(), global_windows.data(), global_windows.size(), &group_port, &trace_port,
        run->urma ? &urma_port : nullptr
    );
    if (!run->state) {
        if (run->groups) run->groups->abort(error);
        if (config.output_prefix[0]) {
            std::filesystem::create_directories(config.output_prefix);
            std::ofstream(std::filesystem::path(config.output_prefix) / "wse_prepare_error.txt") << error << "\n";
        }
        LOG_ERROR("WSE SRAM run admission rejected: %s", error);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    auto rollback = RAIIScopeGuard([&] {
        if (run->groups) run->groups->abort("WSE local preparation rolled back");
        run->shutdown_urma();
        for (auto &engine : dma_engines_)
            engine->unbind();
        destroy_run_(run->state);
    });
    run->dma_trace.sync_base = sync.base;
    run->dma_trace.gm_domain_id = sram_.global_memory_backing().domain_id;
    run->dma_trace.swimlane = config.enable_chip_swimlane != 0;
    wse::DmaObserver observer;
    const char *memory = std::getenv("SIMPLER_WSE_CAPTURE_MEMORY");
    const bool capture_memory =
        std::getenv("SIMPLER_WSE_MEMORY_CAPTURE_ID") && (!memory || std::string_view(memory) != "0");
    const bool capture = run->dma_trace.swimlane || capture_memory;
    if (descriptor->pool_count || capture)
        observer = [visible = descriptor->pool_count ? dma_visible_ : nullptr, state = run->state, capture,
                    &trace = run->dma_trace](const wse::DmaTraceEntry &entry) {
            // Complete is delivered outside the engine lock. The receiver must
            // progress even when every PE on its Core is inside a kernel.
            if (visible && entry.phase == wse::DmaPhase::Complete && entry.transfer.notify_address)
                visible(state, entry.dst_core);
            if (capture) trace.observe(entry);
        };
    uint64_t section_count = 0;
    const auto *sections = memory_sections_(run->state, &section_count);
    for (uint64_t i = 0; i < section_count; ++i) {
        const auto &section = sections[i];
        if (section.kind != WseSectionKind::DMA_DESCRIPTORS) continue;
        auto *words =
            reinterpret_cast<wse::DmaCompletionWord *>(sync.base + calendar.capacity + section.owner * DMA_WORD_BYTES);
        dma_engines_.at(section.owner)
            ->bind(
                reinterpret_cast<wse::DmaDescriptor *>(section.address), words,
                {sync.base, sync.capacity - sync.reserve}, observer
            );
    }
    std::vector<uint64_t> used;
    used.reserve(sram_.core_count());
    for (uint32_t core = 0; core < sram_.core_count(); ++core)
        used.push_back(runtime_used_(run->state, core));
    sram_.set_runtime_used(used);
    run->owner = prepared.get();
    run->expected = descriptor->expected_tasks;
    completion_.reset(prepared->num_aicore + sram_.core_count());
    if (run->groups && !run->urma) run->groups->prepared();
    if (capture_memory) {
        // Each published section is one logical Host write to a Core's Runtime Reserve.
        for (uint64_t i = 0; i < section_count; ++i) {
            const auto &section = sections[i];
            wse_memory_deploy(regions.front().base, section.address, section.bytes, wse_section_name(section.kind));
        }
    }
    active_run_ = std::move(run);
    rollback.dismiss();
    *out = std::move(prepared);
    return 0;
}

WseLaunchTransactionResult DeviceRunner::launch_execution_impl(PreparedExecution &prepared, WseLaunchPermit permit) {
    auto *run = active_run_.get();
    auto rollback = RAIIScopeGuard([&] {
        if (run->groups) run->groups->abort("WSE launch rolled back");
        if (run->urma) run->urma->cancel();
        run->startup.cancel();
        run->join();
        uint64_t device_events = 0;
        for (uint32_t worker = 0; worker < run->pe_threads.size() + run->core_threads.size(); ++worker) {
            uint64_t count = 0;
            (void)run_events_(run->state, worker, &count);
            device_events += count;
        }
        LOG_INFO(
            "WSE startup rollback: joined %zu PE threads, %zu Core threads, device events=%llu", run->pe_threads.size(),
            run->core_threads.size(), static_cast<unsigned long long>(device_events)
        );
        completion_.abandon(PTO_RUNTIME_ERR_INTERNAL);
    });
    auto result = wse::launch_transaction(prepared.identity, std::move(permit), [&](LaunchProgressSink &) -> int {
        try {
            if (run->groups && !run->urma) run->groups->await_ready(prepared.peer_cancel_request);
            for (int worker = 0; worker < prepared.num_aicore; ++worker) {
                run->pe_threads.push_back(create_thread(
                    [this, run, worker] {
                        if (!run->startup.wait()) return;
                        completion_.task_finished(run->finish_worker(execute_pe_(run->state, worker)));
                    },
                    "wse-" + std::to_string(worker / WSE_PE_PER_CORE) + "-" + std::to_string(worker % WSE_PE_PER_CORE)
                ));
            }
            for (uint32_t core = 0; core < sram_.core_count(); ++core) {
                run->core_threads.push_back(create_thread(
                    [this, run, core] {
                        if (!run->startup.wait()) return;
                        completion_.task_finished(run->finish_worker(execute_core_(run->state, core)));
                    },
                    "wse-core-" + std::to_string(core)
                ));
            }
            // URMA participants publish readiness only after creating their last thread.
            if (run->urma) {
                run->urma->start([&] {
                    run->groups->prepared();
                    run->groups->await_ready(prepared.peer_cancel_request);
                    run->urma->set_participants(run->groups->participants());
                });
            }
        } catch (const std::exception &error) {
            if (run->groups) run->groups->abort(error.what());
            LOG_ERROR("WSE collective launch failed: %s", error.what());
            return PTO_RUNTIME_ERR_INTERNAL;
        } catch (...) {
            if (run->groups) run->groups->abort("WSE collective launch failed");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return 0;
    });
    if (result.rc == 0) {
        run->started = std::chrono::steady_clock::now();
        run->startup.release();
        rollback.dismiss();
    }
    return result;
}

int DeviceRunner::poll_execution(const ActiveExecution &) { return completion_.poll(); }

int DeviceRunner::request_peer_cancel(const ActiveExecution &active) {
    if (!active_run_ || active_run_->owner != active.prepared.get()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (completion_.poll() == SIMPLER_NATIVE_RUN_POLL_NOT_READY) cancel_run_(active_run_->state);
    return 0;
}

DrainOutcome DeviceRunner::drain_execution(ActiveExecution &active) {
    if (!active_run_ || active_run_->owner != active.prepared.get())
        return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL);
    auto cleanup = RAIIScopeGuard([&] {
        cleanup_run();
    });
    active_run_->join();
    for (auto &engine : dma_engines_)
        engine->unbind();
    device_wall_ns_ =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - active_run_->started)
            .count();
    if (const int rc = completion_.first_error(); rc != 0) return DrainOutcome::device_error(rc, true);
    if (completed_tasks_(active_run_->state) != active_run_->expected)
        return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL, true);
    const auto &config = active.prepared->config;
    const auto *descriptor = reinterpret_cast<const WseGraphDescriptor *>(
        active.prepared->runtime->dev.scheduler_bootstrap.worker_context_base
    );
    const auto pe_start_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(active_run_->started.time_since_epoch()).count();
    if (descriptor->comm_count && std::getenv("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
        record_dispatch(*descriptor, pe_start_ns);
    if (config.output_prefix[0]) {
        std::error_code error;
        std::filesystem::create_directories(config.output_prefix, error);
        if (error) {
            LOG_ERROR("WSE cannot create diagnostic directory %s: %s", config.output_prefix, error.message().c_str());
            return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        }
        const auto sync_word_count = active_run_->words.size();
        const auto *sync_words = active_run_->words.data();
        if (!write_calendar(
                config.output_prefix, *descriptor, pe_start_ns, sync_words, sync_word_count, active_run_->ready_checks
            ))
            return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        std::ofstream trace(std::filesystem::path(config.output_prefix) / "wse_events.jsonl");
        const auto &identity = active.prepared->identity;
        const auto *nodes = reinterpret_cast<const WseNodePlan *>(descriptor->nodes_address);
        trace << "{\"dispatch_id\":" << identity.dispatch_id << ",\"slot\":" << identity.pipeline_slot
              << ",\"run_generation\":" << identity.generation << ",\"pe_start_ns\":" << pe_start_ns
              << ",\"expected_tasks\":" << active_run_->expected
              << ",\"core_count\":" << active.prepared->num_aicore / WSE_PE_PER_CORE;
        if (config.enable_chip_swimlane) trace << ",\"clock\":\"CLOCK_MONOTONIC\",\"timestamp_unit\":\"ns\"";
        trace << "}\n";
        const auto streams = active_run_->pe_threads.size() + active_run_->core_threads.size();
        std::vector<const WseEvent *> ordered;
        for (size_t stream = 0; stream <= streams + 1; ++stream) {
            uint64_t count = 0;
            const auto source = stream > streams ? WSE_RECEIVER_STREAM : (stream == streams ? UINT32_MAX : stream);
            const auto *events = run_events_(active_run_->state, source, &count);
            for (uint64_t i = 0; i < count; ++i)
                ordered.push_back(events + i);
        }
        std::sort(ordered.begin(), ordered.end(), [](auto *a, auto *b) {
            return a->sequence < b->sequence;
        });
        for (const auto *event : ordered) {
            const auto &e = *event;
            const bool host = e.core == UINT32_MAX;
            trace << "{\"seq\":" << e.sequence << ",\"kind\":" << static_cast<uint32_t>(e.kind)
                  << ",\"core\":" << (host ? "null" : std::to_string(e.core))
                  << ",\"pe\":" << (e.pe == UINT32_MAX ? "null" : std::to_string(e.pe)) << ",\"source\":\""
                  << (host               ? "host_prepare" :
                      e.receiver         ? "receiver" :
                      e.pe == UINT32_MAX ? "core" :
                                           "pe")
                  << "\",\"task\":" << e.task << ",\"block\":" << e.block << ",\"value\":" << e.value;
            if (e.kind == WseEventKind::COMM_SUBMITTED || e.kind == WseEventKind::COMM_RELEASED ||
                e.kind == WseEventKind::COMM_ARRIVED) {
                const auto &comm = descriptor->communication(nodes[e.task]);
                trace << ",\"transfer_id\":" << e.task << ",\"generation\":" << comm.generation
                      << ",\"target\":" << comm.target;
                if (e.kind != WseEventKind::COMM_ARRIVED)
                    trace << ",\"segment\":" << e.block << ",\"request_id\":" << e.value;
            } else if (e.task < descriptor->graph.task_count && !host && !e.receiver) {
                trace << ",\"mode\":\"" << wse_kernel_mode_name(e.mode) << "\",\"tick\":" << e.tick
                      << ",\"participants\":" << e.participants << ",\"generation\":" << e.generation;
                if (e.rank != UINT32_MAX) trace << ",\"rank\":" << e.rank;
            }
            if (e.monotonic_ns) trace << ",\"monotonic_ns\":" << e.monotonic_ns;
            trace << "}\n";
        }
        trace.close();
        if (!trace) return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        std::ofstream memory(std::filesystem::path(config.output_prefix) / "wse_sram.json");
        memory << "{\"device_id\":" << device_id_ << ",\"configuration\":[";
        const auto effective = sram_.configuration();
        for (size_t i = 0; i < effective.size(); ++i)
            memory << (i ? "," : "") << effective[i];
        memory << "],\"cores\":[";
        const auto regions = sram_.regions();
        if (regions.size() < sram_.core_count()) return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        for (uint32_t core = 0; core < sram_.core_count(); ++core) {
            const auto info = sram_.info(core);
            memory << (core ? "," : "") << "{\"owner\":" << core << ",\"base\":" << info[0]
                   << ",\"capacity\":" << info[1] << ",\"reserve\":" << info[2] << ",\"application_used\":" << info[3]
                   << ",\"runtime_base\":" << regions[core].runtime_base << ",\"runtime_used\":" << info[6]
                   << ",\"control_address\":" << control_address_(active_run_->state, core) << "}";
        }
        const auto *pools = reinterpret_cast<const WsePoolPlan *>(
            reinterpret_cast<const std::byte *>(descriptor) + descriptor->pool_offset
        );
        memory << "],\"hbg_pools\":[";
        for (uint64_t i = 0; i < descriptor->pool_count; ++i) {
            const auto &p = pools[i];
            // All DMA engines have drained. Capture the words before the run returns its pool.
            const auto counter_bytes = wse::SimCounterBindings::bytes(p.counter_count);
            if (p.core >= sram_.core_count() || counter_bytes > p.bytes)
                return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
            const auto &region = regions[p.core];
            if (p.base < region.base || p.base > region.runtime_base || p.bytes > region.runtime_base - p.base)
                return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
            memory << (i ? "," : "") << "{\"core\":" << p.core << ",\"base\":" << p.base << ",\"bytes\":" << p.bytes
                   << ",\"counter_capacity\":" << p.counter_capacity << ",\"counter_count\":" << p.counter_count
                   << ",\"counter_bytes\":" << counter_bytes << ",\"counter_values\":[";
            const auto start = p.base + p.bytes - counter_bytes;
            for (uint64_t j = 0; j < counter_bytes; j += sizeof(uint32_t)) {
                uint32_t value;
                std::memcpy(&value, reinterpret_cast<const void *>(start + j), sizeof(value));
                memory << (j ? "," : "") << value;
            }
            memory << "]}";
        }
        const auto *storage = reinterpret_cast<const WseStoragePlan *>(
            reinterpret_cast<const std::byte *>(descriptor) + descriptor->storage_offset
        );
        memory << "],\"intermediates\":[";
        for (uint64_t i = 0; i < descriptor->storage_count; ++i) {
            const auto &v = storage[i];
            memory << (i ? "," : "") << "{\"storage_id\":" << v.id << ",\"core\":" << v.core
                   << ",\"address\":" << v.address << ",\"offset\":" << v.offset << ",\"bytes\":" << v.bytes
                   << ",\"reserved\":" << v.reserved << ",\"peak\":" << v.peak << ",\"first_task\":" << v.first_task
                   << ",\"last_task\":" << v.last_task << ",\"version\":" << v.version
                   << ",\"landing\":" << (v.landing ? "true" : "false");
            if (v.ring_slot != UINT32_MAX) memory << ",\"output_ring_slot\":" << v.ring_slot;
            memory << ",\"reused_from\":[";
            bool first_alias = true;
            for (uint64_t j = 0; j < descriptor->storage_count; ++j) {
                const auto &other = storage[j];
                if (other.core != v.core || other.last_task >= v.first_task ||
                    other.offset + other.reserved <= v.offset || v.offset + v.reserved <= other.offset)
                    continue;
                memory << (first_alias ? "" : ",") << other.id;
                first_alias = false;
            }
            memory << "]}";
        }
        memory << "],\"sram_domain_windows\":[";
        bool first_sram = true;
        for (const auto &allocation : sram_.allocations()) {
            memory << (first_sram ? "" : ",") << "{\"device_id\":" << allocation.device_id
                   << ",\"core\":" << allocation.owner % sram_.core_count() << ",\"base\":" << allocation.base
                   << ",\"bytes\":" << allocation.bytes << "}";
            first_sram = false;
        }
        const auto global = sram_.window(wse::GLOBAL_MEMORY);
        const auto sync = sram_.sync_region();
        const auto calendar = calendar_region(sync, sram_.core_count());
        memory << "],\"global_memory\":{\"base\":" << global.base << ",\"bytes\":" << global.bytes
               << ",\"gm_domain_id\":" << sram_.global_memory_backing().domain_id << "},\"global_memory_windows\":[";
        bool first_gm = true;
        for (const auto &gm : sram_.global_memory_windows()) {
            if (!gm.window.bytes) continue;
            memory << (first_gm ? "" : ",") << "{\"gm_domain_id\":" << gm.domain_id << ",\"base\":" << gm.window.base
                   << ",\"bytes\":" << gm.window.bytes << ",\"backing_offset\":" << gm.file_offset
                   << ",\"mapping_id\":" << gm.mapping_id << ",\"source_byte_origin\":" << gm.source_byte_origin
                   << ",\"read_only\":" << gm.read_only << "}";
            first_gm = false;
        }
        memory << "],\"sync_memory\":{\"base\":" << sync.base << ",\"bytes\":" << sync.capacity
               << ",\"kernel_bytes\":" << sync.capacity - sync.reserve
               << ",\"calendar_offset\":" << sync.runtime_base - sync.base << ",\"calendar_bytes\":" << calendar.reserve
               << ",\"dma_offset\":" << calendar.capacity << ",\"dma_bytes_per_core\":" << DMA_WORD_BYTES
               << ",\"dma_slots_per_pe\":" << wse::DmaSlotsPerPe
               << ",\"dma_word_bytes\":" << sizeof(wse::DmaCompletionWord) << ",\"words\":";
        wse::write_sync_words(memory, sync_words, sync_word_count);
        memory << "},\"sections\":[";
        uint64_t section_count = 0;
        const auto *sections = memory_sections_(active_run_->state, &section_count);
        for (uint64_t i = 0; i < section_count; ++i) {
            const auto &section = sections[i];
            memory << (i ? "," : "") << "{\"owner\":" << section.owner
                   << ",\"kind\":" << static_cast<uint32_t>(section.kind) << ",\"name\":\""
                   << wse_section_name(section.kind) << '"' << ",\"address\":" << section.address
                   << ",\"bytes\":" << section.bytes << "}";
        }
        memory << "]}";
        memory.close();
        if (!memory) return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        if (config.enable_chip_swimlane &&
            !wse::write_swimlane_records(
                config.output_prefix, *descriptor, pe_start_ns, config.enable_chip_swimlane, active_run_->state,
                ordered, sync_records_, &active_run_->dma_trace,
                active_run_->trace ? active_run_->trace->filename() : nullptr
            )) {
            LOG_ERROR("Failed to write WSE swimlane records in %s", config.output_prefix);
            return DrainOutcome::device_complete(PTO_RUNTIME_ERR_INTERNAL);
        }
    }
    return DrainOutcome::device_complete(0);
}

void DeviceRunner::cleanup_run() noexcept {
    if (!active_run_) return;
    active_run_->join();
    for (auto &engine : dma_engines_)
        engine->unbind();
    // An aborted prelaunch can leave the service attached without any PE
    // completing it. Cancel/join before releasing the graph or its buffers.
    active_run_->shutdown_urma();
    destroy_run_(active_run_->state);
    active_run_.reset();
    sram_.reset_runtime_used();
}
void DeviceRunner::abandon_prepared_execution(PreparedExecution &) noexcept {
    if (active_run_ && active_run_->groups) active_run_->groups->abort("WSE prepared collective was abandoned");
    completion_.abandon();
    cleanup_run();
}
void DeviceRunner::unload_executor() {
    if (aicore_so_handle_) dlclose(aicore_so_handle_);
    aicore_so_handle_ = nullptr;
    create_run_ = nullptr;
    destroy_run_ = nullptr;
    cancel_run_ = nullptr;
    dma_visible_ = nullptr;
    execute_pe_ = nullptr;
    execute_core_ = nullptr;
    run_events_ = nullptr;
    completed_tasks_ = nullptr;
    runtime_used_ = nullptr;
    memory_sections_ = nullptr;
    sync_records_ = nullptr;
    control_address_ = nullptr;
    if (!aicore_so_path_.empty()) std::remove(aicore_so_path_.c_str());
    aicore_so_path_.clear();
}
int DeviceRunner::finalize() {
    if (active_run_ && active_run_->urma) active_run_->urma->cancel();
    if (active_run_ && active_run_->groups) active_run_->groups->abort("WSE device context is closing");
    if (active_run_) cancel_run_(active_run_->state);
    cleanup_run();
    group_service_.reset();
    if (device_id_ == -1 && aicore_so_handle_ == nullptr) return 0;
    release_callable_state();

    unload_executor();
    release_graph_staging();
    // Host allocations here, so a failure has no device meaning; this
    // finalize reports none of its releases, as its siblings above do not.
    (void)release_scheduler_state_storage();
    release_sm_mirrors();
    release_run_image_stagings();

    for (auto &bank : arena_banks_) {
        bank->gm_heap.release();
        bank->gm_sm.release();
        bank->runtime_pool.release();
    }
    clear_temporary_buffer();
    for (auto &bank : arena_banks_) {
        bank->cached_gm_heap_size = 0;
        bank->cached_gm_sm_size = 0;
        bank->cached_runtime_arena_size = 0;
    }

    clear_fixed_memory();
    host_graph_storage_.finalize();
    clear_cpu_sim_shared_storage();

    device_id_ = -1;
    worker_count_ = 0;
    return 0;
}
