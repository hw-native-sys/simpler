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
#include "common/hardware_spec.h"
#include "wse/dma_types.h"
#include "dr_api.h"
#include "sync_operand.h"
#include "include/wse_tile_probe.h"
#include "drmgr.h"
#include "drutil.h"
#include "drwrap.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <cstring>
#include <csignal>
#include <vector>
#include <iterator>
#include <limits>
#include <map>
#include <new>
#include <string>
#include <string_view>

namespace {
struct Window {
    uintptr_t owner, base, bytes;
    int32_t core;
    uintptr_t app_bytes, dma_bytes;
    bool peer_gm{false};
    bool peer_device{false};
    uint64_t mapping_id{};
};
enum class TileDetail { SEMANTIC, OPERANDS, TILE_ONLY };
// Each map entry stores [begin, end); byte counts retain repeated accesses.
struct Coverage {
    uintptr_t window_base;
    bool write;
    std::map<uintptr_t, uintptr_t> ranges;
    uint64_t measured{}, operands{};

    void include(uintptr_t address, uintptr_t bytes) {
        auto end = address + bytes;
        if (!ranges.empty() && ranges.rbegin()->second == address) {
            ranges.rbegin()->second = end;
            return;
        }
        auto it = ranges.upper_bound(address);
        if (it != ranges.begin() && std::prev(it)->second >= address) --it;
        while (it != ranges.end() && it->first <= end) {
            if (it->first <= address && it->second >= end) return;
            address = std::min(address, it->first);
            end = std::max(end, it->second);
            it = ranges.erase(it);
        }
        ranges.emplace_hint(it, address, end);
    }
};
using IndexOffsets = std::map<uintptr_t, std::vector<uintptr_t>>;
struct Transfer {
    const char *opcode{};
    uint64_t begin{};
    bool semantic{}, nested{};
    // The probe's argument pointers expire when the entry callback returns.
    WseTileLayout layout{};
    IndexOffsets indexed;
    uint64_t width{};
    std::vector<Coverage> coverage;

    Coverage &group(uintptr_t base, bool write) {
        for (auto &g : coverage) {
            if (g.window_base == base && g.write == write) return g;
        }
        return coverage.emplace_back(Coverage{base, write, {}});
    }
};
struct Lane {
    uintptr_t owner, core, pe;
    uintptr_t task{}, block{};
    bool in_kernel{};
    uint64_t copy_begin{}, move{};
    wse::DmaTransfer copy{};
    Transfer tile{};
    WordAccess pending{};
    // Devices register all fixed windows before launching any PE kernel.
    std::vector<Window> windows{};
    std::string records{};
    uint64_t pe_records{}, tile_records{}, sync_records{}, runtime_records{};
};
struct Session {
    void *mutex;
    file_t output;
    process_id_t pid;
    std::vector<Window> windows;
    std::string raw_path, capture_id, detail_name;
    bool memory, remote_only, sync;
    TileDetail detail;
    uint32_t home_domain{};
    uint64_t local_copy_records{}, dispatch_records{};
    uint64_t host_records{0}, pe_records{0}, tile_records{0}, sync_records{0}, dma_records{0}, runtime_records{0};
};
Session *session;
reg_id_t tls_register;
uint tls_offset;

struct TraceTls {
    Lane *lane;
    WordAccess *pending;
    Lane *dynamic_tile;
    Lane *observed;
    uintptr_t start, last_chunk;
    uintptr_t payload_offset, payload_chunks;
};
constexpr uint TLS_SLOTS = sizeof(TraceTls) / sizeof(void *);
constexpr uint CHUNK_SHIFT = 6;
constexpr uintptr_t CHUNK_BYTES = uintptr_t{1} << CHUNK_SHIFT;

[[noreturn]] void fail(const char *message, app_pc pc = nullptr) {
    dr_fprintf(STDERR, "WSE memory capture failed: %s (pc=" PFX ")\n", message, pc);
    if (pc) {
        auto *module = dr_lookup_module(pc);
        if (module) {
            dr_fprintf(STDERR, "  %s + " PFX "\n", module->full_path, pc - module->start);
            dr_free_module_data(module);
        }
        disassemble(dr_get_current_drcontext(), pc, STDERR);
    }
    dr_abort_with_code(1);
    __builtin_unreachable();
}
template <class... Args>
void emit(const char *format, Args... args) {
    if (dr_fprintf(session->output, format, args...) < 0) fail("cannot write capture record");
}
class Lock {
public:
    Lock() { dr_mutex_lock(session->mutex); }
    ~Lock() { dr_mutex_unlock(session->mutex); }
};
void flush_records(Lane &who) {
    if (who.records.empty()) return;
    Lock lock;
    size_t offset = 0;
    while (offset < who.records.size()) {
        const auto n = dr_write_file(session->output, who.records.data() + offset, who.records.size() - offset);
        if (n <= 0) fail("cannot write PE capture records");
        offset += static_cast<size_t>(n);
    }
    who.records.clear();
}
template <class... Args>
void emit(Lane &who, const char *format, Args... args) {
    char part[512];
    const int n = dr_snprintf(part, sizeof(part), format, args...);
    if (n < 0 || static_cast<size_t>(n) >= sizeof(part)) fail("cannot format PE capture record");
    who.records.append(part, static_cast<size_t>(n));
    // Only release complete JSON lines; other PEs can flush between writes.
    if (who.records.size() >= 64 * 1024 && who.records.back() == '\n') flush_records(who);
}
TraceTls &tls() {
    auto *base = static_cast<char *>(dr_get_dr_segment_base(tls_register));
    return *reinterpret_cast<TraceTls *>(base + tls_offset);
}
uintptr_t arg(void *wrap, int n) { return reinterpret_cast<uintptr_t>(drwrap_get_arg(wrap, n)); }
uint64_t now() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("CLOCK_MONOTONIC unavailable");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
// SINGLE_THREAD kernels run on the Core executor. UINT32_MAX is not a physical PE.
constexpr uintptr_t CORE_EXECUTOR_PE = UINT32_MAX;
bool physical_pe(uintptr_t pe) { return pe < wse::PE_PER_CORE; }
bool valid_issuer_pe(uintptr_t pe) { return physical_pe(pe) || pe == CORE_EXECUTOR_PE; }
const char *pe_id_json(uintptr_t pe, char (&buf)[16]) {
    if (pe == CORE_EXECUTOR_PE) return "null";
    dr_snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(pe));
    return buf;
}
void open_capture(void *wrap, void **) {
    Lock lock;
    const auto pid = dr_get_process_id();
    if (session->output != INVALID_FILE) fail("expected one Worker memory context per chip process");
    // A local L3 forks its chip workers before they map their windows.
    const auto path = pid == session->pid ? session->raw_path : session->raw_path + "." + std::to_string(pid);
    session->output = dr_open_file(path.c_str(), DR_FILE_WRITE_REQUIRE_NEW | DR_FILE_CLOSE_ON_FORK);
    if (session->output == INVALID_FILE) fail("cannot exclusively create raw output");
    session->pid = pid;
    session->home_domain = static_cast<uint32_t>(arg(wrap, 1));
    emit(
        "{\"kind\":\"capture\",\"version\":2,\"pid\":%d,\"device_id\":%d,\"gm_domain_id\":%d,"
        "\"backing_device\":%llu,\"backing_inode\":%llu,\"capture_id\":\"%s\",\"sync_capture\":%s,",
        pid, static_cast<int>(arg(wrap, 0)), static_cast<int>(arg(wrap, 1)), arg(wrap, 2), arg(wrap, 3),
        session->capture_id.c_str(), session->sync ? "true" : "false"
    );
    if (session->memory)
        emit(
            "\"memory_capture\":true,\"mode\":\"%s\",\"tile_detail\":\"%s\"}\n",
            session->remote_only ? "remote" : "all", session->detail_name.c_str()
        );
    else emit("\"memory_capture\":false,\"mode\":null,\"tile_detail\":null}\n");
}
void register_window(const Window &w) {
    if (session->output == INVALID_FILE || session->pid != dr_get_process_id()) fail("window outside capture");
    if (w.bytes > std::numeric_limits<uintptr_t>::max() - w.base) fail("memory window address overflow");
    if (w.app_bytes > w.bytes || w.dma_bytes > w.bytes - w.app_bytes) fail("invalid application window prefix");
    auto &windows = session->windows;
    const auto next = std::lower_bound(windows.begin(), windows.end(), w.base, [](const Window &a, uintptr_t base) {
        return a.base < base;
    });
    windows.insert(next, w);
    emit(
        "{\"kind\":\"window\",\"owner\":%llu,\"base\":%llu,\"bytes\":%llu,\"core_id\":%d", w.owner, w.base,
        w.core >= 0 ? w.app_bytes : w.bytes, w.core
    );
}
void window(void *wrap, void **) {
    Lock lock;
    const auto core = static_cast<int32_t>(arg(wrap, 1));
    const auto bytes = arg(wrap, 3);
    Window w{arg(wrap, 0), arg(wrap, 2), bytes, core, arg(wrap, 4), arg(wrap, 5)};
    register_window(w);
    if (w.core >= 0 && w.bytes > w.app_bytes && session->memory && session->detail != TileDetail::TILE_ONLY)
        emit(",\"runtime_bytes\":%llu", w.bytes - w.app_bytes);
    if (w.core == -2) emit(",\"app_bytes\":%llu", w.app_bytes);
    emit("}\n");
}
void peer_window(void *wrap, void **) {
    Lock lock;
    const auto core = static_cast<int32_t>(arg(wrap, 2));
    const auto bytes = arg(wrap, 4);
    Window window{arg(wrap, 0), arg(wrap, 3), bytes, core, bytes, 0, false, true};
    register_window(window);
    emit(",\"source_device_id\":%u", static_cast<uint32_t>(arg(wrap, 1)));
    if (core == -2) emit(",\"app_bytes\":%llu", bytes);
    emit("}\n");
}
void gm_window(void *wrap, void **) {
    Lock lock;
    const auto domain = static_cast<uint32_t>(arg(wrap, 1));
    const auto bytes = arg(wrap, 3);
    register_window({arg(wrap, 0), arg(wrap, 2), bytes, -1, bytes, 0, domain != session->home_domain});
    emit(",\"gm_domain_id\":%u,\"backing_offset\":%llu}\n", domain, arg(wrap, 4));
}
void gm_grant(void *wrap, void **) {
    Lock lock;
    const auto domain = static_cast<uint32_t>(arg(wrap, 1));
    const auto bytes = arg(wrap, 3), token = arg(wrap, 5);
    if (!token) fail("GM grant requires a mapping identity");
    register_window({arg(wrap, 0), arg(wrap, 2), bytes, -1, bytes, 0, domain != session->home_domain, false, token});
    emit(
        ",\"gm_domain_id\":%u,\"backing_offset\":%llu,\"mapping_id\":%llu,"
        "\"source_byte_origin\":%llu,\"source_capacity\":%llu,\"read_only\":1,\"monotonic_ns\":%llu}\n",
        domain, arg(wrap, 4), token, arg(wrap, 6), arg(wrap, 7), now()
    );
}
void gm_unmap(void *wrap, void **) {
    Lock lock;
    auto &windows = session->windows;
    const auto owner = arg(wrap, 0), token = arg(wrap, 1);
    const auto found = std::find_if(windows.begin(), windows.end(), [owner, token](const Window &window) {
        return window.owner == owner && window.mapping_id == token;
    });
    if (found == windows.end()) fail("unmap of an unknown GM grant");
    windows.erase(found);
    emit("{\"kind\":\"window_unmap\",\"owner\":%llu,\"mapping_id\":%llu,\"monotonic_ns\":%llu}\n", owner, token, now());
}
void close_window(void *wrap, void **) {
    Lock lock;
    const auto owner = arg(wrap, 0);
    auto &ws = session->windows;
    ws.erase(
        std::remove_if(
            ws.begin(), ws.end(),
            [owner](Window w) {
                return w.owner == owner;
            }
        ),
        ws.end()
    );
    emit("{\"kind\":\"close\",\"owner\":%llu}\n", owner);
}
bool intersects(const Window &w, uintptr_t addr, uintptr_t bytes) {
    return bytes && w.bytes && (addr >= w.base ? addr - w.base < w.bytes : w.base - addr < bytes);
}
void deploy(void *wrap, void **) {
    if (session->remote_only || session->detail == TileDetail::TILE_ONLY) return;
    Lock lock;
    const auto owner = arg(wrap, 0), address = arg(wrap, 1), bytes = arg(wrap, 2);
    for (const auto &w : session->windows) {
        if (w.owner != owner || w.core < 0 || address < w.base + w.app_bytes || address - w.base >= w.bytes || !bytes ||
            bytes > w.bytes - (address - w.base))
            continue;
        ++session->runtime_records;
        emit(
            "{\"kind\":\"runtime\",\"actor\":\"host\",\"owner\":%llu,\"op\":\"write\",\"addr\":%llu,"
            "\"bytes\":%llu,\"monotonic_ns\":%llu,\"section\":\"%s\"}\n",
            owner, address, bytes, now(), reinterpret_cast<const char *>(arg(wrap, 3))
        );
        return;
    }
    fail("Host deployment outside Runtime Reserve");
}
void copy(void *wrap, void **) {
    if (session->remote_only) return;
    Lock lock;
    auto address = arg(wrap, 1), bytes = arg(wrap, 2);
    for (const auto &w : session->windows) {
        if (intersects(w, address, bytes)) {
            if (w.core == -2) fail("Host copy intersects chip synchronization SRAM");
            ++session->host_records;
            emit(
                "{\"kind\":\"host\",\"owner\":%llu,\"op\":\"%s\",\"addr\":%llu,\"bytes\":%llu,\"monotonic_ns\":%llu}\n",
                w.owner, static_cast<bool>(static_cast<uint8_t>(arg(wrap, 0))) ? "write" : "read", address, bytes, now()
            );
            return;
        }
    }
    fail("copy outside registered Worker windows");
}
void scope_event(const Lane &who, const char *name) {
    Lock lock;
    constexpr auto format =
        "{\"kind\":\"%s\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%s,\"task_id\":%llu,\"block_idx\":%llu,"
        "\"monotonic_ns\":%llu}\n";
    const auto stamp = now();
    char pe[16];
    emit(format, name, who.owner, who.core, pe_id_json(who.pe, pe), who.task, who.block, stamp);
}
// Each PE worker or Core executor owns its window snapshot for the entire run,
// including argument preparation and retirement outside any application kernel.
void start_lane(void *wrap, void **data, uintptr_t core, uintptr_t pe) {
    if (tls().lane) fail("nested kernel execution");
    if (!valid_issuer_pe(pe)) fail("invalid kernel issuer PE");
    auto *state = new (dr_thread_alloc(drwrap_get_drcontext(wrap), sizeof(Lane))) Lane{0, core, pe};
    {
        Lock lock;
        if (session->windows.empty()) fail("kernel execution without Worker windows");
        state->owner = session->windows.front().owner;
        if (session->memory) state->windows = session->windows;
        else
            std::copy_if(
                session->windows.begin(), session->windows.end(), std::back_inserter(state->windows),
                [](const Window &w) {
                    return w.core == -2;
                }
            );
    }
    // Cover every possible start of a fixed transfer that touches any registered window.
    // Holes, reserved SRAM and the two edges still go through the exact window checks.
    uintptr_t first = UINTPTR_MAX, end = 0;
    for (const auto &w : state->windows) {
        first = std::min(first, w.base);
        end = std::max(end, w.base + w.bytes);
    }
    auto &local = tls();
    local.start = first - std::min(first, CHUNK_BYTES - 1);
    local.last_chunk = end > local.start ? (end - 1 - local.start) >> CHUNK_SHIFT : 0;
    local.lane = state;
    local.observed = state;
    local.payload_chunks = 0;
    *data = state;
}
void begin_execution(void *wrap, void **data) {
    const auto worker = static_cast<uint32_t>(arg(wrap, 1));
    start_lane(wrap, data, worker / wse::PE_PER_CORE, worker % wse::PE_PER_CORE);
}
void begin_core_execution(void *wrap, void **data) {
    start_lane(wrap, data, static_cast<uint32_t>(arg(wrap, 1)), CORE_EXECUTOR_PE);
}
void enter(void *wrap, void **data) {
    auto *state = tls().lane;
    const auto pe = uint32_t(arg(wrap, 2));
    if (!state || state->in_kernel || state->owner != arg(wrap, 0) || state->core != uint32_t(arg(wrap, 1)) ||
        state->pe != pe || !valid_issuer_pe(pe))
        fail("inconsistent kernel invocation");
    if (session->memory) {
        auto *module = dr_lookup_module(reinterpret_cast<app_pc>(arg(wrap, 5)));
        if (!module || !dr_get_proc_address(module->handle, "wse_pto_transfer_probe"))
            fail("kernel ELF lacks WSE Tile capture support: compile it using the capture launcher");
        dr_free_module_data(module);
    }
    state->task = uint32_t(arg(wrap, 3));
    state->block = uint32_t(arg(wrap, 4));
    state->in_kernel = true;
    scope_event(*state, "pe_begin");
    *data = state;
}
void leave(void *wrap, void *data) {
    auto *state = tls().lane;
    if (!wrap || !state || state != data) fail("exceptional or unmatched PE return");
    if (tls().pending) fail("unfinished synchronization instruction at kernel exit");
    if (state->tile.opcode) fail("kernel returned with an unfinished Tile transfer");
    flush_records(*state);
    scope_event(*state, "pe_end");
    state->in_kernel = false;
}
void end_execution(void *wrap, void *data) {
    auto *state = tls().lane;
    if (!wrap || !state || state != data || state->in_kernel || state->copy_begin || tls().pending)
        fail("incomplete PE execution");
    flush_records(*state);
    {
        Lock lock;
        session->pe_records += state->pe_records;
        session->tile_records += state->tile_records;
        session->sync_records += state->sync_records;
        session->runtime_records += state->runtime_records;
    }
    tls().observed = nullptr;
    tls().lane = nullptr;
    state->~Lane();
    dr_thread_free(drwrap_get_drcontext(wrap), state, sizeof(Lane));
}
bool selected(const Window &w, const Lane &who) {
    return w.core != -2 && (!session->remote_only || w.peer_gm || w.peer_device ||
                            (w.core >= 0 && static_cast<uintptr_t>(w.core) != who.core));
}
void emit_ranges(Lane &who, const std::map<uintptr_t, uintptr_t> &ranges) {
    bool first = true;
    emit(who, "[");
    for (const auto &[begin, end] : ranges) {
        emit(who, "%s{\"addr\":%llu,\"bytes\":%llu}", first ? "" : ",", begin, end - begin);
        first = false;
    }
    emit(who, "]");
}
// Sync words and diagnostic operands stream independently of the enclosing
// call. Only its first nested observation needs to open the decoder scope.
void mark_transfer(Lane &who) {
    auto &tile = who.tile;
    if (tile.opcode && !tile.nested) {
        emit(who, ",\"pto_start_ns\":%llu", tile.begin);
        tile.nested = true;
    }
}
void emit_arguments(Lane &who) {
    const auto &tile = who.tile;
    const auto &layout = tile.layout;
    if (layout.rows) {
        emit(
            who,
            ",\"layout\":{\"addr\":%llu,\"rows\":%llu,\"columns\":%llu,\"element_bits\":%llu,"
            "\"row_stride\":%llu,\"column_stride\":%llu,\"row_major\":%s}",
            layout.address, layout.rows, layout.columns, layout.element_bits, layout.row_stride, layout.column_stride,
            layout.row_major ? "true" : "false"
        );
    } else {
        emit(who, ",\"indexed\":[");
        bool first = true;
        for (const auto &[base, offsets] : tile.indexed) {
            emit(who, "%s{\"addr\":%llu,\"element_bytes\":%llu,\"offsets\":[", first ? "" : ",", base, tile.width);
            for (size_t i = 0; i < offsets.size(); ++i)
                emit(who, "%s%llu", i ? "," : "", offsets[i]);
            emit(who, "]}");
            first = false;
        }
        emit(who, "]");
    }
}
const Window *find_window(const Lane &who, uintptr_t address, uintptr_t bytes) {
    const auto &windows = who.windows;
    const auto it = std::partition_point(windows.begin(), windows.end(), [address](const Window &w) {
        return w.base + w.bytes <= address;
    });
    return it != windows.end() && intersects(*it, address, bytes) ? &*it : nullptr;
}
// Exclude only full chunks inside a known application window. A transfer
// starting in the last 63 bytes can extend into Runtime Reserve or leave GM.
void skip_payload(const Window &w) {
    auto &local = tls();
    const auto bytes = w.core >= 0 ? w.app_bytes : w.bytes;
    local.payload_offset = w.base - local.start;
    local.payload_chunks = bytes < CHUNK_BYTES ? 0 : (bytes - (CHUNK_BYTES - 1)) >> CHUNK_SHIFT;
}
bool in_payload(const Window &w, const Lane &who, uintptr_t address, uintptr_t bytes) {
    if (who.owner != w.owner) fail("PE accessed another Worker's window");
    const auto limit = w.core >= 0 ? w.app_bytes : w.bytes;
    return w.core != -2 && address >= w.base && address + bytes <= w.base + limit;
}
// Only the bounding interval is needed for window selection. The decoder
// computes the actual footprint, including gaps and overlapping rows.
bool collect_layout(Lane &who, const WseTileLayout &layout) {
    const auto &[base, rows, cols, bits, rs, cs, row_major] = layout;
    if (!rows || !cols || !bits) fail("empty Tile layout");
    const auto lanes = row_major ? cols : rows;
    const auto lines = row_major ? rows : cols;
    const auto line_stride = row_major ? rs : cs;
    uintptr_t extent, tail;
    if (row_major && bits != 4) {
        if (__builtin_mul_overflow(lanes - 1, cs, &tail) || __builtin_add_overflow(tail, bits / 8, &tail))
            fail("invalid Tile column stride");
    } else {
        if (__builtin_mul_overflow(lanes, bits, &tail)) fail("invalid Tile line");
        tail = tail / 8 + (tail % 8 != 0);
    }
    if (__builtin_mul_overflow(lines - 1, line_stride, &extent) || __builtin_add_overflow(extent, tail, &extent) ||
        extent > UINTPTR_MAX - base)
        fail("invalid Tile layout");
    const auto *w = find_window(who, base, extent);
    if (!w) return true;
    if (!in_payload(*w, who, base, extent)) return false;
    skip_payload(*w);
    if (selected(*w, who)) who.tile.layout = layout;
    return true;
}
// Use one source per call. Transfers touching a control region or crossing
// a window need the original per-operand checks, including sync validation.
bool collect_spans(Lane &who, const WseTileSpan *spans, uint64_t count) {
    if (count == UINT64_MAX) return false;
    if (!count) return true;
    if (!spans) fail("missing Tile indices");
    IndexOffsets indexed;
    const Window *payload = nullptr;
    for (uint64_t i = 0; i < count; ++i) {
        const auto [address, bytes] = spans[i];
        if (!bytes || bytes != spans->bytes || bytes > UINTPTR_MAX - address) fail("invalid Tile index");
        const auto *w = find_window(who, address, bytes);
        if (!w) continue;
        if (!in_payload(*w, who, address, bytes)) return false;
        payload = w;
        if (selected(*w, who)) indexed[w->base].push_back(address - w->base);
    }
    if (payload) skip_payload(*payload);
    who.tile.indexed.swap(indexed);
    who.tile.width = spans->bytes;
    return true;
}
void tile_begin(void *wrap, void **) {
    auto *who = tls().lane;
    if (!who) return;
    auto &tile = who->tile;
    if (tile.opcode) fail("nested PTO memory operations");
    const auto *opcode = reinterpret_cast<const char *>(arg(wrap, 0));
    static constexpr std::string_view transfers[] = {"TLOAD",        "TSTORE",       "MGATHER",      "MGATHER_MASK",
                                                     "MGATHER_ADD",  "MGATHER_AND",  "MGATHER_CAS",  "MGATHER_DEC",
                                                     "MGATHER_EXCH", "MGATHER_INC",  "MGATHER_MAX",  "MGATHER_MIN",
                                                     "MGATHER_OR",   "MGATHER_XOR",  "MSCATTER",     "MSCATTER_MASK",
                                                     "MSCATTER_ADD", "MSCATTER_AND", "MSCATTER_DEC", "MSCATTER_INC",
                                                     "MSCATTER_MAX", "MSCATTER_MIN", "MSCATTER_OR",  "MSCATTER_POPC",
                                                     "MSCATTER_XOR"};
    if (std::find(std::begin(transfers), std::end(transfers), opcode) == std::end(transfers))
        fail("unknown PTO memory operation");
    tile.opcode = opcode;
    tile.begin = now();
    const auto *layout = reinterpret_cast<const WseTileLayout *>(arg(wrap, 3));
    const auto *spans = reinterpret_cast<const WseTileSpan *>(arg(wrap, 1));
    tile.semantic = session->detail != TileDetail::OPERANDS &&
                    (layout ? collect_layout(*who, *layout) : collect_spans(*who, spans, arg(wrap, 2)));
    if (!tile.semantic && session->detail == TileDetail::TILE_ONLY) tls().dynamic_tile = who;
}
void emit_groups(Lane &who) {
    emit(who, ",\"groups\":[");
    bool first = true;
    for (const auto &g : who.tile.coverage) {
        uint64_t unique = 0;
        for (const auto &[lo, hi] : g.ranges)
            unique += hi - lo;
        emit(
            who, "%s{\"op\":\"%s\",\"addr\":%llu,\"bytes\":%llu,\"ranges\":", first ? "" : ",",
            g.write ? "write" : "read", g.ranges.begin()->first, unique
        );
        emit_ranges(who, g.ranges);
        emit(who, ",\"footprint_source\":\"observed\"");
        if (session->detail == TileDetail::TILE_ONLY) emit(who, ",\"measured_bytes\":null,\"operand_count\":null}");
        else emit(who, ",\"measured_bytes\":%llu,\"operand_count\":%llu}", g.measured, g.operands);
        first = false;
    }
    emit(who, "]");
}
void tile_end(void *, void **) {
    auto *who = tls().lane;
    if (!who) return;
    auto &tile = who->tile;
    if (!tile.opcode) fail("unmatched PTO end");
    tls().dynamic_tile = nullptr;
    tls().payload_chunks = 0;
    const bool arguments = tile.layout.rows || !tile.indexed.empty();
    if (arguments || !tile.coverage.empty() || !session->remote_only || session->sync) {
        ++who->tile_records;
        char pe[16];
        emit(
            *who,
            "{\"kind\":\"pto\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%s,"
            "\"monotonic_ns\":%llu,\"end_ns\":%llu,\"op\":\"%s\"",
            who->owner, who->core, pe_id_json(who->pe, pe), tile.begin, now(), tile.opcode
        );
        if (arguments) emit_arguments(*who);
        else emit_groups(*who);
        emit(*who, "}\n");
    }
    tile = {};
}

void begin_copy(void *wrap, void **data) {
    auto *who = tls().lane;
    if (!who || who->in_kernel || who->copy_begin ||
        !dr_safe_read(reinterpret_cast<void *>(arg(wrap, 1)), sizeof(who->copy), &who->copy, nullptr))
        fail("invalid WSE local copy");
    who->task = uint32_t(arg(wrap, 0));
    who->block = uint32_t(arg(wrap, 2));
    who->move = uint32_t(arg(wrap, 3));
    who->copy_begin = now();
    *data = who;
}

void finish_copy(void *wrap, void *data) {
    const auto end = now();
    auto *who = tls().lane;
    if (!wrap || !who || who != data || !who->copy_begin) fail("incomplete WSE local copy");
    const auto &t = who->copy;
    Lock lock;
    ++session->local_copy_records;
    emit(
        "{\"kind\":\"local_copy\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%llu,\"task_id\":%llu,\"block_idx\":"
        "%llu,\"move\":%llu,"
        "\"dst\":%llu,\"src\":%llu,\"rows\":%llu,\"row_bytes\":%llu,\"src_stride_bytes\":%llu,\"dst_stride_bytes\":%"
        "llu,"
        "\"monotonic_ns\":%llu,\"end_ns\":%llu}\n",
        who->owner, who->core, who->pe, who->task, who->block, who->move, t.dst, t.src, t.rows, t.row_bytes,
        t.src_stride_bytes, t.dst_stride_bytes, who->copy_begin, end
    );
    who->copy_begin = 0;
}

void dispatch_complete(void *wrap, void **) {
    Lock lock;
    ++session->dispatch_records;
    emit(
        "{\"kind\":\"dispatch\",\"pe_start_ns\":%llu,\"completed\":%llu,\"kernels\":%llu,\"copies\":%llu,"
        "\"aliases\":%llu,\"pushes\":%llu,\"requests\":%llu,\"bytes\":%llu,\"communication_tasks\":%llu,\"arrivals\":%"
        "llu,\"end_ns\":%"
        "llu}\n",
        arg(wrap, 0), arg(wrap, 1), arg(wrap, 2), arg(wrap, 3), arg(wrap, 4), arg(wrap, 5), arg(wrap, 6), arg(wrap, 7),
        arg(wrap, 8), arg(wrap, 9), now()
    );
}

void dma_complete(void *wrap, void **) {
    Lock lock;
    if (session->windows.empty() || tls().lane) fail("DMA completion outside an engine thread with live SRAM");
    if (!physical_pe(arg(wrap, 1))) fail("DMA completion requires a physical PE issuer");
    ++session->dma_records;
    emit(
        "{\"kind\":\"dma\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%llu,\"request_id\":%llu,"
        "\"dst\":%llu,\"src\":%llu,\"rows\":%llu,\"row_bytes\":%llu,\"src_stride_bytes\":%llu,"
        "\"dst_stride_bytes\":%llu,\"monotonic_ns\":%llu}\n",
        session->windows.front().owner, arg(wrap, 0), arg(wrap, 1), arg(wrap, 2), arg(wrap, 3), arg(wrap, 4),
        arg(wrap, 5), arg(wrap, 6), arg(wrap, 7), arg(wrap, 8), arg(wrap, 9)
    );
}

// No Tile instruction can replace a pending sync word. Only suspend a PE
// after proving that its operands and descriptors are outside WSE storage.
void tile_body(void *wrap, void **) {
    auto &local = tls();
    auto *who = local.lane;
    if (!who || !who->in_kernel) return;
    const auto first = arg(wrap, 0), last = arg(wrap, 1);
    if (last == 0) {
        local.observed = who;
    } else if ((!who->tile.opcode || who->tile.semantic) && last > first && !find_window(*who, first, last - first)) {
        local.observed = nullptr;
    }
}

void register_kernel(void *wrap, void **) {
    auto *module = dr_lookup_module(reinterpret_cast<app_pc>(arg(wrap, 0)));
    if (!module) fail("registered PE kernel has no loaded module");
    if (session->memory && dr_get_proc_address(module->handle, "wse_pto_transfer_probe")) {
        auto *begin = reinterpret_cast<app_pc>(dr_get_proc_address(module->handle, "wse_pto_begin"));
        auto *end = reinterpret_cast<app_pc>(dr_get_proc_address(module->handle, "wse_pto_end"));
        if (!begin || !end || !drwrap_wrap(begin, tile_begin, nullptr) || !drwrap_wrap(end, tile_end, nullptr))
            fail("cannot attach WSE Tile probes");
        auto *body = reinterpret_cast<app_pc>(dr_get_proc_address(module->handle, "wse_pto_body"));
        if (body && !drwrap_wrap(body, tile_body, nullptr)) fail("cannot attach WSE Tile body probe");
    }
    dr_free_module_data(module);
}

void module_load(void *, const module_data_t *module, bool) {
    const char *soname = dr_module_preferred_name(module);
    if (!soname || (std::strcmp(soname, "libhost_runtime.so") && std::strcmp(soname, "libaicore_kernel.so"))) return;
    const bool has_host = dr_get_proc_address(module->handle, "get_fixed_memory_window_ctx") != nullptr;
    const bool has_executor = dr_get_proc_address(module->handle, "wse_execute_pe") != nullptr ||
                              dr_get_proc_address(module->handle, "wse_execute_core") != nullptr;
    struct Probe {
        const char *symbol;
        void (*pre)(void *, void **);
        void (*post)(void *, void *);
    };
    for (auto probe :
         {Probe{"wse_memory_open", open_capture, nullptr}, Probe{"wse_memory_window", window, nullptr},
          Probe{"wse_memory_gm_window", gm_window, nullptr}, Probe{"wse_memory_peer_window", peer_window, nullptr},
          Probe{"wse_memory_gm_grant", gm_grant, nullptr}, Probe{"wse_memory_gm_unmap", gm_unmap, nullptr},
          Probe{"wse_memory_close", close_window, nullptr}, Probe{"wse_memory_copy", copy, nullptr},
          Probe{"wse_memory_dma", dma_complete, nullptr}, Probe{"wse_memory_register_kernel", register_kernel, nullptr},
          Probe{"wse_memory_deploy", deploy, nullptr}, Probe{"wse_execute_pe", begin_execution, end_execution},
          Probe{"wse_execute_core", begin_core_execution, end_execution}, Probe{"wse_invoke_pe_kernel", enter, leave},
          Probe{"wse_copy_local_rows", begin_copy, finish_copy},
          Probe{"wse_memory_dispatch", dispatch_complete, nullptr}}) {
        if (!session->memory && (probe.pre == copy || probe.pre == begin_copy || probe.pre == deploy ||
                                 probe.pre == dma_complete || probe.pre == register_kernel))
            continue;
        auto *pc = reinterpret_cast<app_pc>(dr_get_proc_address(module->handle, probe.symbol));
        const bool executor_probe = probe.pre == enter || probe.pre == begin_copy || probe.pre == begin_execution ||
                                    probe.pre == begin_core_execution;
        const bool required = executor_probe ? has_executor : has_host;
        if (!pc && required) fail(probe.symbol);
        if (pc && !drwrap_wrap(pc, probe.pre, probe.post)) fail("cannot attach WSE trace boundary", pc);
    }
}
void record(
    Lane &who, uintptr_t address, uint bytes, bool write, app_pc pc, bool supported, bool scalar,
    WordAccess *word = nullptr
) {
    const auto *target = find_window(who, address, bytes);
    if (!target) return;
    const auto &w = *target;
    if (address < w.base || bytes > w.bytes - (address - w.base)) fail("operand crosses a memory window", pc);
    if (who.owner != w.owner) fail("PE accessed another Worker's window", pc);
    const bool sync = w.core == -2;
    const bool runtime = w.core >= 0 && address - w.base >= w.app_bytes;
    // Calendar sync, local copies and DMA have dedicated probes outside the kernel.
    if (!who.in_kernel && !runtime) return;
    if (w.core >= 0 && !runtime && bytes > w.app_bytes - (address - w.base))
        fail("operand crosses into Runtime Reserve", pc);
    if (runtime && session->detail == TileDetail::TILE_ONLY) return;
    if (sync && (address - w.base > w.app_bytes || bytes > w.app_bytes - (address - w.base))) {
        // A kernel calling the DMA port also executes the platform's slot bookkeeping
        // on its own thread. Direct kernel accesses to private words remain invalid.
        if (address - w.base < w.bytes - w.dma_bytes) fail("kernel accessed private calendar synchronization SRAM", pc);
        auto *module = dr_lookup_module(pc);
        const bool platform = module && dr_get_proc_address(module->handle, "wse_memory_dma");
        if (module) dr_free_module_data(module);
        if (platform) return;
        fail("kernel accessed private synchronization SRAM", pc);
    }
    if (sync && !session->sync) return;
    if (!sync && session->detail == TileDetail::TILE_ONLY && !who.tile.opcode) return;
    if (!sync && !selected(w, who)) return;
    // Indexed calls can touch several windows, and complex operands still
    // reach this callback. Never count their semantic payload a second time.
    if (who.tile.opcode && who.tile.semantic && !runtime && !sync) return;
    if (sync || (word && word->op != WordOp::LOAD && word->op != WordOp::STORE)) {
        if (!word || word->op == WordOp::NONE) fail("unsupported synchronization word instruction", pc);
        if (sync && ((bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8) || address % bytes))
            fail("synchronization SRAM needs aligned scalar words", pc);
        if (tls().pending) fail("overlapping instrumented memory instructions", pc);
        who.pending = *word;
        who.pending.sync = sync;
        who.pending.address = address;
        who.pending.width = bytes;
        who.pending.pc = pc;
        who.pending.begin = now();
        tls().pending = &who.pending;
        return;
    }
    if (!supported) fail("unsupported machine operand intersects traced memory", pc);
    // A kernel can read descriptors stored in the reserve inside a PTO call.
    // Keep these accesses out of the transfer's application footprint.
    if (runtime) {
        ++who.runtime_records;
        char pe[16];
        emit(
            who,
            "{\"kind\":\"runtime\",\"actor\":\"pe\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%s,"
            "\"op\":\"%s\",\"addr\":%llu,\"bytes\":%u,\"pc\":%llu,\"monotonic_ns\":%llu}\n",
            who.owner, who.core, pe_id_json(who.pe, pe), write ? "write" : "read", address, bytes,
            reinterpret_cast<uintptr_t>(pc), now()
        );
        return;
    }
    auto &tile = who.tile;
    if (tile.opcode) {
        auto &g = tile.group(w.base, write);
        g.include(address, bytes);
        g.measured += bytes;
        ++g.operands;
        if (session->detail != TileDetail::OPERANDS) return;
    }
    ++who.pe_records;
    char pe[16];
    emit(
        who,
        "{\"kind\":\"pe\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%s,"
        "\"op\":\"%s\",\"addr\":%llu,\"bytes\":%u,\"pc\":%llu,\"monotonic_ns\":%llu,"
        "\"instruction\":\"%s\"",
        who.owner, who.core, pe_id_json(who.pe, pe), write ? "write" : "read", address, bytes,
        reinterpret_cast<uintptr_t>(pc), now(), scalar ? "scalar" : "operand"
    );
    mark_transfer(who);
    emit(who, "}\n");
}
// These AArch64 load/store encodings access one contiguous, fixed-width memory operand.
bool fixed_transfer(int opcode) {
    constexpr int supported[] = {OP_ldr,    OP_ldrb,  OP_ldrh,  OP_ldrsb, OP_ldrsh, OP_ldrsw,  OP_ldp,
                                 OP_ldpsw,  OP_ldnp,  OP_ldur,  OP_ldurb, OP_ldurh, OP_ldursb, OP_ldursh,
                                 OP_ldursw, OP_ldar,  OP_ldarb, OP_ldarh, OP_ld1,   OP_ld2,    OP_ld3,
                                 OP_ld4,    OP_ld1r,  OP_ld2r,  OP_ld3r,  OP_ld4r,  OP_str,    OP_strb,
                                 OP_strh,   OP_stp,   OP_stnp,  OP_stur,  OP_sturb, OP_sturh,  OP_stlr,
                                 OP_stlrb,  OP_stlrh, OP_st1,   OP_st2,   OP_st3,   OP_st4};
    return std::find(std::begin(supported), std::end(supported), opcode) != std::end(supported);
}
bool scalar_transfer(instr_t *inst, bool write) {
    // Classify single-register integer and scalar FP loads/stores. Pairs, NEON
    // vector operands and other encodings remain visible as machine operands.
    const int op = instr_get_opcode(inst);
    constexpr int single[] = {OP_ldr,   OP_ldrb,   OP_ldrh,   OP_ldrsb,  OP_ldrsh, OP_ldrsw, OP_ldur,  OP_ldurb,
                              OP_ldurh, OP_ldursb, OP_ldursh, OP_ldursw, OP_ldar,  OP_ldarb, OP_ldarh, OP_str,
                              OP_strb,  OP_strh,   OP_stur,   OP_sturb,  OP_sturh, OP_stlr,  OP_stlrb, OP_stlrh};
    if (std::find(std::begin(single), std::end(single), op) == std::end(single)) return false;
    const auto operand = write ? instr_get_src(inst, 0) : instr_get_dst(inst, 0);
    if (!opnd_is_reg(operand)) return false;
    const auto reg = opnd_get_reg(operand);
    return reg_is_gpr(reg) || reg == DR_REG_WZR || reg == DR_REG_XZR || (reg >= DR_REG_S0 && reg <= DR_REG_S31) ||
           (reg >= DR_REG_D0 && reg <= DR_REG_D31) || (reg >= DR_REG_H0 && reg <= DR_REG_H31) ||
           (reg >= DR_REG_B0 && reg <= DR_REG_B31);
}
void word_complete() {
    const auto a = *tls().pending;
    tls().pending = nullptr;
    dr_mcontext_t regs{};
    regs.size = sizeof(regs);
    regs.flags = DR_MC_INTEGER;
    if (!dr_get_mcontext(dr_get_current_drcontext(), &regs)) fail("cannot read retired word operand", a.pc);
    const auto result = returns_value(a.result) ? word_value(a.result, regs, a.width) : 0;
    const bool load = a.op == WordOp::LOAD || a.op == WordOp::LOAD_EXCLUSIVE;
    const bool store = a.op == WordOp::STORE || a.op == WordOp::STORE_EXCLUSIVE;
    const bool conditional = a.op == WordOp::CAS || a.op == WordOp::STORE_EXCLUSIVE;
    if (conditional && !returns_value(a.result)) fail("conditional write discards its status or observed value", a.pc);
    const bool success = a.op == WordOp::CAS ? result == a.expected : a.op != WordOp::STORE_EXCLUSIVE || result == 0;
    auto &who = *tls().lane;
    if (!a.sync) {
        if (!store) record(who, a.address, a.width, false, a.pc, true, true);
        if (!load && success) record(who, a.address, a.width, true, a.pc, true, true);
        return;
    }
    ++who.sync_records;
    const char *order =
        a.acquire ? (a.release && success ? "acq_rel" : "acquire") : (a.release && success ? "release" : "relaxed");
    char pe[16];
    emit(
        who,
        "{\"kind\":\"sync\",\"owner\":%llu,\"issuer_core_id\":%llu,\"pe_id\":%s,"
        "\"op\":\"%s\",\"addr\":%llu,\"bytes\":%u,\"pc\":%llu,\"monotonic_ns\":%llu,\"end_ns\":%llu,"
        "\"order\":\"%s\"",
        who.owner, who.core, pe_id_json(who.pe, pe), load ? "read" : (store ? "write" : "rmw"), a.address, a.width,
        reinterpret_cast<uintptr_t>(a.pc), a.begin, now(), order
    );
    mark_transfer(who);
    if (!store && returns_value(a.result)) emit(who, ",\"observed\":%llu", result);
    if (!load && success && (store || returns_value(a.result) || a.op == WordOp::SWAP))
        emit(who, ",\"written\":%llu", store ? a.operand : rmw_result(a, result));
    if (conditional) emit(who, ",\"success\":%s", success ? "true" : "false");
    emit(who, "}\n");
}
bool sve_replicates_one_element(int opcode) {
    return opcode == OP_ld1rb || opcode == OP_ld1rh || opcode == OP_ld1rw || opcode == OP_ld1rd ||
           opcode == OP_ld1rsb || opcode == OP_ld1rsh || opcode == OP_ld1rsw;
}
// DynamoRIO enumerates active indexed SVE lanes. For scalar-base addressing
// it returns the base only; the predicate and data register shape supply the lanes.
void sve_accesses(Lane &who, instr_t *inst, dr_mcontext_t &regs, app_pc pc) {
    const int opcode = instr_get_opcode(inst);
    constexpr int lane_transfers[] = {OP_ld1b,   OP_ld1h,    OP_ld1w,    OP_ld1d,   OP_st1b,   OP_st1h,   OP_st1w,
                                      OP_st1d,   OP_ld2b,    OP_ld2h,    OP_ld2w,   OP_ld2d,   OP_st2b,   OP_st2h,
                                      OP_st2w,   OP_st2d,    OP_ld3b,    OP_ld3h,   OP_ld3w,   OP_ld3d,   OP_st3b,
                                      OP_st3h,   OP_st3w,    OP_st3d,    OP_ld4b,   OP_ld4h,   OP_ld4w,   OP_ld4d,
                                      OP_st4b,   OP_st4h,    OP_st4w,    OP_st4d,   OP_ldnt1b, OP_ldnt1h, OP_ldnt1w,
                                      OP_ldnt1d, OP_stnt1b,  OP_stnt1h,  OP_stnt1w, OP_stnt1d, OP_ld1sb,  OP_ld1sh,
                                      OP_ld1sw,  OP_ldnt1sb, OP_ldnt1sh, OP_ldnt1sw};
    if (!sve_replicates_one_element(opcode) &&
        std::find(std::begin(lane_transfers), std::end(lane_transfers), opcode) == std::end(lane_transfers))
        fail("unsupported SVE transfer geometry or fault policy", pc);
    const bool write = instr_is_scatter(inst);
    const auto mem = write ? instr_get_dst(inst, 0) : instr_get_src(inst, 0);
    const auto bytes = drutil_opnd_mem_size_in_bytes(mem, inst);
    if (!bytes) fail("unknown SVE element width", pc);
    if (opnd_is_vector_base_disp(mem)) {
        app_pc addr;
        bool store;
        for (uint i = 0; instr_compute_address_ex(inst, &regs, i, &addr, &store); ++i)
            record(who, reinterpret_cast<uintptr_t>(addr), bytes, store, pc, true, false);
        return;
    }
    reg_id_t predicate = DR_REG_NULL;
    for (int i = 0; i < instr_num_srcs(inst); ++i) {
        const auto o = instr_get_src(inst, i);
        if (opnd_is_reg(o) && opnd_is_governing(o)) predicate = opnd_get_reg(o);
    }
    const auto data = write ? instr_get_src(inst, 0) : instr_get_dst(inst, 0);
    const auto lane_bytes = opnd_size_in_bytes(opnd_get_vector_element_size(data));
    const uint fields = write ? instr_num_srcs(inst) - 1 : instr_num_dsts(inst);
    const uint vl = proc_get_vector_length_bytes();
    if (predicate < DR_REG_START_P || predicate > DR_REG_STOP_P || !lane_bytes || fields < 1 || fields > 4 ||
        vl > 8 * sizeof(regs.svep[0].u64[0]) || !opnd_is_base_disp(mem))
        fail("unsupported SVE lane geometry", pc);
    const auto mask = regs.svep[predicate - DR_REG_START_P].u64[0];
    const auto base = reinterpret_cast<uintptr_t>(opnd_compute_address(mem, &regs));
    const auto width = fields * bytes;
    for (uint i = 0; i < vl; i += lane_bytes) {
        if (!(mask & (uint64_t{1} << i))) continue;
        if (sve_replicates_one_element(opcode)) {
            record(who, base, bytes, false, pc, true, false);
            return;
        }
        record(who, base + (i / lane_bytes) * width, width, write, pc, true, false);
    }
}
void memory_instruction(app_pc pc) {
    auto *who = tls().lane;
    if (!who) return;
    auto *ctx = dr_get_current_drcontext();
    dr_mcontext_t regs{};
    regs.size = sizeof(regs);
    regs.flags = static_cast<dr_mcontext_flags_t>(DR_MC_INTEGER | DR_MC_CONTROL);
    instr_noalloc_t storage;
    instr_noalloc_init(ctx, &storage);
    auto *inst = instr_from_noalloc(&storage);
    if (!dr_get_mcontext(ctx, &regs) || !decode(ctx, pc, inst)) fail("cannot decode machine operand", pc);
    const int opcode = instr_get_opcode(inst);
    uint32_t bits;
    std::memcpy(&bits, pc, sizeof(bits));
    const auto op = atomic_operation(inst, bits);
    if (op != WordOp::NONE) {
        auto a = atomic_word(op, bits, regs);
        record(*who, a.address, a.width, false, pc, true, true, &a);
        return;
    }
    if (opcode == OP_dc_zva) {
        uint64_t dczid;
        asm volatile("mrs %0, dczid_el0" : "=r"(dczid));
        if (dczid & (1U << 4)) fail("DC ZVA prohibited by DCZID_EL0", pc);
        const uint bytes = 4U << (dczid & 15);
        const auto address = reinterpret_cast<uintptr_t>(opnd_compute_address(instr_get_dst(inst, 0), &regs));
        record(*who, address & ~(uintptr_t(bytes) - 1), bytes, true, pc, true, false);
        return;
    }
    if (instr_is_gather(inst) || instr_is_scatter(inst) || sve_replicates_one_element(opcode)) {
        regs.flags = DR_MC_ALL;
        if (!dr_get_mcontext(ctx, &regs)) fail("cannot read SVE register context", pc);
        sve_accesses(*who, inst, regs, pc);
        return;
    }
    for (int i = 0; i < instr_num_srcs(inst); ++i) {
        const auto src = instr_get_src(inst, i);
        if (opnd_is_reg(src) && opnd_is_governing(src)) fail("unsupported masked vector operand", pc);
    }
    const bool supported = fixed_transfer(opcode) && !instr_is_predicated(inst);
    uint pos;
    app_pc addr;
    bool write;
    uint index = 0;
    for (; instr_compute_address_ex_pos(inst, &regs, index, &addr, &write, &pos); ++index) {
        const auto operand = write ? instr_get_dst(inst, pos) : instr_get_src(inst, pos);
        const uint bytes = drutil_opnd_mem_size_in_bytes(operand, inst);
        if (!bytes || opnd_is_vector_base_disp(operand)) fail("unsupported operand width or addressing", pc);
        const bool scalar = scalar_transfer(inst, write);
        WordAccess a{};
        if (session->sync && scalar && bytes <= 8) {
            const auto data = write ? instr_get_src(inst, 0) : instr_get_dst(inst, 0);
            const auto reg = opnd_get_reg(data);
            if (reg_is_gpr(reg) || reg == DR_REG_XZR || reg == DR_REG_WZR) {
                a.op = write ? WordOp::STORE : WordOp::LOAD;
                a.acquire = opcode == OP_ldar || opcode == OP_ldarb || opcode == OP_ldarh;
                a.release = opcode == OP_stlr || opcode == OP_stlrb || opcode == OP_stlrh;
                if (write) a.operand = word_value(reg, regs, bytes);
                else a.result = reg;
            }
        }
        record(
            *who, reinterpret_cast<uintptr_t>(addr), bytes, write, pc, supported, scalar,
            a.op == WordOp::NONE ? nullptr : &a
        );
    }
    if (!index) fail("no effective address available for memory instruction", pc);
}

opnd_t fixed_operand(instr_t *inst) {
    if (!fixed_transfer(instr_get_opcode(inst)) || instr_is_predicated(inst)) return opnd_create_null();
    const auto mem = instr_writes_memory(inst) ? instr_get_dst(inst, 0) : instr_get_src(inst, 0);
    if (!opnd_is_base_disp(mem) || opnd_is_vector_base_disp(mem) || opnd_uses_reg(mem, dr_get_stolen_reg()))
        return opnd_create_null();
    const uint width = drutil_opnd_mem_size_in_bytes(mem, inst);
    return width && width <= CHUNK_BYTES ? mem : opnd_create_null();
}

reg_id_t scratch_register(opnd_t mem, reg_id_t reg) {
    while (reg == dr_get_stolen_reg() || (!opnd_is_null(mem) && opnd_uses_reg(mem, reg)))
        ++reg;
    return reg;
}

void guarded_call(void *ctx, instrlist_t *bb, instr_t *inst, uint offset, app_pc pc, opnd_t mem = opnd_create_null()) {
    auto *skip = INSTR_CREATE_label(ctx);
    auto *done = INSTR_CREATE_label(ctx);
    auto add = [&](instr_t *i) {
        instrlist_meta_preinsert(bb, inst, i);
    };
    const auto scratch = scratch_register(mem, DR_REG_X0);
    const auto tmp = opnd_create_reg(scratch);
    dr_save_reg(ctx, bb, inst, scratch, SPILL_SLOT_1);
    dr_insert_read_raw_tls(ctx, bb, inst, tls_register, offset, scratch);
    add(INSTR_CREATE_cbz(ctx, opnd_create_instr(skip), tmp));
    if (!opnd_is_null(mem)) {
        const auto addr = scratch_register(mem, scratch + 1);
        dr_save_reg(ctx, bb, inst, addr, SPILL_SLOT_2);
        const bool computed = drutil_insert_get_mem_addr(ctx, bb, inst, mem, addr, scratch);
        if (computed) {
            // Compare ((address - start) >> 6) <= last_chunk without changing NZCV.
            // Both chunk indices fit in 63 bits, even after unsigned underflow.
            const auto ea = opnd_create_reg(addr);
            dr_insert_read_raw_tls(ctx, bb, inst, tls_register, tls_offset + offsetof(TraceTls, start), scratch);
            add(INSTR_CREATE_sub(ctx, ea, ea, tmp));
            dr_insert_read_raw_tls(ctx, bb, inst, tls_register, tls_offset + offsetof(TraceTls, last_chunk), scratch);
            add(INSTR_CREATE_sub_shift(ctx, tmp, tmp, ea, OPND_CREATE_LSR(), OPND_CREATE_INT(CHUNK_SHIFT)));
            if (session->memory && session->detail != TileDetail::OPERANDS) {
                auto *restore = INSTR_CREATE_label(ctx);
                add(INSTR_CREATE_tbnz(ctx, opnd_create_instr(restore), tmp, OPND_CREATE_INT(63)));
                // Skip a semantic payload when ((address - base) >> 6) < payload_chunks.
                // Zero chunks leaves scalar, Runtime and sync observation unchanged.
                dr_insert_read_raw_tls(
                    ctx, bb, inst, tls_register, tls_offset + offsetof(TraceTls, payload_offset), scratch
                );
                add(INSTR_CREATE_sub(ctx, ea, ea, tmp));
                add(INSTR_CREATE_ubfm(ctx, ea, ea, OPND_CREATE_INT(CHUNK_SHIFT), OPND_CREATE_INT(63)));
                dr_insert_read_raw_tls(
                    ctx, bb, inst, tls_register, tls_offset + offsetof(TraceTls, payload_chunks), scratch
                );
                add(INSTR_CREATE_sub(ctx, tmp, ea, tmp));
                add(restore);
            }
        }
        dr_restore_reg(ctx, bb, inst, addr, SPILL_SLOT_2);
        if (computed) add(INSTR_CREATE_tbnz(ctx, opnd_create_instr(skip), tmp, OPND_CREATE_INT(63)));
    }
    dr_restore_reg(ctx, bb, inst, scratch, SPILL_SLOT_1);
    if (pc) {
        dr_insert_clean_call_ex(
            ctx, bb, inst, reinterpret_cast<void *>(memory_instruction), DR_CLEANCALL_READS_APP_CONTEXT, 1,
            OPND_CREATE_INTPTR(pc)
        );
    } else {
        dr_insert_clean_call_ex(
            ctx, bb, inst, reinterpret_cast<void *>(word_complete), DR_CLEANCALL_READS_APP_CONTEXT, 0
        );
    }
    add(XINST_CREATE_jump(ctx, opnd_create_instr(done)));
    add(skip);
    dr_restore_reg(ctx, bb, inst, scratch, SPILL_SLOT_1);
    add(done);
}
dr_emit_flags_t instrument(void *ctx, void *, instrlist_t *bb, instr_t *inst, bool, bool, void *) {
    if (!instr_is_app(inst) || instr_is_prefetch(inst) ||
        (!instr_reads_memory(inst) && !instr_writes_memory(inst) && instr_get_opcode(inst) != OP_dc_zva))
        return DR_EMIT_DEFAULT;
    // PE stacks are private host memory. An indexed SP operand can still form a device address.
    const auto mem = fixed_operand(inst);
    if (!opnd_is_null(mem) && opnd_get_base(mem) == DR_REG_SP && opnd_get_index(mem) == DR_REG_NULL)
        return DR_EMIT_DEFAULT;
    const auto observed = session->detail == TileDetail::TILE_ONLY && !session->sync ?
                              offsetof(TraceTls, dynamic_tile) :
                              offsetof(TraceTls, observed);
    guarded_call(ctx, bb, inst, tls_offset + observed, instr_get_app_pc(inst), mem);
    if (!session->sync || !scalar_transfer(inst, instr_writes_memory(inst))) {
        uint32_t bits;
        std::memcpy(&bits, instr_get_app_pc(inst), sizeof(bits));
        if (atomic_operation(inst, bits) == WordOp::NONE) return DR_EMIT_DEFAULT;
    }
    auto *after = INSTR_CREATE_label(ctx);
    instrlist_meta_postinsert(bb, inst, after);
    guarded_call(ctx, bb, after, tls_offset + offsetof(TraceTls, pending), nullptr);
    return DR_EMIT_DEFAULT;
}
dr_signal_action_t handle_signal(void *, dr_siginfo_t *info) {
    if (tls().lane && (info->sig == SIGSEGV || info->sig == SIGBUS || info->sig == SIGILL || info->sig == SIGFPE))
        fail("kernel instruction fault during capture", info->mcontext->pc);
    return DR_SIGNAL_DELIVER;
}
void finish() {
    if (session->output != INVALID_FILE && dr_get_process_id() == session->pid) {
        if (!session->windows.empty()) fail("Worker did not close its windows");
        emit(
            "{\"kind\":\"end\",\"host_records\":%llu,\"pe_records\":%llu,\"tile_records\":%llu,\"sync_records\":%llu,"
            "\"dma_records\":%llu,\"runtime_records\":%llu,\"local_copy_records\":%llu,\"dispatch_records\":%llu}"
            "\n",
            session->host_records, session->pe_records, session->tile_records, session->sync_records,
            session->dma_records, session->runtime_records, session->local_copy_records, session->dispatch_records
        );
        dr_close_file(session->output);
    }
    dr_mutex_destroy(session->mutex);
    delete session;
    dr_raw_tls_cfree(tls_offset, TLS_SLOTS);
    drwrap_exit();
    drutil_exit();
    drmgr_exit();
}
}  // namespace
DR_EXPORT void dr_client_main(client_id_t, int argc, const char *argv[]) {
    if (argc < 5) fail("expected output filename, capture mode, capture ID and Tile detail");
    const char *mode = argv[2], *id = argv[3];
    const bool remote_only = std::strcmp(mode, "remote") == 0;
    const bool memory = std::strcmp(mode, "none") != 0;
    if (memory && !remote_only && std::strcmp(mode, "all") != 0) fail("invalid memory capture mode");
    if (std::strlen(id) != 32 || std::strspn(id, "0123456789abcdef") != 32) fail("invalid memory capture ID");
    TileDetail detail;
    if (!std::strcmp(argv[4], "semantic")) detail = TileDetail::SEMANTIC;
    else if (!std::strcmp(argv[4], "operands")) detail = TileDetail::OPERANDS;
    else if (!std::strcmp(argv[4], "tile_only")) detail = TileDetail::TILE_ONLY;
    else fail("unknown WSE Tile detail");
    const bool sync = argc == 6;
    if (argc > 6 || (sync && std::strcmp(argv[5], "sync"))) fail("expected only the optional sync capture flag");
    if (!memory && !sync) fail("capture requires memory or synchronization");
    session = new Session{dr_mutex_create(), INVALID_FILE, dr_get_process_id(), {},   argv[1], id,
                          argv[4],           memory,       remote_only,         sync, detail};
    if (!drmgr_init() || !drwrap_init() || !drutil_init() ||
        !dr_raw_tls_calloc(&tls_register, &tls_offset, TLS_SLOTS, 0))
        fail("DynamoRIO initialization failed");
    if (!drmgr_register_bb_instrumentation_event(nullptr, instrument, nullptr) ||
        !drmgr_register_module_load_event(module_load) || !drmgr_register_signal_event(handle_signal) ||
        !drmgr_register_exit_event(finish))
        fail("cannot install instrumentation");
}
