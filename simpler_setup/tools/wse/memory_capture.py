# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve WSE Tile transfers and executed memory operands against the live Worker windows."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import uuid
from bisect import bisect_left, bisect_right, insort
from heapq import merge
from operator import itemgetter
from pathlib import Path

from . import PTO_MEMORY_INSTRUCTIONS, selected_tasks, traffic_bytes

RAW = "memory_access_records.jsonl"
RESOLVED = "memory_accesses.json"
SUMMARY = "memory_summary.json"
PENDING = ".wse_capture_pending"
RUN = "wse_capture_run.json"
PE_PER_CORE = 4


def capture_files(directory, pattern):
    """Find files owned by one recording without following another capture or task projection."""
    for path in directory.rglob(pattern):
        prefix = path.parent
        while prefix != directory:
            if (prefix / RUN).is_file() or (prefix / RESOLVED).is_file():
                break
            prefix = prefix.parent
        else:
            yield path


def dispatch_files(directory, name):
    return capture_files(directory, f"rank*/d*/{name}")


def local_chip_records(directory, capture_id):
    prefix = f"chip_swimlane_records.{capture_id}."
    return sorted(capture_files(directory, f"{prefix}*.json"))


def _uint(row, key):
    value = row[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {key}: {value!r}")
    return value


def _copy_move(row):
    """A single-transfer local copy has implicit Move zero on Block zero."""
    if "move" in row:
        return _uint(row, "move")
    if _uint(row, "block_idx"):
        raise ValueError("missing move for a multi-Block local copy")
    return 0


def _with_dispatch_counts(row):
    """A single-transfer dispatch has one task per Move and one arrival per push."""
    if "communication_tasks" not in row and "arrivals" not in row:
        pushes = _uint(row, "pushes")
        tasks = _uint(row, "copies") + _uint(row, "aliases") + pushes
        return {**row, "communication_tasks": tasks, "arrivals": pushes}
    if "communication_tasks" not in row or "arrivals" not in row:
        raise ValueError("incomplete managed dispatch counts")
    return row


def issuer_pe(row, key="pe_id", *, physical=False):
    """Physical PE index, or None when a Core executor issued the record."""
    value = row[key]
    if value is None:
        if physical:
            raise ValueError(f"{key} must identify a physical PE")
        return None
    if type(value) is not int or not 0 <= value < PE_PER_CORE:
        raise ValueError(f"invalid {key}: {value!r}")
    return value


def _window_id(region):
    storage = region.get("gm_domain_id", region.get("core_id"))
    if "source_device_id" in region:
        storage = region["source_device_id"], storage
    if region.get("mapping_id"):
        storage = storage, region["mapping_id"]
    return region["memory"], storage


def _window_extent(region):
    return region["bytes"] + region.get("runtime_bytes", 0)


def _layout_ranges(offset, rows, columns, row_stride, column_stride, width):
    """Return disjoint offset/length pairs. A contiguous footprint needs no range list."""
    if row_stride < column_stride:
        rows, columns, row_stride, column_stride = columns, rows, column_stride, row_stride
    if column_stride <= width:
        line = (columns - 1) * column_stride + width
        if rows == 1 or row_stride <= line:
            return []
        return [[offset + i * row_stride, line] for i in range(rows)]

    # Both axes have gaps. Lines can interleave or alias, so merge in address order.
    if rows > columns:
        rows, columns, row_stride, column_stride = columns, rows, column_stride, row_stride
    starts = range(offset, offset + rows * row_stride, row_stride)
    lines = (range(s, s + columns * column_stride, column_stride) for s in starts)
    return _merged_ranges(merge(*lines), width)


def _merged_ranges(starts, width):
    """Merge sorted, equal-width elements, including repeats and partial overlaps."""
    ranges = []
    for start in starts:
        if ranges and start <= sum(ranges[-1]):
            ranges[-1][1] = start + width - ranges[-1][0]
        else:
            ranges.append([start, width])
    return ranges


class _Windows:
    def __init__(self):
        self.owner = None
        self.closed = False
        self.bases = []
        self.regions = []
        self.cores = set()
        self.history = []
        self.mapping_events = []

    def _position(self, row):
        base = row["base"]
        at = bisect_right(self.bases, base)
        if (at and self.bases[at - 1] + _window_extent(self.regions[at - 1]) > base) or (
            at < len(self.bases) and base + _window_extent(row) > self.bases[at]
        ):
            raise ValueError("overlapping Worker memory windows")
        return at

    def add(self, row):
        owner, base, length = (_uint(row, key) for key in ("owner", "base", "bytes"))
        core = row["core_id"]
        if self.closed or self.owner not in (None, owner):
            raise ValueError("capture requires one Worker memory context")
        if type(core) is not int or core < -2 or not length:
            raise ValueError(f"invalid or duplicate window for core {core}")
        region: dict[str, str | int] = (
            {"memory": "global" if core == -1 else "sync"} if core < 0 else {"memory": "local", "core_id": core}
        )
        if "source_device_id" in row:
            region["source_device_id"] = _uint(row, "source_device_id")
        if "runtime_bytes" in row:
            if core < 0 or "source_device_id" in row:
                raise ValueError("only an owned Core window can register Runtime SRAM")
            region["runtime_bytes"] = _uint(row, "runtime_bytes")
        if core == -2:
            public = _uint(row, "app_bytes")
            if public > length:
                raise ValueError("invalid application synchronization SRAM extent")
            region["app_bytes"] = public
        if core == -1 and "gm_domain_id" in row:
            region.update(gm_domain_id=_uint(row, "gm_domain_id"), backing_offset=_uint(row, "backing_offset"))
            if row.get("mapping_id"):
                region.update(
                    mapping_id=_uint(row, "mapping_id"),
                    source_byte_origin=_uint(row, "source_byte_origin"),
                    source_capacity=_uint(row, "source_capacity"),
                    read_only=_uint(row, "read_only"),
                )
                if region["read_only"] != 1:
                    raise ValueError("GM grants must be read-only")
                if region["source_byte_origin"] + length > region["source_capacity"]:
                    raise ValueError("GM grant exceeds its physical source capacity")
                if any(previous.get("mapping_id") == region["mapping_id"] for previous in self.history):
                    raise ValueError("duplicate GM mapping identity")
        at = self._position(row)
        if any(_window_id(other) == _window_id(region) for other in self.regions):
            raise ValueError(f"duplicate Worker memory window {_window_id(region)}")
        self.owner = owner
        if "source_device_id" not in region:
            self.cores.add(core)
        self.bases.insert(at, base)
        stored = {**region, "bytes": length}
        self.regions.insert(at, stored)
        self.history.append(stored)
        if region.get("mapping_id") and "monotonic_ns" in row:
            self.mapping_events.append(dict(kind="map", **stored, monotonic_ns=_uint(row, "monotonic_ns")))

    def remove(self, row):
        self.check_live(row)
        token = _uint(row, "mapping_id")
        index = next((i for i, region in enumerate(self.regions) if region.get("mapping_id") == token), None)
        if not token or index is None:
            raise ValueError("unknown GM mapping identity")
        region = self.regions.pop(index)
        self.bases.pop(index)
        self.mapping_events.append(dict(kind="unmap", **region, monotonic_ns=_uint(row, "monotonic_ns")))

    def check_live(self, row):
        if self.closed or self.owner is None or _uint(row, "owner") != self.owner:
            raise ValueError("record outside its Worker memory context")

    def location(self, address, length, *, runtime=False):
        index = bisect_right(self.bases, address) - 1
        offset = address - self.bases[index] if index >= 0 else 0
        if index < 0 or not length or (not runtime and offset + length > self.regions[index]["bytes"]):
            raise ValueError(f"access at {address:#x} ({length} bytes) exceeds its memory window")
        region = self.regions[index]
        if runtime and (offset < region["bytes"] or offset + length > _window_extent(region)):
            raise ValueError(f"access at {address:#x} ({length} bytes) outside Core Runtime SRAM")
        if region["memory"] == "sync":
            if offset + length > region["app_bytes"]:
                raise ValueError("access overlaps private calendar synchronization SRAM")
        location = {"memory": region["memory"], "offset": offset, "bytes": length}
        if "source_device_id" in region:
            location["source_device_id"] = region["source_device_id"]
        if region["memory"] == "local":
            location["core_id"] = region["core_id"]
        elif "gm_domain_id" in region:
            location["gm_domain_id"] = region["gm_domain_id"]
            if region.get("mapping_id"):
                location.update(mapping_id=region["mapping_id"], mapping_offset=offset, read_only=region["read_only"])
                location["offset"] += region["source_byte_origin"]
        return location

    def resolve(self, row):
        self.check_live(row)
        if row["op"] not in ("read", "write"):
            raise ValueError(f"unknown memory operation {row['op']!r}")
        runtime = row["kind"] == "runtime"
        location = self.location(_uint(row, "addr"), _uint(row, "bytes"), runtime=runtime)
        if row["op"] == "write" and location.get("read_only"):
            raise ValueError("write to a read-only GM grant")
        return {
            **location,
            "actor": row["actor"] if runtime else row["kind"],
            "op": row["op"],
            "monotonic_ns": _uint(row, "monotonic_ns"),
        }

    def dma(self, row, mode, home_domain):
        """Resolve physical source and destination footprints at a completed transfer boundary."""
        self.check_live(row)
        local = row.get("kind") == "local_copy"
        rows, width, core = (_uint(row, k) for k in ("rows", "row_bytes", "issuer_core_id"))
        if not rows or not width:
            raise ValueError("empty DMA transfer")
        for side, op in (("src", "read"), ("dst", "write")):
            address, stride = _uint(row, side), _uint(row, side + "_stride_bytes")
            extent = (rows - 1) * stride + width
            location = self.location(address, extent)
            remote_core = location["memory"] == "local" and (
                "source_device_id" in location or location["core_id"] != core
            )
            local_core = location["memory"] == "local" and not remote_core
            if local:
                if not local_core or (rows > 1 and stride < width):
                    raise ValueError("invalid local copy window or pitch")
            elif op == "read":
                home_gm = home_domain is not None and _window_id(location) == ("global", home_domain)
                if not (local_core or home_gm):
                    raise ValueError("DMA source must be local application SRAM or home GM")
                push = local_core
            elif not (remote_core if push else local_core) or (rows > 1 and stride < width):
                raise ValueError("DMA destination has invalid locality or overlapping rows")
            if mode == "remote" and not remote_core:
                continue
            offset = location["offset"]
            ranges = (
                [[offset, extent]]
                if stride <= width or rows == 1
                else [[offset + i * stride, width] for i in range(rows)]
            )
            yield {
                **location,
                "actor": "pe" if local else "dma",
                "instruction": "LOCAL_COPY" if local else "DMA",
                "op": op,
                "issuer_core_id": core,
                "pe_id": issuer_pe(row, physical=True),
                **(
                    {key: _uint(row, key) for key in ("task_id", "block_idx", "move", "end_ns")}
                    if local
                    else {"request_id": _uint(row, "request_id")}
                ),
                "monotonic_ns": _uint(row, "monotonic_ns"),
                "rows": rows,
                "row_bytes": width,
                "stride_bytes": stride,
                "ranges": ranges,
                "bytes": sum(length for _, length in ranges),
                "measured_bytes": rows * width,
            }

    def footprint(self, row):
        """Resolve disjoint byte ranges in one registered data window."""
        base, total = _uint(row, "addr"), _uint(row, "bytes")
        parts = [self.location(_uint(p, "addr"), _uint(p, "bytes")) for p in row.get("ranges", [row])]
        if not parts or sum(p["bytes"] for p in parts) != total or row.get("ranges", [row])[0]["addr"] != base:
            raise ValueError("Tile footprint size or base disagrees with its ranges")
        for prev, cur in zip(parts, parts[1:]):
            if _window_id(prev) != _window_id(cur) or prev["offset"] + prev["bytes"] > cur["offset"]:
                raise ValueError("Tile ranges overlap, are out of order, or cross a memory window")
        if parts[0]["memory"] == "sync":
            raise ValueError("synchronization traffic must be a sync record")
        if row["op"] in ("write", "TSTORE") and parts[0].get("read_only"):
            raise ValueError("write to a read-only GM grant")
        event = {**parts[0], "bytes": total}
        if len(parts) > 1:
            event["ranges"] = [[p["offset"], p["bytes"]] for p in parts]
        return event

    def _tile_span(self, op, addr, extent, logical):
        if max(logical, addr + extent) >= 1 << 64:
            raise ValueError("Tile byte count or address overflow")
        event = self.footprint({"op": op, "addr": addr, "bytes": extent})
        event.update(op=op, footprint_source="semantic", logical_bytes=logical, measured_bytes=None, operand_count=None)
        return event

    def _tile_layout(self, layout, instruction):
        addr, rows, cols, bits, pitch, stride = (
            _uint(layout, key) for key in ("addr", "rows", "columns", "element_bits", "row_stride", "column_stride")
        )
        if type(layout["row_major"]) is not bool or not rows or not cols or bits not in (4, 8, 16, 32, 64):
            raise ValueError("invalid Tile dimensions, element width or order")
        if max(rows, cols, pitch, stride) >= 1 << 64:
            raise ValueError("Tile layout field exceeds uint64")
        # LINX packs the minor axis independently on each line. Column-major rows are contiguous.
        width = bits // 8
        if not layout["row_major"]:
            rows, cols, pitch, stride = cols, rows, stride, width
        if bits == 4:
            cols, stride, width = (cols + 1) // 2, 1, 1
        extent = (rows - 1) * pitch + (cols - 1) * stride + width
        op = "read" if instruction == "TLOAD" else "write"
        event = self._tile_span(op, addr, extent, rows * cols * width)
        return event, _layout_ranges(event["offset"], rows, cols, pitch, stride, width)

    def tile_arguments(self, row):
        """Resolve regular layouts or active byte indices into one footprint per window and direction."""
        instruction = row["op"]
        if "layout" in row:
            if instruction not in {"TLOAD", "TSTORE"}:
                raise ValueError("unexpected Tile layout")
            yield self._tile_layout(row["layout"], instruction)
            return
        indexed = row["indexed"]
        if not instruction.startswith(("MGATHER", "MSCATTER")) or not isinstance(indexed, list) or not indexed:
            raise ValueError("expected an indexed transfer with active lanes")
        op = "read" if instruction in ("MGATHER", "MGATHER_MASK") else "write"
        seen = set()
        width = _uint(indexed[0], "element_bytes")
        for group in indexed:
            base, offsets = _uint(group, "addr"), group["offsets"]
            if width not in (1, 2, 4, 8) or _uint(group, "element_bytes") != width or base in seen:
                raise ValueError("invalid indexed element width or duplicate window")
            seen.add(base)
            if not isinstance(offsets, list) or not offsets or any(type(i) is not int or i < 0 for i in offsets):
                raise ValueError("expected active unsigned Tile offsets")
            offsets.sort()
            extent = offsets[-1] - offsets[0] + width
            event = self._tile_span(op, base + offsets[0], extent, len(offsets) * width)
            if event.get("mapping_offset", event["offset"]) != offsets[0]:
                raise ValueError("indexed Tile address differs from the registered window base")
            origin = event["offset"] - offsets[0]
            ranges = _merged_ranges((origin + i for i in offsets), width)
            if op == "write" and instruction not in ("MSCATTER", "MSCATTER_MASK"):
                yield dict(event, op="read"), ranges
            yield event, ranges


class _RuntimeRecords:
    """Core-resident Runtime traffic can precede and follow kernel scopes."""

    def __init__(self, header, summary):
        self.enabled = header.get("memory_capture", True) and header["tile_detail"] != "tile_only"
        self.remote = header["mode"] == "remote"
        self.sections = {}
        self.accesses = None if summary else []
        self.count = 0
        self.traffic = {actor: {"read": 0, "write": 0} for actor in ("host", "pe")}

    def accept(self, row, windows, activity):
        if not self.enabled:
            raise ValueError("Runtime record while Runtime memory collection is disabled")
        event = windows.resolve(row)
        actor, core, offset = event["actor"], event["core_id"], event["offset"]
        end = offset + event["bytes"]
        if actor == "host":
            if event["op"] != "write":
                raise ValueError("expected a Host write to Runtime SRAM")
            section = row["section"]
            if not isinstance(section, str) or not section:
                raise ValueError("invalid Runtime section name")
            event["section"] = section
            # Each deployment publishes core_control first and allocates sections downwards.
            if section == "core_control":
                self.sections[core] = []
            insort(self.sections.setdefault(core, []), (-offset, end, section))
        elif actor == "pe":
            event.update({key: _uint(row, key) for key in ("issuer_core_id", "pc")})
            event["pe_id"] = issuer_pe(row)
            if event["issuer_core_id"] not in windows.cores:
                raise ValueError("invalid Runtime PE issuer")
            sections = self.sections.get(core, ())
            index = bisect_left(sections, (-offset,))
            if index < len(sections) and end <= sections[index][1]:
                event["section"] = sections[index][2]
        else:
            raise ValueError(f"invalid Runtime actor {actor!r}")
        event["locality"] = _access_locality(event, None)
        if self.remote and event["locality"] != "remote":
            raise ValueError("unexpected local Runtime access in remote capture")
        self.count += 1
        self.traffic[actor][event["op"]] += event["bytes"]
        if activity is not None:
            activity.runtime(event)
        if self.accesses is not None:
            self.accesses.append(event)


class _OperandGroup:
    """Observed traffic and disjoint byte ranges for one PTO window and direction."""

    def __init__(self, keep):
        self.details = [] if keep else None
        self.count = 0
        self.measured = 0
        self.spans = []

    def add(self, event, track_coverage):
        self.count += 1
        self.measured += event["bytes"]
        if self.details is not None:
            self.details.append({k: event[k] for k in ("offset", "bytes", "monotonic_ns", "pc")})
        if track_coverage:
            start = event["offset"]
            end = start + event["bytes"]
            first = bisect_left(self.spans, start, key=itemgetter(1))
            last = bisect_right(self.spans, end, key=itemgetter(0))
            if first < last:
                start = min(start, self.spans[first][0])
                end = max(end, self.spans[last - 1][1])
            self.spans[first:last] = [(start, end)]


def _tile_counts(row, detail):
    """Validate raw and resolved Tile records. Only measured groups have operand counts."""
    source = row.get("footprint_source", "observed")
    if source == "semantic":
        if detail == "operands":
            raise ValueError("operand capture cannot contain a semantic Tile footprint")
        if _uint(row, "logical_bytes") < row["bytes"]:
            raise ValueError("logical Tile bytes below distinct address coverage")
    elif source != "observed" and not (detail == "tile_only" and source == "declared"):
        raise ValueError("invalid PTO footprint source")
    if detail == "tile_only" or source == "semantic":
        if row["measured_bytes"] is not None or row["operand_count"] is not None or "operands" in row:
            raise ValueError("unmeasured Tile cannot report machine operands")
        return None
    measured, count = _uint(row, "measured_bytes"), _uint(row, "operand_count")
    if (not count) != (not measured) or count > measured:
        raise ValueError("inconsistent Tile byte and operand counts")
    return measured, count


class _KernelRecords:
    def __init__(self, windows, header, summary, projected, activity=None):
        self.activity = activity
        self.windows = windows
        self.detail = header["tile_detail"]
        self.mode = header["mode"]
        self.home_domain = header.get("gm_domain_id")
        self.summary = summary
        self.projected = projected
        self.selected = selected_tasks(header)
        if self.selected and not projected <= self.selected:
            raise ValueError("requested tasks fall outside the recorded task selection")
        self.unseen_tasks = set(self.selected)
        self.scope_count = 0
        self.sync_count = 0
        self.access_counts = {"pe": 0, "host": 0}
        self.traffic = {"host": {}, "dma": {}, "pe": None if self.detail == "tile_only" else {}}
        self.logical_tile_bytes = {}
        self.remote_bytes = None if self.detail == "tile_only" else {"read": 0, "write": 0}
        self.active = {}
        self.tiles = {}
        self.scopes = []
        self.local_copies = []
        self.dispatches = []
        # Only managed submissions emit a drain record. Keep timestamps to
        # exclude preceding ordinary submissions without retaining PE operands.
        self.kernel_starts, self.copy_intervals, self.dma_completions = [], [], []
        self.accesses = []
        self.sync_accesses = []
        self.pe_records = 0
        self.tile_records = 0
        self.empty_calls = []

    def keep(self, task):
        return not self.summary and (not self.projected or task in self.projected)

    def record_access(self, access):
        actor, op = access["actor"], access["op"]
        path = _access_locality(access, self.home_domain)
        if self.mode == "remote" and path != "remote":
            raise ValueError(f"unexpected {path} access in remote capture")
        traffic = self.traffic[actor]
        size = traffic_bytes(access) if traffic is not None else None
        self.access_counts[actor] = self.access_counts.get(actor, 0) + 1
        if path == "remote" and self.remote_bytes is not None:
            self.remote_bytes[op] += size
        if (self.summary or self.projected) and traffic is not None:
            if access.get("footprint_source") == "semantic":
                traffic = self.logical_tile_bytes
            traffic.setdefault(path, {"read": 0, "write": 0})[op] += size
        if self.activity is not None:
            self.activity.memory(access, path, size)
        if self.keep(access.get("task_id")) or (actor == "host" and not self.summary):
            access["locality"] = path
            self.accesses.append(access)

    def accept(self, row):
        self.windows.check_live(row)
        kind = row["kind"]
        lane = _uint(row, "issuer_core_id"), issuer_pe(row)
        stamp = _uint(row, "monotonic_ns")
        if kind == "pe_begin":
            self.begin_scope(lane, row, stamp)
            return
        scope = self.active.get(lane)
        if scope is None:
            raise ValueError(f"unmatched {kind} on {lane}")
        for key in ("task_id", "block_idx"):
            if key in row and _uint(row, key) != scope[key]:
                raise ValueError(f"{kind} belongs to a different kernel on {lane}")
        if kind == "pto":
            self.transfer(lane, row, scope, stamp)
            return
        if stamp < scope["last_ns"]:
            raise ValueError(f"unordered {kind} on {lane}")
        if "pto_start_ns" in row:
            start = _uint(row, "pto_start_ns")
            if kind not in ("pe", "sync") or lane in self.tiles or not scope["last_ns"] <= start <= stamp:
                raise ValueError(f"invalid nested PTO observation on {lane}")
            self.tiles[lane] = {"pto_start_ns": start, "operand_groups": {}}
        scope["last_ns"] = stamp
        if kind == "pe_end":
            self.finish_scope(lane, scope, stamp)
        elif kind in ("tile_begin", "pto_begin"):
            self.begin_tile(lane, row, scope, stamp)
        elif kind == "pto_end":
            self.finish_pto(lane, row, stamp)
        elif kind == "tile_end":
            self.finish_tile(lane, row, stamp)
        elif kind == "sync":
            self.sync_word(row, scope, stamp)
        elif kind == "pe":
            self.operand(lane, row, scope)
        else:
            raise ValueError(f"unexpected {kind} on {lane}")

    def local_copy(self, row):
        lane = _uint(row, "issuer_core_id"), _uint(row, "pe_id")
        task, block = _uint(row, "task_id"), _uint(row, "block_idx")
        row["move"] = _copy_move(row)
        begin, end = _uint(row, "monotonic_ns"), _uint(row, "end_ns")
        if lane in self.active or end < begin:
            raise ValueError("invalid local copy interval")
        self.copy_intervals.append((begin, end))
        scope = dict(
            task_id=task,
            block_idx=block,
            move=row["move"],
            core_id=lane[0],
            pe_id=lane[1],
            begin_ns=begin,
            end_ns=end,
        )
        if self.activity is not None:
            self.activity.begin(lane, scope, local_copy=True)
        for operand in self.windows.dma(row, self.mode, self.home_domain):
            self.record_access(operand)
        if self.activity is not None:
            self.activity.end(lane, end)
        self.unseen_tasks.discard(task)
        if self.keep(task):
            self.local_copies.append(scope)

    def drain(self, row):
        if self.active:
            raise ValueError("dispatch completed with an open kernel scope")
        row = _with_dispatch_counts(row)
        if not self.selected:
            _check_dispatches(
                [row],
                self.kernel_starts,
                self.copy_intervals,
                self.dma_completions,
                memory=self.mode is not None,
                summarize=self.summary or bool(self.projected),
                last=self.dispatches[-1]["end_ns"] if self.dispatches else 0,
            )
        self.dispatches.append(row)
        self.kernel_starts.clear()
        self.copy_intervals.clear()
        self.dma_completions.clear()

    def begin_scope(self, lane, row, stamp):
        self.kernel_starts.append(stamp)
        if lane in self.active or lane[0] not in self.windows.cores:
            raise ValueError(f"unexpected kernel begin on {lane}")
        self.active[lane] = {
            "issuer_core_id": lane[0],
            "pe_id": lane[1],
            "task_id": _uint(row, "task_id"),
            "block_idx": _uint(row, "block_idx"),
            "begin_ns": stamp,
            "last_ns": stamp,
        }
        if self.activity is not None:
            self.activity.begin(lane, self.active[lane])

    def finish_scope(self, lane, scope, stamp):
        if lane in self.tiles:
            raise ValueError("unfinished Tile operation at kernel exit")
        self.active.pop(lane)
        if self.activity is not None:
            self.activity.end(lane, stamp)
        self.scope_count += 1
        self.unseen_tasks.discard(scope["task_id"])
        if self.keep(scope["task_id"]):
            self.scopes.append(
                {
                    "core_id": lane[0],
                    "pe_id": lane[1],
                    "task_id": scope["task_id"],
                    "block_idx": scope["block_idx"],
                    "begin_ns": scope["begin_ns"],
                    "end_ns": stamp,
                }
            )

    def transfer(self, lane, row, scope, start):
        """The first diagnostic operand or sync word can precede the complete transfer record."""
        end = _uint(row, "end_ns")
        pending = self.tiles.pop(lane, None)
        if pending is None:
            if not scope["last_ns"] <= start <= end:
                raise ValueError(f"invalid PTO interval on {lane}")
        elif pending.get("pto_start_ns") != start or scope["last_ns"] > end:
            raise ValueError(f"mismatched PTO interval on {lane}")
        if "addr" in row or sum(k in row for k in ("layout", "indexed", "groups")) != 1:
            raise ValueError("expected one PTO footprint source")
        self.begin_tile(lane, row, scope, start)
        if pending is not None and self.detail == "operands":
            self.tiles[lane]["operand_groups"] = pending["operand_groups"]
        row.setdefault("groups", [])
        self.finish_pto(lane, row, end)
        scope["last_ns"] = end

    def begin_tile(self, lane, row, scope, stamp):
        instruction = row["op"]
        if lane in self.tiles or instruction not in PTO_MEMORY_INSTRUCTIONS:
            raise ValueError(f"invalid {instruction!r} instruction entry on {lane}")
        event = {k: scope[k] for k in ("issuer_core_id", "pe_id", "task_id", "block_idx")}
        event.update(actor="pe", instruction=instruction, monotonic_ns=stamp)
        if row["kind"] in ("pto", "pto_begin"):
            if "layout" in row or "indexed" in row:
                if self.detail == "operands" or "addr" in row or ("layout" in row and "indexed" in row):
                    raise ValueError("conflicting Tile footprint sources")
                event["arguments"] = row
            elif "addr" in row:
                event["declared"] = self.windows.footprint(row)
        else:
            if instruction not in {"TLOAD", "TSTORE"}:
                raise ValueError(f"invalid legacy Tile entry {instruction!r}")
            event.update(self.windows.footprint(row), op="read" if instruction == "TLOAD" else "write")
        if self.detail == "operands":
            event["operand_groups"] = {}
        self.tiles[lane] = event

    def sync_word(self, row, scope, stamp):
        event = self.windows.location(_uint(row, "addr"), _uint(row, "bytes"))
        if event["memory"] != "sync" or event["bytes"] not in (1, 2, 4, 8) or event["offset"] % event["bytes"]:
            raise ValueError("expected an aligned access to a scalar sync word")
        end = _uint(row, "end_ns")
        if (
            row["op"] not in {"read", "write", "rmw"}
            or row["order"] not in {"relaxed", "acquire", "release", "acq_rel"}
            or end < stamp
        ):
            raise ValueError("invalid synchronization instruction")
        event.update({k: scope[k] for k in ("issuer_core_id", "pe_id", "task_id", "block_idx")})
        event.update(op=row["op"], order=row["order"], pc=_uint(row, "pc"), monotonic_ns=stamp, end_ns=end)
        for key in ("observed", "written"):
            if key in row:
                value = _uint(row, key)
                if value >= 1 << (8 * event["bytes"]):
                    raise ValueError("synchronization value exceeds word width")
                event[key] = value
        if "success" in row:
            if type(row["success"]) is not bool or (not row["success"] and "written" in row):
                raise ValueError("invalid conditional write")
            event["success"] = row["success"]
        self.sync_count += 1
        if self.activity is not None:
            self.activity.sync(event)
        if self.keep(scope["task_id"]):
            self.sync_accesses.append(event)
        scope["last_ns"] = end

    def finish_pto(self, lane, row, stamp):
        call = self.tiles.pop(lane, None)
        if call is None or "op" in call or "instruction" not in call:
            raise ValueError("unmatched PTO exit")
        if not isinstance(row.get("groups"), list):
            raise ValueError("PTO groups must be a list")
        call.update(pto_call=self.tile_records, end_ns=stamp)
        self.tile_records += 1
        if "arguments" in call:
            if row["groups"] != []:
                raise ValueError("Tile arguments and explicit groups cannot describe the same call")
            for part, ranges in self.windows.tile_arguments(call.pop("arguments")):
                if len(ranges) > 1:
                    part.update(ranges=ranges, bytes=sum(length for _, length in ranges))
                self.record_access({**call, **part})
            return
        declared = call.pop("declared", None)
        by_window = call.pop("operand_groups", {})
        if self.keep(call["task_id"]) and self.mode == "all" and not row["groups"]:
            self.empty_calls.append(call)
        if len({g["footprint_source"] for g in row["groups"]}) > 1:
            raise ValueError("mixed footprint sources in one PTO call")
        seen = set()
        for group in row["groups"]:
            part = self.windows.footprint(group)
            key = (*_window_id(part), group["op"])
            if key in seen or key[2] not in {"read", "write"}:
                raise ValueError("duplicate or invalid PTO window/direction group")
            seen.add(key)
            part.update(call, op=key[2], footprint_source=group["footprint_source"])
            if part["footprint_source"] == "semantic":
                part["logical_bytes"] = group["logical_bytes"]
            elif declared is not None and key == (
                *_window_id(declared),
                "read" if call["instruction"] == "TLOAD" else "write",
            ):
                part["logical_bytes"] = declared["bytes"]
            self.finish_counts(part, group, by_window.pop(key, None))
            self.record_access(part)
        if by_window:
            raise ValueError("PTO operands without a matching window/direction summary")

    def finish_tile(self, lane, row, stamp):
        tile = self.tiles.pop(lane, None)
        if tile is None or "op" not in tile or stamp < tile["monotonic_ns"]:
            raise ValueError("unmatched Tile end")
        key = (*_window_id(tile), tile["op"])
        self.finish_counts(tile, row, tile.pop("operand_groups", {}).get(key))
        tile["end_ns"] = stamp
        self.record_access(tile)
        self.tile_records += 1

    def finish_counts(self, tile, row, operands):
        counts = _tile_counts(row, self.detail)
        if counts is not None:
            measured, count = counts
            if self.detail == "operands":
                if operands is None:
                    operands = _OperandGroup(self.keep(tile["task_id"]))
                if operands.measured != measured or operands.count != count:
                    raise ValueError("Tile operands differ from its measured summary")
                if "pto_call" in tile:
                    ranges = [[lo, hi - lo] for lo, hi in operands.spans]
                    if ranges != tile.get("ranges", [[tile["offset"], tile["bytes"]]]):
                        raise ValueError("PTO operand coverage differs from its summary")
                if operands.details is not None:
                    tile["operands"] = operands.details
            if "pto_call" in tile and measured < tile["bytes"]:
                raise ValueError("measured PTO bytes below distinct address coverage")
        tile.update(measured_bytes=row["measured_bytes"], operand_count=row["operand_count"])

    def operand(self, lane, row, scope):
        if self.detail == "tile_only":
            raise ValueError("unexpected machine operand in Tile-only capture")
        event = self.windows.resolve(row)
        event["pc"] = _uint(row, "pc")
        self.pe_records += 1
        if lane not in self.tiles:
            event.update({k: scope[k] for k in ("issuer_core_id", "pe_id", "task_id", "block_idx")})
            instruction = row.get("instruction", "operand")
            if instruction not in ("scalar", "operand"):
                raise ValueError(f"unknown machine access class {instruction!r}")
            event["instruction"] = instruction
            self.record_access(event)
            return
        tile = self.tiles[lane]
        if self.detail != "operands":
            raise ValueError("unexpected machine operand in summarized Tile")
        if "op" in tile:
            if event["op"] != tile["op"] or _window_id(event) != _window_id(tile):
                raise ValueError("Tile operand has inconsistent direction or window")
            offset, size = event["offset"], event["bytes"]
            ranges = tile.get("ranges", [[tile["offset"], tile["bytes"]]])
            if not any(start <= offset and offset + size <= start + length for start, length in ranges):
                raise ValueError("operand outside Tile footprint or time")
        key = (*_window_id(event), event["op"])
        groups = tile["operand_groups"]
        if key not in groups:
            groups[key] = _OperandGroup(self.keep(scope["task_id"]))
        groups[key].add(event, track_coverage="op" not in tile)


def _access_locality(access, home_domain):
    if access["actor"] == "host":
        return "host"
    if access["memory"] == "global":
        return "remote" if access.get("gm_domain_id", home_domain) != home_domain else "global"
    return "local" if "source_device_id" not in access and access["core_id"] == access["issuer_core_id"] else "remote"


def resolve_records(lines, expected_id=None, *, summary=False):
    document, _ = _decode_stream(lines, expected_id, summary, frozenset())
    return document


def _dma_digest(requests):
    """Fingerprint sorted (completion time, Core, PE, request ID, bytes) records."""
    digest = hashlib.sha256()
    for request in requests:
        digest.update(struct.pack("<5Q", *request))
    return digest.hexdigest()


def _check_dispatches(dispatches, kernels, copies, completions, *, memory, last=0, summarize=False):
    """Check the same drained work against raw observations or the chip timeline."""
    kernels.sort()
    copies.sort()
    completions.sort()
    matched = 0
    for row in dispatches:
        start, end = _uint(row, "pe_start_ns"), _uint(row, "end_ns")
        if start < last or end < start:
            raise ValueError("invalid managed dispatch interval")
        last = end
        count, pushes = _uint(row, "kernels"), _uint(row, "pushes")
        transfers = _uint(row, "copies") + _uint(row, "aliases") + pushes
        tasks = _uint(row, "communication_tasks")
        arrivals = _uint(row, "arrivals")
        if arrivals > transfers or (pushes and not arrivals):
            raise ValueError("invalid managed dispatch arrivals")
        if not 0 < tasks <= transfers or tasks + bool(count) > _uint(row, "completed"):
            raise ValueError("incomplete managed dispatch")
        if bisect_right(kernels, end) - bisect_left(kernels, start) != count:
            raise ValueError("missing or unexpected kernel scopes for managed dispatch")
        if not memory:
            continue
        local = copies[bisect_left(copies, (start,)) : bisect_left(copies, (end + 1,))]
        if len(local) != row["copies"] or any(stop > end for _, stop in local):
            raise ValueError("incomplete local copy coverage")
        matched += len(local)
        # Mixed kernels may submit their own DMA. Pure transfers have an exact budget.
        requests = completions[bisect_left(completions, (start,)) : bisect_left(completions, (end + 1,))]
        observed = len(requests), sum(request[-1] for request in requests)
        expected = _uint(row, "requests"), _uint(row, "bytes")
        if (
            min(expected) < pushes
            or any(a < b for a, b in zip(observed, expected))
            or (not count and observed != expected)
        ):
            raise ValueError("incomplete DMA evidence for managed dispatch")
        if summarize:
            row["dma_digest"] = _dma_digest(requests)
        elif "dma_digest" in row and row["dma_digest"] != _dma_digest(requests):
            raise ValueError(f"raw DMA requests differ from chip completions for dispatch {start}")
    if matched != len(copies):
        raise ValueError("local copy outside a managed dispatch")


def _decode_stream(lines, expected_id, summary, projected, activity=None):  # noqa: PLR0912
    windows = _Windows()
    header = None
    counts = None
    dma_records = copy_records = 0
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            kind = row["kind"]
            if counts is not None:
                raise ValueError("records after capture end")
            if header is None:
                if kind != "capture" or row["version"] != 2:
                    raise ValueError("expected a WSE memory capture header")
                memory = row.get("memory_capture", True)
                if type(memory) is not bool:
                    raise ValueError("invalid application memory collection setting")
                capture_id = row["capture_id"]
                if not isinstance(capture_id, str) or uuid.UUID(hex=capture_id).hex != capture_id:
                    raise ValueError("invalid WSE memory capture ID")
                if expected_id is not None and capture_id != expected_id:
                    raise ValueError("raw records belong to a different workload launch")
                if type(row.get("sync_capture", False)) is not bool:
                    raise ValueError("invalid synchronization collection setting")
                if memory and row["mode"] not in ("all", "remote"):
                    raise ValueError("unknown memory capture mode")
                if memory and row["tile_detail"] not in ("semantic", "operands", "tile_only"):
                    raise ValueError("unknown Tile capture detail")
                if not memory and (
                    row["mode"] is not None or row["tile_detail"] is not None or not row["sync_capture"]
                ):
                    raise ValueError("sync-only capture requires sync and disabled memory settings")
                kernel = _KernelRecords(windows, row, summary, projected, activity)
                runtime = _RuntimeRecords(row, summary)
                tasks = kernel.selected
                header = row
            elif kind == "window":
                windows.add(row)
            elif kind == "window_unmap":
                if kernel.active:
                    raise ValueError("GM mapping retired while a kernel is active")
                windows.remove(row)
            elif not memory and kind in ("pe", "host", "dma", "tile_begin", "tile_end", "pto_begin", "pto_end", "pto"):
                raise ValueError("application memory record while memory collection is disabled")
            elif kind == "sync" and not header.get("sync_capture"):
                raise ValueError("synchronization record while sync collection is disabled")
            elif kind in ("pe_begin", "pe_end", "pe", "tile_begin", "tile_end", "pto_begin", "pto_end", "pto", "sync"):
                if kind == "pe_begin" and tasks and _uint(row, "task_id") not in tasks:
                    raise ValueError("kernel invocation outside selected tasks")
                kernel.accept(row)
            elif kind == "host":
                kernel.record_access(windows.resolve(row))
            elif kind == "runtime":
                runtime.accept(row, windows, activity)
            elif kind == "local_copy":
                if not memory:
                    raise ValueError("local copy record with memory collection disabled")
                kernel.local_copy(row)
                copy_records += 1
            elif kind == "dispatch":
                kernel.drain(row)
            elif kind == "dma":
                if tasks or projected:
                    raise ValueError("cannot attribute DMA completion to selected tasks")
                for operation in windows.dma(row, header["mode"], header.get("gm_domain_id")):
                    kernel.record_access(operation)
                identity = (_uint(row, key) for key in ("monotonic_ns", "issuer_core_id", "pe_id", "request_id"))
                kernel.dma_completions.append((*identity, row["rows"] * row["row_bytes"]))
                dma_records += 1
            elif kind == "close":
                windows.check_live(row)
                if kernel.active:
                    raise ValueError("unfinished kernel scopes on Worker close")
                windows.closed = True
            elif kind == "end":
                if kernel.copy_intervals and not tasks:
                    raise ValueError("local copy without a managed dispatch")
                raw = {"pe": kernel.pe_records, "host": kernel.access_counts["host"], "tile": kernel.tile_records}
                if copy_records or "local_copy_records" in row:
                    raw["local_copy"] = copy_records
                if kernel.dispatches or "dispatch_records" in row:
                    raw["dispatch"] = len(kernel.dispatches)
                if dma_records or "dma_records" in row:
                    raw["dma"] = dma_records
                if "runtime_records" in row or any("runtime_bytes" in region for region in windows.history):
                    raw["runtime"] = runtime.count
                if header.get("sync_capture"):
                    raw["sync"] = kernel.sync_count
                elif "sync_records" in row and _uint(row, "sync_records") != 0:
                    raise ValueError("unexpected sync count without sync capture")
                if any(_uint(row, key + "_records") != value for key, value in raw.items()):
                    raise ValueError("memory record counts differ from the collector footer")
                counts = kernel.access_counts
            else:
                raise ValueError(f"unexpected record {row!r}")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"memory record {number}: {exc}") from exc
    if header is None or counts is None or not windows.closed:
        raise ValueError("incomplete capture: expected Worker windows, close and capture end")
    return _decoded_documents(kernel, runtime, header, raw, counts)


def _decoded_documents(kernel, runtime, header, raw, counts):
    tasks = kernel.selected
    memory = header.get("memory_capture", True)
    common = {
        **(
            {k: _uint(header, k) for k in ("device_id", "gm_domain_id", "backing_device", "backing_inode")}
            if "device_id" in header
            else {}
        ),
        "tile_detail": kernel.detail,
        "memory_capture": memory,
        "sync_capture": header.get("sync_capture", False),
        **({"selected_tasks": sorted(tasks)} if tasks else {}),
        "raw_record_counts": raw,
        **({"managed_dispatches": kernel.dispatches} if kernel.dispatches else {}),
        "remote_bytes": kernel.remote_bytes if memory else None,
        "version": header["version"],
        "mode": header["mode"],
        "capture_id": header["capture_id"],
        "backend": "DynamoRIO",
        "complete": True,
        "record_counts": counts if memory else None,
        "clock": "CLOCK_MONOTONIC",
        "windows": kernel.windows.history,
        **({"mapping_events": kernel.windows.mapping_events} if kernel.windows.mapping_events else {}),
    }

    totals = {
        **common,
        "measured_bytes": kernel.traffic if memory else None,
        **({"logical_tile_bytes": kernel.logical_tile_bytes} if kernel.logical_tile_bytes else {}),
        "kernel_scope_count": kernel.scope_count,
        "sync_count": kernel.sync_count if header.get("sync_capture") else None,
        **({"observed_selected_tasks": sorted(tasks - kernel.unseen_tasks)} if tasks else {}),
    }
    if kernel.dispatches and not tasks:
        # A mixed dispatch's calendar omits DMA issued inside its kernels.
        totals["dispatches_verified"] = not memory or not any(r["kernels"] for r in kernel.dispatches)
    if runtime.enabled and "runtime" in raw:
        totals["runtime_bytes"] = runtime.traffic
    if kernel.summary:
        if kernel.activity is not None:
            totals["activity"] = kernel.activity.finish()
        return totals, None

    kernel.accesses.sort(key=lambda r: r["monotonic_ns"])
    events = {
        **common,
        "accesses": kernel.accesses,
        "kernel_scopes": kernel.scopes,
        **({"local_copies": kernel.local_copies} if kernel.local_copies else {}),
        **({"empty_pto_calls": kernel.empty_calls} if kernel.empty_calls else {}),
        **(
            {"sync_accesses": sorted(kernel.sync_accesses, key=lambda r: r["monotonic_ns"])}
            if header.get("sync_capture")
            else {}
        ),
    }
    if runtime.enabled and "runtime" in raw:
        runtime.accesses.sort(key=itemgetter("monotonic_ns"))
        events["runtime_accesses"] = runtime.accesses
    if kernel.projected:
        events["projected_tasks"] = sorted(kernel.projected)
        if memory:
            events["record_counts"] = {"pe": len(kernel.accesses) - counts["host"], "host": counts["host"]}
        if events["remote_bytes"] is not None:
            remote = {"read": 0, "write": 0}
            for access in kernel.accesses:
                if access["locality"] == "remote":
                    remote[access["op"]] += traffic_bytes(access)
            events["remote_bytes"] = remote
    return events, totals if kernel.projected else None


def _gm_extent(window):
    return (
        *(_uint(window, key) for key in ("gm_domain_id", "backing_offset", "bytes")),
        *(window.get(key, 0) for key in ("mapping_id", "source_byte_origin", "read_only")),
    )


def _verify_device_layouts(directory, devices):
    streams = {device["device_id"]: device for device in devices}
    for path in directory.rglob("wse_sram.json"):
        layout = json.loads(path.read_text())
        device = _uint(layout, "device_id")
        if device not in streams:
            raise ValueError(f"missing memory capture for Device {device} in {path}")
        stream = streams[device]
        gm = layout["global_memory"]
        windows = [w for w in stream["windows"] if w["memory"] == "global"]
        capacity = next(
            (w["bytes"] for w in windows if w.get("gm_domain_id", stream["gm_domain_id"]) == stream["gm_domain_id"]), 0
        )
        if "global_memory_windows" in layout:
            recorded = set(map(_gm_extent, windows))
            declared = set(map(_gm_extent, layout["global_memory_windows"]))
            fixed = {window for window in recorded if not window[3]}
            if not declared <= recorded or {window for window in declared if not window[3]} != fixed:
                raise ValueError(f"captured GM windows differ from Device {device} layout")
        if stream["gm_domain_id"] != gm["gm_domain_id"] or capacity != gm["bytes"]:
            raise ValueError(f"captured GM domain or capacity differs from Device {device} layout")


def _raw_streams(directory):
    raw = directory / RAW
    children = sorted(directory.glob(RAW + ".*"))
    if children and raw.exists():
        raise ValueError("expected the chip processes of one local L3 Worker")
    if children:
        return children
    if raw.is_file():
        return [raw]
    raise ValueError("workload produced no WSE memory capture")


def _check_envelopes(paths, receipt):
    # drrun can return success for a command that never opens a Worker. Verify
    # every chip stream, including when the user defers full record validation.
    for path in paths:
        with path.open("rb") as stream:
            header = json.loads(stream.readline())
            if header.get("kind") != "capture" or header.get("capture_id") != receipt["capture_id"]:
                raise ValueError(f"{path.name}: missing header for the completed workload")
            for key, default in (("memory_capture", True), ("sync_capture", False)):
                if key in receipt and header.get(key, default) is not receipt[key]:
                    raise ValueError(f"{path.name}: {key} differs from the requested capture")
            # The fixed-format end record contains only integer counters.
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - 1024))
            tail = stream.read().splitlines()
            if not tail or json.loads(tail[-1]).get("kind") != "end":
                raise ValueError(f"{path.name}: missing capture footer")


def _launch_marker(directory):
    directory = directory.resolve()
    return directory.with_name("." + directory.name + PENDING)


def convert(directory, *, summary=False, projected=frozenset(), output_dir=None, activity_factory=None):
    if (directory / PENDING).exists() or _launch_marker(directory).exists():
        raise ValueError("workload did not finish successfully; raw records are available for diagnosis only")
    receipt = directory / RUN
    run = json.loads(receipt.read_bytes()) if receipt.is_file() else None
    if projected and output_dir is None:
        source = directory.resolve()
        suffix = f"task-{next(iter(projected))}" if len(projected) == 1 else "tasks"
        output_dir = source.with_name(f"{source.name}-{suffix}")
    if output_dir is not None:
        if not projected or summary:
            raise ValueError("offline task projection requires --task and --decode events")
        if output_dir.exists() or output_dir.is_symlink():
            raise ValueError(f"task projection output already exists: {output_dir}; choose a fresh --output-dir")
    paths = _raw_streams(directory)
    capture, full = _decode_files(directory, paths, run, summary, projected, activity_factory)
    if projected:
        _publish_summary(directory / SUMMARY, full, paths)
        return _write_view(directory, output_dir, capture)
    if summary:
        return _publish_summary(directory / SUMMARY, capture, paths)
    return _write_json(directory / RESOLVED, capture)


def _decode_files(directory, paths, run, summary, projected, activity_factory):
    expected_id = run["capture_id"] if run is not None else None
    if run is not None:
        _check_envelopes(paths, run)
    documents, totals = [], []
    for path in paths:
        with path.open() as records:
            activity = None if activity_factory is None else activity_factory()
            document, full = _decode_stream(records, expected_id, summary, projected, activity)
        documents.append(document)
        if full is not None:
            totals.append(full)
    multi = paths[0].name != RAW
    return _assemble(directory, documents, multi), _assemble(directory, totals, multi) if projected else None


def _publish_summary(path, document, sources):
    import fcntl  # noqa: PLC0415 -- serialize publishers of this local Unix recording

    # Offline projections and full reports can finish together. Keep a current
    # full report when an independently verified projection produces the same totals.
    with sources[0].open("rb") as source:
        fcntl.flock(source, fcntl.LOCK_EX)
        if (
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and "activity" not in document.get("devices", [document])[0]
            and path.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in sources)
        ):
            try:
                cached = json.loads(path.read_bytes())
            except ValueError:
                cached = None
            if isinstance(cached, dict):
                streams = cached.get("devices", [cached])
                if isinstance(streams, list) and all(isinstance(device, dict) for device in streams):
                    for device, fresh in zip(streams, document.get("devices", [document])):
                        device.pop("activity", None)
                        # Raw decoding cannot repeat the cached chip comparison.
                        if device.get("dispatches_verified") and fresh.get("dispatches_verified") is False:
                            device["dispatches_verified"] = False
                    if cached == document:
                        return path
        return _write_json(path, document)


def _assemble(directory, devices, multi):
    devices.sort(key=lambda d: d.get("device_id", 0))
    first = devices[0]
    if multi:
        if len({d["device_id"] for d in devices}) != len(devices):
            raise ValueError("repeated Device ID in chip process captures")
        _verify_device_layouts(directory, devices)
        settings = (
            "capture_id",
            "mode",
            "tile_detail",
            "memory_capture",
            "sync_capture",
            "selected_tasks",
            "projected_tasks",
        )
        if any(d.get(key) != first.get(key) for d in devices for key in settings):
            raise ValueError("chip process captures have different IDs or collection settings")
        capture = {key: first[key] for key in settings if key in first}
        capture["devices"] = devices
    else:
        capture = first
    tasks = set(capture.get("projected_tasks", ())) or selected_tasks(capture)
    if tasks:
        if "kernel_scopes" in first:
            observed = {
                s["task_id"] for d in devices for key in ("kernel_scopes", "local_copies") for s in d.get(key, ())
            }
        else:
            observed = {task for d in devices for task in d["observed_selected_tasks"]}
        if missing := tasks - observed:
            raise ValueError(f"selected task IDs did not execute: {sorted(missing)}")
    return capture


def _write_view(directory, output_dir, capture):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish the projection and same-run inputs together; keep large source files
    # in place. Paths relative to the final directory also work in its sibling staging directory.
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staging = Path(tmp)
        _write_json(staging / RESOLVED, capture)
        layouts = [p.parent.relative_to(directory) for p in dispatch_files(directory, "dispatch_identity.json")]
        for folder in [Path("."), *layouts]:
            dest = staging / folder
            dest.mkdir(parents=True, exist_ok=True)
            for name in (
                "chip_swimlane_records.json",
                "dispatch_identity.json",
                "wse_sram.json",
                "memory_annotations.json",
                RUN,
            ):
                source = directory / folder / name
                if source.is_file():
                    (dest / name).symlink_to(os.path.relpath(source.resolve(), (output_dir / folder).resolve()))
            for source in (
                *sorted((directory / folder).glob("wse_barriers.*.jsonl")),
                *local_chip_records(directory / folder, capture["capture_id"]),
            ):
                (dest / source.name).symlink_to(os.path.relpath(source.resolve(), (output_dir / folder).resolve()))
        if output_dir.exists() or output_dir.is_symlink():
            raise ValueError("task projection output directory already exists")
        staging.rename(output_dir)
    return output_dir / RESOLVED


def _write_json(output, payload):
    stream = tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _parse_workload(parser):
    args = parser.parse_args()
    operands = args.operands
    if operands[:1] == ["--"]:
        operands = operands[1:]
    if not operands:
        parser.error("a capture directory is required")
    args.directory = Path(operands[0])
    # Accept options on either side of the directory; the first program argument ends option parsing.
    command = parser.parse_args(operands[1:], namespace=args).operands
    if command[:1] == ["--"]:
        command = command[1:]
    return args, command


def launch_capture(directory, command, *, drrun, client, memory, sync, mode="all", tile_detail="semantic"):
    """Record one workload without decoding it. Return after all chip processes close their streams."""
    if not memory and not sync:
        raise ValueError("capture requires memory or sync")
    if mode not in ("all", "remote") or tile_detail not in ("semantic", "operands", "tile_only"):
        raise ValueError("invalid memory capture settings")
    if not memory and (mode != "all" or tile_detail != "semantic"):
        raise ValueError("memory capture options require application memory collection")
    directory.mkdir(parents=True, exist_ok=True)
    raw = (directory / RAW).resolve()
    capture_id = uuid.uuid4().hex
    options = [str(raw), mode if memory else "none", capture_id, tile_detail]
    if sync:
        options.append("sync")
    env = {
        **os.environ,
        "SIMPLER_WSE_MEMORY_CAPTURE_ID": capture_id,
        "SIMPLER_WSE_CAPTURE_DIR": str(directory.resolve()),
        "SIMPLER_WSE_CAPTURE_MEMORY": "1" if memory else "0",
        "SIMPLER_WSE_CAPTURE_SYNC": "1" if sync else "0",
    }
    # A failing workload can close its Worker and write a valid footer. Keep its
    # raw evidence, but do not promote that prefix to a completed run.
    pending = _launch_marker(directory)
    receipt = {"capture_id": capture_id, "memory_capture": memory, "sync_capture": sync}
    try:
        with pending.open("x", encoding="utf-8") as marker:
            json.dump(receipt, marker)
    except FileExistsError as exc:
        raise ValueError("choose a fresh output directory for a new capture") from exc
    outputs = (
        RAW,
        RESOLVED,
        SUMMARY,
        RUN,
        PENDING,
        "chip_swimlane_records.json",
        "merged_swimlane.json",
        "calendar.json",
        "wse_sram.json",
        "wse_events.jsonl",
        "wse_memory_report.html",
        "wse_gm_layout.json",
        "wse_swimlanes.html",
    )
    if (
        any(os.path.lexists(directory / name) for name in outputs)
        or any(directory.glob(RAW + ".*"))
        or any(dispatch_files(directory, "dispatch_identity.json"))
    ):
        pending.unlink()
        raise ValueError("choose a fresh output directory for a new capture")
    try:
        # drrun registers clients by executable and PID. Separate namespaces can reuse both.
        with tempfile.TemporaryDirectory(prefix="wse-drrun-") as registration:
            env["DYNAMORIO_CONFIGDIR"] = registration
            subprocess.run(
                [
                    drrun,
                    "-no_follow_children",
                    "-max_bb_instrs",
                    "48",
                    "-disable_traces",
                    "-c",
                    str(client.resolve()),
                    *options,
                    "--",
                    *command,
                ],
                env=env,
                check=True,
            )
        _check_envelopes(_raw_streams(directory), receipt)
    except (Exception, KeyboardInterrupt):
        _write_json(directory / PENDING, receipt)
        pending.unlink()
        raise
    _write_json(directory / RUN, receipt)
    pending.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s [options] directory [-- command ...]")
    parser.add_argument(
        "--mode",
        choices=("all", "remote"),
        help="memory accesses to capture (default: all)",
    )
    parser.add_argument(
        "--tile-detail",
        choices=("semantic", "operands", "tile_only"),
        help="derive Tile traffic from call arguments (default), retain CPU operands, or collect only Tile footprints",
    )
    parser.add_argument(
        "--task",
        action="append",
        type=int,
        help="export PE memory and sync for this task from an existing recording (repeatable)",
    )
    parser.add_argument(
        "--decode",
        choices=("events", "summary", "none"),
        default="events",
        help="export all events (default), stream validated byte totals, or keep only the launch recording",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="fresh projection directory (default: sibling <run>-task-ID or <run>-tasks)"
    )
    parser.add_argument("--sync", action="store_true", help="capture executed synchronization SRAM word values")
    parser.add_argument("--drrun", default="drrun", help="DynamoRIO launcher")
    parser.add_argument("--client", type=Path, help="compiled WSE memory capture client")
    parser.add_argument(
        "operands",
        nargs=argparse.REMAINDER,
        metavar="directory [-- command ...]",
        help="capture directory and optional workload command",
    )
    args, command = _parse_workload(parser)
    if command and args.task:
        parser.error("--task selects tasks offline; pass an existing recording without a workload command")
    if args.task and any(not 0 <= task < 2**32 for task in args.task):
        parser.error("--task requires an unsigned 32-bit task ID")
    if args.task and args.decode != "events":
        parser.error("--task projects recorded events and requires --decode events")
    if args.output_dir and not args.task:
        parser.error("--output-dir requires offline --task selection")
    if command:
        if not args.client:
            parser.error("a workload command requires --client")
        try:
            launch_capture(
                args.directory,
                command,
                drrun=args.drrun,
                client=args.client,
                memory=True,
                sync=args.sync,
                mode=args.mode or "all",
                tile_detail=args.tile_detail or "semantic",
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.decode == "none":
            print(args.directory)
            return
    elif args.mode or args.tile_detail or args.sync:
        parser.error("capture options apply when launching a workload")
    elif args.decode == "none":
        parser.error("--decode none requires a workload command")
    print(
        convert(
            args.directory,
            summary=args.decode == "summary",
            projected=frozenset(args.task or ()),
            output_dir=args.output_dir,
        )
    )


if __name__ == "__main__":
    main()
