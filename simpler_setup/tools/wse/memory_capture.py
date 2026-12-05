# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture executed WSE CPU memory operands and resolve them against the live Worker windows."""

import argparse
import json
import os
import subprocess
import tempfile
import uuid
from bisect import bisect_right
from pathlib import Path

from . import PTO_MEMORY_INSTRUCTIONS, selected_tasks

RAW = "memory_access_records.jsonl"
RESOLVED = "memory_accesses.json"


def _uint(row, key):
    value = row[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {key}: {value!r}")
    return value


def _window_id(region):
    return region["memory"], region.get("gm_domain_id", region.get("core_id"))


class _Windows:
    def __init__(self):
        self.owner = None
        self.closed = False
        self.bases = []
        self.regions = []
        self.cores = set()

    def add(self, row):
        owner, base, length = (_uint(row, key) for key in ("owner", "base", "bytes"))
        core = row["core_id"]
        if self.closed or self.owner not in (None, owner):
            raise ValueError("capture requires one Worker memory context")
        if type(core) is not int or core < -2 or not length:
            raise ValueError(f"invalid or duplicate window for core {core}")
        at = bisect_right(self.bases, base)
        if (at and self.bases[at - 1] + self.regions[at - 1]["bytes"] > base) or (
            at < len(self.bases) and base + length > self.bases[at]
        ):
            raise ValueError("overlapping Worker memory windows")
        region: dict[str, str | int] = (
            {"memory": "global" if core == -1 else "sync"} if core < 0 else {"memory": "local", "core_id": core}
        )
        if core == -2:
            public = _uint(row, "app_bytes")
            if public > length:
                raise ValueError("invalid application synchronization SRAM extent")
            region["app_bytes"] = public
        if core == -1 and "gm_domain_id" in row:
            region.update(gm_domain_id=_uint(row, "gm_domain_id"), backing_offset=_uint(row, "backing_offset"))
        if any(_window_id(other) == _window_id(region) for other in self.regions):
            raise ValueError(f"duplicate Worker memory window {_window_id(region)}")
        self.owner = owner
        self.cores.add(core)
        self.bases.insert(at, base)
        self.regions.insert(at, {**region, "bytes": length})

    def check_live(self, row):
        if self.closed or self.owner is None or _uint(row, "owner") != self.owner:
            raise ValueError("record outside its Worker memory context")

    def location(self, address, length):
        index = bisect_right(self.bases, address) - 1
        offset = address - self.bases[index] if index >= 0 else 0
        if index < 0 or not length or offset + length > self.regions[index]["bytes"]:
            raise ValueError(f"access at {address:#x} ({length} bytes) exceeds its memory window")
        region = self.regions[index]
        if region["memory"] == "sync":
            if offset + length > region["app_bytes"]:
                raise ValueError("access overlaps private calendar synchronization SRAM")
            return {"memory": "sync", "offset": offset, "bytes": length}
        location = {"memory": region["memory"], "offset": offset, "bytes": length}
        if region["memory"] == "local":
            location["core_id"] = region["core_id"]
        elif "gm_domain_id" in region:
            location["gm_domain_id"] = region["gm_domain_id"]
        return location

    def resolve(self, row):
        self.check_live(row)
        if row["op"] not in ("read", "write"):
            raise ValueError(f"unknown memory operation {row['op']!r}")
        return {
            **self.location(_uint(row, "addr"), _uint(row, "bytes")),
            "actor": row["kind"],
            "op": row["op"],
            "monotonic_ns": _uint(row, "monotonic_ns"),
        }

    def dma(self, row, mode, home_domain):
        """Decode completed DMA payload using its two physical windows and row geometry."""
        self.check_live(row)
        rows, width, core = (_uint(row, k) for k in ("rows", "row_bytes", "issuer_core_id"))
        if not rows or not width:
            raise ValueError("empty DMA transfer")
        for side, op in (("src", "read"), ("dst", "write")):
            address, stride = _uint(row, side), _uint(row, side + "_stride_bytes")
            extent = (rows - 1) * stride + width
            location = self.location(address, extent)
            remote_core = location["memory"] == "local" and location["core_id"] != core
            if op == "read":
                home_gm = home_domain is not None and _window_id(location) == ("global", home_domain)
                if not (remote_core or home_gm):
                    raise ValueError("DMA source must be remote Core SRAM or home GM")
            elif location.get("core_id") != core:
                raise ValueError("DMA destination must be the issuing Core's application SRAM")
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
                "actor": "dma",
                "instruction": "DMA",
                "op": op,
                "issuer_core_id": core,
                "pe_id": _uint(row, "pe_id"),
                "request_id": _uint(row, "request_id"),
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
            raise ValueError("Tile logical size or base disagrees with its ranges")
        for prev, cur in zip(parts, parts[1:]):
            if _window_id(prev) != _window_id(cur) or prev["offset"] + prev["bytes"] > cur["offset"]:
                raise ValueError("Tile ranges overlap, are out of order, or cross a memory window")
        if parts[0]["memory"] == "sync":
            raise ValueError("synchronization traffic must be a sync record")
        event = {**parts[0], "bytes": total}
        if len(parts) > 1:
            event["ranges"] = [[p["offset"], p["bytes"]] for p in parts]
        return event


class _KernelRecords:
    def __init__(self, windows, detail, mode):
        self.windows = windows
        self.detail = detail
        self.mode = mode
        self.active = {}
        self.tiles = {}
        self.scopes = []
        self.accesses = []
        self.sync_accesses = []
        self.pe_records = 0
        self.tile_records = 0
        self.empty_calls = []

    def accept(self, row):
        self.windows.check_live(row)
        kind = row["kind"]
        lane = _uint(row, "issuer_core_id"), _uint(row, "pe_id")
        stamp = _uint(row, "monotonic_ns")
        if kind == "pe_begin":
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
            return
        scope = self.active.get(lane)
        if scope is None or stamp < scope["last_ns"]:
            raise ValueError(f"unmatched {kind} on {lane}")
        scope["last_ns"] = stamp
        for key in ("task_id", "block_idx"):
            if key in row and _uint(row, key) != scope[key]:
                raise ValueError(f"{kind} belongs to a different kernel on {lane}")
        if kind == "pe_end":
            if lane in self.tiles:
                raise ValueError("unfinished Tile operation at kernel exit")
            self.active.pop(lane)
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

    def begin_tile(self, lane, row, scope, stamp):
        instruction = row["op"]
        if lane in self.tiles or instruction not in PTO_MEMORY_INSTRUCTIONS:
            raise ValueError(f"invalid {instruction!r} instruction entry on {lane}")
        event = {k: scope[k] for k in ("issuer_core_id", "pe_id", "task_id", "block_idx")}
        event.update(actor="pe", instruction=instruction, monotonic_ns=stamp)
        if row["kind"] == "pto_begin":
            if "addr" in row:
                event["declared"] = self.windows.footprint(row)
        else:
            if instruction not in {"TLOAD", "TSTORE"}:
                raise ValueError(f"invalid legacy Tile entry {instruction!r}")
            event.update(self.windows.footprint(row), op="read" if instruction == "TLOAD" else "write")
        if self.detail == "operands":
            event["operands"] = []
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
        self.sync_accesses.append(event)
        scope["last_ns"] = end

    def finish_pto(self, lane, row, stamp):
        call = self.tiles.pop(lane, None)
        if call is None or "op" in call:
            raise ValueError("unmatched PTO exit")
        call.update(pto_call=self.tile_records, end_ns=stamp)
        self.tile_records += 1
        declared = call.pop("declared", None)
        by_window = {}
        for operand in call.pop("operands", []):
            key = (*_window_id(operand), operand["op"])
            by_window.setdefault(key, []).append({k: operand[k] for k in ("offset", "bytes", "monotonic_ns", "pc")})
        if self.mode == "all" and not row["groups"]:
            self.empty_calls.append(call)
        seen = set()
        for group in row["groups"]:
            part = self.windows.footprint(group)
            key = (*_window_id(part), group["op"])
            if key in seen or key[2] not in {"read", "write"}:
                raise ValueError("duplicate or invalid PTO window/direction group")
            seen.add(key)
            source = group["footprint_source"]
            if source != "observed" and not (self.detail == "tile_only" and source == "declared"):
                raise ValueError("invalid PTO footprint source")
            part.update(call, op=key[2], footprint_source=source)
            if declared is not None and key == (
                *_window_id(declared),
                "read" if call["instruction"] == "TLOAD" else "write",
            ):
                part["logical_bytes"] = declared["bytes"]
            self.finish_counts(part, group, by_window.pop(key, []), stamp)
            self.accesses.append(part)
        if by_window:
            raise ValueError("PTO operands without a matching window/direction summary")

    def finish_tile(self, lane, row, stamp):
        tile = self.tiles.pop(lane, None)
        if tile is None or "op" not in tile or stamp < tile["monotonic_ns"]:
            raise ValueError("unmatched Tile end")
        self.finish_counts(tile, row, tile.get("operands", []), stamp)
        tile["end_ns"] = stamp
        self.accesses.append(tile)
        self.tile_records += 1

    def finish_counts(self, tile, row, details, stamp):
        if self.detail == "tile_only":
            if row["measured_bytes"] is not None or row["operand_count"] is not None:
                raise ValueError("Tile-only capture cannot report measured operands")
        else:
            measured, count = _uint(row, "measured_bytes"), _uint(row, "operand_count")
            if (not count) != (not measured) or count > measured:
                raise ValueError("inconsistent Tile byte and operand counts")
            if self.detail == "operands":
                tile["operands"] = details
                if sum(p["bytes"] for p in details) != measured or len(details) != count:
                    raise ValueError("Tile operands differ from its measured summary")
                if any(p["monotonic_ns"] > stamp for p in details):
                    raise ValueError("operand after Tile exit")
                if "pto_call" in tile:
                    # The union can be smaller than traffic when an address is visited repeatedly.
                    spans = []
                    for part in sorted(details, key=lambda item: item["offset"]):
                        lo, hi = part["offset"], part["offset"] + part["bytes"]
                        if spans and lo <= spans[-1][1]:
                            spans[-1][1] = max(hi, spans[-1][1])
                        else:
                            spans.append([lo, hi])
                    if [[lo, hi - lo] for lo, hi in spans] != tile.get("ranges", [[tile["offset"], tile["bytes"]]]):
                        raise ValueError("PTO operand coverage differs from its summary")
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
            self.accesses.append(event)
            return
        tile = self.tiles[lane]
        if self.detail != "operands":
            raise ValueError("unexpected machine operand in summarized Tile")
        if "op" not in tile:
            tile["operands"].append(event)
            return
        if event["op"] != tile["op"] or _window_id(event) != _window_id(tile):
            raise ValueError("Tile operand has inconsistent direction or window")
        offset, size = event["offset"], event["bytes"]
        ranges = tile.get("ranges", [[tile["offset"], tile["bytes"]]])
        if event["monotonic_ns"] < tile["monotonic_ns"] or not any(
            start <= offset and offset + size <= start + length for start, length in ranges
        ):
            raise ValueError("operand outside Tile footprint or time")
        tile["operands"].append({k: event[k] for k in ("offset", "bytes", "monotonic_ns", "pc")})


def _access_locality(access, home_domain):
    if access["actor"] == "host":
        return "host"
    if access["memory"] == "global":
        return "remote" if access.get("gm_domain_id", home_domain) != home_domain else "global"
    return "local" if access["core_id"] == access["issuer_core_id"] else "remote"


def resolve_records(lines):  # noqa: PLR0912
    windows = _Windows()
    header = None
    counts = None
    host_records = dma_records = dma_accesses = 0
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            kind = row["kind"]
            if counts is not None:
                raise ValueError("records after capture end")
            if header is None:
                if kind != "capture" or row["version"] != 2:
                    raise ValueError("expected a WSE memory capture header")
                if row["mode"] not in ("all", "remote"):
                    raise ValueError("unknown memory capture mode")
                capture_id = row["capture_id"]
                if not isinstance(capture_id, str) or uuid.UUID(hex=capture_id).hex != capture_id:
                    raise ValueError("invalid WSE memory capture ID")
                detail = row["tile_detail"]
                if detail not in ("semantic", "operands", "tile_only"):
                    raise ValueError("unknown Tile capture detail")
                tasks = selected_tasks(row)
                kernel = _KernelRecords(windows, detail, row["mode"])
                header = row
            elif kind == "window":
                windows.add(row)
            elif kind in ("pe_begin", "pe_end", "pe", "tile_begin", "tile_end", "pto_begin", "pto_end", "sync"):
                if kind == "pe_begin" and tasks and _uint(row, "task_id") not in tasks:
                    raise ValueError("kernel invocation outside selected tasks")
                kernel.accept(row)
            elif kind == "host":
                kernel.accesses.append(windows.resolve(row))
                host_records += 1
            elif kind == "dma":
                if tasks:
                    raise ValueError("cannot attribute DMA completion to selected tasks")
                operations = list(windows.dma(row, header["mode"], header.get("gm_domain_id")))
                kernel.accesses.extend(operations)
                dma_records += 1
                dma_accesses += len(operations)
            elif kind == "close":
                windows.check_live(row)
                if kernel.active:
                    raise ValueError("unfinished kernel scopes on Worker close")
                windows.closed = True
            elif kind == "end":
                raw = {"pe": kernel.pe_records, "host": host_records, "tile": kernel.tile_records}
                if dma_records or "dma_records" in row:
                    raw["dma"] = dma_records
                if header.get("sync_capture"):
                    raw["sync"] = len(kernel.sync_accesses)
                elif kernel.sync_accesses:
                    raise ValueError("unexpected sync records without sync capture")
                if any(_uint(row, key + "_records") != value for key, value in raw.items()):
                    raise ValueError("memory record counts differ from the collector footer")
                counts = {"pe": len(kernel.accesses) - host_records - dma_accesses, "host": host_records}
                if dma_accesses:
                    counts["dma"] = dma_accesses
            else:
                raise ValueError(f"unexpected record {row!r}")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"memory record {number}: {exc}") from exc
    if header is None or counts is None or not windows.closed:
        raise ValueError("incomplete capture: expected Worker windows, close and capture end")
    kernel.accesses.sort(key=lambda event: event["monotonic_ns"])
    remote_bytes = None if kernel.detail == "tile_only" else {"read": 0, "write": 0}
    for access in kernel.accesses:
        locality = _access_locality(access, header.get("gm_domain_id"))
        access["locality"] = locality
        if header["mode"] == "remote" and locality != "remote":
            raise ValueError(f"unexpected {locality} access in remote capture")
        if locality == "remote" and remote_bytes is not None:
            remote_bytes[access["op"]] += access.get("measured_bytes", access["bytes"])
    return {
        **(
            {
                "sync_accesses": sorted(kernel.sync_accesses, key=lambda r: r["monotonic_ns"]),
            }
            if header.get("sync_capture")
            else {}
        ),
        **({"empty_pto_calls": kernel.empty_calls} if kernel.empty_calls and header["mode"] == "all" else {}),
        **(
            {k: _uint(header, k) for k in ("device_id", "gm_domain_id", "backing_device", "backing_inode")}
            if "device_id" in header
            else {}
        ),
        "tile_detail": kernel.detail,
        **({"selected_tasks": sorted(tasks)} if tasks else {}),
        "raw_record_counts": raw,
        "remote_bytes": remote_bytes,
        "version": header["version"],
        "mode": header["mode"],
        "capture_id": header["capture_id"],
        "backend": "DynamoRIO",
        "complete": True,
        "record_counts": counts,
        "kernel_scopes": kernel.scopes,
        "clock": "CLOCK_MONOTONIC",
        "windows": windows.regions,
        "accesses": kernel.accesses,
    }


def _gm_extent(window):
    return tuple(_uint(window, key) for key in ("gm_domain_id", "backing_offset", "bytes"))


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
            if sorted(map(_gm_extent, windows)) != sorted(map(_gm_extent, layout["global_memory_windows"])):
                raise ValueError(f"captured GM windows differ from Device {device} layout")
        if stream["gm_domain_id"] != gm["gm_domain_id"] or capacity != gm["bytes"]:
            raise ValueError(f"captured GM domain or capacity differs from Device {device} layout")


def convert(directory):
    children = sorted(directory.glob(RAW + ".*"))
    raw = directory / RAW
    if children:
        if raw.exists():
            raise ValueError("expected the chip processes of one local L3 Worker")
        devices = []
        for path in children:
            with path.open() as records:
                devices.append(resolve_records(records))
        devices.sort(key=lambda d: d["device_id"])
        if len({d["device_id"] for d in devices}) != len(devices):
            raise ValueError("repeated Device ID in chip process captures")
        _verify_device_layouts(directory, devices)
        first = devices[0]
        settings = ("capture_id", "mode", "tile_detail", "selected_tasks")
        if any(d.get(key) != first.get(key) for d in devices for key in settings):
            raise ValueError("chip process captures have different IDs or collection settings")
        capture = {key: first[key] for key in settings if key in first}
        capture["devices"] = devices
    else:
        with raw.open() as records:
            capture = resolve_records(records)
    tasks = selected_tasks(capture)
    if tasks:
        observed = {s["task_id"] for d in capture.get("devices", [capture]) for s in d["kernel_scopes"]}
        if missing := tasks - observed:
            raise ValueError(f"selected task IDs did not execute: {sorted(missing)}")
    output = directory / RESOLVED
    stream = tempfile.NamedTemporaryFile("w", dir=directory, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(capture, stream, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "remote"),
        help="memory accesses to capture (default: all)",
    )
    parser.add_argument(
        "--tile-detail",
        choices=("semantic", "operands", "tile_only"),
        help="summarize measured PTO operands (default), retain individual operands, or collect only PTO footprints",
    )
    parser.add_argument(
        "--task", action="append", type=int, help="capture PE memory and sync for this task ID (repeatable)"
    )
    parser.add_argument("--sync", action="store_true", help="capture executed synchronization SRAM word values")
    parser.add_argument("--drrun", default="drrun", help="DynamoRIO launcher")
    parser.add_argument("--client", type=Path, help="compiled WSE memory capture client")
    parser.add_argument("directory", type=Path, help="capture directory")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="optional workload command")
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if command:
        if not args.client:
            parser.error("a workload command requires --client")
        args.directory.mkdir(parents=True, exist_ok=True)
        raw = (args.directory / RAW).resolve()
        if raw.exists() or any(args.directory.glob(RAW + ".*")) or (args.directory / RESOLVED).exists():
            parser.error("choose a fresh output directory for a new capture")
        capture_id = uuid.uuid4().hex
        options = [str(raw), args.mode or "all", capture_id, args.tile_detail or "semantic"]
        if args.sync:
            options.append("sync")
        if args.task:
            if any(not 0 <= task < 2**32 for task in args.task):
                parser.error("--task requires an unsigned 32-bit task ID")
            options.extend(f"task={task}" for task in sorted(set(args.task)))
        env = {**os.environ, "SIMPLER_WSE_MEMORY_CAPTURE_ID": capture_id}
        # Keep generated blocks within DynamoRIO's size bound when both sides of a word instruction are instrumented.
        dbi = ["-max_bb_instrs", "48", "-disable_traces"] if args.sync else []
        subprocess.run(
            [args.drrun, "-no_follow_children", *dbi, "-c", str(args.client.resolve()), *options, "--", *command],
            env=env,
            check=True,
        )
    elif args.mode or args.tile_detail or args.sync or args.task:
        parser.error("capture options apply when launching a workload")
    print(convert(args.directory))


if __name__ == "__main__":
    main()
