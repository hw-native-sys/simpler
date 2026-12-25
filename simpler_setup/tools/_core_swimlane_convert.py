# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode A5 Core Swimlane captures into per-core records or Chrome traces."""

from __future__ import annotations

import argparse
import ctypes
import filecmp
import json
import logging
import os
import shutil
import struct
import sys
from collections.abc import Collection, Iterator
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import IO, BinaryIO

from ._runtime_dispatch import CALENDAR_MODEL, HBG_RUNTIME, TMR_RUNTIME, aicore_record_fields, execution_sequence

# The offline reader mirrors common/core_swimlane_profiling.h. The protocol test checks both.
TASK_BASE = 0x800
TASK_MASK = 0x3FF
TAIL_MARK = 0xF00
_TASK_COLOR_KEYS = "ABCD"
LANES = ("SCALAR", "VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "FIXP")
BUSY_COLUMNS = ["anchor_syscnt", "start_cycles", "end_cycles", "lane", "block_id", "clip_flags"]
MARK_COLUMNS = ["anchor_syscnt", "elapsed_cycles", "pipe", "mark_id", "block_id"]
CORE_FREQUENCY_FIELDS = {1: "aic_frequency_hz", 2: "aiv_frequency_hz"}
MAX_PHYSICAL_CORES = 108  # A5 PLATFORM_MAX_CORES bounds the native core-type array.
_CAPTURE_FILENAME = "core_swimlane.bin"
_CAPTURE_MAGIC = b"CSWIM002"
_CAPTURE_TRAILER = struct.Struct("<Q8s")
_MAX_METADATA_BYTES = 1 << 20  # Fixed-size fields for at most 108 physical cores.


def _all_complete(states: Collection[bool | None]) -> bool | None:
    if False in states:
        return False
    return True if states and None not in states else None


def _unsigned(value: int, bits: int) -> bool:
    return type(value) is int and 0 <= value < 1 << bits


def _uint64(metadata: dict, field: str, *, minimum: int = 0) -> int:
    value = metadata[field]
    if not _unsigned(value, 64) or value < minimum:
        raise ValueError(f"{field} out of range for uint64: {value}")
    return value


def _normalize_workers(cores: list[dict]) -> None:
    """Discard ambiguous Chip associations without losing physical data."""
    workers: dict[int, dict] = {}
    for core in cores:
        worker = core.get("worker_id")
        if worker is None:
            continue
        if type(worker) is not int or not 0 <= worker < MAX_PHYSICAL_CORES or not core["core_type"]:
            core["worker_id"] = None
        elif worker in workers:
            workers[worker]["worker_id"] = core["worker_id"] = None
        else:
            workers[worker] = core


def _read_capture(stream: BinaryIO) -> dict:
    file_size = stream.seek(0, os.SEEK_END)
    trailer_start = file_size - _CAPTURE_TRAILER.size
    if trailer_start < 0:
        raise ValueError("truncated Core Swimlane capture trailer")
    stream.seek(trailer_start)
    trailer = stream.read(_CAPTURE_TRAILER.size)
    if len(trailer) != _CAPTURE_TRAILER.size:
        raise ValueError("truncated Core Swimlane capture trailer")
    metadata_size, magic = _CAPTURE_TRAILER.unpack(trailer)
    if magic != _CAPTURE_MAGIC:
        raise ValueError("unsupported Core Swimlane capture format")
    if not 0 < metadata_size <= min(trailer_start, _MAX_METADATA_BYTES):
        raise ValueError("invalid Core Swimlane capture metadata length")
    payload_size = trailer_start - metadata_size
    stream.seek(payload_size)
    metadata = json.loads(stream.read(metadata_size))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("cores"), list) or not metadata["cores"]:
        raise ValueError("Core Swimlane capture has no core metadata")

    _uint64(metadata, "execution_sequence", minimum=1)
    _uint64(metadata, "recording_key", minimum=1)
    seen = set()
    remaining = payload_size
    for core in metadata["cores"]:
        core_id = core["physical_core_id"]
        if type(core_id) is not int or not 0 <= core_id < MAX_PHYSICAL_CORES:
            raise ValueError(f"physical core ID out of range: {core_id}")
        if core_id in seen:
            raise ValueError(f"duplicate physical core ID {core_id} in capture")
        core_type = core["core_type"]
        if type(core_type) is not int or core_type not in (0, 1, 2):
            raise ValueError(f"invalid core type for physical core {core_id}")
        size = core["raw_bytes"]
        if type(size) is not int or not 0 <= size <= remaining:
            raise ValueError(f"invalid raw byte count for physical core {core_id}: {size}")
        if size and core_type == 0:
            raise ValueError(f"core type missing for physical core {core_id} with raw data")
        remaining -= size
        seen.add(core_id)
    if remaining:
        raise ValueError(f"Core Swimlane capture has {remaining} unaccounted payload bytes")
    _normalize_workers(metadata["cores"])
    stream.seek(0)
    return metadata


def read_capture_metadata(path: Path) -> dict:
    """Read Core Swimlane capture metadata and validate the raw payload layout."""
    with path.open("rb") as stream:
        return _read_capture(stream)


def _decode_records(
    stream: BinaryIO, metadata: dict, decoder_library: Path, scratch: Path
) -> Iterator[tuple[dict, dict | None]]:
    library = ctypes.CDLL(str(decoder_library.resolve()))
    export = library.simpler_export_l0_event_records
    export.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    export.restype = ctypes.c_bool
    aic_hz = _uint64(metadata, "aic_frequency_hz")
    aiv_hz = _uint64(metadata, "aiv_frequency_hz")
    execution_sequence = _uint64(metadata, "execution_sequence")
    cores = metadata["cores"]
    core_types = (ctypes.c_uint32 * (max(core["physical_core_id"] for core in cores) + 1))()
    for core in cores:
        core_types[core["physical_core_id"]] = core["core_type"]

    for core in cores:
        size = core["raw_bytes"]
        if not size:
            yield core, None
            continue
        core_id = core["physical_core_id"]
        raw = scratch / f"core_{core_id}.bin"
        # The native decoder takes a directory of per-core raw files. Keep
        # only one core's input and records in the temporary directory at a time.
        with raw.open("wb") as dest:
            remaining = size
            while remaining:
                block = stream.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError(f"Core Swimlane capture truncated at physical core {core_id}")
                dest.write(block)
                remaining -= len(block)
        if not export(os.fsencode(scratch), execution_sequence, aic_hz, aiv_hz, core_types, len(core_types)):
            raise ValueError(f"raw Core Swimlane decode failed for physical core {core_id}")
        raw.unlink()
        records = scratch / f"core_{core_id}.events.json"
        data = json.loads(records.read_text(encoding="utf-8"))
        records.unlink()
        if data.get("format") != "simpler_a5_l0_events_v5":
            raise ValueError("incompatible Core Swimlane decoder library; use the A5 decoder built with this tool")
        if (
            data["physical_core_id"] != core_id
            or data["raw_file"] != raw.name
            or data["execution_sequence"] != execution_sequence
            or data["raw_bytes"] != size
            or data["core_frequency_hz"] != _uint64(metadata, CORE_FREQUENCY_FIELDS[core["core_type"]])
        ):
            raise ValueError(f"inconsistent Core Swimlane decoder output for physical core {core_id}")
        data["core_type"] = "AIC" if core["core_type"] == 1 else "AIV"
        if data.get("busy_interval_columns") != BUSY_COLUMNS or data.get("mark_columns") != MARK_COLUMNS:
            raise ValueError(f"unsupported Core Swimlane columns for physical core {core_id}")
        yield core, data
        del data


def _is_task_mark(lane: int, mark: int) -> bool:
    return lane == 0 and TASK_BASE <= mark <= TASK_BASE + TASK_MASK


def _local_task_pairs(boundaries: Iterator[tuple[int, int]]) -> Iterator[tuple[int, int, int]]:
    # A lost edge leaves a singleton. A longer run is ambiguous after wraparound.
    for mark, group in groupby(boundaries, key=lambda item: item[1]):
        times = [t for t, _ in group]
        if len(times) == 2 and times[0] < times[1]:
            yield times[0], times[1], mark & TASK_MASK


def _trace_task_ids(data: dict) -> dict[int, int]:
    """Map only whole, unclipped pipe intervals to a local dispatch in the same trusted segment."""
    result = {}
    busy_begin = mark_begin = 0
    for segment in data["segment_ends"]:
        mark_end = segment.get("valid_mark_end", segment["mark_end"])
        pairs = _local_task_pairs(
            (t, mark) for _, t, lane, mark, _ in data["marks"][mark_begin:mark_end] if _is_task_mark(lane, mark)
        )
        pair = next(pairs, None)
        # The decoder emits intervals in closing order, even when several pipes overlap.
        for index in range(busy_begin, segment.get("valid_busy_end", segment["busy_end"])):
            _, start, end, _, _, flags = data["busy_intervals"][index]
            while pair and end > pair[1]:
                pair = next(pairs, None)
            if pair is None:
                break
            if not flags and pair[0] <= start < end:
                result[index] = pair[2]
        busy_begin, mark_begin = segment["busy_end"], segment["mark_end"]
    return result


def _core_events(data: dict, sys_hz: int, core_hz: int, task_marks: bool) -> tuple[list[dict], list[dict]]:
    core_id = data["physical_core_id"]
    anchored, relative = [], []
    task_ids = _trace_task_ids(data) if task_marks else {}
    for index, (anchor, start, end, lane, block_id, flags) in enumerate(data["busy_intervals"]):
        if not 0 <= lane < len(LANES) or end < start or (anchor is None) != (block_id is None):
            raise ValueError(f"invalid busy interval for physical core {core_id}")
        args = {"physical_core_id": core_id, "clip_flags": flags}
        name = LANES[lane]
        if index in task_ids:
            low = task_ids[index]
            args.update(pipe=name, dispatch_low10=low)
            # Perfetto strips digits from slice names before selecting colors.
            color_key = _TASK_COLOR_KEYS[(low - 1) % len(_TASK_COLOR_KEYS)]
            name = f"Task {low} [{color_key}]"
        timestamp = start * 1_000_000 / core_hz
        if anchor is not None:
            args["block_id"] = block_id
            timestamp += anchor * 1_000_000 / sys_hz
        event = {
            "ph": "X",
            "cat": "a5.core_swimlane",
            "name": name,
            "pid": 100000 + core_id,
            "tid": lane,
            "ts": timestamp,
            "dur": (end - start) * 1_000_000 / core_hz,
            "args": args,
        }
        (relative if anchor is None else anchored).append(event)
    for anchor, cycles, pipe, mark_id, block in data["marks"]:
        if not 0 <= pipe < len(LANES) or not 0 <= mark_id < 4096 or (anchor is None) != (block is None):
            raise ValueError(f"invalid mark for physical core {core_id}")
        if task_marks and (_is_task_mark(pipe, mark_id) or (pipe == 0 and mark_id == TAIL_MARK)):
            continue
        ts = (anchor or 0) * 1_000_000 / sys_hz + cycles * 1_000_000 / core_hz
        args = {
            "physical_core_id": core_id,
            "pipe": LANES[pipe],
            "mark_id": mark_id,
            "elapsed_cycles": cycles,
        }
        if block is not None:
            args["block_id"] = block
        stamp = {
            "pid": 100000 + core_id,
            "tid": len(LANES),
            "ph": "i",
            "s": "t",
            "cat": "a5.mark_stamp",
            "name": str(mark_id),
            "ts": ts,
            "args": args,
        }
        events = relative if anchor is None else anchored
        events.append(stamp)
    return anchored, relative


def _capture_metadata(capture: dict, sys_hz: int) -> dict:
    continuous = capture.get("capture_mode") == "continuous"
    incomplete_cores = sorted(
        core["physical_core_id"]
        for core in capture["cores"]
        if core.get("capture_complete") is False
        or core.get("capture_error", 0) != 0
        or (core.get("run_retired") != 1 if continuous else core.get("producer_stopped", 1) != 1)
    )
    transport_complete = False if incomplete_cores else capture.get("raw_transport_complete")
    metadata = {
        "format": "simpler_a5_core_swimlane_v2",
        "execution_sequence": _uint64(capture, "execution_sequence"),
        "recording_key": _uint64(capture, "recording_key"),
        "system_counter_frequency_hz": sys_hz,
        "capture_complete": capture.get("capture_complete"),
        "raw_transport_complete": transport_complete,
        "incomplete_capture_cores": incomplete_cores,
        "data_missing": bool(incomplete_cores),
    }
    if continuous:
        metadata["capture_mode"] = "continuous"
        metadata["range_semantics"] = capture.get("range_semantics")
    return metadata


def _trace_metadata(metadata: dict, decode_complete: bool | None, untimed_cores: list[int]) -> dict:
    return {
        **metadata,
        "capture_complete": _all_complete(
            (metadata["capture_complete"], metadata["raw_transport_complete"], decode_complete, not untimed_cores)
        ),
        "decode_complete": decode_complete,
        "untimed_cores": sorted(untimed_cores),
    }


def _write_trace(stream: IO[str], events: list[dict], metadata: dict) -> None:
    json.dump({"traceEvents": events, "metadata": metadata}, stream, separators=(",", ":"))
    stream.write("\n")


def _publish_trace(output: Path, events: list[dict], metadata: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
    )
    temp_path = Path(temp.name)
    try:
        with temp:
            _write_trace(temp.file, events, metadata)
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)


def _process_name(metadata: dict, core_id: int, domain: str) -> dict:
    worker = metadata["worker_id"]
    if worker is not None:
        label = f"{worker} (physical {core_id}, {domain})"
    else:
        label = f"physical {core_id} ({domain})"
    return {
        "ph": "M",
        "name": "process_name",
        "pid": 100000 + core_id,
        "tid": 0,
        "args": {"name": f"A5 {metadata['core_type']} {label}"},
    }


def _track_metadata(events: list[dict], metadata: dict, core_id: int, domain: str) -> list[dict]:
    process_name = _process_name(metadata, core_id, domain)
    track_metadata = [process_name]
    for tid in dict.fromkeys(event["tid"] for event in events):
        name = "mark_stamp" if tid == len(LANES) else LANES[tid]
        track_metadata.append(
            {"ph": "M", "name": "thread_name", "pid": process_name["pid"], "tid": tid, "args": {"name": name}}
        )
    return track_metadata


def _write_core_trace(
    path: Path, events: list[dict], metadata: dict, core_id: int, core_hz: int, *, relative: bool
) -> None:
    events.sort(key=lambda event: (event["ts"], event["tid"]))
    domain = "core_relative" if relative else "device_syscnt"
    metadata = {**metadata, "physical_core_id": core_id, "core_frequency_hz": core_hz, "clock_domain": domain}
    if relative:
        metadata["relative_origin"] = "first_timed_record"
    track_metadata = _track_metadata(events, metadata, core_id, domain)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        _write_trace(stream, [*track_metadata, *events], metadata)


def _publish_once(path: Path, target: Path) -> bool:
    """Allow identical retries without replacing another capture's output."""
    try:
        os.link(path, target)
    except FileExistsError:
        return not target.is_symlink() and target.is_file() and filecmp.cmp(path, target, shallow=False)
    return True


def _publish_core_traces(files: list[Path], directory: Path) -> None:
    # An execution owns an immutable capture. A retry may find traces published before an interruption.
    directory.mkdir(exist_ok=True)
    conflicts = []
    for path in files:
        target = directory / path.name
        if not _publish_once(path, target):
            conflicts.append(str(target))
    if conflicts:
        raise ValueError(f"Core Swimlane trace paths already in use: {', '.join(conflicts)}")


def _publish_offline(output: Path, directory: Path, events: list[dict], metadata: dict, anchored: bool) -> Path | None:
    relative_dir = None
    if any(directory.iterdir()):
        relative_dir = directory.with_name(directory.name[1:])
        directory.rename(relative_dir)
    try:
        if anchored or relative_dir is None:
            events.sort(key=lambda event: (event.get("ts", -1), event["pid"], event["tid"]))
            _publish_trace(output, events, metadata | {"clock_domain": "device_syscnt"})
    except BaseException:
        if relative_dir is not None:
            shutil.rmtree(relative_dir, ignore_errors=True)
        raise
    return relative_dir


def _check_calendar_bindings(chip: dict, workers: dict, tasks: dict) -> None:
    """Exclude both sides of a conflict with an AICore's own Calendar stream."""
    scheduler = chip.get("scheduler_records", {})
    if not isinstance(scheduler, dict):
        raise ValueError("invalid Calendar scheduler records")
    owners = {core["physical_core_id"]: worker for worker, core in workers.items()}
    for stream in scheduler.get("streams", []):
        if "physical_core_id" not in stream:
            continue
        worker = stream["worker_id"]
        physical = stream["physical_core_id"]
        if not _unsigned(worker, 32) or not _unsigned(physical, 32):
            raise ValueError("invalid Calendar worker binding")
        owner = owners.get(physical)
        if owner != worker:
            tasks.pop(owner, None)
            tasks.pop(worker, None)
        elif worker in tasks and stream["core_type"] != chip["metadata"]["core_types"][worker]:
            tasks.pop(worker)


def _read_chip_tasks(capture_path: Path, capture: dict) -> dict[int, list]:
    """Only marked cores with a verified worker binding can use the sibling Chip file."""
    workers = {
        core["worker_id"]: core
        for core in capture["cores"]
        if core.get("task_marks") is True and core.get("worker_id") is not None
    }
    if not workers:
        return {}
    capture_path = capture_path.resolve()
    if capture_path.parent.name != "core_swimlane":
        return {}
    path = capture_path.parent.parent / "chip_swimlane_records.json"
    try:
        chip = json.loads(path.read_bytes())
        metadata = chip["metadata"]
        producer = (metadata["runtime"], metadata.get("scheduler_model"))
        calendar = producer == (HBG_RUNTIME, CALENDAR_MODEL)
        if not calendar and producer != (TMR_RUNTIME, None):
            raise ValueError("unsupported Chip task format")
        collection = metadata["collection"]
        end = collection["execution_end"]
        if (
            collection["verdict"] != "published"
            or _uint64(end, "status") != 0
            or _uint64(end, "dropped_records") != 0
            or execution_sequence(metadata) != capture["execution_sequence"]
            or _uint64(end, "recording_key") != capture["recording_key"]
        ):
            raise ValueError("incomplete Chip capture or different execution")
        types = metadata["core_types"]
        if not isinstance(types, list) or not isinstance(chip["aicore_tasks"], list):
            raise ValueError("invalid Chip core types or tasks")
        tasks = {
            worker: []
            for worker, core in workers.items()
            if worker < len(types) and types[worker] == {1: "aic", 2: "aiv"}[core["core_type"]]
        }
        if calendar:
            _check_calendar_bindings(chip, workers, tasks)
        for index, row in enumerate(chip["aicore_tasks"]):
            aicore_record_fields(row, calendar, index)
            worker, token, reg = row[:3]
            if not _unsigned(worker, 64) or not _unsigned(token, 64) or not _unsigned(reg, 32):
                raise ValueError("invalid Chip task")
            if worker in tasks:
                tasks[worker].append(row)
        return tasks
    except FileNotFoundError:
        return {}  # Core-only captures have no sibling Chip file.
    except (KeyError, OSError, TypeError, ValueError) as error:
        logging.getLogger(__name__).warning("Skipping Core task association with %s: %s", path, error)
        return {}


def _mark_positions(expected: list[int], observed: list[int], reverse: bool) -> list[int]:
    """Greedy subsequence alignment gives the earliest or latest possible index of each MARK."""
    indices = range(len(expected))
    remaining = iter(reversed(indices) if reverse else indices)
    result = []
    for mark in reversed(observed) if reverse else observed:
        for index in remaining:
            if expected[index] == mark:
                result.append(index)
                break
        else:
            return []
    if reverse:
        result.reverse()
    return result


def _add_task_intervals(segments: list[dict], tasks: list | None) -> dict:
    """Keep local cycle spans separate from verified Chip task identities."""
    stamps = []
    for segment in segments:
        events = segment["events"]
        boundaries = ((t, mark) for lane, t, mark in events["marks"] if _is_task_mark(lane, mark))
        if tasks is None:
            pairs = _local_task_pairs((int(t), mark) for t, mark in boundaries)
            events["local_task_intervals"] = [[str(start), str(end), low] for start, end, low in pairs]
        else:
            events["task_intervals"] = []
            stamps.extend((events, t, mark) for t, mark in boundaries)

    if tasks is None:
        return {"status": "unavailable", "expected": None, "matched": 0}

    conflict = {"status": "conflict", "expected": len(tasks), "matched": 0}
    tasks.sort(key=lambda row: row[3])
    if len({row[2] for row in tasks}) != len(tasks) or any(a[4] > b[3] for a, b in zip(tasks, tasks[1:])):
        return conflict
    expected = [TASK_BASE | (row[2] & TASK_MASK) for row in tasks for _ in range(2)]
    observed = [mark for _, _, mark in stamps]
    # A missing boundary can make a singleton look like either end of a pair.
    # Only equal forward/backward indices identify the same endpoint in every alignment.
    if observed == expected:
        positions = range(len(expected))
    else:
        left = _mark_positions(expected, observed, False)
        if observed and not left:
            return conflict
        right = _mark_positions(expected, observed, True)
        positions = [a if a == b else -1 for a, b in zip(left, right)]

    matched = 0
    for i, pos in enumerate(positions):
        if pos < 0 or pos % 2 or i + 1 == len(positions) or positions[i + 1] != pos + 1:
            continue
        events, start, _ = stamps[i]
        other, end, _ = stamps[i + 1]
        if events is other and int(start) < int(end):
            _, token, reg, *_ = tasks[pos // 2]
            events["task_intervals"].append([start, end, reg, str(token)])
            matched += 1
    status = "complete" if matched == len(tasks) else "partial" if matched else "unmatched"
    return {"status": status, "expected": len(tasks), "matched": matched}


def _frequency(hz: int) -> int | None:
    if not _unsigned(hz, 53):
        raise ValueError(f"invalid frequency: {hz}")
    return hz or None


def _segment(boundary: dict, busy: list, marks: list, hz: int | None, quality: str) -> dict:
    anchor, block = boundary["anchor_syscnt"], boundary["block_id"]
    if not ((anchor is None and block is None) or (_unsigned(anchor, 64) and _unsigned(block, 16))):
        raise ValueError("invalid START_STAMP")
    for a, start, end, lane, b, flags in busy:
        if (a, b) != (anchor, block) or not (_unsigned(lane, 3) and lane < len(LANES) and _unsigned(flags, 2)):
            raise ValueError("invalid busy interval")
        if not (_unsigned(start, 64) and _unsigned(end, 64) and start <= end):
            raise ValueError("invalid busy interval cycles")
    for a, cycles, lane, mark, b in marks:
        if (a, b) != (anchor, block) or not (_unsigned(lane, 3) and lane < len(LANES)):
            raise ValueError("invalid mark")
        if not (_unsigned(cycles, 64) and _unsigned(mark, 12)):
            raise ValueError("invalid mark cycles or ID")
    # The decoder emits intervals when they close. Overlapping pipes can close out of start order.
    busy.sort(key=lambda row: row[1])
    # First and last decoded timestamps, including MARKs and idle STATE samples.
    window = boundary["cycle_range"]
    return {
        "anchor_syscnt": str(anchor) if anchor is not None else None,
        "block_id": block,
        "core_frequency_hz": hz,
        "frequency_source": "rated" if hz else "unknown",
        "quality": quality,
        "observed_ranges": [[str(window[0]), str(window[1])]] if window else [],
        "events": {
            "busy_intervals": [[lane, str(start), str(end), flags] for _, start, end, lane, _, flags in busy],
            "marks": [[lane, str(t), mark] for _, t, lane, mark, _ in marks],
        },
    }


def _segments(decoded: dict, captured: bool | None) -> list[dict]:
    if "segment_ends" not in decoded:
        raise ValueError("missing segment boundaries; rebuild the A5 decoder library")
    hz = _frequency(decoded["core_frequency_hz"])
    busy, marks = decoded["busy_intervals"], decoded["marks"]
    segments = []
    begin = mark_begin = 0
    for boundary in decoded["segment_ends"]:
        end, mark_end = boundary["busy_end"], boundary["mark_end"]
        valid = boundary.get("valid_busy_end", end)
        valid_marks = boundary.get("valid_mark_end", mark_end)
        if not (begin <= valid <= end <= len(busy) and mark_begin <= valid_marks <= mark_end <= len(marks)):
            raise ValueError("invalid decoder segment boundary")
        # Unreliable suffixes remain in the diagnostic trace only.
        intervals = busy[begin:valid]
        intervals.extend(boundary.get("clipped_tail", []))
        if intervals or valid_marks > mark_begin or boundary["cycle_range"]:
            quality = "complete" if captured is True else "unknown"
            if "clipped_tail" in boundary:
                quality = "partial"
            segments.append(_segment(boundary, intervals, marks[mark_begin:valid_marks], hz, quality))
        begin, mark_begin = end, mark_end
    if begin != len(busy) or mark_begin != len(marks):
        raise ValueError("missing decoder segment boundary")
    return segments


def _core_document(capture: dict, core: dict, decoded: dict | None) -> dict:
    retired = "run_retired" if capture.get("capture_mode") == "continuous" else "producer_stopped"
    captured = core.get("capture_complete")
    if captured is not None and not isinstance(captured, bool):
        logging.getLogger(__name__).warning("Invalid capture_complete for physical core %s", core["physical_core_id"])
        captured = None
    if core.get("capture_error", 0) or core.get(retired) == 0:
        captured = False
    elif core.get(retired) != 1 and captured is not False:
        captured = None
    valid = decoded["stats"]["structurally_complete"] if decoded is not None else None
    segments = _segments(decoded, captured) if decoded is not None else []
    if segments:
        status = "data"
    elif captured is False or valid is False:
        status = "failed"
    else:
        status = "empty" if captured else "unknown"
    return {
        "format": "core_swimlane",
        "version": 1,
        "metadata": {
            "platform": "a5",
            "worker_id": core.get("worker_id"),
            "physical_core_id": core["physical_core_id"],
            "core_type": {1: "aic", 2: "aiv"}.get(core["core_type"]),
            "system_counter_frequency_hz": _frequency(capture["system_counter_frequency_hz"]),
            "lanes": LANES,
            "collection": {
                "execution_end": {
                    "recording_key": str(capture["recording_key"]),
                    "sequence": str(capture["execution_sequence"]),
                },
                "status": status,
                "capture_complete": captured,
                "decode_complete": valid,
            },
        },
        "segments": segments,
    }


def _publish_records(directory: Path, capture: dict, core: dict, decoded: dict | None, chip_tasks: dict) -> bool:
    """Atomically publish a single core without replacing a different result on retry."""
    document = _core_document(capture, core, decoded)
    if core.get("task_marks") is True:
        for segment in document["segments"]:
            events = segment["events"]
            events["marks"] = [m for m in events["marks"] if m[0] != 0 or m[2] != TAIL_MARK]
        tasks = chip_tasks.get(core.get("worker_id"))
        document["metadata"]["task_match"] = _add_task_intervals(document["segments"], tasks)
    if core["core_type"] == 0 and document["metadata"]["collection"]["status"] == "empty":
        return False  # No physical core was bound to this slot.
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"ide_core_{core['physical_core_id']}.swimlane.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, prefix=f".{target.name}.") as temp:
        json.dump(document, temp.file, separators=(",", ":"))
        temp.flush()
        if not _publish_once(Path(temp.name), target):
            raise ValueError(f"records path already in use: {target}")
    return True


def export_records(capture_path: Path, directory: Path, decoder_library: Path) -> int:
    """Decode each physical core once. The exchange format also supports untimed captures."""
    count = 0
    errors = []
    with capture_path.open("rb") as stream, TemporaryDirectory(prefix="core-swimlane-") as scratch:
        capture = _read_capture(stream)
        chip_tasks = _read_chip_tasks(capture_path, capture)
        for core, decoded in _decode_records(stream, capture, decoder_library, Path(scratch)):
            try:
                count += _publish_records(directory, capture, core, decoded, chip_tasks)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                errors.append(f"core {core['physical_core_id']}: {error}")
    if errors:
        raise ValueError("; ".join(errors))
    return count


def convert(capture_path: Path, output: Path | None, decoder_library: Path) -> tuple[int | None, int, Path | None]:
    """SceneTest publishes per-core records and traces. Offline trace conversion merges anchored events."""
    anchored_events: list[dict] = []
    decode_statuses: list[bool | None] = []
    have_anchored_time = False
    anchored_count = relative_count = 0
    relative_dir = None
    destination = capture_path.parent if output is None else output.parent
    destination.mkdir(parents=True, exist_ok=True)
    with (
        capture_path.open("rb") as stream,
        TemporaryDirectory(prefix="core-swimlane-") as scratch,
        TemporaryDirectory(dir=destination, prefix=f".{output.stem if output else 'core_swimlane'}.relative-") as stage,
    ):
        capture = _read_capture(stream)
        sys_hz = _uint64(capture, "system_counter_frequency_hz", minimum=1)
        capture_metadata = _capture_metadata(capture, sys_hz)
        untimed_cores = [
            core["physical_core_id"]
            for core in capture["cores"]
            if core["raw_bytes"] and not _uint64(capture, CORE_FREQUENCY_FIELDS[core["core_type"]])
        ]
        directory = Path(stage)
        chip_tasks = _read_chip_tasks(capture_path, capture) if output is None else {}
        for core, records in _decode_records(stream, capture, decoder_library, Path(scratch)):
            if output is None:
                try:
                    _publish_records(destination / "records", capture, core, records, chip_tasks)
                except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                    logging.getLogger(__name__).warning(
                        "Could not export Core Swimlane records for core %s: %s", core["physical_core_id"], error
                    )
            if records is None:
                continue
            stats = records["stats"]
            decode_complete = stats["structurally_complete"]
            decode_statuses.append(decode_complete)
            core_id = records["physical_core_id"]
            core_hz = records["core_frequency_hz"]
            if not core_hz:
                continue
            # Hidden runtime MARKs still establish the relative clock of an unanchored prefix.
            has_relative = stats["relative_states"] > 0 or any(mark[0] is None for mark in records["marks"])
            has_anchored = stats["start_stamps"] > 0 or not has_relative
            anchored, relative = _core_events(records, sys_hz, core_hz, core.get("task_marks") is True)
            metadata = _trace_metadata(capture_metadata, decode_complete, untimed_cores)
            metadata["core_type"] = records["core_type"]
            metadata["worker_id"] = core.get("worker_id")
            path = directory / f"perfetto_core_{core_id}.json"
            if output is not None:
                if anchored:
                    anchored_events.extend(_track_metadata(anchored, metadata, core_id, "device_syscnt"))
                anchored_events.extend(anchored)
                have_anchored_time |= stats["start_stamps"] > 0
            elif has_anchored:
                _write_core_trace(path, anchored, metadata, core_id, core_hz, relative=False)
                path = path.with_suffix(".relative.json")
            if has_relative:
                _write_core_trace(path, relative, metadata, core_id, core_hz, relative=True)
            anchored_count += len(anchored)
            relative_count += len(relative)

        if untimed_cores and len(untimed_cores) == len(decode_statuses):
            raise ValueError("core frequency unavailable for all exported cores; cannot convert core cycles to time")

        metadata = _trace_metadata(capture_metadata, _all_complete(decode_statuses), untimed_cores)
        if output is None:
            _publish_core_traces(list(directory.iterdir()), destination / "perfetto")
        else:
            relative_dir = _publish_offline(output, directory, anchored_events, metadata, have_anchored_time)
            if relative_dir and not have_anchored_time:
                anchored_count = None

    if metadata["capture_complete"] is False:
        _warn_incomplete_capture(metadata)
    return anchored_count, relative_count, relative_dir


def _warn_incomplete_capture(metadata: dict) -> None:
    details = []
    if metadata["incomplete_capture_cores"]:
        details.append(f"incomplete capture cores: {metadata['incomplete_capture_cores']}")
    if metadata["untimed_cores"]:
        details.append(f"core frequency unavailable for cores: {metadata['untimed_cores']}")
    suffix = f" ({'; '.join(details)})" if details else ""
    print(f"core_swimlane convert: warning: capture incomplete{suffix}", file=sys.stderr)


def render_captures(executions: list[Path], runtime: str) -> None:
    """Render the Core Swimlane files published for a single scene case."""
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    decoder = None
    for execution in executions:
        capture = execution / "core_swimlane" / _CAPTURE_FILENAME
        try:
            if not capture.is_file():
                continue
            if decoder is None:
                decoder = RuntimeBuilder("a5").get_binaries(runtime).host_path
            convert(capture, None, decoder)
        except Exception as error:  # noqa: BLE001 -- preserve case failures and process the remaining captures
            logging.getLogger(__name__).warning("Could not render Core Swimlane capture %s: %s", capture, error)


def convert_main(argv: list[str]) -> None:
    default_trace = Path("perfetto/perfetto_core_swimlane.json")
    parser = argparse.ArgumentParser(
        prog="python -m simpler_setup.tools.core_swimlane convert",
        description="Convert an A5 Core Swimlane capture to Perfetto traces or compact per-core records.",
    )
    parser.add_argument("--records", action="store_true", help="write ide_core_<id>.swimlane.json files for the IDE")
    parser.add_argument("capture", type=Path, help="core_swimlane.bin or its containing directory")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=f"trace path (default: {default_trace}) or --records directory (default: records/)",
    )
    parser.add_argument("--decoder-library", type=Path, required=True, help="A5 libhost_runtime.so with the decoder")
    args = parser.parse_args(argv)
    capture = args.capture / _CAPTURE_FILENAME if args.capture.is_dir() else args.capture
    try:
        if args.records:
            directory = args.output or capture.parent / "records"
            count = export_records(capture, directory, args.decoder_library)
            print(f"wrote {count} per-core records files in {directory}")
            return
        output = args.output or capture.parent / default_trace
        if output.resolve() == capture.resolve():
            raise ValueError("trace output must differ from the capture file")
        anchored_count, relative_count, relative_dir = convert(capture, output, args.decoder_library)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"core_swimlane convert: {error}\n")
    if anchored_count is not None:
        print(f"wrote {anchored_count} Core Swimlane events to {output}")
    if relative_dir is not None:
        print(f"wrote {relative_count} Core Swimlane events to per-core relative traces in {relative_dir}")
