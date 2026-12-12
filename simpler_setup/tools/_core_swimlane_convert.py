# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode an A5 Core Swimlane capture offline and write Chrome traces."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import sys
from collections.abc import Collection, Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import IO, BinaryIO

LANES = ("SCALAR", "VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "FIXP")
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


def _uint64(metadata: dict, field: str, *, minimum: int = 0) -> int:
    value = metadata[field]
    if type(value) is not int or not minimum <= value < 2**64:
        raise ValueError(f"{field} out of range for uint64: {value}")
    return value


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
    stream.seek(0)
    return metadata


def read_capture_metadata(path: Path) -> dict:
    """Read Core Swimlane capture metadata and validate the raw payload layout."""
    with path.open("rb") as stream:
        return _read_capture(stream)


def _decode_records(stream: BinaryIO, metadata: dict, decoder_library: Path, scratch: Path) -> Iterator[dict]:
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
        if data.get("format") != "simpler_a5_l0_events_v3":
            raise ValueError("incompatible Core Swimlane decoder library; use the A5 decoder built with this tool")
        if (
            data["physical_core_id"] != core_id
            or data["raw_file"] != raw.name
            or data["execution_sequence"] != execution_sequence
            or data["raw_bytes"] != size
            or data["core_frequency_hz"] != _uint64(metadata, CORE_FREQUENCY_FIELDS[core["core_type"]])
        ):
            raise ValueError(f"inconsistent Core Swimlane decoder output for physical core {core_id}")
        yield data


def _timed_intervals(data: dict, sys_hz: int, core_hz: int) -> tuple[list[dict], list[dict]]:
    core_id = data["physical_core_id"]
    if data.get("busy_interval_columns") != [
        "anchor_syscnt",
        "start_cycles",
        "end_cycles",
        "lane",
        "block_id",
        "clip_flags",
    ]:
        raise ValueError(f"unsupported busy interval columns for physical core {core_id}")
    anchored, relative = [], []
    for anchor, start, end, lane, block_id, flags in data["busy_intervals"]:
        if not 0 <= lane < len(LANES) or end < start or (anchor is None) != (block_id is None):
            raise ValueError(f"invalid busy interval for physical core {core_id}")
        args = {"physical_core_id": core_id, "clip_flags": flags}
        timestamp = start * 1_000_000 / core_hz
        if anchor is not None:
            args["block_id"] = block_id
            timestamp += anchor * 1_000_000 / sys_hz
        event = {
            "ph": "X",
            "cat": "a5.core_swimlane",
            "name": LANES[lane],
            "pid": 100000 + core_id,
            "tid": lane,
            "ts": timestamp,
            "dur": (end - start) * 1_000_000 / core_hz,
            "args": args,
        }
        (relative if anchor is None else anchored).append(event)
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


def _write_relative_trace(directory: Path, events: list[dict], metadata: dict, core_id: int, core_hz: int) -> None:
    events.sort(key=lambda event: (event["ts"], event["tid"]))
    process_name = {
        "ph": "M",
        "name": "process_name",
        "pid": 100000 + core_id,
        "tid": 0,
        "args": {"name": f"A5 physical sub-core {core_id} (relative time)"},
    }
    with (directory / f"core_{core_id}.json").open("w", encoding="utf-8") as stream:
        _write_trace(
            stream,
            [process_name, *events],
            metadata
            | {
                "clock_domain": "core_relative",
                "physical_core_id": core_id,
                "core_frequency_hz": core_hz,
                "relative_origin": "first_state_sample",
            },
        )


def convert(capture_path: Path, output: Path, decoder_library: Path) -> tuple[int | None, int, Path | None]:
    anchored_events: list[dict] = []
    decode_statuses: list[bool | None] = []
    untimed_cores: list[int] = []
    have_anchored_time = False
    relative_count = 0
    staged_relative = None
    relative_dir = None
    with (
        capture_path.open("rb") as stream,
        TemporaryDirectory(prefix="core-swimlane-") as scratch,
        ExitStack() as stage,
    ):
        capture = _read_capture(stream)
        sys_hz = _uint64(capture, "system_counter_frequency_hz", minimum=1)
        capture_metadata = _capture_metadata(capture, sys_hz)
        for records in _decode_records(stream, capture, decoder_library, Path(scratch)):
            stats = records["stats"]
            decode_complete = stats["structurally_complete"]
            decode_statuses.append(decode_complete)
            core_id = records["physical_core_id"]
            core_hz = records["core_frequency_hz"]
            if not core_hz:
                untimed_cores.append(core_id)
                continue
            anchored, relative = _timed_intervals(records, sys_hz, core_hz)
            anchored_events.extend(anchored)
            have_anchored_time |= stats["start_stamps"] > 0
            if stats["relative_states"]:
                if staged_relative is None:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    staged_relative = Path(
                        stage.enter_context(TemporaryDirectory(dir=output.parent, prefix=f".{output.stem}.relative-"))
                    )
                metadata = _trace_metadata(capture_metadata, decode_complete, [])
                _write_relative_trace(staged_relative, relative, metadata, core_id, core_hz)
                relative_count += len(relative)

        if untimed_cores and len(untimed_cores) == len(decode_statuses):
            raise ValueError("core frequency unavailable for all exported cores; cannot convert core cycles to time")

        metadata = _trace_metadata(capture_metadata, _all_complete(decode_statuses), untimed_cores)
        if staged_relative is not None:
            relative_dir = staged_relative.with_name(staged_relative.name[1:])
            staged_relative.rename(relative_dir)
        anchored_count = None
        try:
            if have_anchored_time or relative_dir is None:
                anchored_events.sort(key=lambda event: (event["ts"], event["pid"], event["tid"]))
                _publish_trace(output, anchored_events, metadata | {"clock_domain": "device_syscnt"})
                anchored_count = len(anchored_events)
        except BaseException:
            if relative_dir is not None:
                shutil.rmtree(relative_dir, ignore_errors=True)
            raise

    if metadata["capture_complete"] is False:
        details = []
        incomplete_cores = metadata["incomplete_capture_cores"]
        if incomplete_cores:
            details.append(f"incomplete capture cores: {incomplete_cores}")
        if untimed_cores:
            details.append(f"core frequency unavailable for cores: {sorted(untimed_cores)}")
        suffix = f" ({'; '.join(details)})" if details else ""
        print(f"core_swimlane convert: warning: capture incomplete{suffix}", file=sys.stderr)
    return anchored_count, relative_count, relative_dir


def convert_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m simpler_setup.tools.core_swimlane convert",
        description="Convert an A5 Core Swimlane capture to Perfetto-compatible traces offline.",
    )
    parser.add_argument("capture", type=Path, help="core_swimlane.bin or its containing directory")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="anchored trace path and relative directory basename (default: core_swimlane.json beside input)",
    )
    parser.add_argument("--decoder-library", type=Path, required=True, help="A5 libhost_runtime.so with the decoder")
    args = parser.parse_args(argv)
    capture = args.capture / _CAPTURE_FILENAME if args.capture.is_dir() else args.capture
    output = args.output or capture.parent / "core_swimlane.json"
    try:
        if output.resolve() == capture.resolve():
            raise ValueError("trace output must differ from the capture file")
        anchored_count, relative_count, relative_dir = convert(capture, output, args.decoder_library)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"core_swimlane convert: {error}\n")
    if anchored_count is not None:
        print(f"wrote {anchored_count} Core Swimlane intervals to {output}")
    if relative_dir is not None:
        print(f"wrote {relative_count} Core Swimlane intervals to per-core relative traces in {relative_dir}")
