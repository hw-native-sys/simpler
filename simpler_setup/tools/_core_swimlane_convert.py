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
import fcntl
import json
import logging
import os
import re
import struct
import sys
from collections.abc import Collection, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

LANES = ("SCALAR", "VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "FIXP")
CORE_FREQUENCY_FIELDS = {1: "aic_frequency_hz", 2: "aiv_frequency_hz"}
MAX_PHYSICAL_CORES = 108  # A5 PLATFORM_MAX_CORES bounds the native core-type array.
_CAPTURE_FILENAME = "core_swimlane.bin"
_CAPTURE_MAGIC = b"CSWIM001"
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
    run_epoch = _uint64(metadata, "run_epoch")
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
        if not export(os.fsencode(scratch), run_epoch, aic_hz, aiv_hz, core_types, len(core_types)):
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
            or data["run_epoch"] != run_epoch
            or data["raw_bytes"] != size
            or data["core_frequency_hz"] != _uint64(metadata, CORE_FREQUENCY_FIELDS[core["core_type"]])
        ):
            raise ValueError(f"inconsistent Core Swimlane decoder output for physical core {core_id}")
        data["core_type"] = "AIC" if core["core_type"] == 1 else "AIV"
        yield data


def _core_events(data: dict, sys_hz: int, core_hz: int) -> tuple[list[dict], list[dict]]:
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
    if data["mark_columns"] != ["anchor_syscnt", "elapsed_cycles", "pipe", "mark_id", "block_id"]:
        raise ValueError("unsupported Core Swimlane mark columns")
    for anchor, cycles, pipe, mark_id, block in data["marks"]:
        if not 0 <= pipe < len(LANES) or not 0 <= mark_id < 4096 or (anchor is None) != (block is None):
            raise ValueError(f"invalid mark for physical core {core_id}")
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
        "format": "simpler_a5_core_swimlane_v1",
        "run_epoch": capture["run_epoch"],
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


def _write_core_trace(
    path: Path, events: list[dict], metadata: dict, core_id: int, core_hz: int, *, relative: bool
) -> None:
    events.sort(key=lambda event: (event["ts"], event["tid"]))
    domain = "core_relative" if relative else "device_syscnt"
    metadata = {**metadata, "physical_core_id": core_id, "core_frequency_hz": core_hz, "clock_domain": domain}
    if relative:
        metadata["relative_origin"] = "first_timed_record"
    process_name = {
        "ph": "M",
        "name": "process_name",
        "pid": 100000 + core_id,
        "tid": 0,
        "args": {"name": f"A5 {metadata['core_type']} {core_id} ({domain})"},
    }
    track_metadata = [process_name]
    for tid in dict.fromkeys(event["tid"] for event in events):
        name = "mark_stamp" if tid == len(LANES) else LANES[tid]
        track_metadata.append(
            {"ph": "M", "name": "thread_name", "pid": process_name["pid"], "tid": tid, "args": {"name": name}}
        )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"traceEvents": [*track_metadata, *events], "metadata": metadata}, stream, separators=(",", ":"))
        stream.write("\n")


def _publish_core_traces(files: list[Path], capture_path: Path, stream: BinaryIO) -> None:
    # Serialize publishers of the same epoch; never replace the directory holding the raw capture.
    run = capture_path.parent
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not os.path.samestat(os.fstat(stream.fileno()), capture_path.stat()):
            raise ValueError(f"Core Swimlane capture changed during decoding: {capture_path}")
        new_names = {path.name for path in files}
        stale = []
        for path in run.iterdir():
            if not re.fullmatch(r"core_[0-9]+(?:\.relative)?\.json", path.name):
                continue
            if not path.is_file() or path.is_symlink():
                if path.name in new_names:
                    raise ValueError(f"Core Swimlane trace path already in use: {path}")
            elif path.name not in new_names:
                stale.append(path)
        for path in files:
            path.replace(run / path.name)
        for path in stale:
            path.unlink()
    finally:
        os.close(fd)


def convert(
    capture_path: Path,
    output: Path | None,
    decoder_library: Path,
) -> tuple[int, Path]:
    """Write per-core traces beside the capture unless an offline output path is supplied."""
    destination = capture_path.parent if output is None else output.parent
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    incomplete_decodes = []
    with (
        capture_path.open("rb") as stream,
        TemporaryDirectory(prefix="core-swimlane-") as scratch,
        TemporaryDirectory(dir=destination, prefix=f".{output.stem if output else 'core_swimlane'}.cores-") as stage,
    ):
        capture = _read_capture(stream)
        sys_hz = _uint64(capture, "system_counter_frequency_hz", minimum=1)
        capture_metadata = _capture_metadata(capture, sys_hz)
        sampled = [core for core in capture["cores"] if core["raw_bytes"]]
        if not sampled:
            raise ValueError(
                f"capture contains no samples (incomplete cores: {capture_metadata['incomplete_capture_cores']})"
            )
        untimed_cores = [
            core["physical_core_id"]
            for core in sampled
            if not _uint64(capture, CORE_FREQUENCY_FIELDS[core["core_type"]])
        ]
        if len(untimed_cores) == len(sampled):
            raise ValueError("core frequency unavailable for all exported cores; cannot convert core cycles to time")
        directory = Path(stage)
        for records in _decode_records(stream, capture, decoder_library, Path(scratch)):
            stats = records["stats"]
            core_id = records["physical_core_id"]
            core_hz = records["core_frequency_hz"]
            if not core_hz:
                continue
            metadata = _trace_metadata(capture_metadata, stats["structurally_complete"], untimed_cores)
            metadata["core_type"] = records["core_type"]
            if not stats["structurally_complete"]:
                incomplete_decodes.append(core_id)
            anchored, relative = _core_events(records, sys_hz, core_hz)
            has_relative = stats["relative_states"] > 0 or bool(relative)
            has_anchored = stats["start_stamps"] > 0 or not has_relative
            base = directory / f"core_{core_id}.json"
            if has_anchored:
                _write_core_trace(base, anchored, metadata, core_id, core_hz, relative=False)
            if has_relative:
                path = base.with_suffix(".relative.json") if has_anchored else base
                _write_core_trace(path, relative, metadata, core_id, core_hz, relative=True)
            count += len(anchored) + len(relative)
        files = list(directory.iterdir())
        if output is None:
            _publish_core_traces(files, capture_path, stream)
            published = capture_path.parent
        elif len(files) == 1:
            os.replace(files[0], output)
            published = output
        else:
            published = directory.with_name(directory.name[1:])
            directory.rename(published)
    if (
        capture_metadata["capture_complete"] is False
        or capture_metadata["raw_transport_complete"] is False
        or incomplete_decodes
        or untimed_cores
    ):
        print(
            f"core_swimlane convert: warning: capture incomplete "
            f"(capture cores: {capture_metadata['incomplete_capture_cores']}, "
            f"incomplete decodes: {incomplete_decodes}, untimed cores: {untimed_cores})",
            file=sys.stderr,
        )
    return count, published


def published_captures(prefix: Path) -> dict[Path, tuple[int, int]]:
    """Identify atomically published raw files, including Rank-local dispatches."""
    captures = {}
    pattern = "core_swimlane/raw/run_[0-9]*/core_swimlane.bin"
    for parent in ("", "rank[0-9]*/d[0-9]*/"):
        for path in prefix.glob(parent + pattern):
            try:
                status = path.stat()
            except FileNotFoundError:
                continue
            except OSError as error:
                logging.getLogger(__name__).warning("Could not inspect Core Swimlane capture %s: %s", path, error)
                continue
            captures[path] = (status.st_ino, status.st_mtime_ns)
    return captures


def render_new_captures(prefix: Path, previous: dict[Path, tuple[int, int]], decoder_library: Path) -> None:
    """Postprocess this run's published captures without changing its device result."""
    for capture, version in published_captures(prefix).items():
        if previous.get(capture) == version:
            continue
        try:
            count, output = convert(capture, None, decoder_library)
            print(f"wrote {count} Core Swimlane events to {output}")
            previous[capture] = version
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            logging.getLogger(__name__).warning("Could not render Core Swimlane capture %s: %s", capture, error)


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
        help="single trace filename or basename for a new directory of per-core traces",
    )
    parser.add_argument("--decoder-library", type=Path, required=True, help="A5 libhost_runtime.so with the decoder")
    args = parser.parse_args(argv)
    capture = args.capture / _CAPTURE_FILENAME if args.capture.is_dir() else args.capture
    output = args.output or capture.parent / "core_swimlane.json"
    try:
        if output.resolve() == capture.resolve():
            raise ValueError("trace output must differ from the capture file")
        count, published = convert(capture, output, args.decoder_library)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"core_swimlane convert: {error}\n")
    print(f"wrote {count} Core Swimlane events to {published}")
