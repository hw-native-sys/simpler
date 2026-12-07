# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Convert runtime-exported L0 event records into a Chrome swimlane trace.

Usage: python -m simpler_setup.tools.l0_swimlane_converter path/to/l0_raw/run_1
The input is ``core_*.events.json``. Use ``--decoder-library`` with an L0-enabled
Host library to export ordered ``core_*.bin`` records using ``manifest.json`` first.
Physical GM snapshots (``core_*.gm.bin``) are not ordered record streams.
Missing capture data retains the available intervals, prints a warning, and marks
the trace metadata incomplete with per-core byte counts.
A successful raw export removes cached event files not produced by that export.
Event-only archives remain usable without ``--decoder-library``.
Cached events must match the clocks recorded in the capture manifest and the
SHA-256 of any available raw input. Rerun with ``--decoder-library`` to refresh them.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
from collections.abc import Collection, Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO

LANES = ("SCALAR", "VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "FIXP")
CORE_FREQUENCY_FIELDS = {1: "aic_frequency_hz", 2: "aiv_frequency_hz"}
MAX_PHYSICAL_CORES = 108  # A5 PLATFORM_MAX_CORES bounds the native core-type array.


def _all_complete(states: Iterable[bool | None]) -> bool | None:
    values = tuple(states)
    if any(value is False for value in values):
        return False
    return True if all(value is True for value in values) else None


def _raw_core_id(filename: str) -> int | None:
    match = re.fullmatch(r"core_([0-9]+)\.bin", filename)
    return int(match[1]) if match else None


def _raw_files(run_dir: Path, selected: Collection[int]) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for path in run_dir.glob("core_*.bin"):
        core = _raw_core_id(path.name)
        if core is None or core not in selected or not path.is_file():
            continue
        if core in files:
            raise ValueError(f"duplicate raw files for physical core {core}: {files[core]} and {path}")
        files[core] = path
    return files


def _raw_digest(path: Path, *, copy_to: BinaryIO | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        for block in iter(lambda: raw.read(1 << 20), b""):
            digest.update(block)
            if copy_to is not None:
                copy_to.write(block)
    return digest.hexdigest()


def _core_types(manifest: dict) -> dict[int, int]:
    cores = {}
    for core in manifest["cores"]:
        core_id = core["physical_core_id"]
        if type(core_id) is not int or not 0 <= core_id < MAX_PHYSICAL_CORES:
            raise ValueError(f"physical core ID out of range: {core_id}")
        if core_id in cores:
            raise ValueError(f"duplicate physical core ID {core_id} in manifest")
        core_type = core["core_type"]
        if type(core_type) is not int or core_type not in (0, 1, 2):
            raise ValueError(f"invalid core type for physical core {core_id}")
        cores[core_id] = core_type
    return cores


def _frequency(manifest: dict, field: str, *, minimum: int = 0) -> int:
    value = manifest[field]
    if type(value) is not int or not minimum <= value < 2**64:
        raise ValueError(f"{field} out of range for uint64: {value}")
    return value


def _core_frequency(manifest: dict, core_type: int) -> int | None:
    field = CORE_FREQUENCY_FIELDS.get(core_type)
    return _frequency(manifest, field) if field else None


def _read_records(path: Path, raw_files: dict[int, Path], *, cached: bool) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != "simpler_a5_l0_events_v1":
        raise ValueError(f"unsupported L0 records format: {path}")
    core = data["physical_core_id"]
    if type(core) is not int or not 0 <= core < MAX_PHYSICAL_CORES:
        raise ValueError(f"invalid physical core ID in {path}")
    raw_path = raw_files.get(core)
    raw_name = data.get("raw_file")
    if not isinstance(raw_name, str) or _raw_core_id(raw_name) != core:
        raise ValueError(f"raw_file does not identify physical core {core} in {path}")
    if raw_path is not None and raw_name != raw_path.name:
        raise ValueError(f"raw_file in {path} differs from {raw_path.name}; rerun with --decoder-library")
    if cached and raw_path is not None and data.get("raw_sha256") != _raw_digest(raw_path):
        raise ValueError(f"raw capture does not match cached events: {raw_path}; rerun with --decoder-library")
    return data


def _timed_intervals(data: dict, path: Path, sys_hz: int, core_hz: int) -> Iterable[dict[str, object]]:
    core_id = data["physical_core_id"]
    if data.get("busy_interval_columns") != [
        "anchor_syscnt",
        "start_cycles",
        "end_cycles",
        "lane",
        "block_id",
        "clip_flags",
    ]:
        raise ValueError(f"unsupported busy interval columns: {path}")
    for anchor, start, end, lane, block_id, flags in data["busy_intervals"]:
        if not 0 <= lane < len(LANES) or end < start:
            raise ValueError(f"invalid busy interval in {path}")
        if core_hz == 0:
            continue
        yield {
            "ph": "X",
            "cat": "a5.l0",
            "name": f"L0 {LANES[lane]}",
            "pid": 100000 + core_id,
            "tid": lane,
            "ts": anchor * 1_000_000 / sys_hz + start * 1_000_000 / core_hz,
            "dur": (end - start) * 1_000_000 / core_hz,
            "args": {"physical_core_id": core_id, "block_id": block_id, "clip_flags": flags},
        }


def convert(run_dir: Path, output: Path, *, record_paths: Iterable[Path] | None = None) -> int:
    paths = sorted(run_dir.glob("core_*.events.json") if record_paths is None else record_paths)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if not paths and not manifest:
        raise ValueError(f"no L0 event records found in {run_dir}")

    core_types = _core_types(manifest) if manifest else {}
    raw_files = _raw_files(run_dir, core_types if manifest else range(MAX_PHYSICAL_CORES))
    events: list[dict[str, object]] = []
    run_epoch = int(manifest["run_epoch"]) if manifest else None
    system_hz = _frequency(manifest, "system_counter_frequency_hz", minimum=1) if manifest else None
    decode_results: list[bool | None] = []
    exported_cores: set[int] = set()
    untimed_cores: set[int] = set()
    decoded_sizes: dict[int, int | None] = {}
    for path in paths:
        named_core = re.fullmatch(r"core_([0-9]+)\.events\.json", path.name)
        if manifest and named_core and int(named_core[1]) not in core_types:
            continue
        data = _read_records(path, raw_files, cached=record_paths is None)
        core_id = data["physical_core_id"]
        if manifest and core_id not in core_types:
            continue
        epoch = int(data["run_epoch"])
        sys_hz = int(data["system_counter_frequency_hz"])
        core_hz = _frequency(data, "core_frequency_hz")
        if core_id in core_types and core_hz != _core_frequency(manifest, core_types[core_id]):
            raise ValueError(f"core clock differs from the manifest in {path}; rerun with --decoder-library")
        if core_id in exported_cores:
            raise ValueError(f"duplicate physical core ID {core_id} in {path}")
        exported_cores.add(core_id)
        decoded_sizes[core_id] = int(data["raw_bytes"]) if "raw_bytes" in data else None
        decode_results.append(data.get("stats", {}).get("structurally_complete"))
        if sys_hz <= 0:
            raise ValueError(f"missing system counter frequency in {path}")
        if core_hz == 0:
            untimed_cores.add(core_id)
        if run_epoch is not None and epoch != run_epoch:
            raise ValueError(f"mixed run identity in {run_dir}")
        if system_hz is not None and sys_hz != system_hz:
            raise ValueError(f"inconsistent system clock in {path}; rerun with --decoder-library")
        run_epoch, system_hz = epoch, sys_hz
        events.extend(_timed_intervals(data, path, sys_hz, core_hz))

    if untimed_cores and untimed_cores == exported_cores:
        raise ValueError(
            f"core frequency unavailable for all exported cores in {run_dir}; cannot convert core cycles to time"
        )

    events.sort(key=lambda event: (event["ts"], event["pid"], event["tid"]))
    decode_complete = _all_complete(decode_results) if decode_results else None
    expected_sizes = {
        int(core["physical_core_id"]): int(core["raw_bytes"])
        for core in manifest.get("cores", [])
        if int(core["raw_bytes"]) > 0
    }
    expected_cores = set(expected_sizes)
    continuous = manifest.get("capture_mode") == "continuous"
    incomplete_cores = sorted(
        int(core["physical_core_id"])
        for core in manifest.get("cores", [])
        if core.get("capture_complete") is False
        or core.get("capture_error", 0) != 0
        or (core.get("run_retired") != 1 if continuous else core.get("producer_stopped", 1) != 1)
    )
    missing_cores = sorted(expected_cores - exported_cores)
    unexpected_cores = sorted(exported_cores - expected_cores) if manifest else []
    mismatches = [
        {"physical_core_id": core, "expected_raw_bytes": expected_sizes[core], "decoded_raw_bytes": decoded_sizes[core]}
        for core in sorted(expected_cores & exported_cores)
        if decoded_sizes[core] is not None and decoded_sizes[core] != expected_sizes[core]
    ]
    unverified_sizes = sorted(core for core in expected_cores & exported_cores if decoded_sizes[core] is None)
    data_missing = bool(missing_cores or incomplete_cores) or any(
        mismatch["decoded_raw_bytes"] < mismatch["expected_raw_bytes"] for mismatch in mismatches
    )
    input_complete = (
        False
        if missing_cores or incomplete_cores or unexpected_cores or mismatches
        else None
        if unverified_sizes
        else True
    )
    transport_complete = (
        False
        if incomplete_cores or mismatches or (record_paths is not None and missing_cores)
        else manifest.get("raw_transport_complete")
    )
    capture_complete = _all_complete(
        (manifest.get("capture_complete"), transport_complete, decode_complete, input_complete, not untimed_cores)
    )
    metadata = {
        "format": "simpler_a5_l0_swimlane_v1",
        "run_epoch": run_epoch,
        "system_counter_frequency_hz": system_hz,
        "capture_complete": capture_complete,
        "raw_transport_complete": transport_complete,
        "decode_complete": decode_complete,
        "missing_event_cores": missing_cores,
        "untimed_cores": sorted(untimed_cores),
        "incomplete_capture_cores": incomplete_cores,
        "unexpected_event_cores": unexpected_cores,
        "data_missing": data_missing,
        "raw_byte_mismatches": mismatches,
        "unverified_byte_count_cores": unverified_sizes,
    }
    if continuous:
        metadata["capture_mode"] = "continuous"
        metadata["range_semantics"] = manifest.get("range_semantics")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
    )
    temp_path = Path(temp.name)
    try:
        trace = {
            "traceEvents": events,
            "metadata": metadata,
        }
        with temp:
            json.dump(trace, temp, separators=(",", ":"))
            temp.write("\n")
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    if capture_complete is False:
        details = [f"missing event cores: {missing_cores}"] if missing_cores else []
        if untimed_cores:
            details.append(f"core frequency unavailable for cores: {sorted(untimed_cores)}")
        details.extend([f"incomplete capture cores: {incomplete_cores}"] if incomplete_cores else [])
        details.extend(
            f"core {entry['physical_core_id']}: expected {entry['expected_raw_bytes']} raw bytes, "
            f"decoded {entry['decoded_raw_bytes']}"
            for entry in mismatches
        )
        warning = "L0 data missing; capture incomplete" if data_missing else "L0 capture incomplete"
        suffix = f" ({'; '.join(details)})" if details else ""
        print(f"l0_swimlane_converter: warning: {warning}{suffix}", file=sys.stderr)
    return len(events)


def _prepare_core_events(core: int, raw: Path, inputs: Path, staging: Path, export, export_args, system_hz: int) -> str:
    # Both native decoding passes and the digest must use the same bytes,
    # even if the capture producer rewrites its file between passes.
    snapshot = inputs / raw.name
    with snapshot.open("wb") as out:
        digest = _raw_digest(raw, copy_to=out)
    if snapshot.stat().st_size:
        if not export(os.fsencode(inputs), *export_args):
            raise ValueError(f"raw L0 record export failed for {raw}")
        source = inputs / f"core_{core}.events.json"
        data = _read_records(source, {core: snapshot}, cached=False)
        if data["physical_core_id"] != core:
            raise ValueError(f"unexpected physical core ID in {source}")
        data["raw_sha256"] = digest
        data["system_counter_frequency_hz"] = system_hz
        (staging / source.name).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        source.unlink()
    snapshot.unlink()
    return digest


def _export_raw_records(run_dir: Path, decoder_library: Path) -> list[Path]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cores = _core_types(manifest)
    if not cores:
        raise ValueError("manifest has no valid physical core IDs")
    system_hz = _frequency(manifest, "system_counter_frequency_hz", minimum=1)
    aic_hz = _frequency(manifest, "aic_frequency_hz")
    aiv_hz = _frequency(manifest, "aiv_frequency_hz")
    core_types = (ctypes.c_uint32 * (max(cores) + 1))()
    for core_id, core_type in cores.items():
        core_types[core_id] = core_type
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
    raw_files = _raw_files(run_dir, cores)
    export_args = int(manifest["run_epoch"]), aic_hz, aiv_hz, core_types, len(core_types)
    with TemporaryDirectory(prefix=".l0-export-", dir=run_dir) as scratch:
        staging = Path(scratch)
        inputs = staging / "inputs"
        inputs.mkdir()
        digests = {
            core: _prepare_core_events(core, raw, inputs, staging, export, export_args, system_hz)
            for core, raw in sorted(raw_files.items())
        }

        latest = json.loads(manifest_path.read_text(encoding="utf-8"))
        latest_cores = _core_types(latest)
        if _raw_files(run_dir, latest_cores) != raw_files or any(
            _raw_digest(raw) != digests[core] for core, raw in raw_files.items()
        ):
            raise ValueError(f"raw capture changed during decoding in {run_dir}; rerun with --decoder-library")

        decoded = [core for core in digests if (staging / f"core_{core}.events.json").is_file()]
        if (
            latest["run_epoch"] != manifest["run_epoch"]
            or _frequency(latest, "system_counter_frequency_hz", minimum=1) != system_hz
            or any(
                _core_frequency(latest, latest_cores[core]) != _core_frequency(manifest, cores[core])
                for core in decoded
            )
        ):
            raise ValueError(f"manifest changed during decoding in {run_dir}; rerun with --decoder-library")
        paths = [run_dir / f"core_{core}.events.json" for core in decoded]
        for target in paths:
            os.replace(staging / target.name, target)
    current_paths = set(paths)
    for path in run_dir.glob("core_*.events.json"):
        if path not in current_paths:
            path.unlink(missing_ok=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="directory containing core_*.events.json")
    parser.add_argument("-o", "--output", type=Path, help="trace output path (default: run_dir/l0_swimlane_trace.json)")
    parser.add_argument("--decoder-library", type=Path, help="L0-enabled Host library for offline raw record export")
    args = parser.parse_args()
    output = args.output or args.run_dir / "l0_swimlane_trace.json"
    try:
        if args.decoder_library is None:
            count = convert(args.run_dir, output)
        else:
            import fcntl  # noqa: PLC0415 -- only native raw export needs POSIX locking.

            # Keep one lock inode across exports, even when the manifest is replaced.
            with (args.run_dir / ".l0-export.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                paths = _export_raw_records(args.run_dir, args.decoder_library)
                count = convert(args.run_dir, output, record_paths=paths)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"l0_swimlane_converter: {error}\n")
    print(f"wrote {count} L0 intervals to {output}")


if __name__ == "__main__":
    main()
