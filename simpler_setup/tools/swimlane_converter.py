#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
Swimlane JSON to Perfetto JSON Converter

Converts performance data JSON (.json) to Chrome Trace Event Format JSON
for visualization in Perfetto (https://ui.perfetto.dev/).

Usage:
    python -m simpler_setup.tools.swimlane_converter  # latest chip_swimlane_records_*.json under ./outputs/
    python -m simpler_setup.tools.swimlane_converter outputs/<case>_<ts>/chip_swimlane_records.json
    python -m simpler_setup.tools.swimlane_converter outputs/<case>_<ts>/chip_swimlane_records.json -o out.json
    python -m simpler_setup.tools.swimlane_converter outputs/<case>_<ts>/chip_swimlane_records.json -k kernel_config.py
    python -m simpler_setup.tools.swimlane_converter outputs/<case>_<ts>/chip_swimlane_records.json -v

SPMD (block_num>1): Worker View fans dependency flows out to every consumer
slice. Scheduler View uses the earliest slice per (func_id, task_id). See
docs/dfx/chip-swimlane-profiling.md §3.5.
"""

import argparse
import bisect
import gzip
import importlib.util
import io
import json
import math
import os
import re
import stat
import sys
import tempfile
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from simpler_setup.tools import containment
from simpler_setup.tools._runtime_dispatch import (
    CALENDAR_MODEL,
    HBG_RUNTIME,
    WorkerLaneContext,
    get,
    normalize_task_id_int,
    resolve_runtime,
)
from simpler_setup.tools.hbg.calendar import scheduler_view as calendar_scheduler_view
from simpler_setup.tools.hbg.graph_scheduler import integrate_graph_scheduler
from simpler_setup.tools.hbg.phases import scheduler_role_label
from simpler_setup.tools.hbg.resource_view import capture_context
from simpler_setup.tools.strace_timing import (
    _PIPELINE_IDENTITY_FIELDS,
    _parsed_attrs,
    host_process_lanes,
    parse_span_records,
    parse_spans,
    span_family,
)


def _func_id_to_letter(func_id):
    """Map a non-negative integer func_id to a numeric+letter label.

    0 → '0_a', 1 → '1_b', …, 25 → '25_z', 26 → '26_aa', 27 → '27_ab', …
    """
    try:
        n = int(func_id)
    except (TypeError, ValueError):
        return str(func_id)
    letters = []
    m = n + 1  # shift so that 0 maps to 'a' (1-based bijective base-26)
    while m > 0:
        m, rem = divmod(m - 1, 26)
        letters.append(chr(ord("a") + rem))
    return str(n) + "_" + "".join(reversed(letters))


def _task_display_name(func_id, func_id_to_name, tdisp, *, spmd=False):
    """Build the swimlane event label for a task.

    Naming, in priority order:
      - ``func_id < 0`` (unresolved): ``task(<task-id>)``. This is the no-deps.json
        case — without a dep_gen capture the host never carries func_id, so
        every lane is an anonymous ``task(...)`` distinguished only by id.
      - a name mapping exists for the func_id: ``<name>(<task-id>)``.
      - otherwise: ``func_<letter>(<task-id>)`` (resolved id, but no name map entry).

    The caller supplies the runtime-specific task-id label. SPMD logical tasks
    append ``_spmd`` unless the name already contains ``spmd``. The display
    suffixes ``_aic_spmd`` and ``_aiv_spmd`` share the same ``_spmd`` label.
    """
    try:
        resolved = int(func_id) >= 0
    except (TypeError, ValueError):
        resolved = False
    if not resolved:
        name = "task"
    elif func_id_to_name and str(func_id) in func_id_to_name:
        name = func_id_to_name[str(func_id)]
    else:
        name = f"func_{_func_id_to_letter(func_id)}"
    if spmd and "spmd" not in name.lower():
        name += "_spmd"
    name = re.sub(r"_(?:aic|aiv)_spmd$", "_spmd", name, flags=re.IGNORECASE)
    return f"{name}({tdisp})"


def _group_l2_spmd_kernels(events, spmd_ids, task_display):
    """Chrome JSON track colors follow the slice name. Native TrackEvents use correlation_id."""

    slices = defaultdict(list)
    for event in events:
        if event["pid"] != 4 or event["ph"] != "X" or "kernel-duration-us" not in event["args"]:
            continue
        task_id = event["args"].get("taskId")
        if task_id in spmd_ids:
            slices[task_id].append(event)
        else:
            task_label = task_display(task_id)
            stem = event["name"].removesuffix(f"({task_label})")
            event["name"] = f"{task_label}-{stem}"

    for task_id, members in slices.items():
        task_label = task_display(task_id)
        suffix = f"({task_label})"
        stems = {event["name"].removesuffix(suffix) for event in members}
        if len(stems) > 1:
            stems = {re.sub(r"_(?:aic|aiv[01]?)(?=_spmd$|$)", "", stem) for stem in stems}
        label = f"{task_label}-" + " / ".join(sorted(stems))
        for event in members:
            event["args"] = {**event["args"], "kernel_slice_label": event["name"], "correlation_id": f"spmd/{task_id}"}
            event["name"] = label


def _scheduler_task_key(row):
    """Join key for a ``scheduler_tasks.records`` row: ``(run_epoch, core_id, reg_task_id)``.

    A five-column row carries ``run_epoch`` last. A four-column row is a capture
    written before run identity existed; its epoch is reported as ``None`` rather
    than 0, because 0 is an epoch a device can really be given and coercing to it
    would let such a capture collide with a real run.
    """
    return (int(row[4]) if len(row) > 4 else None, int(row[0]), int(row[1]))


# A scheduler thread index has to fit the runtime's `int8_t core_to_thread[]`,
# and an AICore scheduler index is bounded by the cluster capacity, so no real
# producer emits an id anywhere near this. It exists only so a corrupt artifact
# cannot turn one large id into a multi-gigabyte list.
_MAX_SCHEDULER_ID = 256


def _place_streams_by_scheduler_id(streams_records, streams_metadata):
    """Return the stream lists re-indexed so each stream sits at its own
    ``scheduler_id``, with the omitted ids left as empty slots.

    The position in these lists *is* the scheduler thread index to every
    consumer: `sched_overhead_analysis.compute_dag_stats_from_deps` keys its
    per-thread accumulators on the values in ``core_to_thread`` (which the AICPU
    fills with its own thread indices), and the scene tests compare list
    positions against the same table. The writer omits a stream that recorded
    nothing, so appending the survivors in encounter order would renumber every
    stream above the gap and charge their work to a thread that does not exist.

    Falls back to the encounter order when any id is missing, negative, out of
    range, or repeated — the invariant cannot be restored from those, and
    keeping the previous shape beats raising on an artifact that is merely odd.
    """
    ids = [metadata.get("scheduler_id") for metadata in streams_metadata]
    if not all(isinstance(sid, int) and not isinstance(sid, bool) and 0 <= sid < _MAX_SCHEDULER_ID for sid in ids):
        return streams_records, streams_metadata
    if len(set(ids)) != len(ids):
        return streams_records, streams_metadata

    # Every real producer shares one producer per artifact, so a gap inherits it
    # and keeps lane naming consistent with the streams around it.
    producers = {metadata.get("producer") for metadata in streams_metadata if metadata.get("producer")}
    gap_producer = producers.pop() if len(producers) == 1 else None

    placed_records = [[] for _ in range(max(ids) + 1)] if ids else []
    placed_metadata = [
        {
            "platform": None,
            "producer": gap_producer,
            "scheduler_id": index,
            "worker_id": index,
            "core_type": None,
            "physical_core_id": None,
            "capture": None,
        }
        for index in range(len(placed_records))
    ]
    for sid, records, metadata in zip(ids, streams_records, streams_metadata):
        placed_records[sid] = records
        placed_metadata[sid] = metadata
    return placed_records, placed_metadata


_CLOCK_ALIGNMENT_FIELDS = (
    "status",
    "device_anchor_cycles",
    "host_anchor_ns",
    "host_anchor_min_ns",
    "host_anchor_max_ns",
)


def _capture_without_alignment(raw):
    """Compare capture data independently of the saved mapping."""
    document = dict(raw)
    metadata = dict(document.get("metadata") or {})
    metadata.pop("clock_alignment", None)
    document["metadata"] = metadata
    return document


@dataclass(frozen=True)
class _StoredClockAlignment:
    """A saved device-to-Host mapping, using the capture's counter frequency."""

    record: dict
    frequency_hz: int

    @property
    def place_lo_ns(self):
        return self.record["host_anchor_min_ns"]

    def map_cycles_to_host_ns(self, cycles):
        return self.record["host_anchor_ns"] + (
            (cycles - self.record["device_anchor_cycles"]) * 1_000_000_000 / self.frequency_hz
        )


def _is_recorded_window(raw):
    collection = (raw.get("metadata") or {}).get("collection")
    return isinstance(collection, dict) and collection.get("recorded_window") is True


def _l1_worker_lanes(core_types):
    """Map captured worker IDs to type-local names and numeric display order, counting idle cores."""
    lanes = {}
    for kind in ("aic", "aiv"):
        workers = (worker for worker, core_type in enumerate(core_types) if core_type == kind)
        for ordinal, worker in enumerate(workers):
            lanes[worker] = (f"{kind.upper()}{ordinal}", len(lanes))
    return lanes


def _aicore_record_fields(row, calendar_capture, row_index):
    expected = 9 if calendar_capture else 7
    if not isinstance(row, list) or len(row) != expected:
        raise ValueError(f"aicore_tasks[{row_index}] must contain {expected} columns")
    if not calendar_capture:
        return {}
    block, blocks = row[7:9]
    if type(block) is not int or type(blocks) is not int or not 0 <= block < blocks:
        raise ValueError("invalid calendar AICore block identity")
    return {"block_idx": block, "block_num": blocks}


def _calendar_worker_lanes(core_types):
    cluster_count = core_types.count("aic")
    return {
        worker: (worker, 0)
        if worker < cluster_count
        else ((worker - cluster_count) // 2, 1 + (worker - cluster_count) % 2)
        for worker in range(len(core_types))
    }


def _decode_recorded_window(raw):  # noqa: PLR0912, PLR0915
    """Keep received intervals and the device's collection metadata."""
    level = int(raw.get("chip_swimlane_level"))
    if level not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported chip_swimlane_level: {level} (expected 1, 2, 3, or 4)")
    metadata = raw.get("metadata") or {}
    frequency = metadata.get("clock_freq_hz")
    if type(frequency) is not int or frequency <= 0:
        raise ValueError("recorded window needs a positive clock_freq_hz")
    for name in ("aicpu_lifecycle_records", "calendar_task_events"):
        if raw.get(name):
            raise ValueError(f"recorded window has no replay-local provenance for {name}")
    device, host = [], []

    def rows(value, population):
        if not isinstance(value, list):
            raise ValueError(f"{population} must be an array")
        return value

    def append(destination, population, index, lane, start, end, fields, stream_index=None):
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f"invalid {population} interval {index}")
        if type(lane) is not int or lane < 0:
            raise ValueError(f"invalid {population} lane {lane!r}")
        destination.append(
            {
                "population": population,
                "record_index": index,
                "stream_index": stream_index,
                "lane": lane,
                "start_raw": start,
                "end_raw": end,
                "fields": fields,
            }
        )

    runtime = resolve_runtime(metadata.get("runtime"))
    scheduler_model = metadata.get("scheduler_model")
    get(runtime, scheduler_model)
    calendar_capture = scheduler_model == CALENDAR_MODEL
    core_types = metadata.get("core_types") or []
    worker_lanes = {}
    if level == 1:
        worker_lanes = _l1_worker_lanes(core_types)
    elif calendar_capture:
        worker_lanes = {
            worker: calendar_scheduler_view.worker_lane(cluster, role)
            for worker, (cluster, role) in _calendar_worker_lanes(core_types).items()
        }
    for index, row in enumerate(rows(raw.get("aicore_tasks", []), "aicore_tasks")):
        row_fields = _aicore_record_fields(row, calendar_capture, index)
        core, token, reg, start, end, receive, epoch = row[:7]
        if type(receive) is not int or not 0 <= receive < start:
            raise ValueError(f"invalid aicore_tasks receive_to_start_cycles at {index}")
        append(
            device,
            "aicore_tasks",
            index,
            core,
            start,
            end,
            {
                "core_id": core,
                "task_id": token,
                "reg_task_id": reg,
                "receive_to_start_cycles": receive,
                "run_epoch": epoch,
                **row_fields,
            },
        )
        if core in worker_lanes:
            device[-1]["worker_lane"] = worker_lanes[core]
    scheduler = raw.get("scheduler_tasks")
    if scheduler is not None:
        if not isinstance(scheduler, dict) or scheduler.get("producer") not in ("aicpu", "aicore"):
            raise ValueError("scheduler_tasks needs an aicpu/aicore producer")
        for index, row in enumerate(rows(scheduler.get("records"), "scheduler_tasks.records")):
            if not isinstance(row, list) or len(row) != 5:
                raise ValueError("recorded scheduler_tasks.records must contain five-column arrays")
            core, reg, start, end, epoch = row
            append(
                device,
                "scheduler_tasks",
                index,
                core,
                start,
                end,
                {
                    "core_id": core,
                    "reg_task_id": reg,
                    "run_epoch": epoch,
                    "producer": scheduler["producer"],
                },
            )
    section = raw.get("scheduler_records")
    if section is not None:
        if not isinstance(section, dict):
            raise ValueError("scheduler_records must be an object")
        for stream_index, stream in enumerate(rows(section.get("streams"), "scheduler_records.streams")):
            if not isinstance(stream, dict):
                raise ValueError("scheduler stream must be an object")
            records = rows(stream.get("records"), "scheduler stream records")
            stream_fields = {key: value for key, value in stream.items() if key not in ("records", "metrics")}
            metrics = {}
            for metric in rows(stream.get("metrics", []), "scheduler stream metrics"):
                if not isinstance(metric, dict):
                    raise ValueError("scheduler metric must be an object")
                index = metric.get("record_index")
                if type(index) is not int or not 0 <= index < len(records) or index in metrics:
                    raise ValueError("scheduler metric needs one valid record_index")
                metrics[index] = {key: value for key, value in metric.items() if key != "record_index"}
            for index, record in enumerate(records):
                record_fields = {
                    "start_cycles",
                    "end_cycles",
                    "run_epoch",
                    "loop_iter",
                    "kind",
                    "tasks_processed",
                    "task_id",
                }
                if not isinstance(record, dict) or set(record) != record_fields:
                    raise ValueError(f"scheduler record must contain exactly {sorted(record_fields)}")
                metric = metrics.get(index, {})
                if record.keys() & metric.keys() or stream_fields.keys() & (record.keys() | metric.keys()):
                    raise ValueError("scheduler metrics and stream metadata must not replace record fields")
                append(
                    device,
                    "scheduler_records",
                    index,
                    stream.get("scheduler_id"),
                    record.get("start_cycles"),
                    record.get("end_cycles"),
                    {**stream_fields, **record, **metric},
                    stream_index,
                )
    for population, destination, start_key, end_key in (
        ("aicpu_orchestrator_phases", device, "start_cycles", "end_cycles"),
        ("host_orchestrator_phases", host, "start_host_ns", "end_host_ns"),
    ):
        for lane, records in enumerate(rows(raw.get(population, []), population)):
            for index, record in enumerate(rows(records, population)):
                if not isinstance(record, dict):
                    raise ValueError(f"{population} record must be an object")
                append(
                    destination, population, index, lane, record.get(start_key), record.get(end_key), dict(record), lane
                )
    for index, record in enumerate(rows(raw.get("host_device_uploads", []), "host_device_uploads")):
        if not isinstance(record, dict):
            raise ValueError("host_device_uploads record must be an object")
        append(
            host, "host_device_uploads", index, 0, record.get("start_host_ns"), record.get("end_host_ns"), dict(record)
        )
    return {
        "chip_swimlane_level": level,
        "runtime": runtime,
        "scheduler_model": scheduler_model,
        "tasks": device,
        "host_preparation": host,
        "host_preparation_source": metadata.get("host_preparation_file"),
        "timeline_metadata": {
            "recorded_window": True,
            "clock_domain": "device_syscnt_cycles",
            "clock_freq_hz": frequency,
            "device_origin_cycles": min((row["start_raw"] for row in device), default=0),
            "host_origin_ns": min((row["start_raw"] for row in host), default=0),
            "cross_domain_latency_available": False,
            "clock_alignment": {"status": "unavailable", "reason": "recorded window has no replay-local Host anchors"},
            "collection": metadata.get("collection"),
        },
    }


def _recorded_trace(tasks, output_path, runtime_name, timeline_metadata):
    metadata = dict(timeline_metadata)
    domain = metadata.get("clock_domain")
    if domain not in ("device_syscnt_cycles", "host_monotonic_ns"):
        raise ValueError("recorded window needs one explicit trace clock domain")
    host = domain == "host_monotonic_ns"
    origin = metadata["host_origin_ns"] if host else metadata["device_origin_cycles"]
    scale = 0.001 if host else 1_000_000 / metadata["clock_freq_hz"]
    populations = {row["population"] for row in tasks}
    if any(population.startswith("host_") != host for population in populations):
        raise ValueError("recorded Host and Device intervals need separate trace files")
    lanes = {name: index + 1 for index, name in enumerate(sorted(populations))}
    events = [
        {"ph": "M", "cat": "__metadata", "name": "process_name", "pid": pid, "args": {"name": f"{name} [{domain}]"}}
        for name, pid in lanes.items()
    ]
    worker_lanes = {row["lane"]: row["worker_lane"] for row in tasks if "worker_lane" in row}
    for worker, (name, order) in worker_lanes.items():
        track = {"ph": "M", "cat": "__metadata", "pid": lanes["aicore_tasks"], "tid": worker}
        events.append({**track, "name": "thread_name", "args": {"name": name}})
        events.append({**track, "name": "thread_sort_index", "args": {"sort_index": order}})
    for row in tasks:
        events.append(
            {
                "ph": "X",
                "cat": "event",
                "name": row["population"],
                "pid": lanes[row["population"]],
                "tid": row["lane"],
                "ts": (row["start_raw"] - origin) * scale,
                "dur": (row["end_raw"] - row["start_raw"]) * scale,
                "args": {
                    **row["fields"],
                    "clock_domain": domain,
                    "population": row["population"],
                    "stream_index": row["stream_index"],
                    "record_index": row["record_index"],
                    "start_raw": row["start_raw"],
                    "end_raw": row["end_raw"],
                },
            }
        )
    metadata["runtime"] = resolve_runtime(runtime_name)
    trace = {"traceEvents": events, "metadata": metadata}
    if output_path is not None:
        _atomic_json(Path(output_path), trace)
    return trace


def _read_clock_alignment(raw):
    """Validate saved anchors, bounds, and the capture counter frequency."""
    if _is_recorded_window(raw):
        return None
    metadata = raw.get("metadata") or {}
    record = metadata.get("clock_alignment")
    if record is None:
        return None
    if not isinstance(record, dict):
        raise ValueError("clock_alignment must be an object")
    if record.get("status") == "unavailable":
        return None
    if record.get("status") != "bounded":
        raise ValueError("unsupported clock_alignment status")
    if any(type(record.get(key)) is not int for key in _CLOCK_ALIGNMENT_FIELDS[1:]):
        raise ValueError("clock_alignment anchors and bounds must be integers")
    frequency_hz = metadata.get("clock_freq_hz")
    if type(frequency_hz) is not int or frequency_hz <= 0:
        raise ValueError("capture metadata has no usable clock_freq_hz")
    lo, hi = record["host_anchor_min_ns"], record["host_anchor_max_ns"]
    if record["device_anchor_cycles"] <= 0 or not 0 < lo <= record["host_anchor_ns"] <= hi:
        raise ValueError("invalid clock_alignment bounds")
    return _StoredClockAlignment(record, frequency_hz)


def _clock_alignment_record(placement, spans=()):
    """Serialize one mapping, bounding both window slack and phase-join freedom."""
    if placement.capture is None or placement.join is None:
        raise ValueError("clock alignment requires device records")
    anchor = placement.capture.extent[0]
    candidates = [
        containment.place(
            placement.host,
            placement.capture,
            containment.Join(origin, placement.join.interval_cycles, placement.join.sources),
        )
        for origin in placement.join.interval_cycles
    ]
    lo = math.floor(min(item.map_cycles_to_host_ns(anchor) for item in candidates))
    hi = math.ceil(max(item.map_cycles_to_host_ns(anchor) + item.slack_ns for item in candidates))
    record = {
        "status": "bounded",
        "device_anchor_cycles": anchor,
        "host_anchor_ns": int(round(placement.map_cycles_to_host_ns(anchor))),
        "host_anchor_min_ns": lo,
        "host_anchor_max_ns": hi,
    }
    roots = [
        s
        for s in spans
        if (s.pid, s.inv) == (placement.host.pid, placement.host.inv)
        and s.name == containment.RUN_SPAN
        and not s.is_device
    ]
    if len(roots) == 1:
        attrs = _parsed_attrs(roots[0])
        if all(type(attrs.get(field)) is int for field in _PIPELINE_IDENTITY_FIELDS):
            record["host_identity"] = dict(
                os_pid=placement.host.pid,
                host_invocation=placement.host.inv,
                **{field: attrs[field] for field in _PIPELINE_IDENTITY_FIELDS},
            )
    return record


def _json_object_members(text, start):
    """Locate value spans without reformatting the surrounding JSON."""
    decoder = json.JSONDecoder()

    def skip_space(position):
        while text[position] in " \t\r\n":
            position += 1
        return position

    cursor = skip_space(start + 1)
    while text[cursor] != "}":
        key, cursor = decoder.raw_decode(text, cursor)
        cursor = skip_space(cursor)
        if text[cursor] != ":":
            raise ValueError("invalid JSON object member")
        value_start = skip_space(cursor + 1)
        _value, value_end = decoder.raw_decode(text, value_start)
        yield key, value_start, value_end
        cursor = skip_space(value_end)
        if text[cursor] == ",":
            cursor = skip_space(cursor + 1)
        elif text[cursor] != "}":
            raise ValueError("invalid JSON object separator")


def _replace_alignment_text(text, record):
    """Only the alignment value is rewritten; compact task rows stay compact."""
    root_start = len(text) - len(text.lstrip())
    metadata_start = next(
        (start for key, start, _end in _json_object_members(text, root_start) if key == "metadata"),
        None,
    )
    if metadata_start is None or text[metadata_start] != "{":
        raise ValueError("capture metadata must be an object")
    encoded = json.dumps(record, separators=(",", ":"), ensure_ascii=True)
    members = list(_json_object_members(text, metadata_start))
    for key, start, end in members:
        if key == "clock_alignment":
            return text[:start] + encoded + text[end:]
    newline = "\r\n" if "\r\n" in text else "\n"
    insertion = members[-1][2] if members else metadata_start + 1
    addition = ("," if members else "") + newline + '    "clock_alignment": ' + encoded
    return text[:insertion] + addition + text[insertion:]


def _write_clock_alignment_record(path, raw, record):
    """Replace the complete JSON atomically, preserving its data and permissions."""
    metadata = raw.setdefault("metadata", {})
    if metadata.get("clock_alignment") == record:
        return
    # Conversion must use the mapping calculated for this run even when the
    # source is read-only or changes before the best-effort writeback.
    metadata["clock_alignment"] = record
    path = Path(path).resolve()
    # The writeback source must still contain the same raw capture.
    source_text = path.read_bytes().decode("utf-8")
    current = json.loads(source_text)
    if _capture_without_alignment(current) != _capture_without_alignment(raw):
        raise ValueError("capture changed during clock alignment")
    updated_text = _replace_alignment_text(source_text, record)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            os.fchmod(output.fileno(), path.stat().st_mode & 0o777)
            output.write(updated_text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _host_record_bounds(raw):
    values = []
    # These are Host-clock records, and only they bound the invocation.
    for name in ("host_orchestrator_phases", "host_device_uploads"):
        for record in containment._phase_records(raw.get(name)):
            values.extend(int(record[field]) for field in ("start_host_ns", "end_host_ns") if record.get(field, 0) > 0)
    return (min(values), max(values)) if values else None


def _capture_run_epoch(raw):
    """The run a background-collected capture names, or ``None`` for any other.

    ``metadata.collection`` is written only for a capture the collector kept
    past its own run boundary, so its absence is what a single-run capture
    looks like and not a defect.
    """
    collection = (raw.get("metadata") or {}).get("collection")
    if not isinstance(collection, dict):
        return None
    # Device execution boundaries own the artifact. The native epoch, when
    # supplied, identifies only the corresponding Host STRACE root span.
    identity_field = "host_span_run_epoch" if collection.get("execution_end") else "run_epoch"
    epoch = collection.get(identity_field)
    return epoch if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0 else None


def _span_run_epoch(span):
    """``run_epoch`` off a root ``chip.run`` span's attrs, or ``None``.

    The same number the capture carries, written by the run that produced both.
    Read on its own rather than through ``containment._host_identity``, whose
    four-field key is absent for a synchronous launch that still has an epoch.
    """
    if span is None:
        return None
    for item in span.attrs.split():
        key, separator, value = item.partition("=")
        if separator and key == "run_epoch":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _matching_capture_host_windows(raw, spans, sidecar):
    windows = containment.host_windows(spans)
    by_name = {(span.pid, span.inv, span.name): span for span in spans}
    windows = [
        window
        for window in windows
        if not by_name[(window.pid, window.inv, containment.RUNNER_SPAN)].is_device
        and by_name[(window.pid, window.inv, containment.DEVICE_WALL_SPAN)].is_device
    ]
    roots = {(span.pid, span.inv): span for span in spans if span.name == containment.RUN_SPAN and not span.is_device}
    identity = containment.capture_identity(sidecar)
    pid = (sidecar or {}).get("host_pid")
    if pid is not None:
        windows = [window for window in windows if window.pid == int(pid)]
    if identity is not None:
        windows = [window for window in windows if window.identity is None or window.identity == identity]
    host_bounds = _host_record_bounds(raw)
    if host_bounds is not None:
        windows = [
            window
            for window in windows
            if (root := roots.get((window.pid, window.inv))) is not None
            and root.ts <= host_bounds[0] <= host_bounds[1] <= root.ts + root.dur
        ]
    windows = [
        window for window in windows if window.start_ns > 0 and window.duration_ns > 0 and window.device_wall_ns > 0
    ]
    # A background-collected capture names its run, and that run's root
    # `chip.run` span carries the same number. Adjacent runs overlap on the Host
    # clock — a predecessor's root span is still open while its successor binds
    # — so containment alone can leave one candidate per overlapping run.
    #
    # The number is per process and nothing in a capture names its own process,
    # so a candidate set the pid and identity filters did not collapse carries
    # no comparable identity. Where the logs identify runs, this capture's run
    # must be among them; logs carrying no `run_epoch` predate it, and absence
    # is not contradiction.
    epoch = _capture_run_epoch(raw)
    collection = (raw.get("metadata") or {}).get("collection") or {}
    if epoch is None and not collection.get("execution_end"):
        epochs = {row[6] for row in raw.get("aicore_tasks", []) if len(row) >= 7}
        if len(epochs) == 1:
            observed = next(iter(epochs))
            epoch = observed if type(observed) is int and observed > 0 else None
    if epoch is not None and windows:
        if len({window.pid for window in windows}) > 1:
            raise ValueError("candidate Host invocations span processes, and a run_epoch is per process")
        identified = [(window, _span_run_epoch(roots.get((window.pid, window.inv)))) for window in windows]
        if any(found is not None for _, found in identified):
            matched = [window for window, found in identified if found == epoch]
            if len(matched) != 1:
                raise ValueError(f"no single Host invocation carries this capture's run_epoch {epoch}")
            windows = matched
    if not windows:
        raise ValueError("no matching Host runner_run/device_wall windows")
    return windows


def _is_host_orchestrated_capture(raw):
    """Whether a level-3/4 capture carries host-side orchestration data to align.

    Clock alignment maps a host-orchestrated capture's device cycles onto the host
    CLOCK_MONOTONIC axis, so what decides it is whether the capture holds host
    orchestration records -- a property of the data, not of the runtime name. Every
    field tested below is written only when the collector received host phase records
    (chip_swimlane_collector.cpp), and only host_build_graph produces those today, so
    naming that runtime here would restate what these fields already say and would
    silently exclude any future runtime that grows the same capture.
    """
    if raw.get("chip_swimlane_level") not in (3, 4):
        return False
    metadata = raw.get("metadata") or {}
    return (
        metadata.get("orchestrator_source") == "host"
        or bool(raw.get("host_orchestrator_phases"))
        or bool(raw.get("host_device_uploads"))
        or isinstance(metadata.get("host_capture"), dict)
    )


def _select_alignment_window(raw, spans, sidecars):
    matches = {}
    last_error = None
    for sidecar in [one for one in sidecars if one] or [None]:
        try:
            for window in _matching_capture_host_windows(raw, spans, sidecar):
                matches[window.pid, window.inv] = window
        except ValueError as error:
            last_error = error
    if not matches and last_error is not None:
        raise last_error
    if len(matches) != 1:
        raise ValueError("capture does not uniquely identify a Host invocation")
    window = next(iter(matches.values()))
    return window


def _prepare_capture_clock_alignment(path, host_logs=None):
    """Return an enriched host-orchestrated capture and any available placement diagnostics.

    Explicit logs request a fresh calculation. With no override, a valid saved
    mapping is sufficient and no log or sidecar is read.
    """
    path = Path(path)
    if path.name == "chip_swimlane_records.json" and (path.parent / "wse_sram.json").is_file():
        from simpler_setup.tools.wse.calendar_recording import read_recording  # noqa: PLC0415

        raw = read_recording(path)
    else:
        raw = json.loads(path.read_text())
    if _is_recorded_window(raw):
        if host_logs is not None:
            raise ValueError("recorded windows cannot use single-invocation Host placement")
        return raw, None
    if not _is_host_orchestrated_capture(raw):
        return raw, None
    try:
        saved = _read_clock_alignment(raw) if host_logs is None else None
        if saved is not None:
            return raw, saved
    except ValueError as error:
        print(f"Warning: ignoring saved clock alignment: {error}", file=sys.stderr)

    placement = None
    try:
        companions = _companion_directory(path)
        logs = (
            [Path(log) for log in host_logs]
            if host_logs is not None
            else (sorted(companions.glob("host_clock_alignment.*.log")) or sorted(companions.glob("host.*.log")))
        )
        if not logs:
            raise ValueError("no Host log available")
        spans = []
        for log in logs:
            with log.open() as input_file:
                spans.extend(parse_spans(input_file))

        sidecars = []
        for name in ("dispatch_identity.json", "dispatch_identity.timing.json"):
            candidate = companions / name
            sidecars.append(json.loads(candidate.read_text()) if candidate.is_file() else None)
        window = _select_alignment_window(raw, spans, sidecars)
        capture = containment.capture_windows(raw)
        placement = containment.place(window, capture)
        record = _clock_alignment_record(placement, spans)
    except (OSError, ValueError, KeyError, TypeError) as error:
        placement = None
        record = {"status": "unavailable", "reason": str(error)}
        print(f"Warning: clock alignment skipped: {error}", file=sys.stderr)
    try:
        _write_clock_alignment_record(path, raw, record)
    except (OSError, ValueError) as error:
        # A read-only source can still be converted with the computed mapping.
        raw.setdefault("metadata", {})["clock_alignment"] = record
        print(f"Warning: could not save clock alignment: {error}", file=sys.stderr)
    return raw, placement


def read_perf_data(filepath, *, timeline_origin_ns=None, placement=None):
    """Read and decode performance data from a swimlane JSON file."""
    with open(filepath) as file:
        data = json.load(file)
    return _decode_perf_data(data, timeline_origin_ns=timeline_origin_ns, placement=placement, source=str(filepath))


def _decode_perf_data(data, *, timeline_origin_ns=None, placement=None, source=None):  # noqa: PLR0912, PLR0915
    """Decode performance data from an already-loaded swimlane document.

    Host dumps raw cycle-domain per-stream records plus metadata; this
    function joins AICore execution records with Scheduler task timing. Schema:

        {
          "chip_swimlane_level": <1..4>,
          "metadata": {
            "clock_freq_hz": <int>,
            "num_cores": <int>,
            "core_types": ["aic"|"aiv", ...],   # indexed by core_id
            "core_to_thread": [<int>, ...]      # optional (level >= 3)
          },
          "aicore_tasks": [[core_id, task_token, reg_task_id, start_cycles,
                            end_cycles, receive_to_start_cycles, run_epoch], ...],
          "scheduler_tasks": {
            "producer": "<aicpu|aicore>",
            "records": [[core_id, reg_task_id, dispatch_cycles, finish_cycles, run_epoch], ...]
          },
          "scheduler_records": {"streams": [...]},
          "aicpu_lifecycle_records": [{aicpu_thread_id, ..._cycles}, ...],
          "aicpu_orchestrator_phases":  [ [ {submit_idx, task_id, start_cycles, end_cycles, run_epoch}, ... ], ... ],
          "host_orchestrator_phases":   [ [ {submit_idx, task_id, start_host_ns, end_host_ns}, ... ], ... ]
        }

    Run identity. Per-task tokens are per-run: reg_task_id restarts at 0 every
    run, and a graph's task ids repeat whenever it is re-executed. So the join
    key is (run_epoch, core_id, reg_task_id) — the epoch is not decoration, it
    is what makes the key unique once one file holds more than one run. Task
    rows and graph execution instances carry it for the same reason.

    Every row carries it: aicore_tasks rows carry seven timing columns plus
    the block index and count for A5 HBG calendar captures. The scheduler_tasks
    rows five, and each phase record has a ``run_epoch`` field. A row of any
    other width is a producer this module does not read.

    The runtime selects the TaskId format. The optional scheduler_model
    selects the calendar row layout for A5 HBG. Each row must match its declared
    layout.

    aicore_tasks columns: the trailing receive_to_start_cycles is a uint32
    delta = AICore-side `start_time - receive_time`, where receive_time is
    captured immediately after AICore's `read_reg(DATA_MAIN_BASE)` returns the
    new task_id (before the per-task dcci + ack pair). Lets DFX split per-task
    head_OH into the AICPU→AICore NoC propagation (dispatch_ts → receive_time,
    hardware-bound) and the AICore-local dcci + ack cost (receive_time →
    start_time, software-tunable).

    ``placement`` optionally supplies a ``containment.Placement`` — where this
    capture's device clock sits on the Host CLOCK_MONOTONIC axis, derived from
    the Host span that brackets it (see ``containment``). With one, device
    records are emitted on the Host timeline. Placement diagnostics report
    block-start slack and separate phase-join freedom; saved anchor bounds
    include both. With no explicit placement, a valid saved
    ``metadata.clock_alignment`` is reused. If neither is available, device
    records remain relative and the HBG composite only preserves causal order.

    ``timeline_origin_ns`` optionally supplies a Host CLOCK_MONOTONIC origin
    shared by several same-host Rank files. It requires an explicit or saved
    placement: a Host origin is meaningless on a relative device timeline.

    Returns a dict shaped for `generate_chrome_trace_json`,
    `print_task_statistics`, and `sched_overhead_analysis`: `tasks`,
    `scheduler_records`, `aicpu_orchestrator_phases`,
    `core_to_thread`.

    The join logic that used to live in `export_swimlane_json` (host C++):

      - per-core `reg_task_id → (task_token, start_cycles, end_cycles)` map
        from `aicore_tasks` (the AICore is the canonical identity producer)
      - `base_time_cycles` = min non-zero timestamp across all streams (task,
        phase, orch)
      - cycles → µs via `clock_freq_hz` from metadata (a2a3=50 MHz, a5=1 GHz —
        the freq MUST come from the host, never be hardcoded here)
      - join `scheduler_tasks.records` by `(core_id, reg_task_id)`; unmatched rows are
        dropped and counted
      - level 1 accepts AICore-only task records; higher levels require Scheduler
        dispatch/finish timing for every emitted task
      - sort joined `tasks` by `task_id` (= task_token)
      - convert phase records from `*_cycles` → `*_time_us`

    Raises:
        ValueError: If the JSON is malformed.
    """
    if _is_recorded_window(data):
        if placement is not None or timeline_origin_ns is not None:
            raise ValueError("recorded windows cannot use single-invocation Host placement")
        return _decode_recorded_window(data)
    level = int(data.get("chip_swimlane_level"))
    if level not in [1, 2, 3, 4]:
        raise ValueError(f"Unsupported chip_swimlane_level: {level} (expected 1, 2, 3, or 4)")

    metadata = data.get("metadata") or {}
    saved_alignment = metadata.get("clock_alignment")
    if placement is None:
        try:
            placement = _read_clock_alignment(data)
        except ValueError as error:
            print(f"Warning: ignoring saved clock alignment: {error}", file=sys.stderr)
            saved_alignment = {"status": "unavailable", "reason": str(error)}
    clock_freq_hz = int(metadata.get("clock_freq_hz") or 0)
    if clock_freq_hz <= 0:
        raise ValueError(f"metadata missing/zero clock_freq_hz: {clock_freq_hz}")
    core_types = list(metadata.get("core_types") or [])
    core_to_thread = list(metadata.get("core_to_thread") or [])

    aicore_rows = data.get("aicore_tasks") or []
    scheduler_task_section = data.get("scheduler_tasks")
    if scheduler_task_section is not None:
        if not isinstance(scheduler_task_section, dict):
            raise ValueError("scheduler_tasks must be an object")
        scheduler_task_producer = scheduler_task_section.get("producer")
        if scheduler_task_producer not in ("aicpu", "aicore"):
            raise ValueError("scheduler_tasks.producer must be 'aicpu' or 'aicore'")
        scheduler_task_rows = scheduler_task_section.get("records")
        # Width is checked per row rather than against a version field: a writer
        # that is wrong about its own rows would be wrong about the number too,
        # and one row of the wrong width is enough to say so.
        if not isinstance(scheduler_task_rows, list) or any(
            not isinstance(row, list) or len(row) != 5 for row in scheduler_task_rows
        ):
            raise ValueError("scheduler_tasks.records must contain five-column arrays")
    else:
        # No scheduler_tasks section: a level-1 capture, which times AICore
        # execution and nothing that dispatched it.
        scheduler_task_rows = []
        scheduler_task_producer = None
    lifecycle_raw = data.get("aicpu_lifecycle_records") or []
    if not isinstance(lifecycle_raw, list) or any(not isinstance(record, dict) for record in lifecycle_raw):
        raise ValueError("aicpu_lifecycle_records must be an array of objects")
    scheduler_stream_metadata = []
    scheduler_section = data.get("scheduler_records")
    if scheduler_section is not None:
        if not isinstance(scheduler_section, dict):
            raise ValueError("scheduler_records must be an object")
        scheduler_streams = scheduler_section.get("streams")
        if not isinstance(scheduler_streams, list):
            raise ValueError("scheduler_records.streams must be an array")
        sched_phases_raw = []
        for stream_index, stream in enumerate(scheduler_streams):
            if not isinstance(stream, dict):
                raise ValueError(f"scheduler_records.streams[{stream_index}] must be an object")
            records = stream.get("records")
            metrics = stream.get("metrics") or []
            if not isinstance(records, list) or not isinstance(metrics, list):
                raise ValueError(f"scheduler stream {stream_index} records/metrics must be arrays")
            # Exact-match on purpose: an unexpected or missing key is producer
            # drift, and this is the only place that would catch it.
            record_fields = {
                "start_cycles",
                "end_cycles",
                "run_epoch",
                "loop_iter",
                "kind",
                "tasks_processed",
                "task_id",
            }
            merged_records = []
            for record_index, record in enumerate(records):
                if not isinstance(record, dict) or set(record) != record_fields:
                    raise ValueError(
                        f"scheduler stream {stream_index} record {record_index} must contain exactly "
                        f"{sorted(record_fields)}"
                    )
                if int(record["end_cycles"]) < int(record["start_cycles"]):
                    raise ValueError(f"scheduler stream {stream_index} record {record_index} has a negative interval")
                merged_records.append(dict(record))
            for metric in metrics:
                if not isinstance(metric, dict) or "record_index" not in metric:
                    raise ValueError(f"scheduler stream {stream_index} has malformed metrics")
                record_index = int(metric["record_index"])
                if record_index < 0 or record_index >= len(merged_records):
                    raise ValueError(
                        f"scheduler stream {stream_index} metric record_index {record_index} is out of range"
                    )
                metric_values = {key: value for key, value in metric.items() if key != "record_index"}
                overwritten_fields = set(metric_values) & record_fields
                if overwritten_fields:
                    raise ValueError(
                        f"scheduler stream {stream_index} metric overwrites fixed record fields: "
                        f"{sorted(overwritten_fields)}"
                    )
                merged_records[record_index].update(metric_values)
            sched_phases_raw.append(merged_records)
            scheduler_stream_metadata.append(
                {
                    key: stream.get(key)
                    for key in (
                        "platform",
                        "producer",
                        "scheduler_id",
                        "worker_id",
                        "core_type",
                        "physical_core_id",
                        "cluster_index",
                        "cluster_lane",
                        "capture",
                    )
                }
            )
        sched_phases_raw, scheduler_stream_metadata = _place_streams_by_scheduler_id(
            sched_phases_raw, scheduler_stream_metadata
        )
    else:
        # No scheduler_records section: the capture is below the level that
        # records phases, so there are no streams to describe.
        sched_phases_raw = []
        scheduler_stream_metadata = []
    orch_phases_raw = data.get("aicpu_orchestrator_phases") or []
    host_orch_phases_raw = data.get("host_orchestrator_phases") or []
    raw_host_capture = metadata.get("host_capture")
    host_mode = (
        metadata.get("orchestrator_source") == "host"
        or bool(host_orch_phases_raw)
        or isinstance(raw_host_capture, dict)
    )
    if orch_phases_raw and host_mode:
        raise ValueError("both AICPU and host orchestrator phases are present; clock-domain source is ambiguous")

    # Which TaskId layout the records in this document carry. Resolved once here, and
    # strictly: nothing in a task_id value says which runtime minted it, so an absent or
    # unrecognised name is refused rather than guessed at. The file is named in the error
    # because a merged multi-rank run decodes several, and "metadata.runtime is missing"
    # alone does not say which one to re-capture.
    runtime_name = resolve_runtime(
        metadata.get("runtime"),
        source=f"{source}: metadata.runtime" if source else "metadata.runtime",
    )
    scheduler_model = metadata.get("scheduler_model")
    runtime = get(runtime_name, scheduler_model)
    calendar_capture = scheduler_model == CALENDAR_MODEL
    calendar_events_raw = None
    if "calendar_task_events" in data:
        if not calendar_capture or level < 2 or scheduler_task_producer != "aicore":
            raise ValueError("calendar_task_events requires an AICore-produced HBG calendar L2 or higher capture")
        calendar_events_raw = calendar_scheduler_view.parse_capture(data["calendar_task_events"])
    calendar_task_ranges = {}
    if "calendar_task_id_ranges" in data:
        if not calendar_capture or level != 1:
            raise ValueError("calendar_task_id_ranges requires a level 1 HBG calendar capture")
        calendar_task_ranges = calendar_scheduler_view.parse_calendar_task_ranges(data["calendar_task_id_ranges"])
    decode_task_id_fields = runtime.task_id_fields

    def task_id_fields(task_token, core_id, run_epoch):
        """This id's layout-dependent row fields, naming the row if it will not decode.

        A corrupt id space raises from the owning runtime's TaskId rather than
        rendering a plausible-looking field set (see hbg.TaskId.space). The raw value
        is in that message; which row carried it is not, and a capture holds
        thousands, so the row's join key is added here.
        """
        try:
            return decode_task_id_fields(task_token)
        except ValueError as exc:
            raise ValueError(
                f"{exc} -- carried by an aicore_tasks row with core_id={core_id}, run_epoch={run_epoch}"
            ) from exc

    actual_host_record_count = sum(len(records) for records in host_orch_phases_raw)
    if isinstance(raw_host_capture, dict):
        host_capture = dict(raw_host_capture)
        capture_status = str(host_capture.get("status") or "unknown")
        raw_dropped_records = host_capture.get("dropped_records")
        dropped_records = int(raw_dropped_records) if raw_dropped_records is not None else None
        reported_records = host_capture.get("recorded_records")
        count_matches = reported_records is None or int(reported_records) == actual_host_record_count
        # Completeness is per kind: the producer records every timed host
        # operation, of which this file carries the ones that submit a task, so
        # `expected_records` is the pass's task count and not its record count.
        # `pool_records`, when present, is the whole population and is carried
        # through for context rather than checked here.
        expected_records = host_capture.get("expected_records")
        expected_count_matches = expected_records is not None and int(expected_records) == actual_host_record_count
        host_capture_complete = (
            capture_status == "complete" and dropped_records == 0 and count_matches and expected_count_matches
        )
        validation_errors = []
        if not count_matches:
            validation_errors.append("recorded_record_count_mismatch")
        if expected_records is None:
            validation_errors.append("expected_record_count_missing")
        elif not expected_count_matches:
            validation_errors.append("expected_record_count_mismatch")
        if validation_errors:
            host_capture["converter_validation_errors"] = validation_errors
    elif host_mode:
        host_capture = {
            "status": "unknown",
            "recorded_records": actual_host_record_count,
            "dropped_records": None,
            "error": "legacy_capture_status_missing",
        }
        host_capture_complete = False
    else:
        host_capture = None
        host_capture_complete = False

    host_timestamps = [
        int(pr[field])
        for thread_records in host_orch_phases_raw
        for pr in thread_records
        for field in ("start_host_ns", "end_host_ns")
    ]
    source_host_origin_ns = int(
        metadata.get("host_orchestration_origin_ns") or metadata.get("host_timeline_origin_ns") or 0
    )
    if host_timestamps and source_host_origin_ns == 0:
        source_host_origin_ns = min(host_timestamps)
    host_origin_ns = source_host_origin_ns
    composite_timestamps = host_timestamps + [
        int(record[field])
        for record in data.get("host_device_uploads") or []
        for field in ("start_host_ns", "end_host_ns")
    ]
    # The unaligned composite preserves upload-before-dispatch causality only;
    # its seam is not a measurement of cross-domain latency.
    host_composite_end_us = (max(composite_timestamps) - host_origin_ns) / 1000.0 if composite_timestamps else 0.0

    # AICore lookup keyed by (run_epoch, core_id, reg_task_id). Two dispatches of
    # the same task_token to the same core (SPMD over-subscription, MIX
    # cluster spread) each get their own reg_task_id, so core+reg_task_id is
    # unique per dispatch *within one run* even when task_token collides.
    # It is not unique across runs: reg_task_id restarts at 0 every run, so a
    # file holding two runs has the same core+reg_task_id twice. run_epoch is
    # what separates them, which is why it leads the key.
    #
    # Key is (run_epoch, core_id, reg_task_id). Spelled loosely because this
    # module has no `from __future__ import annotations` and pyright targets 3.9.
    aicore_lookup: dict[tuple, tuple[int, int, int, int]] = {}
    calendar_worker_lanes = _calendar_worker_lanes(core_types) if calendar_capture else {}
    worker_fields = {}
    for row_index, row in enumerate(aicore_rows):
        row_fields = _aicore_record_fields(row, calendar_capture, row_index)
        core_id, task_token, reg_task_id, start_cycles, end_cycles, r2s_cycles, run_epoch = row[:7]
        start_cycles = int(start_cycles)
        end_cycles = int(end_cycles)
        r2s_cycles = int(r2s_cycles)
        run_epoch = int(run_epoch)
        if not (0 < start_cycles <= end_cycles):
            raise ValueError(f"aicore_tasks[{row_index}] has invalid timing: expected 0 < start_cycles <= end_cycles")
        if not (0 <= r2s_cycles < start_cycles):
            raise ValueError(
                f"aicore_tasks[{row_index}] has invalid receive_to_start_cycles: "
                "expected 0 <= receive_to_start_cycles < start_cycles"
            )
        key = (run_epoch, int(core_id), int(reg_task_id))
        if key in aicore_lookup:
            raise ValueError(f"duplicate aicore_tasks join key: {key}")
        if row_fields:
            cluster, role = calendar_worker_lanes[int(core_id)]
            row_fields.update(cluster_index=cluster, cluster_lane=role, kernel_only=True)
            worker_fields[key] = row_fields
        aicore_lookup[key] = (
            int(task_token),
            start_cycles,
            end_cycles,
            r2s_cycles,
        )

    scheduler_task_keys = [_scheduler_task_key(row) for row in scheduler_task_rows]
    if len(scheduler_task_keys) != len(set(scheduler_task_keys)):
        raise ValueError("scheduler_tasks contains duplicate (run_epoch, core_id, reg_task_id) join keys")
    for row_index, row in enumerate(scheduler_task_rows):
        dispatch_cycles = int(row[2])
        finish_cycles = int(row[3])
        if not (0 < dispatch_cycles <= finish_cycles):
            raise ValueError(
                f"scheduler_tasks.records[{row_index}] has invalid timing: "
                "expected 0 < dispatch_cycles <= finish_cycles"
            )
    if level >= 2:
        missing_scheduler_keys = sorted(set(aicore_lookup) - set(scheduler_task_keys))
        if missing_scheduler_keys:
            preview = ", ".join(str(key) for key in missing_scheduler_keys[:3])
            raise ValueError(
                f"level {level} requires Scheduler task timing for every AICore task; "
                f"missing {len(missing_scheduler_keys)} join key(s): {preview}"
            )

    # base_time = min non-zero timestamp across every stream that will be
    # emitted. Used as the cycle-domain zero for all µs conversions.
    base_time_cycles = None

    def _track(v):
        nonlocal base_time_cycles
        if v > 0 and (base_time_cycles is None or v < base_time_cycles):
            base_time_cycles = v

    for row in aicore_rows:
        # Only the timing columns matter for base_time tracking. The per-task
        # receive_time = start_cycles - receive_to_start_cycles is earlier than
        # start_cycles itself; track it so Worker View task bars that start at
        # receive_time don't land at a negative offset relative to the kernel
        # start.
        start_c = int(row[3])
        end_c = int(row[4])
        r2s_c = int(row[5])
        _track(start_c - r2s_c)
        _track(end_c)
    for _, _, d, f, _epoch in scheduler_task_rows:
        _track(int(d))
        _track(int(f))
    if calendar_events_raw is not None:
        for record in calendar_events_raw["records"]:
            _track(record["cycles"])
            _track(record.get("claim_start_cycles", 0))
            _track(record.get("kernel_start_cycles", 0))
            _track(record.get("wait_start_cycles", 0))
        for record in calendar_events_raw["boundary_records"]:
            _track(record["cycles"])
            _track(record.get("end_cycles", 0))
    for thread_records in sched_phases_raw:
        for pr in thread_records:
            _track(int(pr.get("start_cycles", 0)))
            _track(int(pr.get("end_cycles", 0)))
    for thread_records in orch_phases_raw:
        for pr in thread_records:
            _track(int(pr.get("start_cycles", 0)))
            _track(int(pr.get("end_cycles", 0)))
    lifecycle_cycle_fields = (
        "handshake_start_cycles",
        "handshake_complete_cycles",
        "config_start_cycles",
        "topology_complete_cycles",
        "context_publish_start_cycles",
        "context_publish_complete_cycles",
        "bootstrap_wait_start_cycles",
        "bootstrap_complete_cycles",
        "register_release_start_cycles",
        "register_release_end_cycles",
        "exit_signal_start_cycles",
        "exit_signal_end_cycles",
        "exit_wait_start_cycles",
        "exit_wait_end_cycles",
        "ready_publish_start_cycles",
        "ready_publish_end_cycles",
        "observe_start_cycles",
        "sinks_observed_cycles",
        "observe_end_cycles",
        "shutdown_start_cycles",
        "shutdown_end_cycles",
        "materialize_start_cycles",
        "graph_prepare_start_cycles",
        "graph_prepare_end_cycles",
        "materialize_end_cycles",
    )
    for record in lifecycle_raw:
        for field in lifecycle_cycle_fields:
            _track(int(record.get(field, 0)))

    if base_time_cycles is None:
        base_time_cycles = 0

    source_host_origin_ns = host_origin_ns
    if placement is not None and host_origin_ns == 0:
        # A capture with no Host records of its own still gets a Host origin
        # from the window it is placed in, so its lane starts where the run did
        # rather than at an arbitrary first record.
        host_origin_ns = int(placement.place_lo_ns)
    if timeline_origin_ns is not None:
        if placement is None:
            raise ValueError("a shared timeline origin requires a containment placement for this capture")
        host_origin_ns = int(timeline_origin_ns)
        if host_origin_ns <= 0:
            raise ValueError(f"invalid shared timeline origin: {host_origin_ns}")

    def _to_us(cycles):
        if cycles <= 0:
            return 0.0
        if placement is not None:
            return (placement.map_cycles_to_host_ns(cycles) - host_origin_ns) / 1000.0
        relative_device_us = (cycles - base_time_cycles) * 1_000_000 / clock_freq_hz
        if host_mode:
            # Fail-soft diagnostic layout: preserve both clock domains and only
            # encode the known happens-before relation. The physical gap at
            # this seam is unknown and must never feed cross-domain latency.
            return host_composite_end_us + relative_device_us
        return relative_device_us

    def _core_type(core_id):
        if 0 <= core_id < len(core_types):
            return core_types[core_id]
        return "aiv"

    tasks = []
    unmatched_per_core: dict[int, int] = defaultdict(int)

    if scheduler_task_rows:
        for row in scheduler_task_rows:
            core_id, reg_task_id, dispatch_cycles, finish_cycles, run_epoch = row
            core_id = int(core_id)
            reg_task_id = int(reg_task_id)
            run_epoch = int(run_epoch)
            ac = aicore_lookup.get((run_epoch, core_id, reg_task_id))
            if ac is None:
                unmatched_per_core[core_id] += 1
                continue
            task_token, start_cycles, end_cycles, r2s_cycles = ac
            dispatch_cycles = int(dispatch_cycles)
            finish_cycles = int(finish_cycles)
            start_us = _to_us(start_cycles)
            end_us = _to_us(end_cycles)
            dispatch_us = _to_us(dispatch_cycles)
            receive_us = _to_us(start_cycles - r2s_cycles)
            local_setup_us = start_us - receive_us
            tasks.append(
                {
                    "task_id": task_token,
                    "reg_task_id": reg_task_id,
                    "func_id": -1,
                    "core_id": core_id,
                    "core_type": _core_type(core_id),
                    **task_id_fields(task_token, core_id, run_epoch),
                    **worker_fields.get((run_epoch, core_id, int(reg_task_id)), {}),
                    "start_time_us": start_us,
                    "end_time_us": end_us,
                    "duration_us": end_us - start_us,
                    "dispatch_time_us": dispatch_us,
                    "finish_time_us": _to_us(finish_cycles),
                    "receive_time_us": receive_us,
                    "local_setup_us": local_setup_us,
                    "propagation_us": receive_us - dispatch_us,
                    "run_epoch": run_epoch,
                }
            )
    elif aicore_rows and level == 1:
        for row in aicore_rows:
            core_id, task_token, reg_task_id, start_cycles, end_cycles, r2s_cycles, run_epoch = row[:7]
            r2s_cycles = int(r2s_cycles)
            run_epoch = int(run_epoch)
            core_id = int(core_id)
            task_token = calendar_scheduler_view.calendar_task_token(
                calendar_task_ranges.get(run_epoch, ()), int(task_token)
            )
            start_us = _to_us(int(start_cycles))
            end_us = _to_us(int(end_cycles))
            receive_us = _to_us(int(start_cycles) - r2s_cycles)
            local_setup_us = start_us - receive_us
            tasks.append(
                {
                    "task_id": task_token,
                    "reg_task_id": int(reg_task_id),
                    "func_id": -1,
                    "core_id": core_id,
                    "core_type": _core_type(core_id),
                    **task_id_fields(task_token, core_id, run_epoch),
                    **worker_fields.get((run_epoch, core_id, int(reg_task_id)), {}),
                    "start_time_us": start_us,
                    "end_time_us": end_us,
                    "duration_us": end_us - start_us,
                    "receive_time_us": receive_us,
                    "local_setup_us": local_setup_us,
                    "run_epoch": run_epoch,
                    # propagation_us requires a Scheduler dispatch timestamp.
                }
            )
    elif aicore_rows:
        raise ValueError(f"level {level} requires Scheduler task timing records")

    if level == 1:
        lanes = _l1_worker_lanes(core_types)
        for task in tasks:
            task["worker_lane"] = lanes.get(task["core_id"])

    # Sorting by task_id alone would interleave two runs' executions of the same
    # task. Epoch leads so each run's tasks stay contiguous.
    tasks.sort(key=lambda t: (t["run_epoch"], int(t["task_id"])))

    total_unmatched = sum(unmatched_per_core.values())
    if total_unmatched > 0:
        worst = sorted(unmatched_per_core.items(), key=lambda kv: -kv[1])[:3]
        worst_str = ", ".join(f"core {c}: {n}" for c, n in worst)
        print(
            f"Warning: {total_unmatched} Scheduler task timing record(s) had no matching AICore record "
            f"(producer={scheduler_task_producer}, top offenders: {worst_str}); "
            "the missing AICore buffer(s) were dropped on rotation. Bump PLATFORM_AICORE_BUFFERS_PER_CORE if you "
            "see this regularly.",
            file=sys.stderr,
        )

    def _phase_us(pr):
        # Host already omits pop_hit / pop_miss for Complete records (terse
        # emit), so we don't need to re-strip zero deltas here.
        out = dict(pr)
        out["start_time_us"] = _to_us(int(pr.get("start_cycles", 0)))
        out["end_time_us"] = _to_us(int(pr.get("end_cycles", 0)))
        out.pop("start_cycles", None)
        out.pop("end_cycles", None)
        return out

    scheduler_records = []
    for thread_records in sched_phases_raw:
        converted = []
        for pr in thread_records:
            kind = pr.get("kind", "unknown")
            out = _phase_us(pr)
            # Downstream code branches on "phase" as the sched-record
            # discriminator; surface "kind" under that name.
            out["phase"] = kind
            out.pop("kind", None)
            converted.append(out)
        scheduler_records.append(converted)

    aicpu_orchestrator_phases = []
    for thread_records in orch_phases_raw:
        converted = []
        for pr in thread_records:
            out = _phase_us(pr)
            out["phase"] = "orch_submit"
            converted.append(out)
        aicpu_orchestrator_phases.append(converted)

    aicpu_lifecycle_records = []
    for record_index, record in enumerate(lifecycle_raw):
        converted = dict(record)
        for field in lifecycle_cycle_fields:
            if field not in converted:
                continue
            cycles = int(converted.pop(field))
            if cycles > 0:
                converted[field.removesuffix("_cycles") + "_time_us"] = _to_us(cycles)
        converted["record_index"] = record_index
        aicpu_lifecycle_records.append(converted)

    host_device_uploads = []
    for pr in data.get("host_device_uploads") or []:
        start_ns = int(pr.get("start_host_ns", 0))
        end_ns = int(pr.get("end_host_ns", 0))
        if start_ns < host_origin_ns or end_ns < start_ns:
            raise ValueError(f"invalid host device upload: origin={host_origin_ns}, start={start_ns}, end={end_ns}")
        out = dict(pr)
        out["start_time_us"] = (start_ns - host_origin_ns) / 1000.0
        out["end_time_us"] = (end_ns - host_origin_ns) / 1000.0
        out.pop("start_host_ns", None)
        out.pop("end_host_ns", None)
        host_device_uploads.append(out)

    host_orchestrator_phases = []
    for thread_records in host_orch_phases_raw:
        converted = []
        for pr in thread_records:
            start_ns = int(pr.get("start_host_ns", 0))
            end_ns = int(pr.get("end_host_ns", 0))
            if start_ns < host_origin_ns or end_ns < start_ns:
                raise ValueError(
                    f"invalid host orchestrator phase: origin={host_origin_ns}, start={start_ns}, end={end_ns}"
                )
            out = dict(pr)
            out["start_time_us"] = (start_ns - host_origin_ns) / 1000.0
            out["end_time_us"] = (end_ns - host_origin_ns) / 1000.0
            out["phase"] = "orch_submit"
            out.pop("start_host_ns", None)
            out.pop("end_host_ns", None)
            converted.append(out)
        if converted:
            host_orchestrator_phases.append(converted)

    out = {
        "chip_swimlane_level": level,
        "tasks": tasks,
    }
    # Carried through so every downstream stage picks the same TaskId layout this
    # decode did, rather than re-deriving it from something that only correlates.
    # Unconditional: resolve_runtime above already refused a document without it.
    out["runtime"] = runtime_name
    if scheduler_model is not None:
        out["scheduler_model"] = scheduler_model
    if scheduler_task_producer is not None:
        out["scheduler_task_producer"] = scheduler_task_producer
    if scheduler_records and runtime_name == HBG_RUNTIME:
        from importlib import import_module  # noqa: PLC0415

        scalar_profile = import_module(f"{runtime.__name__}.scalar_profile")

        profiles = scalar_profile.analyze_streams(
            sched_phases_raw,
            scheduler_stream_metadata,
            data.get("aicore_tasks", []),
        )
        idle_by_worker_epoch = defaultdict(list)
        if runtime_name == HBG_RUNTIME and level == 3 and not calendar_capture:
            for records, stream in zip(sched_phases_raw, scheduler_stream_metadata):
                if stream["producer"] == "aicore":
                    for record in records:
                        if record["kind"] == "idle":
                            key = stream["worker_id"], record["run_epoch"]
                            idle_by_worker_epoch[key].append((record["start_cycles"], record["end_cycles"]))
        for profile in profiles:
            if runtime_name == HBG_RUNTIME and level == 3 and not calendar_capture:
                scalar_profile.apply_l3_detail_policy(profile)
            profile["clock_freq_hz"] = clock_freq_hz
            if idle_by_worker_epoch and profile.get("complete"):
                key = profile["worker_id"], profile["run_epoch"]
                profile["no_progress_intervals"] = idle_by_worker_epoch.get(key, [])
            for key in ("rows", "exclusive"):
                for row in profile[key]:
                    row["start_time_us"] = _to_us(row["start_cycles"])
                    row["end_time_us"] = _to_us(row["end_cycles"])
        if profiles:
            out["scalar_profiles"] = profiles
    if scheduler_records:
        out["scheduler_records"] = scheduler_records
        out["scheduler_streams"] = scheduler_stream_metadata
    if aicpu_orchestrator_phases:
        out["aicpu_orchestrator_phases"] = aicpu_orchestrator_phases
        out["orchestrator_source"] = "aicpu"
    if aicpu_lifecycle_records:
        out["aicpu_lifecycle_records"] = aicpu_lifecycle_records
    if level in (1, 2) and calendar_capture and data.get("graph_instances"):
        out["graph_instances"] = data["graph_instances"]
    if calendar_events_raw is not None:
        out["calendar_task_events"] = calendar_scheduler_view.decode_capture(calendar_events_raw, _to_us)
    if host_device_uploads:
        out["host_device_uploads"] = host_device_uploads
    if host_mode:
        out["orchestrator_source"] = "host"
        trace_status = "complete" if host_capture_complete else "partial"
        out["timeline_metadata"] = {
            "layout": "containment_spliced" if placement is not None else "causal_composite",
            "trace_status": trace_status,
            "relation": metadata.get("timeline_relation", "host_orchestration_precedes_device"),
            "host_capture": host_capture,
            "host_records_complete": host_capture_complete,
            # Cross-domain gaps retain placement and phase-join uncertainty,
            # represented together by saved anchor bounds when available.
            "cross_domain_latency_available": placement is not None and host_capture_complete,
            "source_timeline_origin_ns": source_host_origin_ns,
            "timeline_origin_ns": host_origin_ns,
        }
        if placement is None:
            out["timeline_metadata"].update(
                {
                    "cross_domain_gap_unknown": True,
                    "logical_seam_us": host_composite_end_us,
                }
            )
        if host_orchestrator_phases:
            out["aicpu_orchestrator_phases"] = host_orchestrator_phases
        else:
            out["timeline_metadata"]["host_records_missing"] = True
    elif placement is not None:
        out["timeline_metadata"] = {
            "layout": "containment_spliced",
            # The placement is what makes the capture readable on the Host axis;
            # whether the capture itself is whole is `host_capture`'s business,
            # and a capture with no Host records of its own has none to lose.
            "trace_status": "complete",
            "host_records_complete": False,
            "cross_domain_latency_available": True,
            "source_timeline_origin_ns": source_host_origin_ns,
            "timeline_origin_ns": host_origin_ns,
        }
    if saved_alignment is not None and "timeline_metadata" not in out:
        out["timeline_metadata"] = {"layout": "device_relative", "cross_domain_latency_available": False}
    if "timeline_metadata" in out:
        if saved_alignment is not None:
            out["timeline_metadata"]["clock_alignment"] = saved_alignment
        if isinstance(placement, containment.Placement):
            out["timeline_metadata"]["placement"] = placement.metadata()
        host_clock_domain_id = metadata.get("host_clock_domain_id")
        if host_clock_domain_id:
            out["timeline_metadata"]["host_clock_domain_id"] = str(host_clock_domain_id)
    if core_to_thread:
        out["core_to_thread"] = core_to_thread
    return out


def load_deps_json(deps_path, *, sources_by_consumer=None):
    """Load a dep_gen replay output (``deps.json``).

    deps.json is the sole source of truth for the task graph in this tool:
    the device hot path no longer records per-task fanout (see PR #863). The
    typical workflow is a dep_gen run once per topology (``--enable-dep-gen``)
    to produce ``deps.json``, then any number of ``--enable-chip-swimlane`` runs
    that join their per-task timing against that captured graph.

    Returns:
        dict[int, list[int]] mapping ``pred_raw → [succ_raw, ...]``, or
        ``None`` if the file is missing, unreadable, or not v2-shaped. Tasks
        with no successors are absent from the dict (``defaultdict``-like
        lookup-miss semantics).
    """
    deps_path = Path(deps_path)
    if not deps_path.exists():
        return None
    try:
        with deps_path.open() as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"Warning: failed to read {deps_path}: {e}", file=sys.stderr)
        return None
    edges = data.get("edges")
    if not isinstance(edges, list):
        print(f"Warning: {deps_path} has no 'edges' array", file=sys.stderr)
        return None
    # One logical edge per task pair, with all recorded sources for the L2 details.
    by_pred: dict[int, list[int]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        pred = normalize_task_id_int(edge.get("pred"))
        succ = normalize_task_id_int(edge.get("succ"))
        if pred is None or succ is None:
            continue
        key = (pred, succ)
        if sources_by_consumer is not None and isinstance(edge.get("source"), str):
            sources_by_consumer.setdefault(succ, {}).setdefault(pred, set()).add(edge["source"])
        if key in seen:
            continue
        seen.add(key)
        by_pred[pred].append(succ)
    return dict(by_pred)


def load_deps_kernel_map(deps_path):
    """Build a ``task_id → kernel_ids[3]`` map from deps.json's ``tasks[]``.

    a2a3 dep_gen captures per-task ``kernel_ids = [aic, aiv0, aiv1]`` so the
    swimlane post-processor can resolve ``func_id`` at TASK_TIMING (level=1)
    where the AICore record alone is on disk and carries ``func_id == -1``.
    The trace generator uses the per-record ``core_type`` to pick the right
    subslot: ``aic → kernel_ids[0]``, ``aiv → kernel_ids[1]`` (falling back
    to ``[2]`` if AIV0 is inactive). Same pattern fanout edges already use
    (deps.json is the offline-joined identity source).

    Returns:
        dict[int, list[int]] mapping ``task_id → [aic, aiv0, aiv1]``,
        or ``None`` if the file is missing / unreadable / lacks the field.
        Entries without ``kernel_ids`` (pre-schema deps.json from older
        runs) are silently skipped — the caller treats a missing map as
        "no override available" and emits the ``func_-1_(...)`` fallback.
    """
    deps_path = Path(deps_path)
    if not deps_path.exists():
        return None
    try:
        with deps_path.open() as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return None
    kmap: dict[int, list[int]] = {}
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = normalize_task_id_int(task.get("task_id"))
        kids = task.get("kernel_ids")
        if tid is None or not isinstance(kids, list) or len(kids) != 3:
            continue
        kmap[tid] = [int(k) for k in kids]
    return kmap if kmap else None


def load_deps_block_map(deps_path):
    """Build a ``task_id → block_num`` map from deps.json's ``tasks[]``.

    Returns:
        dict[int, int] mapping ``task_id → block_num``, or ``None`` if
        the file is missing / unreadable / lacks the field. Entries without
        ``block_num`` default to 1 (non-SPMD).
    """
    deps_path = Path(deps_path)
    if not deps_path.exists():
        return None
    try:
        with deps_path.open() as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return None
    bmap: dict[int, int] = {}
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = normalize_task_id_int(task.get("task_id"))
        if tid is None:
            continue
        try:
            block_num = int(task.get("block_num", 1))
        except (TypeError, ValueError):
            block_num = 1
        block_num = max(block_num, 1)
        bmap[tid] = block_num
    return bmap if bmap else None


def _identify_spmd_task_ids(task_maps_by_run, deps_block_map=None):
    """Return task_ids whose dependency flow endpoints collapse to one subtask row.

    Multiplicity is counted **within a single run**. A task that executes once
    per run is not SPMD, however many runs a capture holds: counting rows in a
    map merged across runs turns every repeated single-core task into a
    spurious SPMD task, which both mislabels it and makes its dependency fan
    count the number of runs.

    ``deps_block_map`` stays authoritative where present, in both directions —
    ``block_num > 1`` marks SPMD outright, and ``block_num == 1`` is not
    second-guessed by observation.
    """
    spmd_ids: set[int] = set()
    if deps_block_map:
        for tid, block_num in deps_block_map.items():
            if block_num > 1:
                spmd_ids.add(tid)
    for task_map in task_maps_by_run.values():
        for tid, recs in task_map.items():
            if tid in spmd_ids or len(recs) <= 1:
                continue
            if deps_block_map and tid in deps_block_map:
                continue  # authoritative — don't second-guess block_num==1
            core_types = {r.get("core_type") for r in recs}
            if len(core_types) == 1:
                spmd_ids.add(tid)
    return spmd_ids


def _task_slice_start_us(task):
    """Start of the task slice emitted in Worker View."""
    if task.get("kernel_only"):
        return task["start_time_us"]
    receive_time_us = task.get("receive_time_us")
    return receive_time_us if receive_time_us is not None else task["start_time_us"]


def _scheduler_slice_start_us(task):
    """Start of the task slice emitted in Scheduler View."""
    dispatch_time_us = task.get("dispatch_time_us")
    finish_time_us = task.get("finish_time_us")
    if dispatch_time_us is None or dispatch_time_us < 0 or finish_time_us is None or finish_time_us <= 0:
        return float("inf")
    return dispatch_time_us


def _with_run_epoch(args, row):
    """Stamp an event's args with the run its record belongs to, where it has one.

    Every device-side record carries one: it is the trailing column on a task
    row and a field on every scheduler phase record. Host-side records do not
    and never will -- a submit or an upload is timed on the Host clock, which
    no device run bounds -- so the field is absent rather than unknown, and an
    event drawn from one is stamped with nothing.
    """
    if "run_epoch" in row:
        args["run_epoch"] = row["run_epoch"]
    return args


def _with_block_identity(args, row):
    _with_run_epoch(args, row)
    if "block_idx" in row:
        for field in (
            "reg_task_id",
            "block_idx",
            "block_num",
            "subtask_slot",
            "cluster_index",
            "cluster_lane",
        ):
            if field in row:
                args[field] = row[field]
    return args


# An absent (thread, run) bucket: no phases, and therefore no starts.
_NO_COMPLETES: tuple = ((), ())


def _build_complete_index(scheduler_phases):
    """Per-thread complete-phase lookup, built once for the whole conversion.

    Each entry carries the thread's completes in start order (``all``) and the
    same records bucketed by run, each bucket paired with its start times
    (``by_run``). The starts are cached next to the phases because every finish
    bisects them: rebuilding that list per query turns an indexed lookup into a
    full scan of the run's phases, and both the finish counter and the
    completion arrows query once per task.
    """
    index = []
    for thread_records in scheduler_phases:
        sorted_completes = sorted(
            (r for r in thread_records if r.get("phase") == "complete"),
            key=lambda r: r["start_time_us"],
        )
        by_run: dict = defaultdict(list)
        for record in sorted_completes:
            by_run[record.get("run_epoch")].append(record)
        index.append(
            {
                "all": sorted_completes,
                "by_run": {epoch: (phases, [c["start_time_us"] for c in phases]) for epoch, phases in by_run.items()},
            }
        )
    return index


def _select_complete_for_finish(indexed_phases, finish_us):
    """The complete phase containing ``finish_us``, else the next one to start.

    ``indexed_phases`` is one run's ``(phases, starts)`` pair from
    :func:`_build_complete_index`. Complete phases on one thread do not overlap,
    so the only candidate that can contain the timestamp is the last one
    starting at or before it. The next-start fallback covers a finish the
    scheduler had not yet drained — and is exactly why the pair has to be one
    run's: across runs it would step forward into a phase that executed in a
    different execution of the graph.
    """
    phases, starts = indexed_phases
    if not phases:
        return None
    idx = bisect.bisect_right(starts, finish_us)
    if idx > 0:
        prev_c = phases[idx - 1]
        if prev_c["start_time_us"] <= finish_us <= prev_c["end_time_us"]:
            return prev_c
    if idx < len(phases):
        return phases[idx]
    return None


def _execution_key(row):
    """Identity of one dispatch: ``(run_epoch, task_id, core_id, reg_task_id)``.

    Multi-block tasks can execute repeatedly on one core within the same run.
    The dispatch id distinguishes those executions; the static dependency graph
    still uses the original task_id. Older normalized rows without a dispatch
    id retain their run/task/core identity.
    """
    return (row["run_epoch"], row["task_id"], row["core_id"], row.get("reg_task_id"))


def _flow_anchor_rows(task_id, task_map, spmd_task_ids, slice_start, aicpu_worker_anchor_map=None):
    """Flow anchor rows selected by one view's visible slice start.

    Non-SPMD keeps every subtask row. SPMD collapses rows by
    ``(func_id, task_id)`` and keeps the earliest visible slice in each group,
    so MIX tasks with shared task_id but distinct AIC/AIV func_id values remain
    visible as separate dependency endpoints.

    Both ``task_map`` and ``aicpu_worker_anchor_map`` must already be scoped to
    a single run. Task ids repeat across runs, so a map spanning two of them
    returns anchors from both: either mixed endpoints, or — when the merged rows
    make one task's two executions look like two SPMD subtasks — the earliest
    run's row standing in for every run.
    """
    recs = task_map.get(task_id, [])
    if not recs and aicpu_worker_anchor_map:
        return aicpu_worker_anchor_map.get(task_id, [])
    if not recs:
        return []
    if task_id not in spmd_task_ids:
        return recs
    by_func: dict[int, dict] = {}
    for row in recs:
        func_id = row.get("func_id", -1)
        prev = by_func.get(func_id)
        if prev is None or (slice_start(row), row.get("core_id", 0)) < (
            slice_start(prev),
            prev.get("core_id", 0),
        ):
            by_func[func_id] = row
    return list(by_func.values())


def _worker_flow_anchor_rows(task_id, task_map, spmd_task_ids, aicpu_worker_anchor_map=None):
    """Worker View flow anchors."""
    return _flow_anchor_rows(task_id, task_map, spmd_task_ids, _task_slice_start_us, aicpu_worker_anchor_map)


def _scheduler_flow_anchor_rows(task_id, task_map, spmd_task_ids, aicpu_worker_anchor_map=None):
    """Scheduler View flow anchors."""
    return _flow_anchor_rows(task_id, task_map, spmd_task_ids, _scheduler_slice_start_us, aicpu_worker_anchor_map)


def _flow_row_pairs(pred_id, succ_id, task_map, spmd_task_ids, anchor_rows, aicpu_worker_anchor_map=None):
    """(pred_row, succ_row) pairs for one logical dependency edge in one view."""
    pred_rows = anchor_rows(pred_id, task_map, spmd_task_ids, aicpu_worker_anchor_map)
    succ_rows = anchor_rows(succ_id, task_map, spmd_task_ids, aicpu_worker_anchor_map)
    if not pred_rows or not succ_rows:
        return []
    return [(pred_row, succ_row) for pred_row in pred_rows for succ_row in succ_rows]


def _worker_dependencies(edges, fanin, kernel_ids, visible, display):
    """Project DAG paths through kernel-less controls onto this run's visible dependency endpoints."""
    controls = {ref for ref, kernels in kernel_ids.items() if kernels == [-1, -1, -1] and ref not in visible}
    extra = defaultdict(set)
    hints = {}
    sources = {}
    for consumer in visible:
        parents = fanin.get(consumer, ())
        notes = []
        for control in parents:
            if control not in controls:
                continue
            if control not in sources:
                pending = [control]
                visited = {control}
                producers = set()
                while pending:
                    for pred in fanin.get(pending.pop(), ()):
                        if pred in visible:
                            producers.add(pred)
                        elif pred in controls and pred not in visited:
                            visited.add(pred)
                            pending.append(pred)
                sources[control] = sorted(producers)
            if sources[control]:
                notes.append(f"{display(control)} ← {', '.join(display(ref) for ref in sources[control])}")
                for pred in sources[control]:
                    if pred not in parents and pred != consumer:
                        extra[pred].add(consumer)
        if notes:
            hints[consumer] = "; ".join(notes)
    return {**edges, **{pred: [*edges.get(pred, ()), *sorted(children)] for pred, children in extra.items()}}, hints


def _dependency_task_fan_count(task_id, spmd_task_ids, task_map, deps_block_map=None):
    """Logical subtask count for dependency metadata (SPMD block_num, else 1).

    ``task_map`` is this run's. A task the run never executed on AICore — a
    dummy, predicated-skip or alloc node anchored on an AICPU slice — has no row
    here and contributes one logical endpoint, so the count is defined without
    dereferencing a row that does not exist.
    """
    if task_id in spmd_task_ids:
        if deps_block_map and task_id in deps_block_map:
            return deps_block_map[task_id]
        return len(task_map.get(task_id) or ()) or 1
    return 1


def _append_dependency_flow_pair(  # noqa: PLR0913
    events,
    flow_id,
    flow_name,
    src_pid,
    src_tid,
    src_ts,
    src_event_id,
    dst_pid,
    dst_tid,
    dst_ts,
    dst_event_id,
    *,
    input_task_count=1,
    output_task_count=1,
):
    flow_s = {
        "cat": "flow",
        "id": flow_id,
        "name": flow_name,
        "ph": "s",
        "pid": src_pid,
        "tid": src_tid,
        "ts": src_ts,
        "input_task_count": input_task_count,
        "output_task_count": output_task_count,
    }
    if src_event_id is not None:
        flow_s["bind_id"] = src_event_id
    events.append(flow_s)

    flow_f = {
        "cat": "flow",
        "id": flow_id,
        "name": flow_name,
        "ph": "f",
        "pid": dst_pid,
        "tid": dst_tid,
        "ts": dst_ts,
        "bp": "e",
        "input_task_count": input_task_count,
        "output_task_count": output_task_count,
    }
    if dst_event_id is not None:
        flow_f["bind_id"] = dst_event_id
    events.append(flow_f)


def resolve_func_id_from_kernel_map(task_id, core_type, kernel_map):
    """Look up the active ``func_id`` for a TASK_TIMING record via dep_gen.

    Picks the kernel_ids[3] subslot by record ``core_type``. Returns the
    resolved func_id (>= 0) on a hit, or -1 if no usable subslot was found
    (caller keeps the original -1 and emits the ``func_-1_(...)`` fallback
    name). The choice for ``aiv`` prefers AIV0 ([1]) and falls back to AIV1
    ([2]) — works for pure-AIV and MIX-with-single-AIV records; for MIX
    records that span both AIVs the host swimlane record only tells us the
    lane is "aiv", so the resolver may name an AIV1 lane after AIV0's
    kernel. Acceptable trade-off until the host emits a lane-disambiguated
    core_type ("aiv0" / "aiv1").
    """
    if kernel_map is None or task_id is None:
        return -1
    kids = kernel_map.get(int(task_id))
    if not kids:
        return -1
    if core_type == "aic":
        return kids[0] if kids[0] >= 0 else -1
    # "aiv": prefer AIV0, fall back to AIV1.
    for idx in (1, 2):
        if kids[idx] >= 0:
            return kids[idx]
    return -1


def resolve_task_func_id_from_kernel_map(task_id, kernel_map):
    """Look up the first active ``func_id`` for a task without an AICore row."""
    if kernel_map is None or task_id is None:
        return -1
    kids = kernel_map.get(int(task_id))
    if not kids:
        return -1
    return next((func_id for func_id in kids if func_id >= 0), -1)


def load_kernel_config(config_path):
    """Load kernel configuration from kernel_config.py file.

    Args:
        config_path: Path to kernel_config.py file

    Returns:
        dict: Mapping from func_id (as string) to function name
              Example: {"0": "QK", "1": "SF", "2": "PV", "3": "UP"}
              Entries without 'func_id' or 'name' are skipped with a warning

    Raises:
        ValueError: If file cannot be loaded or KERNELS definition is missing
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise ValueError(f"Kernel config file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("kernel_config", config_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load module from: {config_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Extract func_id to name mapping from KERNELS list
    if not hasattr(module, "KERNELS"):
        raise ValueError("kernel_config.py missing KERNELS definition")

    func_id_to_name = {}
    for kernel in module.KERNELS:
        # Skip entries without func_id
        if "func_id" not in kernel:
            print(f"Warning: Kernel entry missing 'func_id', skipping: {kernel}", file=sys.stderr)
            continue

        func_id = kernel["func_id"]

        # If name is missing, we'll fall back to default naming (Func_{func_id})
        if "name" not in kernel:
            print(
                f"Warning: Kernel entry for func_id={func_id} missing 'name', will use default naming",
                file=sys.stderr,
            )
            continue

        # Store as string to match JSON format
        func_id_to_name[str(func_id)] = kernel["name"]

    return func_id_to_name


def load_func_names_json(json_path):
    """Load name mapping from a SceneTest JSON file.

    Each level's mapping carries ``callable_id_to_name`` for its
    next-level-down callables and a ``level`` tag.  The tool uses
    ``callable_id_to_name`` directly — no cross-level merging.

    Returns:
        tuple: (callable_id_to_name dict, orchestrator_name str or None)
    """
    path = Path(json_path)
    if not path.exists():
        raise ValueError(f"Func names JSON not found: {path}")
    with open(path) as f:
        data = json.load(f)
    return data.get("callable_id_to_name", {}), data.get("orchestrator_name")


def print_task_statistics(tasks, func_id_to_name=None, chip_swimlane_level=None):
    """Print task statistics grouped by func_id.

    Exec = kernel execution time (end_time_us - start_time_us) on AICore.
    Latency = Scheduler view: finish_time_us - dispatch_time_us (includes head OH + Exec + tail OH).
    High Latency with low Exec means scheduler/polling overhead (tail OH = finish_ts recorded
    when the scheduler loop next sees the completed handshake; reordering the loop to process
    completed tasks first reduces this).

    Args:
        tasks: List of task dicts
        func_id_to_name: Optional dict mapping func_id to function name
        chip_swimlane_level: Source collection level. Level 2 and above include
            Scheduler per-task dispatch/finish timestamps.
    """
    has_scheduler_timing = any(
        task.get("dispatch_time_us", -1) >= 0 and task.get("finish_time_us", 0) > 0 for task in tasks
    )

    # Group tasks by func_id with extended metrics
    func_stats: defaultdict[Any, dict[str, Any]] = defaultdict(
        lambda: {
            "durations": [],
            "head_overheads": [],
            "tail_overheads": [],
            "propagations": [],  # dispatch_ts → AICore receive_time (NoC + FFTS)
            "local_setups": [],  # receive_time → start_time (dcci + ack on AICore)
            "latencies": [],
            "valid_timing_exec_time": 0.0,
            "total_latency": 0.0,
        }
    )

    # Track global min dispatch and max finish times
    min_dispatch_time = float("inf")
    max_finish_time = float("-inf")
    min_aicore_time = float("inf")
    max_aicore_time = float("-inf")

    for task in tasks:
        func_id = task["func_id"]
        duration = task["duration_us"]
        func_stats[func_id]["durations"].append(duration)

        start_time = task["start_time_us"]
        end_time = task["end_time_us"]
        receive_time = task.get("receive_time_us")
        min_aicore_time = min(min_aicore_time, receive_time if receive_time is not None else start_time)
        max_aicore_time = max(max_aicore_time, end_time)

        if "local_setup_us" in task:
            func_stats[func_id]["local_setups"].append(task["local_setup_us"])

        # Scheduler metrics require valid timestamps for this task.
        if task.get("dispatch_time_us", -1) >= 0 and task.get("finish_time_us", 0) > 0:
            dispatch_time = task["dispatch_time_us"]
            finish_time = task["finish_time_us"]

            # Head overhead: start_time_us - dispatch_time_us
            head_overhead = start_time - dispatch_time
            func_stats[func_id]["head_overheads"].append(head_overhead)

            # Tail overhead: finish_time_us - end_time_us
            tail_overhead = finish_time - end_time
            func_stats[func_id]["tail_overheads"].append(tail_overhead)

            # Head OH split, which needs a dispatch timestamp to measure the
            # AICPU→AICore propagation against; a level-1 capture has none.
            if "propagation_us" in task:
                func_stats[func_id]["propagations"].append(task["propagation_us"])

            # Latency: finish_time_us - dispatch_time_us
            latency = finish_time - dispatch_time
            func_stats[func_id]["latencies"].append(latency)

            # Accumulate execution time and latency for ratio calculation
            func_stats[func_id]["valid_timing_exec_time"] += duration
            func_stats[func_id]["total_latency"] += latency

            # Track global times
            min_dispatch_time = min(min_dispatch_time, dispatch_time)
            max_finish_time = max(max_finish_time, finish_time)

    # Print statistics
    print("\n" + "=" * 140)
    print("Task Statistics by Function")
    level_descriptions = {
        1: "AICore timing only",
        2: "AICore + Scheduler task timing",
        3: "AICore + Scheduler task timing + scheduler phases",
        4: "full collection with orchestrator phases",
    }
    if chip_swimlane_level is None:
        level_description = "unknown"
        level_value = "unknown"
    else:
        level_description = level_descriptions.get(chip_swimlane_level, "unknown")
        level_value = chip_swimlane_level
    print(f"  Source chip_swimlane_level: {level_value} ({level_description}; recorded in chip_swimlane_records.json)")
    print("  Exec = kernel time on AICore; Latency = dispatch->finish (incl. head OH + Exec + tail OH)")
    print("  Head OH split (v3): Prop = NoC propagation (dispatch_ts→AICore receive); Local = dcci+ack (receive→start)")
    pickup_label, entry_label = "Avg Prop(us)", "Avg Local(us)"
    print("=" * 140)
    print(
        f"{'Func_ID':<8} {'Func_Name':<12} {'Count':>5}   {'Avg Exec(us)':>12}  "
        f"{'Avg Latency(us)':>15}  {'Exec%':>6}   {'Avg Head OH(us)':>15}  {'Avg Tail OH(us)':>15}  "
        f"{pickup_label:>12}  {entry_label:>13}"
    )
    print("-" * 140)

    # Sort by func_id for consistent output
    total_count = 0
    total_duration = 0.0

    for func_id in sorted(func_stats.keys()):
        stats = func_stats[func_id]
        durations = stats["durations"]
        count = len(durations)
        sum_duration = sum(durations)
        avg_duration = sum_duration / count

        # Accumulate totals
        total_count += count
        total_duration += sum_duration

        # Get function name
        if func_id_to_name and str(func_id) in func_id_to_name:
            func_name = func_id_to_name[str(func_id)]
        else:
            func_name = f"func_{_func_id_to_letter(func_id)}"

        # Calculate averages
        avg_head_overhead = (
            sum(stats["head_overheads"]) / len(stats["head_overheads"]) if stats["head_overheads"] else 0
        )
        avg_tail_overhead = (
            sum(stats["tail_overheads"]) / len(stats["tail_overheads"]) if stats["tail_overheads"] else 0
        )
        valid_timing_count = len(stats["latencies"])
        avg_latency = stats["total_latency"] / valid_timing_count if valid_timing_count else 0
        # `None` (not NaN) signals "no v3 receive_time data on this func" so
        # the print line below renders a dash. NaN would force ruff's
        # PLR0124 self-compare idiom.
        avg_propagation = sum(stats["propagations"]) / len(stats["propagations"]) if stats["propagations"] else None
        avg_local_setup = sum(stats["local_setups"]) / len(stats["local_setups"]) if stats["local_setups"] else None

        # Execution and latency use the same valid scheduler timing samples.
        exec_ratio = (
            (stats["valid_timing_exec_time"] / stats["total_latency"] * 100) if stats["total_latency"] > 0 else 0
        )

        latency_str = f"{avg_latency:.2f}" if valid_timing_count else "-"
        exec_ratio_str = f"{exec_ratio:.1f}%" if valid_timing_count else "-"
        head_str = f"{avg_head_overhead:.2f}" if valid_timing_count else "-"
        tail_str = f"{avg_tail_overhead:.2f}" if valid_timing_count else "-"
        prop_str = f"{avg_propagation:>12.2f}" if avg_propagation is not None else f"{'-':>12}"
        local_str = f"{avg_local_setup:>13.2f}" if avg_local_setup is not None else f"{'-':>13}"
        print(
            f"{func_id:<8} {func_name:<12} {count:>5}   {avg_duration:>12.2f}  {latency_str:>15}  "
            f"{exec_ratio_str:>6}   {head_str:>15}  {tail_str:>15}  "
            f"{prop_str}  {local_str}"
        )

    # Print total row
    print("-" * 140)

    # Calculate total latency (sum of all latencies)
    total_latency_sum = sum(stats["total_latency"] for stats in func_stats.values())
    total_latency_str = f"{total_latency_sum:.2f}" if has_scheduler_timing else "-"
    print(f"{'TOTAL':<21} {total_count:>5}   {total_duration:>12.2f}  {total_latency_str:>15}")

    # Print total test execution time
    if has_scheduler_timing and min_dispatch_time != float("inf") and max_finish_time != float("-inf"):
        total_test_time = max_finish_time - min_dispatch_time
        print(f"\nTotal Test Time: {total_test_time:.2f} us (from earliest dispatch to latest finish)")
    elif not has_scheduler_timing and min_aicore_time != float("inf") and max_aicore_time != float("-inf"):
        aicore_observed_span = max_aicore_time - min_aicore_time
        print(
            f"\nAICore Observed Span: {aicore_observed_span:.2f} us (from earliest AICore receive to latest AICore end)"
        )

    # Task execution vs Scheduler overhead summary
    valid_timing_count = sum(len(stats["latencies"]) for stats in func_stats.values())
    valid_timing_exec_time = sum(stats["valid_timing_exec_time"] for stats in func_stats.values())
    if valid_timing_count > 0 and total_latency_sum > 0:
        avg_exec_us = valid_timing_exec_time / valid_timing_count
        avg_latency_us = total_latency_sum / valid_timing_count
        exec_latency_ratio_pct = valid_timing_exec_time / total_latency_sum * 100
        print("\n--- Task execution vs Scheduler overhead ---")
        print(
            f"  Per-task (valid scheduler timing):  Avg Exec = {avg_exec_us:.2f} us,  "
            f"Avg Latency (dispatch->finish) = {avg_latency_us:.2f} us,  "
            f"Exec/Latency = {exec_latency_ratio_pct:.2f}%"
        )
        print("  (Latency = dispatch→finish; Exec = AICore kernel time per task)")
        handoff_delays = [delay for stats in func_stats.values() for delay in stats["head_overheads"]]
        if handoff_delays:
            print(
                f"  Dispatch→kernel start (Host-computed): Total = {sum(handoff_delays):.2f} us, "
                f"Max = {max(handoff_delays):.2f} us"
            )

    print("=" * 110)


def build_overhead_counter_events(tasks, deps_edges, pid=2):  # noqa: PLR0912
    """Per-engine + system overhead counter tracks for the Perfetto trace.

    Emits 8 counter (``"ph":"C"``) series under the AICPU Scheduler process
    (``pid=2``) — it is scheduler-overhead analysis, so it lives in the sched
    group — overlaid alongside the scheduler's own tracks and the AICore task
    bars to see, at every instant, why time is or is not wasted (see
    docs/dfx/sched-overhead-model.md):

      {aic,aiv}_idle     core of that type NOT executing (k - running)
      {aic,aiv}_ready    that type's tasks whose producers have ended but that
                         are not yet dispatched. A MIX task (records on BOTH
                         engines) counts for BOTH.
      {aic,aiv}_overhead 1 when idle>0 AND ready>0 (free core + ready work the
                         scheduler hasn't placed)
      all_overhead       1 when EVERY present engine is overhead (whole chip
                         blocked — e.g. a MIX waiting to launch)
      has_overhead       1 when every engine that HAS ready work is overhead
                         (engines with no work are ignored)

    Readiness keys off producer end_time; a task whose predecessors are all
    absent from the perf set falls back to its own dispatch (no unverifiable
    early readiness). Needs ``deps_edges`` (pred -> [succ]); returns [] without it.
    """
    if not deps_edges or not tasks or any(task.get("dispatch_time_us") is None for task in tasks):
        return []

    def _u64(x):
        try:
            x = int(x)
        except (TypeError, ValueError):
            return None
        return x & ((1 << 64) - 1) if x < 0 else x

    cores_by_type = defaultdict(set)
    for t in tasks:
        cores_by_type[t.get("core_type")].add(t.get("core_id"))
    types = [ty for ty in ("aic", "aiv") if cores_by_type.get(ty)]
    if not types:
        return []
    k = {ty: len(cores_by_type[ty]) for ty in types}

    types_of = defaultdict(set)
    disp, end = {}, {}
    for t in tasks:
        tid = _u64(t.get("task_id"))
        if tid is None:
            continue
        # Keyed by (run_epoch, task_id): the same task id in two runs is two
        # executions. Keying on the id alone would take min(dispatch) from one
        # run and max(end) from the other, producing a span covering both.
        key = (t.get("run_epoch"), tid)
        types_of[key].add(t.get("core_type"))
        disp[key] = min(disp.get(key, t["dispatch_time_us"]), t["dispatch_time_us"])
        end[key] = max(end.get(key, t["end_time_us"]), t["end_time_us"])

    preds = defaultdict(set)
    for pred, succs in deps_edges.items():
        p = _u64(pred)
        for s in succs:
            ss = _u64(s)
            if p is not None and ss is not None and p != ss:
                preds[ss].add(p)
    ready = {}
    for (epoch, tid), dp in disp.items():
        # deps_edges is the run-independent static graph, so it is looked up by
        # bare task id — but the predecessor *execution* must be the one from
        # this same run, or a run-2 successor would wait on a run-1 producer.
        in_perf = [p for p in preds.get(tid, ()) if (epoch, p) in end]
        ready[(epoch, tid)] = max(end[(epoch, p)] for p in in_perf) if in_perf else dp

    w0 = min(t["start_time_us"] for t in tasks)
    w1 = max(t["end_time_us"] for t in tasks)
    run = {ty: defaultdict(int) for ty in types}
    rw = {ty: defaultdict(int) for ty in types}
    times = {w0, w1}
    for t in tasks:
        ty = t.get("core_type")
        if ty not in run:
            continue
        s = max(w0, min(t["start_time_us"], w1))
        e = max(w0, min(t["end_time_us"], w1))
        if e > s:
            run[ty][s] += 1
            run[ty][e] -= 1
            times.update((s, e))
    for key, dp in disp.items():
        r = max(w0, min(ready[key], w1))
        dd = max(w0, min(dp, w1))
        if dd > r:
            for ty in types_of[key]:  # MIX -> credit both engines
                if ty in rw:
                    rw[ty][r] += 1
                    rw[ty][dd] -= 1
            times.update((r, dd))

    tids = {
        "oh_aic_idle": 9101,
        "oh_aic_ready": 9102,
        "oh_aic_overhead": 9103,
        "oh_aiv_idle": 9111,
        "oh_aiv_ready": 9112,
        "oh_aiv_overhead": 9113,
        "oh_all_overhead": 9121,
        "oh_has_overhead": 9122,
    }
    # No process metadata: pid=2 is the AICPU Scheduler process (named/sorted
    # elsewhere). Emitting it here would override that — these counters just
    # join the scheduler group as extra tracks (names prefixed "oh_").
    events = []
    run_c = {ty: 0 for ty in types}
    rw_c = {ty: 0 for ty in types}
    prev = {}
    order = sorted(times)
    for i in range(len(order) - 1):
        a = order[i]
        for ty in types:
            run_c[ty] += run[ty][a]
            rw_c[ty] += rw[ty][a]
        ov = {}
        vals = {}
        for ty in types:
            idle = k[ty] - run_c[ty]
            vals[f"oh_{ty}_idle"] = idle
            vals[f"oh_{ty}_ready"] = rw_c[ty]
            ov[ty] = 1 if (idle > 0 and rw_c[ty] > 0) else 0
            vals[f"oh_{ty}_overhead"] = ov[ty]
        vals["oh_all_overhead"] = 1 if all(ov[ty] for ty in types) else 0
        work = [ty for ty in types if rw_c[ty] > 0]
        vals["oh_has_overhead"] = 1 if (work and all(k[ty] - run_c[ty] > 0 for ty in work)) else 0
        for name, v in vals.items():
            if name in tids and prev.get(name) != v:
                events.append(
                    {
                        "ph": "C",
                        "cat": "overhead",
                        "name": name,
                        "pid": pid,
                        "tid": tids[name],
                        "ts": round(a, 3),
                        "args": {name: v},
                    }
                )
                prev[name] = v
    return events


def generate_chrome_trace_json(  # noqa: PLR0912, PLR0913, PLR0915
    tasks,
    output_path,
    func_id_to_name=None,
    verbose=False,
    scheduler_phases=None,
    scheduler_streams=None,
    orchestrator_phases=None,
    core_to_thread=None,
    orchestrator_name=None,
    orchestrator_source=None,
    runtime_name=None,
    scheduler_model=None,
    timeline_metadata=None,
    deps_edges=None,
    deps_kernel_map=None,
    deps_block_map=None,
    emit_overhead=False,
    host_device_uploads=None,
    aicpu_lifecycle_records=None,
    scalar_profiles=None,
    scheduler_task_producer=None,
    chip_swimlane_level=None,
    calendar_task_events=None,
    sources_by_consumer=None,
    host_context=None,
    graph_instances=None,
    graph_definitions=(),
    graph_rank=0,
    graph_palette=None,
    graph_color_by="graph",
):
    """Generate Chrome Trace Event Format JSON from task data.

    Args:
        tasks: List of task dicts with fields:
            - task_id, func_id, core_id, core_type
            - start_time_us, end_time_us, duration_us
            - dispatch_time_us (optional, Scheduler dispatch timestamp)
            - finish_time_us (optional, Scheduler finish timestamp)
        output_path: Path to output JSON file
        func_id_to_name: Optional dict mapping func_id to function name
        verbose: Print progress information
        scheduler_phases: Optional list of per-scheduler record lists (chip_swimlane_level >= 3)
        scheduler_streams: Optional metadata for each scheduler record list
        orchestrator_phases: Optional list of per-task orchestrator phase records (chip_swimlane_level >= 4)
        core_to_thread: Optional list mapping core_id (index) to scheduler thread index (-1 = unassigned)
        aicpu_lifecycle_records: Optional A5 HBG AICPU control-plane lifecycle records
        scheduler_task_producer: Per-task timing producer declared by the capture
        chip_swimlane_level: Profiling level declared by the capture

    Generates processes in the trace:
        - pid=1 "Host/AICPU Orchestrator": orchestrator phase bars (chip_swimlane_level >= 4)
        - pid=2 "AICPU/AICore Scheduler": scheduler record bars (chip_swimlane_level >= 3)
        - pid=3 "Scheduler View": dispatch→finish, or the calendar block lifetime view
        - pid=7 "AICore Schedule (L2)": calendar physical slot and MIX handoffs
        - pid=4 "Worker View": per-subtask kernel execution on physical cores
    """
    runtime = get(runtime_name, scheduler_model)
    calendar_capture = scheduler_model == CALENDAR_MODEL
    if calendar_capture:
        timeline_metadata = {**(timeline_metadata or {}), "scheduler_model": scheduler_model}
    if (timeline_metadata or {}).get("recorded_window"):
        if deps_edges is not None or emit_overhead:
            raise ValueError("recorded windows cannot derive dependency flows or invocation overhead")
        return _recorded_trace(tasks, output_path, runtime_name, timeline_metadata)
    if verbose:
        print("Generating Chrome Trace JSON...")
        print(f"  Tasks: {len(tasks)}")
        if func_id_to_name:
            print(f"  Function names: {len(func_id_to_name)} entries")

    # Step 1: Build core_to_tid mapping (using only core_id, not core_type)
    worker_rows = {}
    for task in tasks:
        worker_rows.setdefault(task["core_id"], task)

    core_to_tid = {}
    for core_id in sorted(worker_rows):
        core_to_tid[core_id] = 10000 + core_id * 10

    if verbose:
        print(f"  Unique cores: {len(worker_rows)}")

    # The runtime whose DFX vocabulary this whole trace follows -- its TaskId layout,
    # its phase names and colours, the lanes it draws. Resolved once, from the runtime
    # the document names, because nothing in a task_id value or a phase name says which
    # runtime produced it.
    task_display = runtime.display

    # Recover func_id for TASK_TIMING (level=1) records, which the host
    # emits as func_id=-1. Resolve once here against dep_gen's per-task
    # kernel_ids[3] (picking the subslot by core_type) and write it back onto
    # the task, so every downstream consumer — Worker View, Scheduler View, and
    # event-hints — sees the same real func_id. See
    # resolve_func_id_from_kernel_map() for the AIV0-vs-AIV1 tie-break and the
    # host-side contract.
    if deps_kernel_map is not None:
        for task in tasks:
            if int(task["func_id"]) < 0:
                kernel_ids = deps_kernel_map.get(task["task_id"])
                if calendar_capture and kernel_ids is not None and "cluster_lane" in task:
                    role = calendar_scheduler_view.calendar_subtask_slot(kernel_ids, task["cluster_lane"])
                    task["subtask_slot"] = role
                    resolved = kernel_ids[role]
                else:
                    resolved = resolve_func_id_from_kernel_map(task["task_id"], task.get("core_type"), deps_kernel_map)
                if resolved >= 0:
                    task["func_id"] = resolved

    # Step 2: Generate JSON events
    events = []

    if aicpu_lifecycle_records:
        events.append(
            {"args": {"name": "AICPU Lifecycle"}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 6}
        )
        events.append(
            {"args": {"sort_index": 2}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": 6}
        )
        lifecycle_intervals = (
            ("handshake_partition", "handshake_start_time_us", "handshake_complete_time_us"),
            ("topology_config", "config_start_time_us", "topology_complete_time_us"),
            ("context_publish", "context_publish_start_time_us", "context_publish_complete_time_us"),
            ("bootstrap_wait", "bootstrap_wait_start_time_us", "bootstrap_complete_time_us"),
            ("register_release", "register_release_start_time_us", "register_release_end_time_us"),
            ("exit_signal", "exit_signal_start_time_us", "exit_signal_end_time_us"),
            ("exit_wait", "exit_wait_start_time_us", "exit_wait_end_time_us"),
            ("Publish core READY", "ready_publish_start_time_us", "ready_publish_end_time_us"),
            ("Observe run completion", "observe_start_time_us", "observe_end_time_us"),
            ("Wait for shutdown", "shutdown_start_time_us", "shutdown_end_time_us"),
            ("Prepare Calendar", "graph_prepare_start_time_us", "graph_prepare_end_time_us"),
            ("Materialize Graph", "materialize_start_time_us", "materialize_end_time_us"),
        )
        seen_threads = set()
        for record in aicpu_lifecycle_records:
            thread_id = int(record.get("aicpu_thread_id", record.get("record_index", 0)))
            tid = 60000 + thread_id
            if thread_id not in seen_threads:
                seen_threads.add(thread_id)
                events.append(
                    {
                        "args": {"name": f"AICPU Thread {thread_id}"},
                        "cat": "__metadata",
                        "name": "thread_name",
                        "ph": "M",
                        "pid": 6,
                        "tid": tid,
                    }
                )
            identity = {"aicpu_thread_id": thread_id}
            shell = record.get("graph_shell_id")
            if shell is not None:
                identity["graph_shell_id"] = shell
            if "graph_tasks_prepared" in record:
                identity["graph_tasks_prepared"] = record["graph_tasks_prepared"]
                identity["calendar_bytes_written"] = record["calendar_bytes_written"]
            for name, start_field, end_field in lifecycle_intervals:
                start = float(record.get(start_field, 0.0))
                end = float(record.get(end_field, 0.0))
                if end <= 0 or end < start:
                    continue
                events.append(
                    {
                        "args": identity,
                        "cat": "aicpu_lifecycle",
                        "name": f"{name} {shell}" if shell is not None else name,
                        "ph": "X",
                        "pid": 6,
                        "tid": tid,
                        "ts": start,
                        "dur": end - start,
                    }
                )

            for field, label in (("sinks_observed_time_us", "Sinks and deferred completions observed"),):
                if field in record and record[field] >= 0:
                    events.append(
                        {
                            "args": identity,
                            "cat": "aicpu_lifecycle",
                            "name": label,
                            "ph": "i",
                            "s": "t",
                            "pid": 6,
                            "tid": tid,
                            "ts": record[field],
                        }
                    )

    # Metadata event: Process names and sort order.
    # Process groups follow their numeric identifiers (top → bottom in Perfetto):
    #   pid=1  Host CPU / AICPU Orchestrator
    #   pid=2  AICPU Scheduler     (pops ready, dispatches, completes)
    #   pid=3  Scheduler View      (AICPU-eye view of each worker's dispatch→finish)
    #   pid=4  Worker View         (physical AIC/AIV execution rows)
    # sort_index intentionally equals pid so JSON ordering is self-evident.
    task_map: dict[int, list] = defaultdict(list)
    for t in tasks:
        task_map[t["task_id"]].append(t)
    # Per-run view of the same grouping. Dependency rendering must use this one:
    # deps.json is the run-independent static graph, so two runs of the same
    # graph share every edge, and pairing predecessor rows with successor rows
    # out of the merged map would draw arrows from one run's producer to the
    # other's consumer.
    task_maps_by_run: dict[object, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        task_maps_by_run[t.get("run_epoch")][t["task_id"]].append(t)
    if not task_maps_by_run:
        # A capture can legitimately have no AICore task rows and still have
        # dependency arrows, anchored on AICPU dummy/alloc slices. Keep one
        # (empty) run so the edge loops below still execute for that path.
        task_maps_by_run[None] = defaultdict(list)
    # Whether a task is SPMD is a property of the task, so the result is one set
    # for the whole capture — but it is *observed* per run, because row count in
    # a merged map is the number of runs rather than a block count. Every
    # consumer that then looks rows up does so in that run's own map.
    spmd_task_ids = _identify_spmd_task_ids(task_maps_by_run, deps_block_map)

    def _marker_event_name(task_id, task_label):
        """The label a task-bearing marker carries, resolved the same way a task bar's is.

        Handed to a contributor so it does not have to know how a func_id is
        recovered from the kernel map, nor what makes a task SPMD.
        """
        func_id = resolve_task_func_id_from_kernel_map(task_id, deps_kernel_map)
        return _task_display_name(func_id, func_id_to_name, task_label, spmd=task_id in spmd_task_ids)

    events.append({"args": {"name": "Worker View"}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 4})
    events.append({"args": {"sort_index": 4}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": 4})

    # Check if any task has Scheduler timestamps.
    has_scheduler_task_data = any(
        task.get("dispatch_time_us", 0) >= 0 and task.get("finish_time_us", 0) > 0 for task in tasks
    )
    worker_scheduler_details = (
        runtime_name == HBG_RUNTIME and scheduler_task_producer == "aicore" and chip_swimlane_level in (3, 4)
    )
    show_scheduler_view = has_scheduler_task_data and not worker_scheduler_details and not calendar_capture

    calendar_l2_events = calendar_task_events if chip_swimlane_level == 2 else None
    if calendar_task_events is not None:
        if chip_swimlane_level is None or chip_swimlane_level not in (2, 3, 4):
            raise ValueError("calendar_task_events requires chip_swimlane_level 2, 3, or 4")
        events.extend(
            calendar_scheduler_view.trace_events(
                calendar_task_events, pid=3, task_name=task_display, level=chip_swimlane_level
            )
        )

    if show_scheduler_view:
        events.append(
            {"args": {"name": "Scheduler View"}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 3}
        )
        events.append(
            {"args": {"sort_index": 3}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": 3}
        )

    for core_id, tid in core_to_tid.items():
        task = worker_rows[core_id]
        track = {"ph": "M", "cat": "__metadata", "pid": 4, "tid": tid}
        worker_lane = task.get("worker_lane")
        if worker_lane is None and calendar_capture and "cluster_index" in task:
            cluster, role = task["cluster_index"], task["cluster_lane"]
            worker_lane = calendar_scheduler_view.worker_lane(cluster, role)
        if worker_lane is not None:
            name, order = worker_lane
            events.append({**track, "name": "thread_sort_index", "args": {"sort_index": order}})
        else:
            name = f"{(task['core_type'] or 'unknown').upper()}_{core_id}"
        events.append({**track, "name": "thread_name", "args": {"name": name}})

    # Duration events (Complete events "X")
    # Build task_id -> event_id mapping for flow events
    task_to_event_id: dict[tuple, int] = {}
    task_to_scheduler_event_id: dict[tuple, int] = {}
    task_to_scheduler_tid: dict[tuple, int] = {}
    # Non-kernel endpoints, including calendar control completions.
    # Task ids repeat on successive runs.
    worker_marker_anchors_by_run: dict[object, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    event_id = 0

    def _next_event_id():
        """Hand out the next flow-event id, keeping one counter for the whole trace.

        Flow arrows bind by this id, so a second source of them would collide
        with the task bars numbered below.
        """
        nonlocal event_id
        assigned = event_id
        event_id += 1
        return assigned

    AICPU_TID_BASE = 19000  # noqa: N806
    scheduler_thread_indices = {int(thread_idx) for thread_idx in (core_to_thread or []) if int(thread_idx) >= 0}
    scheduler_thread_indices.update(
        thread_idx for thread_idx, thread_records in enumerate(scheduler_phases or []) if thread_records
    )
    scheduler_thread_count = (
        max(scheduler_thread_indices) + 1 if scheduler_thread_indices else len(scheduler_phases or [])
    )
    orchestrator_thread_base = scheduler_thread_count

    def worker_flow_endpoint(row):
        event_id_key = row.get("event_id")
        if "trace_tid" in row:
            return row["trace_tid"], event_id_key
        return core_to_tid[row["core_id"]], task_to_event_id.get(_execution_key(row))

    # Invert deps (pred -> [succ]) into a fanin map (succ -> [pred]) so each task
    # bar can show both its consumers (fanout) and producers (fanin) with counts.
    fanin_map: dict[int, list] = defaultdict(list)
    if deps_edges:
        for pred, succs in deps_edges.items():
            for succ in succs:
                fanin_map[succ].append(pred)

    l2_dependencies = chip_swimlane_level == 2 and runtime_name == HBG_RUNTIME
    source_hints = (
        {
            consumer: ", ".join(f"{task_display(pred)} ({', '.join(sorted(kinds))})" for pred, kinds in sources.items())
            for consumer, sources in (sources_by_consumer or {}).items()
        }
        if l2_dependencies
        else {}
    )
    if calendar_l2_events is not None and deps_kernel_map and deps_edges:
        # A control has no worker kernel, but its final counter issue is a measured flow endpoint.
        marker_track = {"pid": 4, "tid": AICPU_TID_BASE - 1}
        for row in calendar_scheduler_view.control_completions(calendar_l2_events, deps_kernel_map, deps_block_map):
            ref, epoch, ts = row["task_id"], row["run_epoch"], row["time_us"]
            if ref in task_maps_by_run.get(epoch, {}):
                continue
            marker_id = _next_event_id()
            events.append(
                {
                    **marker_track,
                    "ph": "i",
                    "s": "t",
                    "cat": "calendar_control",
                    "ts": ts,
                    "id": marker_id,
                    "name": f"{task_display(ref)}-Control completion",
                    "args": {
                        "task_id": ref,
                        "run_epoch": epoch,
                        "worker_id": row["worker_id"],
                        "cluster_index": row["cluster_index"],
                        "cluster_lane": row["cluster_lane"],
                        "evidence": row["kind"],
                        "fanin-hint": ", ".join(map(task_display, fanin_map.get(ref, ()))),
                        "fanout-hint": ", ".join(map(task_display, deps_edges.get(ref, ()))),
                        **({"fanin-sources": source_hints[ref]} if ref in source_hints else {}),
                    },
                }
            )
            worker_marker_anchors_by_run[epoch][ref].append(
                {
                    "task_id": ref,
                    "run_epoch": epoch,
                    "trace_tid": marker_track["tid"],
                    "event_id": marker_id,
                    "start_time_us": ts,
                    "end_time_us": ts,
                }
            )
        if worker_marker_anchors_by_run:
            events.append({**marker_track, "ph": "M", "name": "thread_name", "args": {"name": "Control completions"}})

    worker_edges_by_run = {}
    control_hints_by_run = {}
    if l2_dependencies and deps_edges and deps_kernel_map:
        for epoch in task_maps_by_run.keys() | worker_marker_anchors_by_run.keys():
            visible = task_maps_by_run.get(epoch, {}).keys() | worker_marker_anchors_by_run.get(epoch, {}).keys()
            worker_edges_by_run[epoch], control_hints_by_run[epoch] = _worker_dependencies(
                deps_edges, fanin_map, deps_kernel_map, visible, task_display
            )

    if calendar_l2_events is not None:
        events.extend(
            calendar_scheduler_view.handoff_events(
                calendar_l2_events, worker_edges_by_run, deps_kernel_map, deps_block_map, events, 3, task_display
            )
        )
        # Show the graph inputs beside the measured wait as well as on the kernel.
        for event in events:
            if event.get("cat") != "calendar_task_timing" or event.get("ph") != "X":
                continue
            args = event["args"]
            if args["kind"] != calendar_scheduler_view.INPUT_WAIT:
                continue
            ref = args["task_id"]
            if ref in source_hints:
                args["fanin-sources"] = source_hints[ref]
            via = control_hints_by_run.get(args["run_epoch"], {}).get(ref)
            if via:
                args["kernel-fanin-via-control"] = via

    hbg_kernel_labels = {}
    for task in tasks:
        tid = core_to_tid[task["core_id"]]
        local_setup_us = task.get("local_setup_us", 0.0) or 0.0
        ts = _task_slice_start_us(task)
        dur = task["end_time_us"] - ts

        # func_id is already resolved (level=1 records recovered from
        # dep_gen's kernel_ids up front; see the pre-pass above). Without a
        # deps.json the id stays -1 and the lane is named task(<task-id>).
        func_id = task["func_id"]
        tdisp = task_display(task["task_id"])
        task_name = _task_display_name(func_id, func_id_to_name, tdisp, spmd=task["task_id"] in spmd_task_ids)

        if scalar_profiles and runtime_name == HBG_RUNTIME and task.get("reg_task_id") is not None:
            key = (task["run_epoch"], task["core_id"], task["reg_task_id"])
            block = task.get("block_idx")
            hbg_kernel_labels[key] = task_name if block is None else f"{task_name} [b{block}]"

        # fanout (consumers) / fanin (producers) hints from deps.json — the device
        # hot path no longer carries them. Each leads with the degree (count) so
        # broadcast / reduction nodes are obvious without expanding the list.
        fanout_ids = deps_edges.get(task["task_id"], []) if deps_edges else []
        fanin_ids = fanin_map.get(task["task_id"], [])
        fanout_str = f"{len(fanout_ids)}: [" + ", ".join(task_display(x) for x in fanout_ids) + "]"
        fanin_str = f"{len(fanin_ids)}: [" + ", ".join(task_display(x) for x in fanin_ids) + "]"
        timing_details = {}
        if worker_scheduler_details and _scheduler_slice_start_us(task) != float("inf"):
            timing_details = {
                "dispatch-time-us": task["dispatch_time_us"],
                "receive-time-us": ts,
                "kernel-start-time-us": task["start_time_us"],
                "kernel-end-time-us": task["end_time_us"],
                "finish-time-us": task["finish_time_us"],
                "scheduler-duration-us": task["finish_time_us"] - task["dispatch_time_us"],
            }

        control_hint = control_hints_by_run.get(task.get("run_epoch"), {}).get(task["task_id"])
        if control_hint:
            timing_details["kernel-fanin-via-control"] = control_hint
        if task["task_id"] in source_hints:
            timing_details["fanin-sources"] = source_hints[task["task_id"]]
        events.append(
            {
                "args": _with_block_identity(
                    {
                        "event-hint": f"Task:{tdisp}, FuncId:{func_id}, CoreId:{task['core_id']}",
                        "fanout-hint": fanout_str,
                        "fanin-hint": fanin_str,
                        "duration-us": dur,
                        "kernel-duration-us": task["duration_us"],
                        "local_setup_us": local_setup_us,
                        "taskId": task["task_id"],
                        **timing_details,
                    },
                    task,
                ),
                "cat": "event",
                "id": event_id,
                "name": task_name,
                "ph": "X",
                "pid": 4,
                "tid": tid,
                "ts": ts,
                "dur": dur,
            }
        )

        # Record mapping for flow events
        task_to_event_id[_execution_key(task)] = event_id
        event_id += 1

    # Scheduler View duration events (dispatch_time to finish_time)
    # Assign overlapping tasks on the same core to different tids so Perfetto
    # renders each bar on its own row (Perfetto requires strict nesting on a tid).
    if show_scheduler_view:
        # Build per-core sorted task lists and assign sub-lanes.
        # Each core gets a base tid from core_to_tid; overlapping tasks get base+1.
        _core_scheduler_tasks: dict[int, list] = defaultdict(list)
        for task in tasks:
            d = task.get("dispatch_time_us", 0)
            f = task.get("finish_time_us", 0)
            if d < 0 or f <= 0:
                continue
            _core_scheduler_tasks[task["core_id"]].append(task)
        for ct_list in _core_scheduler_tasks.values():
            ct_list.sort(key=lambda t: t["dispatch_time_us"])

        scheduler_tid_set: set[int] = set()
        for core_id, ct_list in _core_scheduler_tasks.items():
            base_tid = core_to_tid[core_id]
            # Greedy lane assignment: track finish time per sub-lane
            lane_finish = [0.0]  # lane 0 = base_tid
            for task in ct_list:
                d = task["dispatch_time_us"]
                assigned = -1
                for lane_idx, lf in enumerate(lane_finish):
                    if lf <= d:
                        assigned = lane_idx
                        break
                if assigned < 0:
                    assigned = len(lane_finish)
                    lane_finish.append(0.0)
                lane_finish[assigned] = task["finish_time_us"]
                tid = base_tid if assigned == 0 else base_tid + assigned
                task_to_scheduler_tid[_execution_key(task)] = tid
                scheduler_tid_set.add(tid)

        # Thread name metadata for Scheduler View (one entry per unique tid used)
        for core_id, base_tid in core_to_tid.items():
            ct_list = _core_scheduler_tasks.get(core_id)
            core_type_str = ct_list[0]["core_type"].upper() if ct_list else "unknown"
            base_name = f"{core_type_str}_{core_id}"
            # Base lane always gets metadata (even if no tasks, for consistency)
            if base_tid in scheduler_tid_set or not scheduler_tid_set:
                events.append(
                    {
                        "args": {"name": base_name},
                        "cat": "__metadata",
                        "name": "thread_name",
                        "ph": "M",
                        "pid": 3,
                        "tid": base_tid,
                    }
                )
            # Overflow lane (at most one: dual-slot dispatch means max 2 concurrent tasks per core)
            overflow_tid = base_tid + 1
            if overflow_tid in scheduler_tid_set:
                events.append(
                    {
                        "args": {"name": base_name},
                        "cat": "__metadata",
                        "name": "thread_name",
                        "ph": "M",
                        "pid": 3,
                        "tid": overflow_tid,
                    }
                )

        for task in tasks:
            dispatch_us = task.get("dispatch_time_us", 0)
            finish_us = task.get("finish_time_us", 0)
            # 0us is a valid timestamp (base-time aligned); only reject negative/invalid values.
            if dispatch_us < 0 or finish_us <= 0:
                continue

            tid = task_to_scheduler_tid.get(_execution_key(task), core_to_tid[task["core_id"]])
            scheduler_duration_us = finish_us - dispatch_us

            # Get function name if available (task(<task-id>) when no deps.json
            # resolved the func_id; see _task_display_name).
            func_id = task["func_id"]
            tdisp = task_display(task["task_id"])
            task_name = _task_display_name(func_id, func_id_to_name, tdisp, spmd=task["task_id"] in spmd_task_ids)

            events.append(
                {
                    "args": _with_block_identity(
                        {
                            "event-hint": f"Task:{tdisp}, FuncId:{func_id}, CoreId:{task['core_id']}",
                            "dispatch-time-us": dispatch_us,
                            "finish-time-us": finish_us,
                            "scheduler-duration-us": scheduler_duration_us,
                            "taskId": task["task_id"],
                        },
                        task,
                    ),
                    "cat": "event",
                    "id": event_id,
                    "name": task_name,
                    "ph": "X",
                    "pid": 3,
                    "tid": tid,
                    "ts": dispatch_us,
                    "dur": scheduler_duration_us,
                }
            )
            task_to_scheduler_event_id[_execution_key(task)] = event_id
            event_id += 1

    flow_id = 0
    hb_violation_count = 0
    deps_flow_count = 0
    edges_by_pred = deps_edges or {}

    # AICPU Scheduler phase events (chip_swimlane_level >= 3)
    def sched_lane_tid(thread_idx, lane=0):
        return 30000 + thread_idx * 10 + lane

    if scheduler_phases:
        # Process metadata
        producers = {stream.get("producer") for stream in (scheduler_streams or []) if stream.get("producer")}
        scheduler_process_name = "AICore Scheduler" if producers == {"aicore"} else "AICPU Scheduler"
        events.append(
            {"args": {"name": scheduler_process_name}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 2}
        )
        events.append(
            {"args": {"sort_index": 2}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": 2}
        )

        # Phase colour mapping, and which phases the scheduler track draws as a
        # bar. Both come whole from the runtime the document names: a phase two
        # runtimes both emit is still two phases, and the owning runtime's entry is
        # the one that describes it.
        #
        # A phase needs a colour because it is drawn, so the colour table already
        # states the bar set; the only phases it over-states are the ones a runtime
        # draws on another track, and each runtime names its own.
        #
        # `idle` is a drawn bar wherever a producer publishes one. hbg's AICore
        # scheduler does (a SchedulerIdleRecord per spin), so that stream's idle is
        # measured and rendered; tmr publishes none, and the idle a report shows for
        # it is reconstructed from gaps by sched_overhead_analysis rather than drawn
        # here.
        phase_colors = runtime.PHASE_COLORS
        # Only the AICore scheduler renames its phases for display, and only hbg
        # has one -- a runtime without that producer supplies an empty mapping
        # and every phase shows the name it was recorded with.
        phase_display_names = runtime.PHASE_DISPLAY_NAMES
        sched_lane_phases = frozenset(phase_colors) - runtime.MARKER_PHASES

        # Per-complete task-finish rows are retained as an attribution check.
        # The runtime's Complete `tasks_processed` field is the authoritative
        # number of AICore FIN/retire events in the phase (including non-final
        # SPMD sub-block retires), not necessarily a logical-task count.
        # Bucketed per (thread, run): a finish belongs to a complete phase of
        # its own run. Attributing across runs inflates the receiving phase's
        # count with finishes it never drained, and that count is displayed —
        # and, for a record carrying no raw `tasks_processed`, becomes the
        # displayed count outright.
        complete_index = _build_complete_index(scheduler_phases)

        finishes_per_complete: dict[int, int] = defaultdict(int)
        if core_to_thread:
            for t in tasks:
                f_us = t.get("finish_time_us")
                if f_us is None or f_us < 0:
                    continue
                t_cid = t["core_id"]
                if t_cid >= len(core_to_thread):
                    continue
                t_thr = core_to_thread[t_cid]
                if t_thr < 0 or t_thr >= len(complete_index):
                    continue
                t_comp = _select_complete_for_finish(
                    complete_index[t_thr]["by_run"].get(t.get("run_epoch"), _NO_COMPLETES), f_us
                )
                if t_comp is None:
                    continue
                finishes_per_complete[id(t_comp)] += 1

        assigned_thread_indices = {
            assigned for assigned in (core_to_thread or []) if isinstance(assigned, int) and assigned >= 0
        }
        detailed_schedulers = {profile["scheduler_id"] for profile in (scalar_profiles or [])}
        for thread_idx, thread_records in enumerate(scheduler_phases):
            tid = sched_lane_tid(thread_idx, 0)
            resolve_tid = sched_lane_tid(thread_idx, 1)
            nested_resolve_ids = runtime.nested_resolve_record_ids(thread_records)
            is_resolution_thread = (
                runtime.scheduler_thread_role(thread_records, assigned_thread_indices, thread_idx, nested_resolve_ids)
                == "resolution"
            )

            # Thread name metadata
            stream = scheduler_streams[thread_idx] if scheduler_streams and thread_idx < len(scheduler_streams) else {}
            is_aicore_scheduler = stream.get("producer") == "aicore"
            scheduler_id = stream.get("scheduler_id", thread_idx)
            if is_aicore_scheduler and scheduler_id in detailed_schedulers:
                continue
            worker_id = stream.get("worker_id")
            lane_name = f"Sched_{scheduler_id}"
            if is_aicore_scheduler:
                display_id = worker_id if worker_id is not None else scheduler_id
                lane_name = f"Scheduler_{display_id}"
            elif runtime_name == HBG_RUNTIME:
                label = scheduler_role_label(thread_records, assigned_thread_indices, thread_idx, nested_resolve_ids)
                if label:
                    lane_name += " / " + label
            events.append(
                {
                    "args": {"name": lane_name},
                    "cat": "__metadata",
                    "name": "thread_name",
                    "ph": "M",
                    "pid": 2,
                    "tid": tid,
                }
            )
            if nested_resolve_ids and not is_aicore_scheduler:
                events.append(
                    {
                        "args": {"name": f"Sched_{thread_idx}"},
                        "cat": "__metadata",
                        "name": "thread_name",
                        "ph": "M",
                        "pid": 2,
                        "tid": resolve_tid,
                    }
                )

            # Render work phases (complete / dispatch) plus the real operations
            # that otherwise hide inside an idle stretch (poll = completion-scan
            # that retired nothing; release = on_task_release drain). Genuine
            # spin emits no record and shows as a blank gap.
            #
            # Dependency-only task markers do NOT live on the sched track —
            # they represent DAG nodes briefly inhabiting the AICPU as a
            # virtual worker, so we route them to Worker View (pid=4) AICPU_N
            # (where N = the AICPU id of the sched thread that drained them).
            # Dependency-only task markers do NOT live on the sched track —
            # whether this runtime has any, and what they look like, is its own
            # to say. They land on Worker View (pid=4) AICPU_N, so the
            # contributor is given the tid for this thread rather than choosing
            # one.
            marker_events, marker_anchors = runtime.contribute_worker_lane_events(
                thread_records,
                thread_idx,
                WorkerLaneContext(
                    display=task_display,
                    with_run_epoch=_with_run_epoch,
                    event_name=_marker_event_name,
                    tid=lambda idx: AICPU_TID_BASE + idx,
                    next_event_id=_next_event_id,
                ),
            )
            events.extend(marker_events)
            for run_epoch, task_id, row in marker_anchors:
                worker_marker_anchors_by_run[run_epoch][task_id].append(row)

            for record in thread_records:
                raw_phase = record.get("phase", "unknown")
                if runtime_name == HBG_RUNTIME and not calendar_capture and raw_phase == "graph_prepare":
                    continue
                phase = runtime.canonical_sched_phase(raw_phase)
                if phase not in sched_lane_phases:
                    continue
                start_us = record["start_time_us"]
                end_us = record["end_time_us"]
                dur = end_us - start_us
                tasks_processed = record.get("tasks_processed", 0)

                # Queue-depth snapshot fields. Layout per
                # ChipSwimlaneAicpuSchedPhaseRecord docstring: [AIC, AIV, MIX].
                shared_at_start = record.get("shared_at_start")
                shared_at_end = record.get("shared_at_end")
                depths_valid = (
                    isinstance(shared_at_start, list)
                    and isinstance(shared_at_end, list)
                    and len(shared_at_start) == 3
                    and len(shared_at_end) == 3
                )

                # Phase block. When queue depths are present, fold them into
                # args so hover on a complete/dispatch bar surfaces the
                # before/after queue state alongside the phase metadata.
                phase_args = _with_run_epoch(
                    {
                        "phase": phase,
                        "loop_iter": record.get("loop_iter", 0),
                        "tasks_processed": tasks_processed,
                    },
                    record,
                )
                task_id = normalize_task_id_int(record.get("task_id"))
                if is_aicore_scheduler and task_id is not None:
                    phase_args["task_id"] = task_id
                if depths_valid:
                    # Perfetto's args SQL parses key names; `[...]` looks like
                    # an array-index op and crashes the details-panel query.
                    # Encode the AIC/AIV/MIX layout inline so the key stays
                    # parser-safe while still self-documenting.
                    phase_args.update(
                        {
                            "shared_at_start (aic,aiv,mix)": list(shared_at_start),
                            "shared_at_end (aic,aiv,mix)": list(shared_at_end),
                        }
                    )
                if phase == "complete":
                    matched_finish_rows = finishes_per_complete.get(id(record), 0)
                    if "tasks_processed" in record:
                        # Preserve the raw runtime count for trace consumers;
                        # it includes both final and non-final SPMD FINs.
                        phase_args["finishes_processed"] = tasks_processed
                        phase_args["finish_rows_attributed"] = matched_finish_rows
                    else:
                        # Older/synthetic records have no raw count. Keep the
                        # converter useful by falling back to row attribution.
                        phase_args["finishes_processed"] = matched_finish_rows
                        tasks_processed = matched_finish_rows
                        phase_args["tasks_processed"] = tasks_processed
                display_phase = phase_display_names.get(phase, phase) if is_aicore_scheduler else phase
                if not is_aicore_scheduler:
                    display_name = f"{display_phase}({tasks_processed})"
                elif task_id is not None:
                    display_name = f"{display_phase}({task_display(task_id)})"
                else:
                    display_name = display_phase
                event_tid = (
                    resolve_tid
                    if not is_aicore_scheduler and raw_phase == "resolve" and id(record) in nested_resolve_ids
                    else tid
                )
                events.append(
                    {
                        "args": phase_args,
                        "cat": "scheduler",
                        "cname": phase_colors.get(phase, "generic_work"),
                        "name": display_name,
                        "ph": "X",
                        "pid": 2,
                        "tid": event_tid,
                        "ts": start_us,
                        "dur": dur,
                    }
                )

                # Queue-depth counter tracks (Perfetto "ph": "C"). Emit ONE
                # sample per phase at its end_us — phase N's end is phase N+1's
                # start, so emitting both is redundant. Two samples at the
                # SAME ts (e.g. final-drain emit where start_time==end_time)
                # also breaks Perfetto's rate calc (divide-by-zero → NULL).
                # Complete/Dispatch and every HBG P-thread phase carry live
                # shared-queue snapshots. Other runtime phases zero-fill them.
                phase_has_live_depths = phase in ("complete", "dispatch") or (
                    is_resolution_thread and phase in runtime.RESOLUTION_PHASES
                )
                if not phase_has_live_depths:
                    continue
                if not depths_valid:
                    continue
                # Shared queue: dedicated tid 3999 so all 3 schedulers'
                # snapshots compose onto one timeline (it's the same global
                # queue regardless of who sampled it). Samples from different
                # threads at slightly different ts are fine — Perfetto plots
                # them in time order to render the step function.
                events.append(
                    {
                        "args": {"AIC": shared_at_end[0], "AIV": shared_at_end[1], "MIX": shared_at_end[2]},
                        "cat": "queue",
                        "name": "shared_ready_queue",
                        "ph": "C",
                        "pid": 2,
                        "tid": 3999,
                        "ts": end_us,
                    }
                )

        if producers != {"aicore"}:
            # Name the shared-queue pseudo-thread + give it a sort index that
            # places it after the 3 scheduler threads but still inside the
            # AICPU Scheduler process row, so the user reads top-to-bottom:
            # Sched_0 / Sched_1 / Sched_2 / Shared queue (global).
            events.append(
                {
                    "args": {"name": "shared_ready_queue (global)"},
                    "cat": "__metadata",
                    "name": "thread_name",
                    "ph": "M",
                    "pid": 2,
                    "tid": 3999,
                }
            )
            events.append(
                {
                    "args": {"sort_index": 100},
                    "cat": "__metadata",
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": 2,
                    "tid": 3999,
                }
            )

    # Host-to-device transfer lane. These are bind segments, not orchestrator
    # operations, and they are the ones a device timeline can say something about:
    # drawn beside the device lanes they show the handover the device waits on,
    # where the rest of the bind stage is host-only setup with no counterpart here.
    if host_device_uploads:
        events.append(
            {"args": {"name": "Host Prepare"}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 1}
        )
        events.append(
            {"args": {"name": "H2D"}, "cat": "__metadata", "name": "thread_name", "ph": "M", "pid": 1, "tid": 4100}
        )
        for upload in host_device_uploads:
            start_us = float(upload.get("start_time_us", 0.0))
            end_us = float(upload.get("end_time_us", start_us))
            events.append(
                {
                    "name": str(upload.get("phase", "upload")),
                    "cat": "host_h2d",
                    "ph": "X",
                    "pid": 1,
                    "tid": 4100,
                    "ts": start_us,
                    "dur": max(0.0, end_us - start_us),
                    "cname": "thread_state_iowait",
                    "args": {"bytes": upload.get("detail", 0)},
                }
            )

    if scalar_profiles:
        from importlib import import_module  # noqa: PLC0415

        trace_events = import_module(f"{runtime.__name__}.scalar_profile").trace_events

        events.extend(
            trace_events(
                scalar_profiles,
                pid=2,
                tid_base=30000,
                display=task_display,
                streams=scheduler_streams,
                kernel_labels=hbg_kernel_labels,
            )
        )
        if runtime_name == HBG_RUNTIME and chip_swimlane_level == 3 and not calendar_capture:
            from simpler_setup.tools.hbg.kernel_gaps import kernel_gap_events  # noqa: PLC0415

            events.extend(kernel_gap_events(scalar_profiles, scheduler_streams, tasks, fanin_map))

    # AICPU Orchestrator lane (chip_swimlane_level >= 4)
    #
    # Per-event AicpuPhaseRecord[] is the single source of truth for
    # orchestrator timing. There is no separate aggregate summary — the
    # device-side LOG_INFO "orch_start=… orch_end=… orch_cost=…" log
    # line covers the run-window envelope for debugging without swimlane.
    if orchestrator_phases:
        # Process metadata
        if orchestrator_source == "host":
            orch_process_label = "Host Orchestrator"
        else:
            orch_process_label = f"AICPU {orchestrator_name}" if orchestrator_name else "AICPU Orchestrator"
        events.append(
            {"args": {"name": orch_process_label}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": 1}
        )
        events.append(
            {"args": {"sort_index": 1}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": 1}
        )

        # Thread name metadata for each orchestrator thread
        for orch_idx in range(len(orchestrator_phases)):
            tid = 4000 + orch_idx
            name = f"Host_{orch_idx}" if orchestrator_source == "host" else f"Orch_{orch_idx}"
            events.append(
                {"args": {"name": name}, "cat": "__metadata", "name": "thread_name", "ph": "M", "pid": 1, "tid": tid}
            )

        # Per-task orchestrator phase bars. One ORCH_SUBMIT record covers a
        # submit's entire [start, end] window; the device does not break it
        # into sub-steps.
        orch_phase_colors = {
            "orch_submit": "rail_animation",  # purple — primary
        }

        # Build the runtime task-id sets so the orch-phase loop can distinguish
        # alloc_tensors() calls from submitted tasks. deps.json remains the
        # identity source when a runtime timing record is missing.
        regular_task_ids = {int(t.get("task_id", -1)) for t in tasks}
        # Which ids this runtime marked as dependency-only or predicate-skipped;
        # a runtime that marks neither reports both as empty.
        marker_ids = runtime.marker_task_ids(scheduler_phases)
        dummy_task_ids = marker_ids["dummy_task"]
        predicated_skip_task_ids = marker_ids["predicated_skip"]
        deps_dummy_task_ids = {
            task_id
            for task_id, kernel_ids in (deps_kernel_map or {}).items()
            if all(kernel_id < 0 for kernel_id in kernel_ids)
        }
        missing_dummy_record_warnings = set()

        for orch_idx, thread_records in enumerate(orchestrator_phases):
            tid = 4000 + orch_idx
            orch_worker_thread_idx = orchestrator_thread_base + orch_idx
            for record in thread_records:
                phase = record.get("phase", "unknown")
                start_us = record["start_time_us"]
                end_us = record["end_time_us"]
                dur = end_us - start_us
                submit_idx = record.get("submit_idx", 0)
                task_id = record.get("task_id", -1)

                # Strip "orch_" prefix for display name
                display_name = phase.replace("orch_", "") if phase.startswith("orch_") else phase

                # The document runtime selects how the full encoded task id is displayed.
                if task_id >= 0:
                    label = f"{display_name}({task_display(task_id)})"
                else:
                    label = f"{display_name}({submit_idx})"

                event = {
                    "args": _with_run_epoch({"phase": phase, "submit_idx": submit_idx, "task_id": task_id}, record),
                    "cat": "orchestrator",
                    "cname": orch_phase_colors.get(phase, "generic_work"),
                    "name": label,
                    "ph": "X",
                    "pid": 1,
                    "tid": tid,
                    "ts": start_us,
                    "dur": dur,
                }
                events.append(event)

                # deps.json identifies submitted tasks independently of the
                # timing buffers. Runtime records provide the fallback for
                # captures without task metadata.
                if orchestrator_source != "host" and phase == "orch_submit" and task_id >= 0:
                    if deps_kernel_map is not None and task_id in deps_kernel_map:
                        is_dummy = task_id in deps_dummy_task_ids
                        is_regular = not is_dummy
                        if is_dummy and task_id not in dummy_task_ids and task_id not in missing_dummy_record_warnings:
                            print(
                                f"Warning: dummy({task_display(task_id)}) has no dummy_task scheduler record; "
                                "its Worker View bar cannot be rendered.",
                                file=sys.stderr,
                            )
                            missing_dummy_record_warnings.add(task_id)
                    else:
                        is_regular = task_id in regular_task_ids
                        is_dummy = task_id in dummy_task_ids
                    is_predicated_skip = task_id in predicated_skip_task_ids
                    if not is_regular and not is_dummy and not is_predicated_skip:
                        events.append(
                            {
                                "args": _with_run_epoch(
                                    {
                                        "phase": "alloc",
                                        "task_id": task_id,
                                        "event-hint": f"alloc({task_display(task_id)})",
                                    },
                                    record,
                                ),
                                "cat": "event",
                                "cname": "olive",
                                "id": event_id,
                                "name": f"alloc({task_display(task_id)})",
                                "ph": "X",
                                "pid": 4,
                                "tid": AICPU_TID_BASE + orch_worker_thread_idx,
                                "ts": start_us,
                                "dur": max(dur, 0.02),
                            }
                        )
                        worker_marker_anchors_by_run[record.get("run_epoch")][task_id].append(
                            {
                                "task_id": task_id,
                                "run_epoch": record.get("run_epoch"),
                                "start_time_us": start_us,
                                "end_time_us": start_us + max(dur, 0.02),
                                "receive_time_us": start_us,
                                "trace_tid": AICPU_TID_BASE + orch_worker_thread_idx,
                                "event_id": event_id,
                            }
                        )
                        event_id += 1

    # Flow events (Flow events "s" and "f" for dependencies). Edges come from
    # deps.json (dep_gen replay); without one we emit no flow events at all,
    # since the device hot path no longer carries fanout (PR #863).
    # One producer anchor per SPMD function feeds every visible consumer slice.
    # L2 projects through unmeasured controls and anchors recorded completions on their markers.
    # The runs to walk come from the union of both identity sources: a run can
    # contribute only AICPU phases (dummy / alloc nodes and no AICore kernel
    # row at all), and iterating the task map alone would skip it entirely.
    dependency_run_keys = sorted(
        set(task_maps_by_run) | set(worker_marker_anchors_by_run),
        key=lambda epoch: (epoch is not None, epoch or 0),
    ) or [None]
    for run_epoch, pred_id, succ_ids in (
        (_e, _p, _s) for _e in dependency_run_keys for _p, _s in worker_edges_by_run.get(_e, edges_by_pred).items()
    ):
        run_task_map = task_maps_by_run.get(run_epoch) or {}
        run_anchor_map = worker_marker_anchors_by_run.get(run_epoch) or {}
        pred_rows = _worker_flow_anchor_rows(pred_id, run_task_map, spmd_task_ids, run_anchor_map)
        if not pred_rows:
            continue

        for succ_id in succ_ids:
            succ_rows = run_task_map.get(succ_id) or run_anchor_map.get(succ_id)
            if not succ_rows:
                if verbose:
                    print(
                        f"Warning: Task {task_display(pred_id)} (raw {pred_id}) "
                        f"references non-existent successor {task_display(succ_id)} (raw {succ_id})"
                    )
                continue

            output_task_count = _dependency_task_fan_count(pred_id, spmd_task_ids, run_task_map, deps_block_map)
            input_task_count = _dependency_task_fan_count(succ_id, spmd_task_ids, run_task_map, deps_block_map)
            for pred_row, succ_row in product(pred_rows, succ_rows):
                src_bar_start_us = _task_slice_start_us(pred_row)
                src_end_us = pred_row["end_time_us"]
                dst_ts_start = _task_slice_start_us(succ_row)
                hb_violated = src_end_us > dst_ts_start
                flow_name = "hb_violation" if hb_violated else "dependency"
                if hb_violated:
                    hb_violation_count += 1
                src_tid, src_event_id = worker_flow_endpoint(pred_row)
                dst_tid, dst_event_id = worker_flow_endpoint(succ_row)
                _append_dependency_flow_pair(
                    events,
                    flow_id,
                    flow_name,
                    4,
                    src_tid,
                    src_bar_start_us,
                    src_event_id,
                    4,
                    dst_tid,
                    dst_ts_start,
                    dst_event_id,
                    input_task_count=input_task_count,
                    output_task_count=output_task_count,
                )
                flow_id += 1
                deps_flow_count += 1

    if verbose:
        if deps_edges is not None:
            print(f"  Dependency flow events: {deps_flow_count} edges (source: deps.json)")
            if spmd_task_ids:
                print(
                    f"  SPMD tasks: {len(spmd_task_ids)} logical task(s); "
                    "Worker View shows dependencies on every consumer slice"
                )
        else:
            print("  Flow events: 0 (no deps.json — re-run dep_gen and pass --deps-json to add arrows)")
        if hb_violation_count > 0:
            print(f"  Happens-before violations: {hb_violation_count} edge(s) flagged as 'hb_violation'")

    # Scheduler View dependency mirror (Scheduler timestamps).
    if show_scheduler_view:
        for run_task_map, pred_id, succ_ids in (
            (_m, _p, _s) for _m in task_maps_by_run.values() for _p, _s in edges_by_pred.items()
        ):
            if pred_id not in run_task_map:
                continue

            for succ_id in succ_ids:
                if succ_id not in run_task_map:
                    continue

                row_pairs = _flow_row_pairs(
                    pred_id,
                    succ_id,
                    run_task_map,
                    spmd_task_ids,
                    _scheduler_flow_anchor_rows,
                )
                if not row_pairs:
                    continue

                output_task_count = _dependency_task_fan_count(pred_id, spmd_task_ids, run_task_map, deps_block_map)
                input_task_count = _dependency_task_fan_count(succ_id, spmd_task_ids, run_task_map, deps_block_map)
                for pred_row, succ_row in row_pairs:
                    src_dispatch_us = pred_row.get("dispatch_time_us", 0)
                    src_finish_us = pred_row.get("finish_time_us", 0)
                    dst_dispatch_us = succ_row.get("dispatch_time_us", 0)
                    dst_finish_us = succ_row.get("finish_time_us", 0)
                    # Skip when Scheduler timestamps are missing or zero (matches Scheduler
                    # View bar emission, which rejects finish_us <= 0).
                    if src_dispatch_us < 0 or src_finish_us <= 0 or dst_dispatch_us < 0 or dst_finish_us <= 0:
                        continue
                    scheduler_hb_violated = src_finish_us > dst_dispatch_us
                    scheduler_flow_name = "hb_violation" if scheduler_hb_violated else "dependency"
                    _append_dependency_flow_pair(
                        events,
                        flow_id,
                        scheduler_flow_name,
                        3,
                        task_to_scheduler_tid.get(_execution_key(pred_row), core_to_tid[pred_row["core_id"]]),
                        src_dispatch_us,
                        task_to_scheduler_event_id.get(_execution_key(pred_row)),
                        3,
                        task_to_scheduler_tid.get(_execution_key(succ_row), core_to_tid[succ_row["core_id"]]),
                        dst_dispatch_us,
                        task_to_scheduler_event_id.get(_execution_key(succ_row)),
                        input_task_count=input_task_count,
                        output_task_count=output_task_count,
                    )
                    flow_id += 1

    # Complete-phase flow arrows. The complete phase wraps the Scheduler's
    # completion-polling loop: it observes AICore subtask FINs, increments
    # the slot's per-task subtask counter, and on the LAST subtask of a
    # logical task it walks the fanout list and releases each consumer's
    # fanin refcount. The arrows are built in two stages.
    #
    # Inbound: per-task, NOT per-subtask. A task is logically "completed"
    # only when its LAST subtask is observed (the one that triggers
    # logical completion count in firmware). For SPMD with N subtasks across
    # N cores, the earlier N-1 subtasks just bump the slot's
    # completed_subtasks counter inside whatever complete phase happened to
    # poll them; only the LAST subtask's finish actually completes the
    # task. So per task: take max(finish_time_us) across its subtasks and
    # find the complete phase that CONTAINS that time. Each task view starts
    # its visual arrow on the same independently selected anchor it uses for
    # SPMD dependency arrows, then lands at the last subtask's Scheduler finish
    # timestamp inside the complete phase. This keeps related SPMD flows
    # consistent within each view without changing completion attribution.
    #
    # Outbound: per-consumer, gated on full fanin. Each consumer in
    # deps.json has multiple producer fanin edges; refcount += 1 fires
    # whenever ANY producer's complete walks its fanout, but the consumer
    # only becomes ready when ALL producers have completed. The complete
    # that triggers the LAST refcount bump is the one that "released" the
    # consumer — that's the causal edge. Compute by walking complete
    # phases in temporal order and tracking each consumer's satisfied
    # fanin count.
    if scheduler_phases and core_to_thread:
        # `complete_index` was built once in the pre-pass above, which runs
        # under the weaker `if scheduler_phases:` guard and therefore always
        # precedes this block. Rebuilding it here would sort and bucket the same
        # records a second time.

        # Group subtask records by task_id; SPMD tasks have multiple rows.
        # Keyed by (run_epoch, task_id): completion attribution and fanin
        # release describe one execution, so two runs of the same task are two
        # entries. Merging them would let run 2's complete satisfy run 1's
        # consumer and push its fanin past its total.
        tasks_by_id: dict[tuple, list[dict]] = defaultdict(list)
        for t in tasks:
            tasks_by_id[(t.get("run_epoch"), t["task_id"])].append(t)

        # For each task: completion = LAST subtask's finish observation.
        # The owning thread is determined by core_to_thread of that last
        # subtask's core — typical case is the same thread observed
        # earlier subtasks too, but we don't assume. Each task view selects its
        # own earliest visible subtask slice; both flows end at the LAST
        # subtask's Scheduler finish timestamp, preserving completion attribution.
        task_to_complete: dict[tuple, dict] = {}
        # (run_epoch, task_id) -> (last_end_us, last_finish_us, core_id)
        task_last_subtask: dict[tuple, tuple[float, float, int]] = {}
        task_worker_anchors: dict[tuple, list[dict]] = {}
        task_scheduler_anchors: dict[tuple, list[dict]] = {}
        for task_key, recs in tasks_by_id.items():
            run_epoch, tid = task_key
            # This run's rows only: the merged map either returns both runs'
            # rows, or — when they look like two SPMD subtasks of one task —
            # collapses to the earliest run's row for every run.
            run_task_map = task_maps_by_run.get(run_epoch) or {}
            valid_finishes = [
                (r.get("finish_time_us"), r.get("end_time_us"), r["core_id"])
                for r in recs
                if r.get("finish_time_us") is not None and r["finish_time_us"] >= 0 and r.get("end_time_us") is not None
            ]
            worker_anchors = _worker_flow_anchor_rows(tid, run_task_map, spmd_task_ids)
            scheduler_anchors = (
                _scheduler_flow_anchor_rows(tid, run_task_map, spmd_task_ids) if show_scheduler_view else []
            )
            if not valid_finishes or not worker_anchors:
                continue
            last_finish_us, last_end_us, last_cid = max(valid_finishes, key=lambda x: x[0])
            if last_cid >= len(core_to_thread):
                continue
            owning_thread = core_to_thread[last_cid]
            if owning_thread < 0 or owning_thread >= len(complete_index):
                continue
            task_last_subtask[task_key] = (last_end_us, last_finish_us, last_cid)
            task_worker_anchors[task_key] = worker_anchors
            task_scheduler_anchors[task_key] = scheduler_anchors
            # Find the complete phase that CONTAINS this last_finish_us.
            # Fall back to the next-starting complete if none contains
            # (rare: AICore reported the finish but the scheduler hadn't
            # entered its next complete phase by run end). Bisect for O(log N).
            chosen = _select_complete_for_finish(
                complete_index[owning_thread]["by_run"].get(run_epoch, _NO_COMPLETES), last_finish_us
            )
            if chosen is not None:
                task_to_complete[task_key] = chosen

        # ---- Inbound: one arrow per independently selected view anchor ----
        # Source ts = <bar end> - epsilon so it lands INSIDE the task X event
        # selected for that view. Without this anchoring Perfetto can't bind the
        # flow to a slice and the arrow is invisible when you click the task.
        # The pid=2 endpoint (thread + ts) is identical for both views, so
        # completion attribution is unchanged; only the visual source differs.
        FLOW_EPSILON_US = 0.01
        for task_key, comp in task_to_complete.items():
            run_epoch, tid = task_key
            _last_end_us, last_finish_us, last_cid = task_last_subtask[task_key]
            owning_thread = core_to_thread[last_cid]
            dst_tid = sched_lane_tid(owning_thread, 0)
            dst_ts = comp["start_time_us"]
            if comp["start_time_us"] <= last_finish_us <= comp["end_time_us"]:
                dst_ts = last_finish_us
            for anchor in task_worker_anchors[task_key]:
                # Worker View (pid=4): anchor on the kernel slice (end_time_us).
                src_tid = core_to_tid[anchor["core_id"]]
                src_event_id = task_to_event_id.get(_execution_key(anchor))
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "complete",
                        "ph": "s",
                        "pid": 4,
                        "tid": src_tid,
                        "ts": anchor["end_time_us"] - FLOW_EPSILON_US,
                        **({"bind_id": src_event_id} if src_event_id is not None else {}),
                    }
                )
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "complete",
                        "ph": "f",
                        "pid": 2,
                        "tid": dst_tid,
                        "ts": dst_ts,
                        "bp": "e",
                    }
                )
                flow_id += 1

            for anchor in task_scheduler_anchors[task_key]:
                # Scheduler View (pid=3): anchor on the Scheduler dispatch→finish
                # bar (source ts = finish_time_us). Skip when the anchor has
                # no Scheduler finish — its pid=3 bar doesn't exist to bind to.
                anchor_finish_us = anchor.get("finish_time_us")
                if anchor_finish_us is None or anchor_finish_us <= 0:
                    continue
                sched_src_tid = task_to_scheduler_tid.get(_execution_key(anchor), core_to_tid[anchor["core_id"]])
                sched_src_event_id = task_to_scheduler_event_id.get(_execution_key(anchor))
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "complete",
                        "ph": "s",
                        "pid": 3,
                        "tid": sched_src_tid,
                        "ts": anchor_finish_us - FLOW_EPSILON_US,
                        **({"bind_id": sched_src_event_id} if sched_src_event_id is not None else {}),
                    }
                )
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "complete",
                        "ph": "f",
                        "pid": 2,
                        "tid": dst_tid,
                        "ts": dst_ts,
                        "bp": "e",
                    }
                )
                flow_id += 1

        # ---- Outbound: per-consumer, gated on full fanin ----
        if deps_edges is not None:
            # Invert deps_edges to consumer → predecessors for fanin counting.
            preds_for_consumer: dict[int, list[int]] = defaultdict(list)
            for pred, succs in deps_edges.items():
                for succ in succs:
                    preds_for_consumer[succ].append(pred)
            fanin_total = {c: len(preds) for c, preds in preds_for_consumer.items()}
            # Satisfied counts are per (run_epoch, consumer): deps.json is the
            # run-independent graph, so without the epoch a second run's
            # completions would keep incrementing the first run's consumers.
            fanin_satisfied: dict[tuple, int] = defaultdict(int)

            # Reverse map: complete_phase id → the executions it completed.
            complete_to_tasks: dict[int, list[tuple]] = defaultdict(list)
            for task_key, comp in task_to_complete.items():
                complete_to_tasks[id(comp)].append(task_key)

            # Walk completes in temporal order (by end_time). Within each,
            # walk the tasks it completed; for each completed task, bump
            # its consumers' satisfied fanin. The complete that pushes a
            # consumer's satisfied count to its total is the one that
            # released that consumer.
            all_completes = []
            for thr_idx, entry in enumerate(complete_index):
                phases = entry["all"]
                for p in phases:
                    all_completes.append((p["end_time_us"], thr_idx, p))
            # Explicit key restricts the comparison to (end_time_us, thr_idx).
            # Without it, ties in both fields fall through to comparing the
            # third element (a dict), which raises TypeError in Python 3.
            all_completes.sort(key=lambda x: (x[0], x[1]))

            # Earliest dispatch per task_id (for arrow target).
            earliest_dispatch_us: dict[tuple, tuple[float, int]] = {}
            for task_key, recs in tasks_by_id.items():
                valid = [
                    (r.get("dispatch_time_us"), r["core_id"])
                    for r in recs
                    if r.get("dispatch_time_us") is not None and r["dispatch_time_us"] >= 0
                ]
                if not valid:
                    continue
                d_us, d_cid = min(valid, key=lambda x: x[0])
                if d_cid >= len(core_to_thread):
                    continue
                d_thr = core_to_thread[d_cid]
                if d_thr < 0:
                    continue
                earliest_dispatch_us[task_key] = (d_us, d_thr)

            for end_us, comp_thr, comp in all_completes:
                completed_keys = complete_to_tasks.get(id(comp), ())
                if not completed_keys:
                    continue
                triggered: list[tuple] = []
                for completed_epoch, completed_tid in completed_keys:
                    # Static graph looked up by bare id; the consumer it
                    # releases is the one in the same run.
                    for consumer in deps_edges.get(completed_tid, ()):
                        consumer_key = (completed_epoch, consumer)
                        fanin_satisfied[consumer_key] += 1
                        if fanin_satisfied[consumer_key] == fanin_total.get(consumer, 0):
                            triggered.append(consumer_key)
                if not triggered:
                    continue
                src_tid = sched_lane_tid(comp_thr, 0)
                for consumer_key in triggered:
                    if consumer_key not in earliest_dispatch_us:
                        continue
                    d_us, d_thr = earliest_dispatch_us[consumer_key]
                    # Skip degenerate "dispatched before complete ended" —
                    # the consumer was popped/dispatched off a still-in-flight
                    # release path while the complete was still running;
                    # the arrow would point backwards.
                    if d_us < end_us:
                        continue
                    events.append(
                        {
                            "cat": "flow",
                            "id": flow_id,
                            "name": "complete→ready",
                            "ph": "s",
                            "pid": 2,
                            "tid": src_tid,
                            # Anchor inside the complete phase X event so
                            # clicking the complete block surfaces this arrow.
                            "ts": end_us - FLOW_EPSILON_US,
                        }
                    )
                    events.append(
                        {
                            "cat": "flow",
                            "id": flow_id,
                            "name": "complete→ready",
                            "ph": "f",
                            "pid": 2,
                            "tid": sched_lane_tid(d_thr, 0),
                            "ts": d_us,
                            "bp": "e",
                        }
                    )
                    flow_id += 1

    # Scheduler DISPATCH → task execution arrows
    if scheduler_phases and has_scheduler_task_data:
        # Build core_id → scheduler thread mapping.
        # Prefer explicit core_to_thread from perf JSON (written by AICPU after orchestration).
        # Fall back to voting heuristic for older data without the mapping.
        core_to_sched_thread = {}

        if core_to_thread:
            for core_id, thread_idx in enumerate(core_to_thread):
                if thread_idx >= 0:
                    core_to_sched_thread[core_id] = thread_idx
            if verbose:
                print(f"  Core-to-thread mapping: {len(core_to_sched_thread)} cores (from perf JSON)")
        else:
            # Fallback: infer via voting (for perf JSON without core_to_thread field)
            dispatch_phases_by_thread = {}
            for thread_idx, thread_records in enumerate(scheduler_phases):
                dispatch_records = [r for r in thread_records if r.get("phase") == "dispatch"]
                if dispatch_records:
                    dispatch_phases_by_thread[thread_idx] = dispatch_records

            core_thread_votes = defaultdict(lambda: defaultdict(int))
            for task in tasks:
                dispatch_us = task.get("dispatch_time_us", 0)
                if dispatch_us < 0:
                    continue
                core_id = task["core_id"]
                for thread_idx, dispatch_records in dispatch_phases_by_thread.items():
                    for dr in dispatch_records:
                        if dr["start_time_us"] <= dispatch_us <= dr["end_time_us"]:
                            core_thread_votes[core_id][thread_idx] += 1
                            break

            for core_id, votes in core_thread_votes.items():
                core_to_sched_thread[core_id] = max(votes.items(), key=lambda kv: kv[1])[0]
            if verbose:
                print(f"  Core-to-thread mapping: {len(core_to_sched_thread)} cores (inferred via voting)")

        for task in tasks:
            dispatch_us = task.get("dispatch_time_us", 0)
            if dispatch_us < 0:
                continue

            matched_thread = core_to_sched_thread.get(task["core_id"])

            if matched_thread is not None:
                sched_tid = sched_lane_tid(matched_thread, 0)
                core_tid = core_to_tid[task["core_id"]]
                scheduler_view_tid = task_to_scheduler_tid.get(_execution_key(task), core_tid)

                # Flow: scheduler DISPATCH → Worker View task start
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "dispatch",
                        "ph": "s",
                        "pid": 2,
                        "tid": sched_tid,
                        "ts": dispatch_us,
                    }
                )
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "dispatch",
                        "ph": "f",
                        "pid": 4,
                        "tid": core_tid,
                        "ts": task["start_time_us"],
                        "bp": "e",
                    }
                )
                flow_id += 1

                # Flow: scheduler DISPATCH → Scheduler View task start
                if not show_scheduler_view:
                    continue
                scheduler_event_id = task_to_scheduler_event_id.get(_execution_key(task))
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "dispatch",
                        "ph": "s",
                        "pid": 2,
                        "tid": sched_tid,
                        "ts": dispatch_us,
                    }
                )
                flow_f = {
                    "cat": "flow",
                    "id": flow_id,
                    "name": "dispatch",
                    "ph": "f",
                    "pid": 3,
                    "tid": scheduler_view_tid,
                    "ts": dispatch_us,
                    "bp": "e",
                }
                if scheduler_event_id is not None:
                    flow_f["bind_id"] = scheduler_event_id
                events.append(flow_f)
                flow_id += 1

    # Orchestrator → scheduler dispatch:
    # Anchor each task's dispatch arrow on the end of its orch_submit record,
    # which covers the entire submit_task() span.
    cross_domain_aligned = not (
        orchestrator_source == "host"
        and timeline_metadata
        and not timeline_metadata.get("cross_domain_latency_available", False)
    )
    if orchestrator_phases and scheduler_phases and cross_domain_aligned:
        orch_anchor_by_task = {}
        for orch_idx, thread_records in enumerate(orchestrator_phases):
            for record in thread_records:
                phase = record.get("phase")
                task_id = record.get("task_id", -1)
                if task_id < 0:
                    continue
                tid_k = normalize_task_id_int(task_id)
                if tid_k is None:
                    continue
                # First-seen orch_submit wins, so a (defensive) duplicate for
                # the same task cannot move the anchor.
                if phase == "orch_submit" and tid_k not in orch_anchor_by_task:
                    orch_anchor_by_task[tid_k] = (record, orch_idx)

        if has_scheduler_task_data and orch_anchor_by_task:
            for task in tasks:
                tid = normalize_task_id_int(task.get("task_id"))
                if tid is None:
                    continue

                dispatch_us = task.get("dispatch_time_us", 0)
                if dispatch_us < 0:
                    continue

                matched_thread = core_to_sched_thread.get(task["core_id"])
                if matched_thread is None:
                    continue

                sched_tid = sched_lane_tid(matched_thread, 0)

                anchor = orch_anchor_by_task.get(tid)
                if anchor is None:
                    continue

                anchor_rec, orch_idx = anchor
                anchor_us = anchor_rec["end_time_us"]

                orch_tid = 4000 + orch_idx

                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "submit→dispatch",
                        "ph": "s",
                        "pid": 1,
                        "tid": orch_tid,
                        "ts": anchor_us,
                    }
                )
                events.append(
                    {
                        "cat": "flow",
                        "id": flow_id,
                        "name": "submit→dispatch",
                        "ph": "f",
                        "pid": 2,
                        "tid": sched_tid,
                        "ts": dispatch_us,
                        "bp": "e",
                    }
                )
                flow_id += 1

    if verbose:
        print(f"  Total events: {len(events)}")
        print(f"  Flow events: {flow_id}")

    # Step 3: Write JSON file (with traceEvents wrapper to match C++ output)
    if emit_overhead:
        oh = build_overhead_counter_events(tasks, deps_edges)
        events.extend(oh)
        if verbose:
            print(f"  Overhead Analysis: {sum(1 for e in oh if e.get('ph') == 'C')} counter points (8 tracks)")

    if chip_swimlane_level == 2 and runtime_name == HBG_RUNTIME:
        color_tasks = spmd_task_ids | {t["task_id"] for t in tasks if (t.get("block_num") or 0) > 1}
        if calendar_task_events:
            color_tasks.update(
                r["task_id"] for r in calendar_task_events["records"] if r["block_count"] > 1 or r.get("mix")
            )
        _group_l2_spmd_kernels(events, color_tasks, task_display)

    if graph_instances and chip_swimlane_level in (1, 2) and runtime_name == HBG_RUNTIME:
        from .hbg.graph_colors import apply_graph_colors  # noqa: PLC0415

        apply_graph_colors(
            events, graph_instances, graph_definitions, color_by=graph_color_by, rank=graph_rank, palette=graph_palette
        )

    worker_marker_tracks = {
        e["tid"]
        for e in events
        if e.get("pid") == 4 and e.get("ph") in {"X", "i"} and e.get("tid", 0) >= AICPU_TID_BASE
    }
    for tid in sorted(worker_marker_tracks):
        events.append(
            dict(
                ph="M",
                cat="__metadata",
                pid=4,
                tid=tid,
                name="thread_name",
                args=dict(name=f"AICPU_{tid - AICPU_TID_BASE}"),
            )
        )

    trace: dict[str, object] = {"traceEvents": events}
    metadata = dict(timeline_metadata) if timeline_metadata else {}
    # Downstream tools (critical_path) re-format task ids from this trace alone, so it
    # has to name the runtime whose TaskId layout its labels and ids follow. Always set:
    # resolve_runtime above already refused a caller that named none.
    metadata["runtime"] = resolve_runtime(runtime_name)
    if scalar_profiles:
        metadata["scalar_function_capture"] = {
            "minimum_cycles": sorted({p.get("function_min_cycles", 0) for p in scalar_profiles}),
            "short_intervals_omitted": sum(p.get("short_function_intervals_omitted", 0) for p in scalar_profiles),
            "memory_operations": ("disabled" if calendar_capture and chip_swimlane_level == 3 else "per_call"),
        }
    if metadata:
        trace["metadata"] = metadata
    if runtime_name == HBG_RUNTIME and not calendar_capture:
        integrate_graph_scheduler(
            trace,
            scheduler_phases,
            tasks,
            tid_for_thread=sched_lane_tid,
            worker_tid_for_task=lambda task: core_to_tid[task["core_id"]],
            scheduler_streams=scheduler_streams,
        )
    if runtime_name == HBG_RUNTIME and host_context is not None:
        metadata["host_orch"] = dict(
            host_context.get("native_invocations") or {}, passes=host_context.get("passes", [])
        )
    if scheduler_model is not None:
        metadata["scheduler_model"] = scheduler_model
    if output_path is not None:
        _atomic_json(Path(output_path), trace, allow_native=True)

    if verbose and output_path is not None:
        print(f"Trace written to: {output_path}")
    return trace


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Convert swimlane performance JSON to Chrome Trace Event JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                            # Use latest .json in outputs/, output to outputs/
  %(prog)s outputs/<case>_<ts>/chip_swimlane_records.json   # Output: outputs/merged_swimlane_20260210_143526.json
  %(prog)s outputs/<case>_<ts>/chip_swimlane_records.json -o custom_output.json
  %(prog)s outputs/<case>_<ts>/chip_swimlane_records.json \
      -k examples/host_build_graph/paged_attention/kernels/kernel_config.py
  %(prog)s outputs/<case>_<ts>/chip_swimlane_records.json -v
  %(prog)s build_output/<case>/dfx_outputs --dispatch d0
        """,
    )
    parser.add_argument(
        "input",
        nargs="?",
        help=(
            "Input JSON file, or a dfx_outputs directory containing rank*/dN/. "
            "If omitted, uses the latest chip_swimlane_records_*.json in outputs/."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON file (default: merged_swimlane.json for a file, l3_swimlane.json for a directory)",
    )
    parser.add_argument(
        "-k",
        "--kernel-config",
        help="Path to kernel_config.py file for func_id to function name mapping",
    )
    parser.add_argument(
        "--func-names",
        help=(
            "Path to name_map*.json for callable names or WSE task names. "
            "Defaults to a unique sibling name_map*.json next to the input."
        ),
    )
    parser.add_argument(
        "--deps-json",
        help=(
            "Path to a dep_gen replay deps.json (defaults to sibling of the perf JSON). "
            "Without one the trace has no dependency arrows — re-run with --enable-dep-gen first."
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument(
        "--graph-color-by",
        choices=("graph", "instance"),
        default="graph",
        help="Group L1/L2 colours by Graph definition (graph, default) or by invocation (instance).",
    )
    parser.add_argument(
        "--dispatch",
        help="Local capture directory to merge for directory input, for example d0. A directory holding both a "
        "chip_swimlane_records.json and a retained swimlane-*/ artifact offers two separate units; name one of "
        "them with d0:fixed or d0:retained",
    )
    parser.add_argument(
        "--dispatch-id",
        help="Parent dispatch identity to merge for directory input, formatted as RUN_ID:TASK_SLOT, optionally "
        "suffixed with :fixed or :retained",
    )
    parser.add_argument(
        "--host-log",
        action="append",
        help="Host [STRACE] log holding the chip.run.runner_run windows the captures are placed in "
        "(repeatable). Single-file input prefers sibling host_clock_alignment.*.log over host.*.log. "
        "Directory input follows derived Host log paths in dispatch_identity.json, then legacy logs. "
        "A single capture with no matching logs remains unaligned; valid saved alignment needs no logs.",
    )
    parser.add_argument("--publish-derived-host-logs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--rank-pid",
        action="append",
        metavar="RANK=PID[:INV]",
        help="Pin one Rank's capture to the Host invocation that ran it (repeatable). Only needed when the "
        "captures carry no dispatch_identity.json and Ranks running the same shape cannot be told apart by "
        "their device windows. Give :INV when the process ran more than once.",
    )
    parser.add_argument(
        "--overhead",
        action="store_true",
        help="Add an 'Overhead Analysis' track (8 counter lines: per-engine "
        "idle/ready/overhead + system all_overhead/has_overhead). Needs deps.json.",
    )
    parser.add_argument(
        "--wse-level", type=int, choices=(1, 2, 3, 4), help="render a WSE capture at this level or lower its detail"
    )
    parser.add_argument(
        "--wse-memory",
        choices=("none", "remote", "all"),
        help="display recorded WSE memory accesses (defaults to the captured mode)",
    )
    return parser


def _resolve_input_path(args):
    """Resolve input path, auto-selecting newest outputs/<case>/chip_swimlane_records.json if unspecified."""
    if args.input is not None:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Input file not found: {input_path}", file=sys.stderr)
            return None
        return input_path

    outputs_dir = Path.cwd() / "outputs"
    json_files = list(outputs_dir.glob("*/chip_swimlane_records.json"))
    if not json_files:
        print(f"Error: No outputs/*/chip_swimlane_records.json found under {outputs_dir}", file=sys.stderr)
        print("Run a test with --enable-chip-swimlane first, or specify an explicit input.", file=sys.stderr)
        return None

    input_path = max(json_files, key=lambda p: p.stat().st_mtime)
    if args.verbose:
        print(f"Auto-selected latest file: {input_path}")
    return input_path


def _resolve_output_path(args, input_path):
    """Determine output path from args or derive from input directory name."""
    if args.output:
        return Path(args.output)

    if input_path.is_dir():
        return input_path / "l3_swimlane.json"

    # Default: write merged_swimlane.json next to the input. The parent
    # directory name (e.g. outputs/<case>_<ts>/) already disambiguates runs.
    return input_path.parent / "merged_swimlane.json"


def _print_verbose_data_info(data, verbose):
    """Print verbose summary of loaded performance data, including phase counts
    when present (chip_swimlane_level >= SCHED_PHASES)."""
    if not verbose:
        return
    print("\n=== Performance Data ===")
    print(f"  L2 perf level: {data['chip_swimlane_level']}")
    print(f"  Task Count: {len(data['tasks'])}")
    if data["tasks"]:
        start_times = [t["start_time_us"] for t in data["tasks"]]
        end_times = [t["end_time_us"] for t in data["tasks"]]
        min_time = min(start_times)
        max_time = max(end_times)
        print(f"  Time Range: {min_time:.3f} us - {max_time:.3f} us (span: {max_time - min_time:.3f} us)")
    print()
    scheduler_phases = data.get("scheduler_records")
    orchestrator_phases = data.get("aicpu_orchestrator_phases")
    core_to_thread = data.get("core_to_thread")
    if scheduler_phases:
        print(f"  Scheduler threads: {len(scheduler_phases)}")
        print(f"  Total phase records: {sum(len(t) for t in scheduler_phases)}")
    if orchestrator_phases:
        print(f"  Orchestrator threads: {len(orchestrator_phases)}")
        print(f"  Total orchestrator phase records: {sum(len(t) for t in orchestrator_phases)}")
        # submit_count is derivable as the number of orch_submit records (one per submit).
        submit_count = sum(1 for thread in orchestrator_phases for r in thread if r.get("phase") == "orch_submit")
        if submit_count:
            print(f"  Orchestrator: {submit_count} tasks submitted")
    if core_to_thread:
        print(f"  Core-to-thread mapping: {len(core_to_thread)} cores")


def _find_sibling_name_map(input_path, companion_dir=None):
    """Return the unique ``name_map*.json`` beside one capture, if one exists.

    ``companion_dir`` is the directory this capture's companions were already
    verified to live in. Without one it is resolved here, because a retained
    artifact's own directory holds records files and nothing else — its name
    map, deps and sidecar sit in the capture directory above it, and reaching
    them unverified would hand this run another run's map.
    """
    directory = Path(companion_dir) if companion_dir is not None else _companion_directory(input_path)
    candidates = sorted(path for path in Path(directory).glob("name_map*.json") if path.is_file())
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        candidate_names = ", ".join(path.name for path in candidates)
        print(
            f"Warning: multiple sibling name maps found next to {input_path}: {candidate_names}; "
            "pass --func-names explicitly.",
            file=sys.stderr,
        )
    return None


def _resolve_name_map_path(args, input_path):
    if args.func_names:
        return Path(args.func_names)
    return None if args.kernel_config else _find_sibling_name_map(input_path)


def _load_func_names(args, input_path):
    """Load func_id→name mapping from an explicit or sibling source.

    Returns:
        tuple: (func_id_to_name dict, orchestrator_name str or None)
    """
    func_names_path = _resolve_name_map_path(args, input_path)
    if func_names_path is not None:
        if args.verbose:
            source = "Auto-discovered" if not args.func_names else "Loading"
            print(f"{source} func names from: {func_names_path}")
        func_names, orchestrator_name = load_func_names_json(func_names_path)
        if args.verbose:
            print(f"  Loaded {len(func_names)} function name mappings:")
            for func_id, name in sorted(func_names.items(), key=lambda x: int(x[0])):
                print(f"    func_id={func_id}: {name}")
            if orchestrator_name:
                print(f"  Orchestrator: {orchestrator_name}")
            print()
        return func_names, orchestrator_name

    if args.kernel_config:
        if args.verbose:
            print(f"Loading kernel config from: {args.kernel_config}")
        func_names = load_kernel_config(args.kernel_config)
        if args.verbose:
            print(f"  Loaded {len(func_names)} function name mappings from kernel_config.py:")
            for func_id, name in sorted(func_names.items(), key=lambda x: int(x[0])):
                print(f"    func_id={func_id}: {name}")
            print()
        return func_names, None

    return {}, None


_RANK_DIR_PATTERN = re.compile(r"rank([0-9]+)")
_DISPATCH_DIR_PATTERN = re.compile(r"d[0-9]+")
_DISPATCH_ID_PATTERN = re.compile(r"([0-9]+):([0-9]+)")
_CAPTURE_FORM_SUFFIX = re.compile(r"(.+):(fixed|retained)")
# A retained run's artifact: one file per run inside a directory the collector
# reserved under that run's own output prefix. `chip_swimlane_records.json` is
# the one-file-per-boundary name the non-retained path still writes, and the two
# are read by different rules — see `_capture_units`.
_RETAINED_DIR_PATTERN = re.compile(r"swimlane-[0-9]+")
_RETAINED_FILE_PATTERN = re.compile(r"records_e[0-9]+\.json")
_FIXED_RECORDS_NAME = "chip_swimlane_records.json"
# The two forms a capture directory can offer, in the order a listing shows
# them. They are separate conversion units and are never merged.
_CAPTURE_FORMS = ("fixed", "retained")
_NONCE_PATTERN = re.compile(r"[0-9a-f]{16}")
# The widest value a `uint32_t` Rank can hold. The in-tree producer states
# absence through the all-zero nonce rather than this, so Rank 0 is a real
# Rank; a value here can only be a corrupt or foreign artifact's.
_ABSENT_CHIP_RANK = 2**32 - 1


def _dispatch_key(nonce, chip_rank, run_id, endpoint_dispatch_id):
    """The four-field key, or None when any component states nothing.

    Each component is checked for the value its producer writes when it has
    none, not only for its Python type: an all-zero nonce, a zero parent run or
    endpoint dispatch, and the absent-Rank sentinel each mean "nothing stated",
    and a key carrying one of them would match every other run that stated as
    little.
    """
    if not isinstance(nonce, str) or not _NONCE_PATTERN.fullmatch(nonce) or set(nonce) == {"0"}:
        return None
    for value in (chip_rank, run_id, endpoint_dispatch_id):
        if isinstance(value, bool) or not isinstance(value, int):
            return None
    if run_id <= 0 or endpoint_dispatch_id <= 0 or not 0 <= chip_rank < _ABSENT_CHIP_RANK:
        return None
    return (nonce, chip_rank, run_id, endpoint_dispatch_id)


def _capture_graph_rank(raw, records_path):
    dispatch = raw.get("metadata", {}).get("collection", {}).get("dispatch", {})
    if dispatch.get("chip_rank") is not None:
        return dispatch["chip_rank"]
    rank_dir = _RANK_DIR_PATTERN.fullmatch(records_path.parent.parent.name)
    return int(rank_dir.group(1)) if rank_dir else 0


def _artifact_dispatch_key(records_path):
    """The submission a retained artifact names, or None when it names none.

    None covers four cases a caller must not confuse with a mismatch: an
    artifact written before the field existed, one whose producer stated no
    identity, one whose `dispatch` object is not a usable object, and one whose
    key carries an absent component. Invalid final JSON is reported and treated
    as naming nothing, because a crash can leave a partial file under a final
    name.
    """
    try:
        raw = json.loads(Path(records_path).read_text())
    except (OSError, ValueError) as error:
        print(f"Warning: ignoring unreadable capture {records_path}: {error}", file=sys.stderr)
        return None
    if not isinstance(raw, dict):
        return None
    dispatch = raw.get("metadata", {}).get("collection", {}).get("dispatch")
    if not isinstance(dispatch, dict) or dispatch.get("status") != "identified":
        return None
    return _dispatch_key(
        dispatch.get("owner_instance_id"),
        dispatch.get("chip_rank"),
        dispatch.get("run_id"),
        dispatch.get("endpoint_dispatch_id"),
    )


def _sidecar_dispatch_key(identity):
    """The key one capture's sidecar names, or None when it names none."""
    if identity is None:
        return None
    return _dispatch_key(
        identity.get("owner_instance_id"),
        identity.get("chip_rank"),
        identity.get("run_id"),
        identity.get("endpoint_dispatch_id"),
    )


def _retained_artifacts(capture_dir):
    """Every retained artifact under one capture directory, by final name only.

    A temporary a crash left behind is skipped rather than read: publication is
    a `link` onto the final name, so only that name is a complete artifact.
    """
    found = []
    for directory in sorted(Path(capture_dir).glob("swimlane-*")):
        if not directory.is_dir() or not _RETAINED_DIR_PATTERN.fullmatch(directory.name):
            continue
        for path in sorted(directory.glob("records_e*.json")):
            if path.is_file() and _RETAINED_FILE_PATTERN.fullmatch(path.name):
                found.append(path)
    return found


def _retained_capture_for_sidecar(capture_dir, identity):
    """The one retained artifact in `capture_dir` that this sidecar names.

    Returns None when nothing matches, and reports rather than guesses when more
    than one does. Matching is on the whole key — nonce, Rank, parent run and
    endpoint dispatch — never on a filename, a directory index or an epoch
    order, because every one of those repeats across incarnations.
    """
    wanted = _sidecar_dispatch_key(identity)
    if wanted is None:
        return None
    matches = [path for path in _retained_artifacts(capture_dir) if _artifact_dispatch_key(path) == wanted]
    if len(matches) > 1:
        print(
            f"Warning: {capture_dir} holds {len(matches)} retained captures claiming one dispatch identity; "
            "none is paired",
            file=sys.stderr,
        )
        return None
    return matches[0] if matches else None


def _capture_units(capture_dir, identity):
    """Every conversion unit one capture directory offers, keyed by form.

    The two forms are separate units and are never merged. `fixed` is
    `chip_swimlane_records.json`, the one-per-boundary file the non-retained
    path and every historical capture write, paired by directory adjacency with
    or without a sidecar. `retained` is the one artifact below `swimlane-<k>/`
    that this directory's sidecar names, by the whole key. A directory holding
    both offers both.
    """
    units = {}
    fixed = Path(capture_dir) / _FIXED_RECORDS_NAME
    if fixed.is_file():
        units["fixed"] = fixed
    retained = _retained_capture_for_sidecar(capture_dir, identity)
    if retained is not None:
        units["retained"] = retained
    return units


def _capture_records_paths(capture_dir):
    """Every records file one capture directory offers, in form order.

    A sidecar this reader cannot parse withholds the retained form and is
    reported; the fixed name does not depend on it and still answers.
    """
    try:
        identity = _load_dispatch_identity(capture_dir)
    except ValueError as error:
        print(f"Warning: {error}", file=sys.stderr)
        identity = None
    units = _capture_units(capture_dir, identity)
    return [units[form] for form in _CAPTURE_FORMS if form in units]


def _capture_form_of(records_path):
    """Which of the two rules a records file is read under."""
    return "retained" if _RETAINED_DIR_PATTERN.fullmatch(Path(records_path).parent.name) else "fixed"


def _capture_directory_of(records_path):
    """The `dN` directory a records file belongs to, under either rule."""
    path = Path(records_path)
    return path.parent.parent if _capture_form_of(path) == "retained" else path.parent


def _companion_directory(records_path):
    """The directory holding one capture's sidecar, Host log, deps and name map.

    For a fixed-name capture that is its own directory. For a retained artifact
    it is the capture directory one level up — but only once that directory's
    sidecar is confirmed to name this very artifact. An unverified step would
    hand a run the companions of whichever run reserved the directory first,
    which is a wrong answer rather than a missing one.
    """
    path = Path(records_path)
    if _capture_form_of(path) == "fixed":
        return path.parent
    capture_dir = path.parent.parent
    identity = None
    try:
        identity = _load_dispatch_identity(capture_dir)
    except ValueError as error:
        print(f"Warning: ignoring dispatch identity beside {path}: {error}", file=sys.stderr)
    if identity is not None and _retained_capture_for_sidecar(capture_dir, identity) == path:
        return capture_dir
    print(
        f"Warning: {path} is not paired with a dispatch identity; its companions are not used",
        file=sys.stderr,
    )
    return path.parent


def _optional_host_context(input_path, runtime_name):
    if runtime_name != HBG_RUNTIME:
        return None
    try:
        return capture_context(_companion_directory(input_path))
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Warning: optional Host context unavailable for {input_path}: {error}", file=sys.stderr)
        return None


_RANK_PID_STRIDE = 100
# Perfetto orders process groups by pid, so the pid *is* the layout: the two
# clock domains read as two blocks only if every Host-domain pid sorts below
# every Chip one. The Host block takes the first stride, and the Chip views
# start at the stride above it.
#
# Inside the Host block the dispatching processes come first, one pid each —
# the L3 scheduler that sent the work, and whatever level sent to it — because
# they are what the Ranks below them are a consequence of.
_DISPATCHER_PID_BASE = 1
_DISPATCHER_PID_LIMIT = 10
# Then one run of pids per Rank, which keeps its three lanes adjacent.
_HOST_BLOCK_PID_BASE = _DISPATCHER_PID_BASE + _DISPATCHER_PID_LIMIT
# Lanes one Rank contributes to the Host block: its own call tree, the device
# phases the Host log carries, and the window they are placed in.
_HOST_LANES_PER_RANK = 3


def _l3_rank_dirs(root):
    root = Path(root)
    rank_dirs = sorted(path for path in root.glob("rank*") if path.is_dir())
    if not rank_dirs:
        raise ValueError(f"no rankN directories found under {root}")

    discovered = []
    seen_ranks = set()
    for rank_dir in rank_dirs:
        match = _RANK_DIR_PATTERN.fullmatch(rank_dir.name)
        if match is None:
            raise ValueError(f"invalid Rank directory name: {rank_dir.name} (expected rankN)")
        rank = int(match.group(1))
        if rank in seen_ranks:
            raise ValueError(f"duplicate Rank number {rank} under {root}")
        seen_ranks.add(rank)
        discovered.append((rank, rank_dir))
    return sorted(discovered)


def _load_dispatch_identity(capture_dir):
    path = Path(capture_dir) / "dispatch_identity.json"
    if not path.is_file():
        return None
    with path.open() as file:
        identity = json.load(file)
    if (
        not isinstance(identity, dict)
        or isinstance(identity.get("schema_version"), bool)
        or identity.get("schema_version") != 1
    ):
        raise ValueError(f"unsupported dispatch identity schema: {path}")

    integer_fields = (
        "run_id",
        "task_slot",
        "group_index",
        "group_size",
        "chip_rank",
        "local_capture_index",
        "endpoint_dispatch_id",
        "pipeline_slot",
        "pipeline_generation",
    )
    for field in integer_fields:
        value = identity.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"dispatch identity {field} must be an integer: {path}")
    if identity["run_id"] <= 0 or identity["task_slot"] < 0:
        raise ValueError(f"dispatch identity has an invalid parent key: {path}")
    if identity["endpoint_dispatch_id"] <= 0 or identity["pipeline_slot"] < 0 or identity["pipeline_generation"] <= 0:
        raise ValueError(f"dispatch identity has invalid endpoint diagnostics: {path}")
    if identity["group_size"] <= 0 or not 0 <= identity["group_index"] < identity["group_size"]:
        raise ValueError(f"dispatch identity has invalid group membership: {path}")
    # Optional: a sidecar written before the field existed carries no host pid,
    # and its capture is then paired by how well the device windows fit.
    host_pid = identity.get("host_pid")
    if host_pid is not None and (isinstance(host_pid, bool) or not isinstance(host_pid, int) or host_pid <= 0):
        raise ValueError(f"dispatch identity host_pid must be a positive integer: {path}")
    if not re.fullmatch(r"[0-9a-f]{64}", identity.get("callable_digest", "")):
        raise ValueError(f"dispatch identity has an invalid callable digest: {path}")

    rank_match = _RANK_DIR_PATTERN.fullmatch(Path(capture_dir).parent.name)
    dispatch_match = _DISPATCH_DIR_PATTERN.fullmatch(Path(capture_dir).name)
    if rank_match is None or dispatch_match is None:
        raise ValueError(f"dispatch identity is not below rankN/dN: {path}")
    path_rank = int(rank_match.group(1))
    path_capture_index = int(Path(capture_dir).name.removeprefix("d"))
    if identity["chip_rank"] != path_rank or identity["local_capture_index"] != path_capture_index:
        raise ValueError(f"dispatch identity disagrees with its rankN/dN path: {path}")
    return identity


def _validate_parent_dispatch_group(discovered, expected_key):
    if not discovered:
        raise ValueError(f"no Rank captures found for parent dispatch {expected_key[0]}:{expected_key[1]}")
    identities = [identity for _, _, identity in discovered]
    group_sizes = {identity["group_size"] for identity in identities}
    callable_digests = {identity.get("callable_digest") for identity in identities}
    if len(group_sizes) != 1 or len(callable_digests) != 1:
        raise ValueError(f"inconsistent metadata for parent dispatch {expected_key[0]}:{expected_key[1]}")
    group_size = next(iter(group_sizes))
    if group_size <= 1:
        raise ValueError(
            f"parent dispatch {expected_key[0]}:{expected_key[1]} is an individual submission; pair it by dN"
        )
    ranks = [rank for rank, _, _ in discovered]
    if len(set(ranks)) != len(ranks):
        duplicates = sorted({rank for rank in ranks if ranks.count(rank) > 1})
        raise ValueError(
            f"parent dispatch {expected_key[0]}:{expected_key[1]} has several captures on the same "
            f"Rank {duplicates}; one Rank contributes at most one capture to a group"
        )
    group_indexes = [identity["group_index"] for identity in identities]
    if len(discovered) != group_size or sorted(group_indexes) != list(range(group_size)):
        raise ValueError(
            f"incomplete parent dispatch {expected_key[0]}:{expected_key[1]}: "
            f"expected group indexes 0..{group_size - 1}, found {sorted(group_indexes)}"
        )
    # Every Rank of one submission is served by one parent Worker, so one
    # incarnation nonce. Legacy grouping is unchanged — a fixed-name capture is
    # paired by directory adjacency and never carried a nonce — but two
    # retained incarnations that happen to agree on (run_id, task_slot) are
    # different submissions and must not be merged into one trace.
    nonces = {
        identity.get("owner_instance_id")
        for _, records_path, identity in discovered
        if _capture_form_of(records_path) == "retained"
    }
    if len(nonces) > 1:
        raise ValueError(
            f"parent dispatch {expected_key[0]}:{expected_key[1]} draws retained captures from "
            f"{len(nonces)} owner incarnations {sorted(str(nonce) for nonce in nonces)}; "
            "one submission has one owner"
        )
    return {
        "dispatch_pairing": "parent_dispatch_identity",
        "dispatch_identity": {
            "run_id": expected_key[0],
            "task_slot": expected_key[1],
            "group_size": group_size,
            "callable_digest": next(iter(callable_digests)),
        },
    }


def _split_capture_form(selector):
    """Split an optional ``:fixed`` / ``:retained`` suffix off a selector.

    One directory can hold both forms, and they are separate conversion units
    that are never merged, so a selector that would otherwise name two says
    which it means. A selector without the suffix keeps its original meaning.
    """
    match = _CAPTURE_FORM_SUFFIX.fullmatch(selector or "")
    if match is None:
        return selector, None
    return match.group(1), match.group(2)


def _select_capture_unit(units, capture_dir, form):
    """The one unit a selector names, or None when the directory offers none."""
    if form is not None:
        return units.get(form)
    if len(units) > 1:
        offered = ", ".join(f"{capture_dir.name}:{name}" for name in sorted(units))
        raise ValueError(
            f"{capture_dir} holds both capture forms, which are separate conversion units and are never "
            f"merged; name one of {offered}"
        )
    return next(iter(units.values()), None)


def _require_common_capture_form(captures, selector):
    """Refuse a selection that spans both capture forms.

    Each Rank resolves its own unit, so a selector with no form suffix can land
    on a fixed capture for one Rank and a retained one for another even though
    no single directory offers two. The forms are read by different rules and
    are never merged into one trace, so a selection that spans them is refused
    rather than spliced, and the refusal names the suffix that resolves it.
    """
    forms = sorted({_capture_form_of(records_path) for _, records_path, _ in captures})
    if len(forms) > 1:
        named = ", ".join(f"{selector}:{form}" for form in forms)
        raise ValueError(
            f"{selector} selects both capture forms across Ranks, which are separate conversion units and are "
            f"never merged; name one of {named}"
        )


def _rank_dispatch_dirs(rank_dir, *, strict):
    """Each ``dN`` below one Rank, in capture order.

    ``strict`` refuses a directory whose name is not ``dN``; whole-root
    traversal uses it, because an unrecognised name there means the layout is
    not the one being read. A selector-driven lookup does not, because it names
    the directory it wants.
    """
    for capture_dir in sorted(
        (path for path in Path(rank_dir).glob("d*") if path.is_dir()),
        key=lambda path: int(path.name.removeprefix("d"))
        if _DISPATCH_DIR_PATTERN.fullmatch(path.name)
        else sys.maxsize,
    ):
        if not _DISPATCH_DIR_PATTERN.fullmatch(capture_dir.name):
            if strict:
                raise ValueError(f"invalid capture directory name: {capture_dir} (expected dN)")
            continue
        yield capture_dir


def _ambiguous_sidecar_keys(rank_dirs):
    """Dispatch keys more than one capture directory below this root claims.

    A retained artifact is found by its whole key, so a key two directories
    claim identifies neither of them. Reported here and withheld from retained
    pairing everywhere below this root — which only a traversal can see, since
    a single directory cannot know what another one claims. The fixed-name
    captures in those directories are unaffected: their pairing has always been
    directory adjacency.
    """
    claimants = defaultdict(list)
    for _, rank_dir in rank_dirs:
        for capture_dir in _rank_dispatch_dirs(rank_dir, strict=False):
            try:
                key = _sidecar_dispatch_key(_load_dispatch_identity(capture_dir))
            except ValueError:
                continue
            if key is not None:
                claimants[key].append(capture_dir)
    ambiguous = set()
    for key, directories in sorted(claimants.items()):
        if len(directories) > 1:
            named = ", ".join(str(path) for path in sorted(directories))
            print(
                f"Warning: dispatch identity {':'.join(str(part) for part in key)} is claimed by {named}; "
                "no retained capture below them is paired",
                file=sys.stderr,
            )
            ambiguous.add(key)
    return ambiguous


def _pairable_identity(identity, ambiguous):
    """The sidecar a retained artifact may be matched against, or None.

    A key two directories claim pairs nothing, so the identity is withheld from
    retained matching while every other use of it — grouping, `host_pid`,
    the parent key — stays exactly as it was.
    """
    return None if _sidecar_dispatch_key(identity) in ambiguous else identity


def _discover_l3_parent_dispatch_inputs(rank_dirs, dispatch_identity):
    selector, form = _split_capture_form(dispatch_identity)
    match = _DISPATCH_ID_PATTERN.fullmatch(selector or "")
    if match is None:
        raise ValueError(
            "--dispatch-id must use RUN_ID:TASK_SLOT (for example, 17:5), optionally suffixed with :fixed or :retained"
        )
    expected_key = (int(match.group(1)), int(match.group(2)))
    ambiguous = _ambiguous_sidecar_keys(rank_dirs)
    discovered = []
    for rank, rank_dir in rank_dirs:
        for capture_dir in _rank_dispatch_dirs(rank_dir, strict=False):
            identity = _load_dispatch_identity(capture_dir)
            if identity is None or (identity["run_id"], identity["task_slot"]) != expected_key:
                continue
            units = _capture_units(capture_dir, _pairable_identity(identity, ambiguous))
            records_path = _select_capture_unit(units, capture_dir, form)
            if records_path is None:
                continue
            discovered.append((rank, records_path, identity))
    _require_common_capture_form(discovered, f"{expected_key[0]}:{expected_key[1]}")
    pairing = _validate_parent_dispatch_group(discovered, expected_key)
    return [(rank, records_path) for rank, records_path, _ in sorted(discovered)], pairing


def _discover_l3_local_capture_inputs(rank_dirs, dispatch):
    dispatch_name, form = _split_capture_form(dispatch)
    if not _DISPATCH_DIR_PATTERN.fullmatch(dispatch_name or ""):
        raise ValueError(
            "--dispatch must name dN, optionally suffixed with :fixed or :retained (for example, --dispatch d0)"
        )

    # One list of (rank, records_path, identity) triples rather than two parallel
    # lists: the identity belongs to the capture it was read from, and a pairing
    # that depends on two lists staying index-aligned is the failure this
    # function exists to prevent.
    ambiguous = _ambiguous_sidecar_keys(rank_dirs)
    captures = []
    for rank, rank_dir in rank_dirs:
        capture_dir = rank_dir / dispatch_name
        identity = _load_dispatch_identity(capture_dir)
        units = _capture_units(capture_dir, _pairable_identity(identity, ambiguous))
        records_path = _select_capture_unit(units, capture_dir, form)
        if records_path is None:
            raise ValueError(
                f"rank{rank} has no capture for {dispatch_name}: neither {dispatch_name}/{_FIXED_RECORDS_NAME} nor a "
                f"retained capture under {dispatch_name}/swimlane-*/ that its dispatch identity names"
            )
        # The identity belongs to the capture directory, never to the records
        # file's own parent: a retained artifact lives one level below it and
        # the sidecar stays up here.
        captures.append((rank, records_path, identity))

    # Before any identity question: the individual-submission path below asks
    # none, so a mixed-form selection would otherwise reach the merge there.
    _require_common_capture_form(captures, dispatch_name)

    present_count = sum(identity is not None for _, _, identity in captures)
    if present_count not in (0, len(captures)):
        raise ValueError(
            f"{dispatch_name} has dispatch identity metadata for only {present_count}/{len(captures)} Ranks"
        )
    pairing = {"dispatch_pairing": "local_capture_index"}
    if present_count:
        group_keys = {(identity["run_id"], identity["task_slot"]) for _, _, identity in captures}
        has_group = any(identity["group_size"] > 1 for _, _, identity in captures)
        if has_group:
            if len(group_keys) != 1:
                raise ValueError(
                    f"{dispatch_name} refers to different parent dispatches across Ranks; "
                    "use --dispatch-id RUN_ID:TASK_SLOT"
                )
            pairing = _validate_parent_dispatch_group(captures, next(iter(group_keys)))
        else:
            pairing["dispatch_identity_status"] = "individual_submissions"
    return sorted((rank, records_path) for rank, records_path, _ in captures), pairing


def _discover_l3_rank_inputs(root, dispatch, dispatch_identity=None):
    if bool(dispatch) == bool(dispatch_identity):
        raise ValueError("directory input requires exactly one of --dispatch dN or --dispatch-id RUN_ID:TASK_SLOT")
    rank_dirs = _l3_rank_dirs(root)
    if dispatch_identity:
        return _discover_l3_parent_dispatch_inputs(rank_dirs, dispatch_identity)
    return _discover_l3_local_capture_inputs(rank_dirs, dispatch)


def discover_l3_conversion_targets(root):
    """Discover safe automatic conversion units below one L3 output root.

    Public because the SceneTest postprocessor needs the same units this
    module's directory mode would pick, one CLI invocation per unit.

    A capture directory holding both forms yields two units, never one merged
    target, and each carries the selector that names it again plus the exact
    files it selected.

    Raises ValueError only when nothing below ``root`` can be paired safely. A
    remainder that cannot be paired by dN downgrades to a stderr warning while
    the parent-identity targets are still returned.
    """
    rank_dirs = _l3_rank_dirs(root)
    ambiguous = _ambiguous_sidecar_keys(rank_dirs)
    captures_by_rank = {}
    parent_groups = defaultdict(list)
    forms_by_dispatch = defaultdict(set)
    for rank, rank_dir in rank_dirs:
        captures = []
        for capture_dir in _rank_dispatch_dirs(rank_dir, strict=True):
            identity = _load_dispatch_identity(capture_dir)
            units = _capture_units(capture_dir, _pairable_identity(identity, ambiguous))
            for form, records_path in sorted(units.items()):
                capture = (rank, records_path, identity)
                captures.append((capture_dir, form, capture))
                forms_by_dispatch[capture_dir.name].add(form)
                if identity is not None and identity["group_size"] > 1:
                    parent_groups[(identity["run_id"], identity["task_slot"], form)].append(capture)
        captures_by_rank[rank] = captures

    group_forms = defaultdict(set)
    for run_id, task_slot, form in parent_groups:
        group_forms[(run_id, task_slot)].add(form)

    targets = []
    semantically_paired_paths = set()
    for (run_id, task_slot, form), captures in sorted(parent_groups.items()):
        pairing = _validate_parent_dispatch_group(captures, (run_id, task_slot))
        paths = [records_path for _, records_path, _ in sorted(captures)]
        semantically_paired_paths.update(paths)
        qualified = len(group_forms[(run_id, task_slot)]) > 1
        targets.append(
            {
                "dispatch": None,
                "dispatch_id": f"{run_id}:{task_slot}:{form}" if qualified else f"{run_id}:{task_slot}",
                "output_stem": f"l3_swimlane_run{run_id}_task{task_slot}" + (f"_{form}" if qualified else ""),
                "capture_dirs": [_capture_directory_of(path) for path in paths],
                # The exact files this target selected, in the same order as
                # `capture_dirs`. A consumer whose merge failed converts these
                # one by one; re-deriving them from the directories would offer
                # the other form too and could resurrect a unit this traversal
                # rejected.
                "records_paths": paths,
                "pairing": pairing,
            }
        )

    fallback_sets = []
    for rank, captures in sorted(captures_by_rank.items()):
        fallback_sets.append(
            (
                rank,
                {
                    # Keyed by the capture directory and the form, never by the
                    # records file's own parent: a retained artifact's parent is
                    # `swimlane-<k>`, which carries no dN and repeats across
                    # dispatch directories.
                    (capture_dir.name, form): (capture_dir, records_path)
                    for capture_dir, form, (_, records_path, _) in captures
                    if records_path not in semantically_paired_paths
                },
            )
        )
    if fallback_sets:
        expected = set(fallback_sets[0][1])
        if any(set(captures) != expected for _, captures in fallback_sets[1:]):
            # Only the dN-paired remainder is unsafe here. A parent-identity
            # target is paired by (run_id, task_slot) and is unaffected by what
            # the leftover dN sets look like, so dropping those too would
            # discard exactly the pairings this identity exists to make.
            detail = ", ".join(
                f"rank{rank}={sorted(f'{name}:{form}' for name, form in captures)}" for rank, captures in fallback_sets
            )
            message = f"refusing to pair asymmetric local capture indexes under {root}: {detail}"
            if not targets:
                raise ValueError(message)
            print(f"Warning: {message}", file=sys.stderr)
            return targets
        for dispatch_name, form in sorted(expected, key=lambda unit: (int(unit[0].removeprefix("d")), unit[1])):
            qualified = len(forms_by_dispatch[dispatch_name]) > 1
            selected = [captures[(dispatch_name, form)] for _, captures in fallback_sets]
            targets.append(
                {
                    "dispatch": f"{dispatch_name}:{form}" if qualified else dispatch_name,
                    "dispatch_id": None,
                    "output_stem": f"l3_swimlane_{dispatch_name}" + (f"_{form}" if qualified else ""),
                    "capture_dirs": [capture_dir for capture_dir, _ in selected],
                    "records_paths": [records_path for _, records_path in selected],
                    "pairing": {"dispatch_pairing": "local_capture_index"},
                }
            )
    return targets


def _rank_clock_domain(rank, records_path, raw):
    """The Host clock the Rank's own process timestamps on.

    Containment places a Rank inside a window read from that Host's
    CLOCK_MONOTONIC, so two Ranks are comparable exactly when they name the same
    clock. A capture from before the field existed is accepted with a warning:
    the merge it is asked for is same-host by construction, and refusing an old
    capture buys no correctness a reader could act on.
    """
    clock_domain = (raw.get("metadata") or {}).get("host_clock_domain_id")
    if not clock_domain:
        print(
            f"Warning: rank{rank} predates metadata.host_clock_domain_id ({records_path}); "
            "the merge assumes every Rank ran against one Host clock",
            file=sys.stderr,
        )
        return None
    return str(clock_domain)


def _derived_host_log_path(capture_dir, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"invalid derived Host log path in {capture_dir / 'dispatch_identity.json'}")
    path = (capture_dir / relative).resolve()
    if not path.is_relative_to(Path(capture_dir).parent.parent.resolve()) or not path.is_file():
        raise ValueError(f"derived Host log is missing or escapes its L3 output: {path}")
    return path


def _discover_host_logs(root, explicit, capture_dirs=()) -> tuple[list[Path], str]:
    """Return the `[STRACE]` logs and their source kind for these captures.

    Derived logs live with the L3 capture; legacy
    ``host_clock_alignment.<pid>.log`` files hold capture-local timing spans.
    See ``docs/dfx/host-trace.md``.
    """
    if explicit:
        paths = [Path(item) for item in explicit]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"--host-log names a file that does not exist: {', '.join(missing)}")
        return paths, "explicit"
    identities = [_load_dispatch_identity(directory) for directory in capture_dirs]
    derived = [identity.get("host_trace") if identity else None for identity in identities]
    if derived and all(derived):
        if any(identity is not None and "host_trace_publication_id" in identity for identity in identities):
            publications = [identity.get("host_trace_publication_id") if identity else None for identity in identities]
            if (
                any(
                    not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None for value in publications
                )
                or len(set(publications)) != 1
            ):
                raise ValueError("derived Host logs belong to different publications across Ranks")
        paths = {_derived_host_log_path(directory, relative) for directory, relative in zip(capture_dirs, derived)}
        for directory, identity in zip(capture_dirs, identities):
            if identity and identity.get("parent_host_trace"):
                paths.add(_derived_host_log_path(directory, identity["parent_host_trace"]))
        return sorted(paths), "derived"
    if any(derived):
        raise ValueError("only some Ranks have derived Host logs; cross-Rank placement needs every Rank")
    paths = sorted(
        {
            *Path(root).glob("host_clock_alignment.*.log"),
            *Path(root).glob("host.*.log"),
            *Path(root).glob("rank*/d*/host_clock_alignment.*.log"),
        }
    )
    if not paths:
        raise ValueError(
            f"no host_clock_alignment.*.log or host.*.log under {root}: cross-Rank placement reads "
            "each Rank's device work out of the "
            f"{containment.RUNNER_SPAN} window that contains it. Pass --host-log, or re-run with a Host log "
            f"threshold of TIMING or finer."
        )
    return paths, "legacy"


def _span_key(span):
    return (span.pid, span.tid, span.inv, span.hid, span.depth, span.name, span.ts, span.dur, span.attrs)


def _atomic_text(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.writelines(lines)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _scalar_display_lanes(events):
    """Deduplicate run identity without sampling or changing any interval."""
    lanes = {}
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "aicore_scalar":
            continue
        key = event["pid"], event["tid"]
        lane = lanes.setdefault(key, {"epochs": set(), "complete": set()})
        args = event.get("args", {})
        if "run_epoch" in args:
            lane["epochs"].add(args["run_epoch"])
        if "capture_complete" in args:
            lane["complete"].add(args["capture_complete"])
    return lanes


def _scalar_display_event(event, lanes):
    """Project a Scalar display row; authoritative integer fields stay in raw."""
    if event.get("ph") != "X" or event.get("cat") != "aicore_scalar":
        return event
    compact = {key: event[key] for key in ("ph", "name", "pid", "tid", "ts", "dur")}
    args = event.get("args", {})
    if "hbg_stage" in args:
        compact["cat"] = args["hbg_stage"]
        compact["cname"] = event["cname"]
    calls = args.get("scalar_calls", 1)
    if calls != 1:
        compact["name"] += f" [calls={calls}]"
    # Names carry the function/operation, completion boundary, task and calls.
    # Nesting is given by the unchanged intervals. Integer clock evidence lives
    # in the source capture rather than being copied into every display event.
    omitted = {
        "hbg_stage",
        "kind",
        "start_cycles",
        "end_cycles",
        "loop_iter",
        "tasks_processed",
        "task_id",
        "scalar_calls",
        "scalar_depth",
        "raw_scalar_depth",
        "scalar_schema",
    }
    lane = lanes[event["pid"], event["tid"]]
    if len(lane["epochs"]) == 1:
        omitted.add("run_epoch")
    if len(lane["complete"]) == 1:
        omitted.add("capture_complete")
    retained = {key: value for key, value in args.items() if key not in omitted}
    if retained:
        compact["args"] = retained
    return compact


def _dump_trace_json(output, data):
    """Stream compact events without building a second merged event list."""
    events = data.get("traceEvents") if isinstance(data, dict) else None
    if not isinstance(events, list):
        json.dump(data, output, ensure_ascii=False, separators=(",", ":"))
        return
    lanes = _scalar_display_lanes(events)
    metadata = dict(data.get("metadata", {}))
    if lanes:
        metadata["scalar_detail_display"] = {
            "format": "compact-v1",
            "authoritative_format": "chip_swimlane_records",
            "all_events_retained": True,
            "lanes": [
                {
                    "pid": pid,
                    "tid": tid,
                    "run_epochs": sorted(lane["epochs"]),
                    "capture_complete_values": sorted(lane["complete"]),
                }
                for (pid, tid), lane in lanes.items()
            ],
        }
    output.write('{"traceEvents":[\n')
    for index, event in enumerate(events):
        if index:
            output.write(",\n")
        json.dump(_scalar_display_event(event, lanes), output, ensure_ascii=False, separators=(",", ":"))
    output.write("\n]")
    for key, value in data.items():
        if key in ("traceEvents", "metadata"):
            continue
        output.write(",")
        json.dump(key, output)
        output.write(":")
        json.dump(value, output, ensure_ascii=False, separators=(",", ":"))
    if "metadata" in data or lanes:
        output.write(',"metadata":')
        json.dump(metadata, output, ensure_ascii=False, separators=(",", ":"))
    output.write("}\n")


def _atomic_json(path, data, *, allow_native=False):
    """Write the merged trace completely before replacing its previous file."""
    if path.suffix == ".pftrace" and not allow_native:
        raise ValueError("this capture requires .json or .json.gz output to preserve its metadata")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if path.suffix == ".pftrace":
            from .l2_pftrace import encode_l2_trace  # noqa: PLC0415

            with temporary.open("xb") as raw:
                raw.write(encode_l2_trace(data["traceEvents"], metadata=data.get("metadata")))
                raw.flush()
                os.fsync(raw.fileno())
        elif path.suffix == ".gz":
            with temporary.open("xb") as raw:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                    with io.TextIOWrapper(compressed, encoding="utf-8") as output:
                        _dump_trace_json(output, data)
                raw.flush()
                os.fsync(raw.fileno())
        else:
            with temporary.open("x", encoding="utf-8") as output:
                _dump_trace_json(output, data)
                output.flush()
                os.fsync(output.fileno())
        if path.is_file():
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _stage_text(path, lines):
    """Write a complete replacement beside its destination without publishing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.writelines(lines)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return temporary


def _publish_identity_updates(companion_dirs, updated_sidecars, original_sidecars):
    """Stage all Rank identities, then restore committed ones if a replace fails."""
    staged = {}
    committed = []
    try:
        for rank, directory in companion_dirs.items():
            staged[rank] = _stage_text(directory / "dispatch_identity.json", [updated_sidecars[rank]])
        for rank, directory in companion_dirs.items():
            os.replace(staged[rank], directory / "dispatch_identity.json")
            committed.append(rank)
    except BaseException:
        for rank in reversed(committed):
            _atomic_text(companion_dirs[rank] / "dispatch_identity.json", [original_sidecars[rank]])
        raise
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def _publish_derived_host_logs(
    root, output_path, source_paths, companion_dirs, placements, dispatcher_spans
) -> list[Path]:
    """Publish only the spans selected for this merge, then link them from each Rank."""
    if any(not (directory / "dispatch_identity.json").is_file() for directory in companion_dirs.values()):
        raise ValueError("derived Host logs require a dispatch_identity.json for every Rank")
    by_invocation = {(placement.host.pid, placement.host.inv): [] for placement in placements.values()}
    parent_keys = {_span_key(span) for span in dispatcher_spans}
    parent_records = []
    for source in source_paths:
        with source.open(errors="replace") as log:
            for span, record in parse_span_records(log):
                record += "\n"
                if (span.pid, span.inv) in by_invocation:
                    by_invocation[(span.pid, span.inv)].append(record)
                if _span_key(span) in parent_keys:
                    parent_records.append(record)
    publication_id = uuid.uuid4().hex
    parent_path = root / f"host_trace_{output_path.stem}_{publication_id}.log" if parent_records else None
    rank_paths = {}
    for rank, placement in placements.items():
        key = placement.host.pid, placement.host.inv
        records = by_invocation[key]
        if not records:
            raise ValueError(f"no [STRACE] records for paired Rank {rank} invocation {key}")
        rank_paths[rank] = companion_dirs[rank] / f"host_trace_{key[0]}_{key[1]}_{publication_id}.log"
    original_sidecars = {}
    updated_sidecars = {}
    for rank, directory in companion_dirs.items():
        sidecar_path = directory / "dispatch_identity.json"
        original_sidecars[rank] = sidecar_path.read_text()
        identity = _load_dispatch_identity(directory)
        if not isinstance(identity, dict):
            raise ValueError(f"invalid dispatch identity: {sidecar_path}")
        identity["host_trace"] = os.path.relpath(rank_paths[rank], directory)
        identity["host_trace_publication_id"] = publication_id
        if parent_path:
            identity["parent_host_trace"] = os.path.relpath(parent_path, directory)
        else:
            identity.pop("parent_host_trace", None)
        updated_sidecars[rank] = json.dumps(identity, indent=2) + "\n"
    for rank, path in rank_paths.items():
        placement = placements[rank]
        _atomic_text(path, by_invocation[(placement.host.pid, placement.host.inv)])
    if parent_path:
        _atomic_text(parent_path, parent_records)
    _publish_identity_updates(companion_dirs, updated_sidecars, original_sidecars)
    return sorted([*rank_paths.values(), *([parent_path] if parent_path else [])])


def _parse_rank_pid_pins(values):
    """Read ``--rank-pid RANK=PID`` / ``RANK=PID:INV`` into what containment takes.

    The invocation form exists because a process runs many invocations and the
    bare pid only identifies one of them when the run had exactly one.
    """
    pins = {}
    for item in values or []:
        rank, separator, target = item.partition("=")
        pid, _, inv = target.partition(":")
        if not separator or not rank.strip().isdigit() or not pid.strip().isdigit():
            raise ValueError(f"--rank-pid must be RANK=PID or RANK=PID:INV (for example, 0=4242), not {item!r}")
        if inv and not inv.strip().isdigit():
            raise ValueError(f"--rank-pid invocation must be a number, as RANK=PID:INV, not {item!r}")
        pins[int(rank)] = (int(pid), int(inv)) if inv else int(pid)
    return pins


def _place_rank_captures(host_log_paths, raw_inputs, identities, host_pids, pins):
    """Bound where each Rank's device records sit on the Host timeline.

    Returns the spans as well: the same Host log that supplies the outer window
    also holds that process's own call tree, which the merged trace draws beside
    the Rank it belongs to.
    """
    spans = []
    for path in host_log_paths:
        with path.open(errors="replace") as log:
            spans.extend(parse_spans(log))
    windows = containment.host_windows(spans)
    if not windows:
        raise ValueError(
            f"the Host logs hold no {containment.RUNNER_SPAN} / {containment.DEVICE_WALL_SPAN} pair; "
            "nothing brackets the device work"
        )
    captures = {rank: containment.capture_windows(raw) for rank, raw in raw_inputs.items()}
    pins = dict(pins)
    for rank, raw in raw_inputs.items():
        if rank in pins or host_pids.get(rank) is None or not _is_host_orchestrated_capture(raw):
            continue
        # Host orchestration records fall within their own chip.run invocation.
        # They disambiguate synchronous launches, whose dispatch IDs are zero.
        try:
            matches = _matching_capture_host_windows(raw, spans, {"host_pid": host_pids[rank]})
        except ValueError:
            # Logs without a chip.run root cannot use the Host-record bounds.
            continue
        identity = identities.get(rank)
        matches = [window for window in matches if identity is None or window.identity in (None, identity)]
        if len(matches) == 1:
            pins[rank] = (matches[0].pid, matches[0].inv)
    pairs, pairing = containment.pair_captures(
        windows, captures, forced=pins, identities=identities, host_pids=host_pids
    )
    placements = {rank: containment.place(pairs[rank], captures[rank]) for rank in captures}
    return placements, pairing, spans


def _host_block_lane(rank, lane_index, label):
    """Metadata for one lane of a Rank's Host block.

    Perfetto orders process groups by pid, so the Host block has to keep every
    one of its pids below the first Chip view. Each Rank owns a fixed run of
    them, which keeps its three lanes adjacent.
    """
    pid = _HOST_BLOCK_PID_BASE + rank * _HOST_LANES_PER_RANK + lane_index
    # rank0's Chip views start at one stride, so the whole Host block has to fit
    # below it: past that the two blocks interleave and lanes silently merge.
    if pid >= _RANK_PID_STRIDE:
        raise ValueError(
            f"rank{rank} needs Host-block pid {pid}, which does not fit below the per-Rank stride "
            f"{_RANK_PID_STRIDE}; the merge supports at most "
            f"{(_RANK_PID_STRIDE - _HOST_BLOCK_PID_BASE) // _HOST_LANES_PER_RANK} Ranks"
        )
    return pid, [
        {"args": {"name": f"rank{rank} / {label}"}, "cat": "__metadata", "name": "process_name", "ph": "M", "pid": pid},
        {"args": {"sort_index": pid}, "cat": "__metadata", "name": "process_sort_index", "ph": "M", "pid": pid},
    ]


def _span_dispatch_fields(span):
    fields = {}
    for item in span.attrs.split():
        name, separator, value = item.partition("=")
        if separator and name in ("run_id", "task_slot") and value.isdecimal():
            fields[name] = int(value)
    return fields


def _dispatcher_spans(spans, chip_pids, window_ns, dispatch_key=None):
    """The dispatching processes' spans that belong to the merged dispatch.

    Their logs cover the whole run while the merge covers one dispatch. A
    parent identity selects its latest preceding submit and that submission's
    spans by run and task slot, including dispatch calls that finished before a
    ChipWorker began. Old captures without that identity use the Rank window.

    In the fallback, a span with an invocation is kept or dropped with its
    whole invocation. With a parent identity, task-slot spans are selected
    exactly and run-scoped spans of that invocation accompany them. The
    identity names the immediate L3 parent; it cannot identify an L4 task.

    ``inv=0`` says the span belongs to a thread rather than to one run —
    `node.scheduler_loop` is emitted that way (`Scheduler::…`, run id 0), so
    its "invocation" is every loop the process ever ran and cannot be the unit.
    Those are taken span by span, against the story the first pass selected: a
    loop is drawn when it overlaps what the dispatch did, which is wider than
    the Ranks' own windows at both ends.
    """
    window_lo, window_hi = window_ns
    # By family, not only by pid: a chip child that no placement paired with is
    # still a chip child, and labelling it a dispatcher would be a lie.
    host_spans = [
        span for span in spans if span.pid not in chip_pids and not span.is_device and span_family(span.name) != "chip"
    ]

    def overlaps(span, lo, hi):
        return span.ts < hi and span.ts + span.dur > lo

    selected = []
    if dispatch_key is not None:
        run_id, task_slot = dispatch_key
        matched = [
            span
            for span in host_spans
            if span.name.startswith("node.")
            and _span_dispatch_fields(span).get("run_id") == run_id
            and _span_dispatch_fields(span).get("task_slot") == task_slot
        ]
        if len({span.pid for span in matched if span.name in ("node.submit", "node.dispatch")}) > 1:
            return []
        if matched:
            anchors = [span for span in matched if span.name == "node.submit" and span.ts <= window_lo]
            if not anchors:
                anchors = [span for span in matched if span.name == "node.dispatch" and span.ts <= window_lo]
            if anchors:
                anchor = max(anchors, key=lambda span: span.ts)
                next_anchor = min(
                    (
                        span.ts
                        for span in matched
                        if span.pid == anchor.pid and span.name == anchor.name and span.ts > anchor.ts
                    ),
                    default=float("inf"),
                )
                selected = [
                    span
                    for span in host_spans
                    if span.pid == anchor.pid
                    and span.inv == anchor.inv
                    and anchor.ts <= span.ts < next_anchor
                    and _span_dispatch_fields(span).get("run_id") == run_id
                    and _span_dispatch_fields(span).get("task_slot") in (None, task_slot)
                ]
                selected += [
                    span
                    for span in host_spans
                    if span.pid == anchor.pid
                    and span.inv == anchor.inv
                    and span.name == "node.graph_build"
                    and span.ts < anchor.ts <= span.ts + span.dur
                    and _span_dispatch_fields(span).get("run_id") == run_id
                ]
    if dispatch_key is None:
        concurrent = {(span.pid, span.inv) for span in host_spans if span.inv and overlaps(span, window_lo, window_hi)}
        selected = [span for span in host_spans if span.inv and (span.pid, span.inv) in concurrent]
    elif not selected:
        return []

    selected_ids = {id(span) for span in selected}
    selected = [span for span in host_spans if id(span) in selected_ids]
    story_lo = min([window_lo] + [span.ts for span in selected])
    story_hi = max([window_hi] + [span.ts + span.dur for span in selected])
    selected_pids = {span.pid for span in selected}
    selected += [
        span
        for span in host_spans
        if not span.inv
        and id(span) not in selected_ids
        and (dispatch_key is None or span.pid in selected_pids)
        and overlaps(span, story_lo, story_hi)
    ]
    return selected


def _dispatcher_block_events(spans, global_origin_ns):
    """The processes that dispatched to these Ranks, drawn above them.

    The live Host session supplies the L3 scheduler's `node.*` spans. Derived
    logs retain the selected records for offline conversion. They are Host
    CLOCK_MONOTONIC and same-host cross-process comparable, so they go straight
    onto the axis: no containment, no slack. Containment is only needed for the device
    clock, which is why nothing in this block carries a bound.
    """
    processes = host_process_lanes(spans)
    if len(processes) > _DISPATCHER_PID_LIMIT:
        raise ValueError(
            f"{len(processes)} dispatching processes is more than the {_DISPATCHER_PID_LIMIT} the Host block "
            "reserves pids for"
        )

    events = []
    for index, (pid, process) in enumerate(sorted(processes.items())):
        block_pid = _DISPATCHER_PID_BASE + index
        events += [
            {
                "args": {"name": process["label"]},
                "cat": "__metadata",
                "name": "process_name",
                "ph": "M",
                "pid": block_pid,
            },
            {
                "args": {"sort_index": block_pid},
                "cat": "__metadata",
                "name": "process_sort_index",
                "ph": "M",
                "pid": block_pid,
            },
        ]
        events += [
            {
                "args": {"name": name},
                "cat": "__metadata",
                "name": "thread_name",
                "ph": "M",
                "pid": block_pid,
                "tid": tid,
            }
            for tid, name in process["lanes"].items()
        ]
        for span, attrs, tid in process["spans"]:
            events.append(
                {
                    "name": span.name,
                    "cat": "host",
                    "ph": "X",
                    "pid": block_pid,
                    "tid": tid,
                    "ts": (span.ts - global_origin_ns) / 1000.0,
                    "dur": span.dur / 1000.0,
                    "args": {"inv": span.inv, "os_pid": span.pid, "os_tid": span.tid, "depth": span.depth, **attrs},
                }
            )
    return events


def _host_call_tree_events(rank, placement, spans, global_origin_ns):
    """The Rank's own Host call tree — `chip.run` and everything under it.

    Drawn on the Host axis directly, since that is the clock it was recorded
    on: this lane carries no placement error at all, unlike the two below it.
    They nest by timestamp on one track because they are one thread's call
    tree, which is what `depth` already says.
    """
    pid, events = _host_block_lane(rank, 0, "Host")
    events.append(
        {
            "args": {"name": f"pid {placement.host.pid}"},
            "cat": "__metadata",
            "name": "thread_name",
            "ph": "M",
            "pid": pid,
            "tid": 0,
        }
    )
    for span in sorted(spans, key=lambda item: (item.ts, -item.dur)):
        events.append(
            {
                "name": span.name,
                "cat": "host",
                "ph": "X",
                "pid": pid,
                "tid": 0,
                "ts": (span.ts - global_origin_ns) / 1000.0,
                "dur": span.dur / 1000.0,
                "args": {"rank": rank, "inv": span.inv, "os_pid": span.pid, "depth": span.depth},
            }
        )
    return events


def _host_device_phase_events(rank, placement, spans, global_origin_ns):
    """The `clk=dev` spans the Host log carries, placed by containment.

    These cover the head of the run that the capture does not record at all —
    preamble, SO load and graph build produce no swimlane record — so they are
    drawn beside the capture rather than instead of it. One lane per phase
    name: the phases are reduced across AICPU threads, so two of them can
    overlap without either containing the other, which one track cannot show.
    """
    pid, events = _host_block_lane(rank, 1, "Device phases (placed)")
    slack_ns = int(round(placement.slack_ns))
    lane_of = {}
    for span in sorted(spans, key=lambda item: (item.ts, -item.dur)):
        if span.name not in lane_of:
            lane_of[span.name] = len(lane_of)
            events.append(
                {
                    "args": {"name": span.name.rpartition(".")[2]},
                    "cat": "__metadata",
                    "name": "thread_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": lane_of[span.name],
                }
            )
        events.append(
            {
                "name": span.name,
                "cat": "host.device",
                "ph": "X",
                "pid": pid,
                "tid": lane_of[span.name],
                "ts": (placement.phase_ns_to_host_ns(span.ts) - global_origin_ns) / 1000.0,
                "dur": span.dur / 1000.0,
                "args": {"rank": rank, "device_ts_ns": span.ts, "slack_ns": slack_ns},
            }
        )
    return events


def _placement_bound_events(rank, placement, global_origin_ns):
    """Draw each Rank's error bound as slices, not only as metadata.

    The lane says two things a reader needs before comparing Ranks: the outer
    window the device work provably sits in, and the interval its start can
    fall in for the selected phase join. The lane shows placement slack;
    phase-join freedom is reported separately in the join metadata.
    """
    pid, events = _host_block_lane(rank, 2, "Placement Bound")
    outer_start_us = (placement.host.start_ns - global_origin_ns) / 1000.0
    args = placement.metadata()
    events += [
        {"args": {"name": "outer window"}, "cat": "__metadata", "name": "thread_name", "ph": "M", "pid": pid, "tid": 0},
        {
            "args": {"name": "placement slack"},
            "cat": "__metadata",
            "name": "thread_name",
            "ph": "M",
            "pid": pid,
            "tid": 1,
        },
        {
            "name": f"{containment.RUNNER_SPAN} (rank{rank})",
            "cat": "containment",
            "ph": "X",
            "pid": pid,
            "tid": 0,
            "ts": outer_start_us,
            "dur": placement.host.duration_ns / 1000.0,
            "args": args,
        },
        {
            "name": f"slack {placement.slack_ns / 1000.0:.1f} us",
            "cat": "containment",
            "ph": "X",
            "pid": pid,
            "tid": 1,
            "ts": outer_start_us,
            "dur": placement.slack_ns / 1000.0,
            "args": args,
        },
    ]
    return events


def _load_rank_local_artifacts(records_path, companion_dir):
    """One Rank's sidecar, name map and dependency files.

    ``companion_dir`` is where this capture's companions were verified to live.
    A retained artifact's own directory holds records files only, so resolving
    these from the file's parent would silently drop the sidecar, the
    dependency edges and the name map.
    """
    name_map_path = _find_sibling_name_map(records_path, companion_dir)
    if name_map_path is None:
        func_names, orchestrator_name = {}, None
    else:
        func_names, orchestrator_name = load_func_names_json(name_map_path)

    deps_path = Path(companion_dir) / "deps.json"
    sources_by_consumer = {}
    return {
        "dispatch_identity": _load_dispatch_identity(companion_dir),
        "func_names": func_names,
        "orchestrator_name": orchestrator_name,
        "deps_path": deps_path,
        "deps_edges": load_deps_json(deps_path, sources_by_consumer=sources_by_consumer),
        "sources_by_consumer": sources_by_consumer,
        "deps_kernel_map": load_deps_kernel_map(deps_path),
        "deps_block_map": load_deps_block_map(deps_path),
    }


def _namespace_rank_trace(trace, rank, slack_ns):
    # One stride above the Host block, so `rank0 / Worker View` still sorts
    # below every Rank's placement window.
    pid_base = (rank + 1) * _RANK_PID_STRIDE
    for event in trace.get("traceEvents", []):
        if "pid" in event:
            # Every single-Rank view pid must fit inside one stride, or two Ranks
            # land on the same namespaced pid and their lanes silently merge.
            base_pid = int(event["pid"])
            if not 0 <= base_pid < _RANK_PID_STRIDE:
                raise ValueError(f"single-Rank view pid {base_pid} does not fit the per-Rank stride {_RANK_PID_STRIDE}")
            event["pid"] = pid_base + base_pid
        if event.get("ph") == "M" and event.get("name") == "process_name":
            name = event.get("args", {}).get("name")
            if name:
                event["args"]["name"] = f"rank{rank} / {name}"
        elif event.get("ph") == "M" and event.get("name") == "process_sort_index":
            # Mirrors the pid, which is what actually orders the groups.
            sort_index = int(event.get("args", {}).get("sort_index", 0))
            event["args"]["sort_index"] = pid_base + sort_index
        for id_field in ("id", "bind_id"):
            if id_field in event:
                event[id_field] = f"r{rank}:{event[id_field]}"
        # Perfetto treats every counter arg as a separate numeric series. Rank
        # identity is already encoded in the PID, so adding it to ``ph: C``
        # would create a bogus constant counter alongside the real values.
        if event.get("ph") not in ("M", "C"):
            args = event.setdefault("args", {})
            args["rank"] = rank
            # The bound belongs on the slice a reader clicks, not only in the
            # document's metadata: it is what separates a real displacement
            # between two Ranks from the width of their placement. The full
            # record stays in `metadata.ranks[]`, which this keys into by rank.
            args["slack_ns"] = slack_ns
    return trace


def _generate_l3_trace(args, root):  # noqa: PLR0912
    if args.func_names or args.kernel_config or args.deps_json:
        raise ValueError("directory input auto-loads per-Rank name/dependency files; global overrides are not allowed")

    rank_inputs, pairing_metadata = _discover_l3_rank_inputs(root, args.dispatch, args.dispatch_id)
    raw_inputs = {}
    companion_dirs = {}
    rank_identities = {}
    rank_host_pids = {}
    clock_domains = set()
    for rank, records_path in rank_inputs:
        with records_path.open() as f:
            raw_inputs[rank] = json.load(f)
        if (raw_inputs[rank].get("metadata") or {}).get("platform") == "wsesim":
            raise ValueError("WSE captures have per-host clocks; convert each Rank records file independently")
        if _is_recorded_window(raw_inputs[rank]):
            raise ValueError("recorded windows cannot be merged into a single-invocation Host timeline")
        # Resolved once per Rank and reused for every companion read below. For
        # a fixed-name capture this is the file's own directory; for a retained
        # artifact it is the capture directory one level up, and only after
        # that directory's sidecar is confirmed to name this very artifact.
        companion_dirs[rank] = _companion_directory(records_path)
        # The sidecar names both halves of the pairing: `host_pid` is the
        # ChipWorker child that served this capture, and the dispatch key is
        # which of that child's invocations it was. The Host log's root
        # `chip.run` span names the second, and its filename the first, so the
        # two artifacts pair exactly instead of by how well their device
        # windows happen to fit.
        sidecar = _load_dispatch_identity(companion_dirs[rank])
        identity = containment.capture_identity(sidecar)
        if identity is not None:
            rank_identities[rank] = identity
        host_pid = (sidecar or {}).get("host_pid")
        if host_pid is not None:
            rank_host_pids[rank] = int(host_pid)
        clock_domain = _rank_clock_domain(rank, records_path, raw_inputs[rank])
        if clock_domain is not None:
            clock_domains.add(clock_domain)
    if len(clock_domains) > 1:
        raise ValueError(
            f"Rank inputs come from different Host clocks ({sorted(clock_domains)}), so their windows are not "
            "comparable. Placing them on one axis needs the window of the level that dispatched to both — the "
            "cross-host splice is not implemented."
        )

    host_logs, host_log_kind = _discover_host_logs(root, args.host_log, list(companion_dirs.values()))
    placements, host_pairing, host_spans = _place_rank_captures(
        host_logs, raw_inputs, rank_identities, rank_host_pids, _parse_rank_pid_pins(args.rank_pid)
    )
    # The Host log holds several processes; each Rank draws only the spans of
    # the invocation its capture was paired with.
    spans_by_invocation = defaultdict(list)
    for span in host_spans:
        spans_by_invocation[(span.pid, span.inv)].append(span)

    # What the Ranks occupy on the Host axis. It bounds the origin below and
    # selects which of the dispatching processes' spans belong to this merge.
    rank_spans = [
        span
        for placement in placements.values()
        for span in spans_by_invocation[(placement.host.pid, placement.host.inv)]
        if not span.is_device
    ]
    # The axis starts at the earliest thing drawn on it. That is not always a
    # placement: a Rank's `chip.run` opens before the `runner_run` window
    # inside it, and the scheduler's `node.dispatch` opens before that again,
    # so an origin taken from the windows alone would put both at a negative
    # timestamp.
    window_lo = min([int(placement.place_lo_ns) for placement in placements.values()] + [s.ts for s in rank_spans])
    window_hi = max(
        [int(placement.host.end_ns) for placement in placements.values()] + [s.ts + s.dur for s in rank_spans]
    )
    chip_pids = {placement.host.pid for placement in placements.values()}
    parent_identity = pairing_metadata.get("dispatch_identity")
    dispatch_key = None
    if isinstance(parent_identity, dict):
        run_id = parent_identity.get("run_id")
        task_slot = parent_identity.get("task_slot")
        if isinstance(run_id, int) and isinstance(task_slot, int):
            dispatch_key = (run_id, task_slot)
    dispatcher_spans = _dispatcher_spans(host_spans, chip_pids, (window_lo, window_hi), dispatch_key)
    parent_dispatch_status = "unknown"
    if pairing_metadata.get("dispatch_pairing") == "parent_dispatch_identity":
        parent_found = dispatch_key is not None and any(
            span.name in ("node.submit", "node.dispatch")
            and (_span_dispatch_fields(span).get("run_id"), _span_dispatch_fields(span).get("task_slot"))
            == dispatch_key
            for span in dispatcher_spans
        )
        parent_dispatch_status = "present" if parent_found else "missing"
    global_origin_ns = min([window_lo] + [span.ts for span in dispatcher_spans])
    all_events = _dispatcher_block_events(dispatcher_spans, global_origin_ns)
    rank_metadata = []
    from .hbg.graph_colors import instance_palette  # noqa: PLC0415

    rank_graphs = {rank: raw.get("graph_instances", ()) for rank, raw in raw_inputs.items()}
    graph_definitions = {row["definition"] for rows in rank_graphs.values() for row in rows}
    palette = instance_palette(rank_graphs) if args.graph_color_by == "instance" else None
    # Every Rank of one L3 run is the same runtime, so the merged trace names it for
    # downstream tools. A set rather than a scalar so a mixed input is refused below
    # instead of silently taking whichever Rank came last.
    rank_runtimes = set()
    for rank, records_path in rank_inputs:
        placement = placements[rank]
        raw = raw_inputs[rank]
        if _is_host_orchestrated_capture(raw):
            record = _clock_alignment_record(placement, host_spans)
            try:
                _write_clock_alignment_record(records_path, raw, record)
            except (OSError, ValueError) as error:
                print(f"Warning: could not save clock alignment: {error}", file=sys.stderr)
        data = _decode_perf_data(
            raw, timeline_origin_ns=global_origin_ns, placement=placement, source=str(records_path)
        )
        artifacts = _load_rank_local_artifacts(records_path, companion_dirs[rank])
        dispatch_identity = artifacts["dispatch_identity"]
        trace = generate_chrome_trace_json(
            data["tasks"],
            None,
            artifacts["func_names"],
            args.verbose,
            orchestrator_name=artifacts["orchestrator_name"],
            scheduler_phases=data.get("scheduler_records"),
            scalar_profiles=data.get("scalar_profiles"),
            scheduler_streams=data.get("scheduler_streams"),
            scheduler_task_producer=data.get("scheduler_task_producer"),
            chip_swimlane_level=data["chip_swimlane_level"],
            orchestrator_phases=data.get("aicpu_orchestrator_phases"),
            orchestrator_source=data.get("orchestrator_source"),
            runtime_name=data.get("runtime"),
            scheduler_model=data.get("scheduler_model"),
            timeline_metadata=data.get("timeline_metadata"),
            core_to_thread=data.get("core_to_thread"),
            host_device_uploads=data.get("host_device_uploads"),
            aicpu_lifecycle_records=data.get("aicpu_lifecycle_records"),
            calendar_task_events=data.get("calendar_task_events"),
            graph_instances=data.get("graph_instances"),
            graph_definitions=graph_definitions,
            graph_rank=rank,
            graph_palette=palette,
            graph_color_by=args.graph_color_by,
            deps_edges=artifacts["deps_edges"],
            sources_by_consumer=artifacts["sources_by_consumer"],
            deps_kernel_map=artifacts["deps_kernel_map"],
            deps_block_map=artifacts["deps_block_map"],
            emit_overhead=args.overhead,
        )
        _namespace_rank_trace(trace, rank, int(round(placement.slack_ns)))
        all_events.extend(trace["traceEvents"])
        invocation = spans_by_invocation[(placement.host.pid, placement.host.inv)]
        all_events.extend(
            _host_call_tree_events(
                rank, placement, [span for span in invocation if not span.is_device], global_origin_ns
            )
        )
        all_events.extend(
            _host_device_phase_events(
                rank, placement, [span for span in invocation if span.is_device], global_origin_ns
            )
        )
        all_events.extend(_placement_bound_events(rank, placement, global_origin_ns))

        timeline = data["timeline_metadata"]
        rank_runtimes.add(data.get("runtime"))
        rank_metadata.append(
            {
                "rank": rank,
                "input": os.path.relpath(records_path, _resolve_output_path(args, Path(root)).parent),
                "trace_status": timeline["trace_status"],
                "source_timeline_origin_ns": timeline["source_timeline_origin_ns"],
                "placement": placement.metadata(),
                "host_pairing": host_pairing[rank],
                "host_capture": timeline.get("host_capture"),
                **({"scheduler_model": data["scheduler_model"]} if data.get("scheduler_model") else {}),
                "dispatch_identity": dispatch_identity,
            }
        )

    # One merged trace carries one TaskId layout, so Ranks naming different runtimes
    # have no single answer. Refused rather than left unnamed: an unnamed trace would
    # push the same guess onto every downstream label instead of stopping here.
    if len(rank_runtimes) > 1:
        raise ValueError(
            "Ranks of this run name different runtimes "
            f"({', '.join(sorted(str(name) for name in rank_runtimes))}); one merged trace "
            "carries one TaskId layout, so these captures cannot be spliced together."
        )

    output_path = _resolve_output_path(args, Path(root))
    original_sidecars = None
    if args.publish_derived_host_logs and args.host_log:
        original_sidecars = {
            rank: (directory / "dispatch_identity.json").read_text() for rank, directory in companion_dirs.items()
        }
        host_logs = _publish_derived_host_logs(
            Path(root), output_path, host_logs, companion_dirs, placements, dispatcher_spans
        )
        host_log_kind = "derived"
    try:
        if original_sidecars is not None:
            for item in rank_metadata:
                item["dispatch_identity"] = _load_dispatch_identity(companion_dirs[item["rank"]])
        metadata = {
            "layout": "containment_spliced_multi_rank",
            "runtime": resolve_runtime(next(iter(rank_runtimes)) if rank_runtimes else None),
            "dispatch": args.dispatch,
            "dispatch_id": args.dispatch_id,
            "host_clock_domain_id": next(iter(clock_domains)) if clock_domains else None,
            "host_logs": [
                os.path.relpath(path, output_path.parent) if host_log_kind == "derived" else str(path)
                for path in host_logs
            ],
            "global_origin_ns": global_origin_ns,
            # The processes that dispatched to these Ranks, drawn on the Host clock
            # directly — no containment, so no slack applies to their lanes.
            "dispatcher_pids": sorted({span.pid for span in dispatcher_spans}),
            "parent_dispatch_status": parent_dispatch_status,
            "rank_count": len(rank_metadata),
            **pairing_metadata,
            "trace_status": "partial"
            if any(rank["trace_status"] != "complete" for rank in rank_metadata)
            else "complete",
            "ranks": rank_metadata,
            # Worst case for an interval read between two Ranks: each end carries
            # its own Rank's slack, so the two largest bound any pair. null means
            # fewer than two Ranks were placed, never that the comparison is exact.
            "cross_rank_uncertainty_ns": containment.cross_uncertainty_ns(placements.values()),
        }
        _atomic_json(output_path, {"traceEvents": all_events, "metadata": metadata}, allow_native=True)
    except BaseException:
        if original_sidecars is not None:
            _publish_identity_updates(companion_dirs, original_sidecars, original_sidecars)
        raise
    return output_path, rank_metadata


def _require_separate_output(input_path, output_path):
    if output_path.exists() and output_path.samefile(input_path):
        raise ValueError("recorded trace output must not replace its raw input")


def _convert_recorded_window(data, input_path, output_path):
    """Publish separate traces while leaving the original observations untouched."""
    if output_path.suffix == ".pftrace":
        raise ValueError("recorded windows require .json or .json.gz output to preserve clock and companion metadata")
    timeline = dict(data["timeline_metadata"])
    if data.get("scheduler_model") is not None:
        timeline["scheduler_model"] = data["scheduler_model"]
    source_name = data.get("host_preparation_source")
    if isinstance(source_name, str) and source_name and Path(source_name).name == source_name:
        source = input_path.with_name(source_name)
        if source.exists():
            _require_separate_output(source, output_path)
        timeline["host_preparation_source"] = os.path.relpath(source, output_path.parent)
    companion = output_path.with_name(f"{output_path.stem}.host-preparation.{uuid.uuid4().hex}.json")
    destinations = [output_path, companion] if data["host_preparation"] else [output_path]
    for destination in destinations:
        _require_separate_output(input_path, destination)
    if data["host_preparation"]:
        timeline["host_preparation_file"] = companion.name
        host_timeline = {**timeline, "clock_domain": "host_monotonic_ns", "preparation_only": True}
        _recorded_trace(data["host_preparation"], companion, data["runtime"], host_timeline)
    try:
        _recorded_trace(data["tasks"], output_path, data["runtime"], timeline)
    except BaseException:
        if data["host_preparation"]:
            companion.unlink(missing_ok=True)
        raise
    end = (timeline.get("collection") or {}).get("execution_end")
    label = f"Device execution {end['sequence']}" if isinstance(end, dict) and "sequence" in end else "Model window"
    print(f"{label} observations written to {output_path}")
    return 0


def _reject_wse_options(args):
    if args.wse_level is not None or args.wse_memory is not None:
        raise ValueError("WSE detail options require a single WSE capture file")


def _convert_wse(args, input_path, raw):
    from simpler_setup.tools.wse.swimlane import convert_recorded_swimlane, load_task_names  # noqa: PLC0415

    output = _resolve_output_path(args, input_path)
    _require_separate_output(input_path, output)
    name_map_path = _resolve_name_map_path(args, input_path)
    task_names = load_task_names(name_map_path) if name_map_path is not None else None
    trace = convert_recorded_swimlane(
        raw, input_path.parent, output, max_level=args.wse_level, memory=args.wse_memory, task_names=task_names
    )
    _atomic_json(output, trace)
    print(f"  Output: {output}")
    return 0


def main():
    args = _build_parser().parse_args()

    input_path = _resolve_input_path(args)
    if input_path is None:
        return 1

    try:
        if input_path.is_dir():
            _reject_wse_options(args)
            output_path, rank_metadata = _generate_l3_trace(args, input_path)
            print("\n✓ Multi-Rank conversion complete")
            print(f"  Input:  {input_path}")
            print(f"  Ranks:  {', '.join('rank' + str(item['rank']) for item in rank_metadata)}")
            # The bound belongs next to the output, not only inside it: a
            # reader who compares two Ranks needs to know it before they look.
            slacks = [item["placement"]["slack_ns"] for item in rank_metadata]
            width = (
                f"{min(slacks) / 1000.0:.1f}"
                if min(slacks) == max(slacks)
                else (f"{min(slacks) / 1000.0:.1f}–{max(slacks) / 1000.0:.1f}")
            )
            bound = f"  Bound:  each Rank placed within {width} us of its {containment.RUNNER_SPAN} window"
            # Same rule the document publishes as `cross_rank_uncertainty_ns`,
            # so a one-Rank merge cannot print a threshold the document calls
            # unknown — one capture's own slack bounds nothing across Ranks.
            cross_ns = containment.sum_two_widest_slacks(slacks)
            if cross_ns is not None:
                bound += f"; a cross-Rank gap under {cross_ns / 1000.0:.1f} us is undecided"
            print(bound)
            print(f"  Output: {output_path}")
            print(f"\nTo visualize: Open https://ui.perfetto.dev/ and drag in {output_path}")
            return 0
        if args.dispatch or args.dispatch_id:
            raise ValueError("--dispatch and --dispatch-id are only valid when input is a dfx_outputs directory")
        if args.verbose:
            print(f"Reading performance data from: {input_path}")
        raw, placement = _prepare_capture_clock_alignment(input_path, args.host_log)
        if (raw.get("metadata") or {}).get("platform") == "wsesim":
            return _convert_wse(args, input_path, raw)
        _reject_wse_options(args)
        data = _decode_perf_data(raw, placement=placement, source=str(input_path))
        if (data.get("timeline_metadata") or {}).get("recorded_window"):
            if args.overhead or args.deps_json:
                raise ValueError("recorded windows cannot derive dependency flows or invocation overhead")
            return _convert_recorded_window(data, input_path, _resolve_output_path(args, input_path))
        _print_verbose_data_info(data, args.verbose)

        func_names, orchestrator_name = _load_func_names(args, input_path)

        output_path = _resolve_output_path(args, input_path)

        deps_path = Path(args.deps_json) if args.deps_json else Path(input_path).parent / "deps.json"
        sources_by_consumer = {}
        deps_edges = load_deps_json(deps_path, sources_by_consumer=sources_by_consumer)
        # Load the per-task kernel_ids map separately so the trace generator
        # can resolve func_id=-1 records (TASK_TIMING / level=1) back to
        # the real kernel name. Optional — pre-schema deps.json without
        # kernel_ids and SCHEDULE_TIMING+ runs both leave this at None.
        deps_kernel_map = load_deps_kernel_map(deps_path)
        deps_block_map = load_deps_block_map(deps_path)
        if deps_edges is not None:
            if args.verbose:
                print(f"  Using deps.json edges ({sum(len(v) for v in deps_edges.values())} total) from {deps_path}")
                if deps_kernel_map is not None:
                    print(f"  Using deps.json kernel_ids for {len(deps_kernel_map)} tasks (level=1 name recovery)")
        else:
            print(
                f"Warning: no usable deps.json at {deps_path}; Perfetto trace will have no dependency arrows. "
                f"Run a dep_gen capture (--enable-dep-gen) and pass --deps-json <path> to add them.",
                file=sys.stderr,
            )

        generate_chrome_trace_json(
            data["tasks"],
            str(output_path),
            func_names,
            args.verbose,
            orchestrator_name=orchestrator_name,
            scheduler_phases=data.get("scheduler_records"),
            scalar_profiles=data.get("scalar_profiles"),
            scheduler_streams=data.get("scheduler_streams"),
            scheduler_task_producer=data.get("scheduler_task_producer"),
            chip_swimlane_level=data["chip_swimlane_level"],
            orchestrator_phases=data.get("aicpu_orchestrator_phases"),
            orchestrator_source=data.get("orchestrator_source"),
            runtime_name=data.get("runtime"),
            scheduler_model=data.get("scheduler_model"),
            timeline_metadata=data.get("timeline_metadata"),
            core_to_thread=data.get("core_to_thread"),
            host_device_uploads=data.get("host_device_uploads"),
            host_context=_optional_host_context(input_path, data["runtime"]),
            aicpu_lifecycle_records=data.get("aicpu_lifecycle_records"),
            calendar_task_events=data.get("calendar_task_events"),
            graph_instances=data.get("graph_instances"),
            graph_rank=_capture_graph_rank(raw, input_path),
            graph_color_by=args.graph_color_by,
            deps_edges=deps_edges,
            sources_by_consumer=sources_by_consumer,
            deps_kernel_map=deps_kernel_map,
            deps_block_map=deps_block_map,
            emit_overhead=args.overhead,
        )
        if args.overhead and deps_edges is None:
            print(
                "Warning: --overhead needs deps.json for task readiness; no deps found, "
                "Overhead Analysis track skipped.",
                file=sys.stderr,
            )

        print("\n✓ Conversion complete")
        print(f"  Input:  {input_path}")
        print(f"  Output: {output_path}")
        print(f"\nTo visualize: Open https://ui.perfetto.dev/ and drag in {output_path}")

        print_task_statistics(data["tasks"], func_names, chip_swimlane_level=data["chip_swimlane_level"])

        # Scheduler-overhead deep-dive is a SEPARATE manual tool now: it needs
        # the task DAG (deps.json) captured in its own --enable-dep-gen run
        # (co-running dep_gen with swimlane perturbs the timing), so it can't be
        # produced accurately inline here. Run it explicitly:
        #   python -m simpler_setup.tools.sched_overhead_analysis \
        #       --chip-swimlane-records-json <this> --deps-json <deps from dep_gen run>
        print(
            "\nScheduler-overhead deep-dive: run sched_overhead_analysis manually with a "
            "separately-captured deps.json (--enable-dep-gen)."
        )

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
