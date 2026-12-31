# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Convert a Simpler L2 Chrome trace to native Perfetto TrackEvents."""

import argparse
import json
import re
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from simpler_setup.tools import swimlane_layout


def _collect_counter(counters, event, ts, window):
    track = (event["pid"], event.get("tid"), event.get("id"))
    for series, value in event["args"].items():
        key = (event.get("cat", ""), event["name"], series)
        sample_ns = ts
        if window is not None and key == ("frequency", "AI Core", "MHz"):
            start_ns, end_ns = window
            if not start_ns / 1000 <= event["ts"] < end_ns / 1000:
                continue
            # The nearest nanosecond can be the first tick outside the device block.
            sample_ns = min(ts, end_ns - 1)
        counters[track + key].append((sample_ns, value))


def _collect_tracks(events, worker_windows):
    processes, labels, ranks = {}, {}, {}
    streams, counters = defaultdict(list), defaultdict(list)
    bars = defaultdict(list)
    by_id = {}
    for event in events:
        pid, phase = event["pid"], event["ph"]
        key = (pid, event.get("tid"), None)
        if phase == "M":
            name, args = event["name"], event["args"]
            if name == "process_name":
                processes[pid] = args["name"]
            elif name == "thread_name":
                labels[key] = args["name"]
            elif name == "thread_sort_index":
                ranks[key] = args["sort_index"]
            continue
        ts = round(event["ts"] * 1000)
        if phase in ("n", "b", "e") and "id2" in event:
            key = (pid, None, event["id2"]["local"])
            if phase == "n":
                labels[key] = event["name"]
            streams[key].append((ts, phase, event))
        elif phase == "X":
            streams[key].append((ts, "b", event))
            streams[key].append((ts + round(event["dur"] * 1000), "e", event))
            bars[key].append(event)
            if "id" in event:
                by_id[key, event["id"]] = event
        elif phase == "C":
            # Overhead rows can be the only events on their process and have no thread metadata.
            processes.setdefault(pid, f"Process {pid}")
            _collect_counter(counters, event, ts, worker_windows.get(pid))
        elif phase == "i":
            streams[key].append((ts, phase, event))
            if "id" in event:
                by_id[key, event["id"]] = event
        elif phase not in ("s", "f"):
            raise ValueError(f"Unsupported L2 trace phase {phase!r}")

    # The Chrome importer orders async tracks by name. Native tracks have an
    # explicit sibling rank, so display the member name first within each MIX.
    slots = sorted((key for key in labels if key[2] is not None), key=lambda key: labels[key].lower())
    for rank, key in enumerate(slots):
        ranks[key] = rank
        labels[key] = re.sub(
            r"/ (MIX\d+)(?: \((AIV0 proxy)\)|/(AIC|AIV0|AIV1))$",
            lambda match: f"/ {match[2] or match[3]}/{match[1]}",
            labels[key],
        )
    return processes, labels, ranks, streams, counters, bars, by_id


def _flow_bindings(events, streams, bars, by_id):
    starts, ends = defaultdict(list), defaultdict(list)
    flow_ids = {}
    first_tick = {}
    tied_ticks = set()
    for event in events:
        if event["ph"] not in ("s", "f"):
            continue
        key = (event["pid"], event["tid"], None)
        anchor = by_id.get((key, event.get("bind_id")))
        if anchor is None and "bind_id" not in event:
            anchor = next((bar for bar in bars[key] if bar["ts"] <= event["ts"] <= bar["ts"] + bar["dur"]), None)
            if anchor is None:
                # A dispatch checkpoint can sit between measured scheduler slices.
                # Native flows need a TrackEvent at each end; keep its observed time.
                anchor = event
                streams[key].append((round(event["ts"] * 1000), "i", anchor))
        if anchor is None:
            raise ValueError(f"Missing L2 flow endpoint for {event['id']}")
        bindings = starts if event["ph"] == "s" else ends
        flow = flow_ids.setdefault(event["id"], len(flow_ids) + 1)
        bindings[id(anchor)].append(flow)
        tick = round(anchor["ts"] * 1000)
        if first_tick.get(flow) == tick:
            tied_ticks.add(tick)
        first_tick[flow] = tick
    return starts, ends, tied_ticks


def _order_tied_flows(rows, starts, ends):
    # Perfetto imports equal timestamps in packet order. Preserve slice nesting
    # on each track while putting the start of each flow before its termination.
    sources = {flow: i for i, (_, phase, e) in enumerate(rows) if phase != "e" for flow in starts.get(id(e), ())}
    edges = [
        (sources[flow], i)
        for i, (_, phase, e) in enumerate(rows)
        if phase != "e"
        for flow in ends.get(id(e), ())
        if flow in sources and sources[flow] != i
    ]
    if all(start < end for start, end in edges):
        return rows
    order = TopologicalSorter()
    previous = {}
    for i, (track, _, _) in enumerate(rows):
        order.add(i)
        if track in previous:
            order.add(i, previous[track])
        previous[track] = i
    for start, end in edges:
        order.add(end, start)
    try:
        return [rows[i] for i in order.static_order()]
    except CycleError:
        # Conflicting arrows cannot all be represented. Keep track nesting intact.
        return rows


def _ordered_track_events(streams, starts, ends, tied_ticks):
    rows_by_tick = defaultdict(list)
    for key, stream in streams.items():
        order = (
            _handoff_packet_order if any(e["cat"] == "calendar_handoff" for _, _, e in stream) else lambda row: row[0]
        )
        for ts, phase, event in sorted(stream, key=order):
            rows_by_tick[ts].append((key, phase, event))
    for ts in sorted(rows_by_tick):
        rows = rows_by_tick[ts]
        if ts in tied_ticks:
            rows = _order_tied_flows(rows, starts, ends)
        for key, phase, event in rows:
            yield ts, key, phase, event


def _annotation(fields, name, value):
    field = fields.add(name=name)
    if isinstance(value, bool):
        field.bool_value = value
    elif isinstance(value, int):
        if value < 0:
            field.int_value = value
        else:
            field.uint_value = value
    elif isinstance(value, float):
        field.double_value = value
    elif isinstance(value, str):
        field.string_value = value
    elif isinstance(value, dict):
        for key, item in value.items():
            _annotation(field.dict_entries, key, item)
    elif value is not None:
        field.legacy_json_value = json.dumps(value)


def _handoff_packet_order(row):
    ts, phase, event = row
    # A parent handoff must open before a child starting at the same tick and
    # close after a child ending there. Keep zero-duration begin/end pairs together.
    if event["cat"] == "calendar_handoff":
        # An instant summary must also precede point markers at the same tick.
        return ts, 1 if phase == "e" else 2
    ends_here = phase == "e" and event["ph"] == "X" and round(event["dur"] * 1000) > 0
    return ts, 0 if ends_here else 3


def _add_capture_metadata(trace, metadata):
    if metadata:
        if metadata.get("recorded_window"):
            raise ValueError("recorded windows require JSON output to retain the separate Host preparation trace")
        trace.packet.add().chrome_events.metadata.add(
            name="simpler.swimlane", json_value=json.dumps(metadata, allow_nan=False, separators=(",", ":"))
        )


def encode_l2_trace(events, *, metadata=None):
    from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace, TrackDescriptor, TrackEvent  # noqa: PLC0415

    trace = Trace()
    _add_capture_metadata(trace, metadata)
    worker_windows = swimlane_layout.worker_windows_ns(metadata)
    processes, labels, ranks, streams, counters, bars, by_id = _collect_tracks(events, worker_windows)
    starts, ends, tied_ticks = _flow_bindings(events, streams, bars, by_id)
    parents = {}
    for uuid, (pid, name) in enumerate(sorted(processes.items()), 1):
        desc = trace.packet.add(trusted_packet_sequence_id=1).track_descriptor
        desc.uuid, desc.name = uuid, name
        desc.child_ordering = TrackDescriptor.EXPLICIT
        parents[pid] = uuid

    track_ids = {key: uuid for uuid, key in enumerate(streams, len(parents) + 1)}
    for key, uuid in track_ids.items():
        desc = trace.packet.add(trusted_packet_sequence_id=1).track_descriptor
        desc.uuid, desc.parent_uuid, desc.name = uuid, parents[key[0]], labels[key]
        if key in ranks:
            desc.sibling_order_rank = ranks[key]
    for ts, key, phase, event in _ordered_track_events(streams, starts, ends, tied_ticks):
        packet = trace.packet.add(timestamp=ts, trusted_packet_sequence_id=1)
        record = packet.track_event
        record.track_uuid = track_ids[key]
        if phase == "e":
            record.type = TrackEvent.TYPE_SLICE_END
            continue
        record.type = TrackEvent.TYPE_SLICE_BEGIN if phase == "b" else TrackEvent.TYPE_INSTANT
        record.name = labels[key] if phase == "n" else event["name"]
        record.categories.append(event["cat"])
        args = event.get("args", {})
        if "correlation_id" in args:
            record.correlation_id_str = args["correlation_id"]
        for name, value in args.items():
            _annotation(record.debug_annotations, name, value)
        record.flow_ids.extend(starts.get(id(event), ()))
        record.terminating_flow_ids.extend(ends.get(id(event), ()))
    for uuid, ((pid, tid, _, category, name, series), samples) in enumerate(
        counters.items(), len(parents) + len(streams) + 1
    ):
        desc = trace.packet.add(trusted_packet_sequence_id=1).track_descriptor
        desc.uuid, desc.parent_uuid = uuid, parents[pid]
        desc.name = name if name == series else f"{name}.{series}"
        desc.counter.is_incremental = False
        if category:
            desc.counter.categories.append(category)
        if (pid, tid, None) in ranks:
            desc.sibling_order_rank = ranks[pid, tid, None]
        for ts, value in sorted(samples, key=lambda sample: sample[0]):
            record = trace.packet.add(timestamp=ts, trusted_packet_sequence_id=1).track_event
            record.type, record.track_uuid = TrackEvent.TYPE_COUNTER, uuid
            if type(value) is int:
                record.counter_value = value
            elif type(value) is float:
                record.double_counter_value = value
            else:
                raise ValueError(f"Invalid L2 counter value for {name}.{series}: {value!r}")
    return trace.SerializeToString()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.input.read_bytes())
    args.output.write_bytes(encode_l2_trace(document["traceEvents"], metadata=document.get("metadata")))


if __name__ == "__main__":
    main()
