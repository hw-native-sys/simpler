# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Convert WSE Core and PE records on the simulator monotonic clock to Chrome trace events."""

import json
from collections import defaultdict
from itertools import chain

from .memory_events import add_recorded_memory

_PROCESSES = {1: "L1 · Kernel execution", 2: "L2 · Scheduling and synchronization", 3: "L3 · Scheduler detail"}
_HOST_TID = 4


def _pe_tid(level, cores, pes, core, pe):
    # Perfetto imports thread IDs globally across the three display processes.
    if pe is None:
        return _HOST_TID + 1 + len(_PROCESSES) * cores * pes + (level + 1) * cores + core
    return _HOST_TID + 1 + ((level - 1) * cores + core) * pes + pe


def _physical_tracks(levels, cores, pes, dma_lanes, executor_cores, tensor_lanes):
    events = []
    for level in sorted(levels):
        process = {"ph": "M", "cat": "__metadata", "pid": level}
        events.append({**process, "name": "process_name", "args": {"name": _PROCESSES[level]}})
        events.append({**process, "name": "process_sort_index", "args": {"sort_index": level}})
        order = 0
        for core in range(cores):
            # Merged recordings can use different executor, DMA and Tensor tracks on each Core.
            if level in (1, 2):
                order = core * (pes + 2)
            if core in executor_cores[level]:
                lane = {**process, "tid": _pe_tid(level, cores, pes, core, None)}
                events.append({**lane, "name": "thread_name", "args": {"name": f"Core {core} / Executor"}})
                events.append({**lane, "name": "thread_sort_index", "args": {"sort_index": order}})
            order += 1
            for pe in range(pes):
                lane = {**process, "tid": _pe_tid(level, cores, pes, core, pe)}
                events.append({**lane, "name": "thread_name", "args": {"name": f"Core {core} / PE {pe}"}})
                events.append({**lane, "name": "thread_sort_index", "args": {"sort_index": order}})
                order += 1
            if (level == 1 and core in dma_lanes) or (level == 2 and core in tensor_lanes):
                lane = {**process, "tid": (dma_lanes if level == 1 else tensor_lanes)[core]}
                label = "DMA" if level == 1 else "Tensor arrivals"
                events.append({**lane, "name": "thread_name", "args": {"name": f"Core {core} / {label}"}})
                events.append({**lane, "name": "thread_sort_index", "args": {"sort_index": order}})
                order += 1
    return events


def _execution_ends(records):
    """A physical lane has at most one live kernel; both ends carry the same Block identity."""
    active, ends = {}, {}
    for row in records:
        lane = row["core_id"], row["pe_id"]
        if row["kind"] in _KERNEL_BEGIN:
            if lane in active:
                raise ValueError(f"overlapping WSE kernels on lane {lane}")
            active[lane] = row
        elif row["kind"] in _KERNEL_END:
            start = active.pop(lane, None)
            if (
                start is None
                or start["kind"].removesuffix("BEGIN") != row["kind"].removesuffix("END")
                or row["task_id"] != start["task_id"]
                or row["block_idx"] != start["block_idx"]
                or row["monotonic_ns"] < start["monotonic_ns"]
            ):
                raise ValueError(f"unmatched WSE kernel end on lane {lane}")
            ends[start["seq"]] = row
    if active:
        raise ValueError("WSE capture contains unfinished kernels")
    return ends


_KERNEL_BEGIN = {"KERNEL_BEGIN", "CORE_KERNEL_BEGIN"}
_KERNEL_END = {"KERNEL_END", "CORE_KERNEL_END"}
_KERNEL = _KERNEL_BEGIN | _KERNEL_END
_SCHEDULER = {
    "DISPATCH": "Block dispatch",
    "WORKER_RETURN": "Worker returned",
    "ROW_BEGIN": "Calendar row begins",
    "ROW_RETIRED": "Row retired",
    "INPUTS_READY": "Inputs satisfied",
    "GROUP_START_READY": "Group start condition satisfied",
    "READY": "Ready",
    "TASK_DONE": "Dependency published",
    "BLOCK_SKIPPED": "Block skipped",
}
_PHASES = {
    "READ_ROW": "Read calendar row",
    "CHECK_PREDECESSORS": "Check predecessors",
    "WAIT_PREDECESSORS": "Wait for predecessors",
    "WAIT_GROUP_START": "Wait for Group start",
    "PREPARE_ARGUMENTS": "Prepare kernel arguments",
    "RETIRE_ROW": "Retire calendar row",
}


def _event_level(kind):
    if kind in _KERNEL:
        return 1
    if kind in _SCHEDULER:
        return 2
    if kind in _PHASES:
        return 3
    raise ValueError(f"unknown WSE PE record kind: {kind}")


def _select_records(capture, max_level):
    captured = capture["chip_swimlane_level"]
    level = captured if max_level is None else max_level
    if not 1 <= level <= captured <= 4:
        raise ValueError(f"requested WSE swimlane level {level}, captured level {captured}")
    records = sorted(capture["pe_records"], key=lambda row: row["seq"])
    return [row for row in records if _event_level(row["kind"]) <= level], level


def _dependency_flows(records, tasks, arrivals):
    completions = {row["task_id"]: row for row in records if row["kind"] == "TASK_DONE"}
    releases = {row["task_id"]: row for row in records if row["kind"] == "GROUP_START_READY"}
    inputs = defaultdict(list)
    for arrival in arrivals:
        for reader in arrival["readers"]:
            inputs[reader["task"], reader["block"]].append(arrival)
    flows = defaultdict(list)
    flow_id = 0

    def connect(source, destination, name):
        nonlocal flow_id
        if source["monotonic_ns"] > destination["monotonic_ns"]:
            raise ValueError(f"WSE {name} flow ends before it starts")
        flow_id += 1
        pair = {"cat": "flow", "id": flow_id, "name": name}
        flows[source["seq"]].append({**pair, "ph": "s"})
        flows[destination["seq"]].append({**pair, "ph": "f", "bp": "e"})

    for row in records:
        task_id, kind = row["task_id"], row["kind"]
        task = tasks[task_id]
        if kind == ("INPUTS_READY" if task["sync_start"] else "READY"):
            for producer in task["waits"]:
                if producer in completions:
                    connect(completions[producer], row, "dependency")
            for arrival in inputs.get((task_id, row["block_idx"]), ()):
                connect(arrival, row, "Tensor dependency")
        if kind == "INPUTS_READY":
            connect(row, releases[task_id], "sync_start")
        elif kind == "READY" and task["sync_start"]:
            connect(releases[task_id], row, "sync_start")
    return flows


def _scheduler_spans(records, tasks):
    """Keep each interval on the thread which actually performed it."""
    releases = {r["task_id"]: r for r in records if r["kind"] == "GROUP_START_READY"}
    rows = defaultdict(dict)
    for record in records:
        kind = record["kind"]
        if kind in _KERNEL or kind in {
            "ROW_BEGIN",
            "INPUTS_READY",
            "READY",
            "ROW_RETIRED",
            "WORKER_RETURN",
            "DISPATCH",
        }:
            key = (record["task_id"], record["block_idx"], record["core_id"], record["pe_id"])
            rows[key][kind.removeprefix("CORE_")] = record
    spans = defaultdict(list)

    def span(start, end, name, lane_row):
        if start is None or end is None:
            return
        duration = end["monotonic_ns"] - start["monotonic_ns"]
        if duration < 0:
            raise ValueError(f"WSE {name} ends before it starts")
        if duration or name in {"Kernel running", "Completion"}:
            spans[lane_row["seq"]].append((start, end, name))

    for (task, _block, core, pe), stages in rows.items():
        begin, inputs, ready = (stages.get(k) for k in ("ROW_BEGIN", "INPUTS_READY", "READY"))
        anchor = begin or inputs or ready or stages.get("WORKER_RETURN")
        if anchor is None:
            continue
        label = "Read row and check predecessors" if tasks[task]["waits"] else "Read calendar row"
        span(begin, inputs or ready or stages.get("DISPATCH"), label, anchor)
        if inputs is not None:
            release = releases[task]
            # The last participant publishes the condition itself and never blocks on this Group.
            if (core, pe) != (release["core_id"], release["pe_id"]):
                span(inputs, release, "Waiting for Group start", inputs)
                if ready is not None:
                    span(release, ready, "Resume after Group start", ready)
        if ready is not None:
            span(ready, stages.get("KERNEL_BEGIN"), "Prepare kernel entry", ready)
        kernel_end = stages.get("KERNEL_END")
        span(stages.get("KERNEL_BEGIN"), kernel_end, "Kernel running", anchor)
        span(kernel_end, stages.get("WORKER_RETURN") or stages.get("ROW_RETIRED"), "Completion", anchor)
        if kernel_end is None:
            span(stages.get("DISPATCH"), stages.get("ROW_RETIRED"), "Await PE workers", anchor)
    return spans


def _dma_endpoints(args, core):
    source = f"GM {args['src_gm_domain_id']}" if "src_gm_domain_id" in args else f"Core {args['src_core']}"
    if "src_device_id" in args:
        source = f"Device {args['src_device_id']} / {source}"
    destination = f"Core {args.get('dst_core', core)}"
    if "dst_device_id" in args:
        destination = f"Device {args['dst_device_id']} / {destination}"
    return source, destination


def _output_writes(capture, arrivals):
    """Join by dispatch-local output identity, independent of physical address reuse."""
    owners = {}
    remaining = {}
    for arrival in arrivals:
        for output in arrival["outputs"]:
            key = output["task"], output["block"], output["slot"]
            if key in owners:
                raise ValueError("duplicate WSE Tensor output")
            owners[key] = arrival, output["bytes"]
            remaining[key] = output["bytes"]

    writes = defaultdict(list)
    dma_targets = {}
    dma = capture.get("dma_records", [])
    last_write = {(r["core_id"], r["request_id"]): r.get("last_write_ns") for r in dma if r["phase"] == "complete"}
    sends = (r for r in dma if r["phase"] == "submit" and "output_slot" in r)
    for row in chain(sends, capture.get("tstore_records", [])):
        key = row["task_id"], row["block_idx"], row["output_slot"]
        if key not in owners:
            raise ValueError("unknown WSE Tensor output")
        arrival, extent = owners[key]
        target = dict(
            dst_core=arrival["core_id"],
            counter_id=arrival["counter_id"],
            target=arrival["target"],
            arrival_seq=arrival["seq"],
        )
        args = dict(
            task=key[0],
            block_idx=key[1],
            output_slot=key[2],
            output_offset=row["output_offset"],
            core_id=row["core_id"],
            pe_id=row["pe_id"],
            **target,
        )
        if "request_id" in row:
            request = row["core_id"], row["request_id"]
            stamp = last_write.get(request)
            if (
                request in dma_targets
                or not stamp
                or stamp < row["monotonic_ns"]
                or row["dst_core"] != target["dst_core"]
                or row["notify_bytes"] != row["row_bytes"] * row["rows"]
            ):
                raise ValueError("invalid DMA contribution to WSE Tensor")
            dma_targets[request] = target
            args.update(request_id=row["request_id"], bytes=row["notify_bytes"])
        else:
            stamp = row["monotonic_ns"]
            args.update(bytes=row["bytes"])
        if args["bytes"] <= 0 or not 0 <= args["output_offset"] <= extent - args["bytes"]:
            raise ValueError("WSE Tensor write exceeds its output")
        if stamp > arrival["monotonic_ns"]:
            raise ValueError("WSE Tensor write follows its arrival")
        remaining[key] -= args["bytes"]
        writes[arrival["seq"]].append((stamp, args))
    if any(remaining.values()):
        raise ValueError("incomplete WSE Tensor write records")
    return writes, dma_targets


def _tensor_tracks(events, capture, arrivals, flows, origin, dma_lanes, tensor_lanes):
    cores, pes = capture["metadata"]["core_count"], capture["metadata"]["pes_per_core"]
    writes, dma_targets = _output_writes(capture, arrivals)
    flow_id = max((f["id"] for edges in flows.values() for f in edges), default=0)
    for arrival in arrivals:
        core, seq = arrival["core_id"], arrival["seq"]
        if not 0 <= core < cores:
            raise ValueError("invalid WSE Tensor receiver")
        endpoint = {"pid": 2, "tid": tensor_lanes[core], "ts": (arrival["monotonic_ns"] - origin) / 1000}
        links = []
        for stamp, write in writes[seq]:
            issuer, pe = write["core_id"], write["pe_id"]
            if not 0 <= issuer < cores or (pe is not None and not 0 <= pe < pes):
                raise ValueError("invalid WSE Tensor issuer")
            dma = "request_id" in write
            tid = dma_lanes[issuer] if dma else _pe_tid(2, cores, pes, issuer, pe)
            source = {"pid": 1 if dma else 2, "tid": tid, "ts": (stamp - origin) / 1000}
            name = "DMA last write" if dma else "TSTORE write"
            events.append({**source, "ph": "i", "s": "t", "cat": "wse.tensor", "name": name, "args": write})
            flow_id += 1
            link = {"id": flow_id, "cat": "flow", "name": "Tensor contribution"}
            events.append({**source, **link, "ph": "s", "args": write})
            links.append({**endpoint, **link, "ph": "f", "bp": "e", "args": {"seq": seq}})
        args = {k: v for k, v in arrival.items() if k not in ("monotonic_ns", "readers")}
        events.append({**endpoint, "ph": "i", "s": "t", "cat": "wse.tensor", "name": "Tensor ready", "args": args})
        events.extend(links)
        events.extend({**flow, **endpoint, "args": {"seq": seq}} for flow in flows.get(seq, ()))
    return dma_targets


def _dma_tracks(events, records, origin, cores, pes, dma_lanes, dma_targets):
    """Keep each engine on one physical lane even when requests complete out of order."""
    pending = {}
    flow_id = max((e["id"] for e in events if isinstance(e.get("id"), int)), default=0)
    for r in sorted(records, key=lambda row: row["monotonic_ns"]):
        core, pe = r["core_id"], r["pe_id"]
        if not 0 <= core < cores or not 0 <= pe < pes:
            raise ValueError("invalid DMA issuer")
        key, phase = (core, r["request_id"]), r["phase"]
        if phase == "submit":
            if key in pending:
                raise ValueError("duplicate DMA submission")
            flow_id += 1
            args = {k: v for k, v in r.items() if k not in ("phase", "monotonic_ns")}
            args["bytes"] = r["rows"] * r["row_bytes"]
            args.update(dma_targets.get(key, {}))
            pending[key] = [phase, flow_id, args]
        elif key not in pending or (pending[key][0], phase) not in {("submit", "begin"), ("begin", "complete")}:
            raise ValueError("unmatched DMA execution boundary")
        _, link, args = pending[key]
        if args["pe_id"] != pe:
            raise ValueError("DMA request changed issuer")
        tid = _pe_tid(1, cores, pes, core, pe) if phase == "submit" else dma_lanes[core]
        where = {"pid": 1, "tid": tid, "ts": (r["monotonic_ns"] - origin) / 1000}
        source, destination = _dma_endpoints(args, core)
        events.append(
            {
                **where,
                "ph": "i",
                "s": "t",
                "cat": "wse.dma",
                "name": f"DMA {phase} · #{r['request_id']} · {source} → {destination} · {args['bytes']} B",
                "args": {**args, "phase": phase},
            }
        )
        flow = {**where, "id": link, "cat": "flow", "name": "DMA submit"}
        if phase == "submit":
            events.append({**flow, "ph": "s"})
        elif phase == "begin":
            events.append({**flow, "ph": "f", "bp": "e"})
            pending[key][0] = phase
        else:
            del pending[key]
    if pending:
        raise ValueError("unfinished DMA requests in successful WSE capture")


def load_task_names(path):
    name_map = json.loads(path.read_text())
    if not isinstance(name_map, dict):
        raise ValueError(f"{path}: expected a name map object")
    task_names = name_map.get("task_id_to_name", {})
    if not isinstance(task_names, dict) or any(
        not isinstance(name, str) or not name.strip() for name in task_names.values()
    ):
        raise ValueError(f"{path}: task_id_to_name must map task IDs to non-empty names")
    return task_names


def generate_wse_trace(capture, max_level=None, *, task_names=None):  # noqa: PLR0912, PLR0915
    metadata = capture["metadata"]
    version = metadata.get("wse_swimlane_version")
    if type(version) is not int or version != 3:
        raise ValueError(f"unsupported WSE swimlane version: {version}")
    if metadata["device_clock_domain"] != "host_monotonic_ns":
        raise ValueError("WSE PE records require host monotonic timestamps")
    cores, pes = metadata["core_count"], metadata["pes_per_core"]
    tasks = {task["task_id"]: task for task in capture["tasks"]}
    task_names = task_names or {}
    records, level = _select_records(capture, max_level)
    dma_records = capture.get("dma_records", [])
    arrivals = capture.get("tensor_arrivals", [])
    origin = min((row["monotonic_ns"] for row in chain(capture["pe_records"], dma_records, arrivals)), default=0)
    if level < 2:
        arrivals = []
    ends = _execution_ends(records)
    flows = _dependency_flows(records, tasks, arrivals) if level >= 2 else {}
    spans = _scheduler_spans(records, tasks) if level >= 2 else {}

    levels = {_event_level(row["kind"]) for row in records} | {1}
    lane_base = _HOST_TID + 1 + len(_PROCESSES) * cores * pes
    dma_lanes = {r["core_id"]: lane_base + r["core_id"] for r in dma_records}
    tensor_lanes = {r["core_id"]: lane_base + cores + r["core_id"] for r in arrivals}
    executor_cores = {
        1: {r["core_id"] for r in ends.values() if r["kind"] == "CORE_KERNEL_END"},
        2: range(cores),
        3: range(cores),
    }
    events = _physical_tracks(levels, cores, pes, dma_lanes, executor_cores, tensor_lanes)
    dma_targets = (
        _tensor_tracks(events, capture, arrivals, flows, origin, dma_lanes, tensor_lanes) if level >= 2 else {}
    )
    publications = {r["task_id"]: r for r in records if r["kind"] == "TASK_DONE"}
    covered_publications = set()
    host_track = False
    for row in records:
        seq, kind = row["seq"], row["kind"]
        if kind in _KERNEL_END or kind == "ROW_RETIRED" or (kind == "TASK_DONE" and seq not in flows):
            continue
        core, pe = row["core_id"], row["pe_id"]
        task_id = row["task_id"]
        args = {"seq": seq, "task": task_id}
        for attr in ("mode", "tick", "participants", "generation", "rank"):
            if attr in row:
                args[attr] = row[attr]
        pid = _event_level(kind)
        if core is None and pe is None and kind == "TASK_DONE":
            tid = _HOST_TID
            if not host_track:
                events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": "WSE Host"}})
                host_track = True
        elif isinstance(core, int) and 0 <= core < cores and (pe is None or (isinstance(pe, int) and 0 <= pe < pes)):
            if kind in _KERNEL and (pe is None) != kind.startswith("CORE_"):
                raise ValueError(f"invalid WSE execution identity for event {seq}")
            tid = _pe_tid(pid, cores, pes, core, pe)
            args.update(core_id=core, pe_id=pe)
        else:
            raise ValueError(f"invalid WSE coordinates for event {seq}")
        stamp = row["monotonic_ns"]
        if kind != "TASK_DONE":
            args["block_idx"] = row["block_idx"]
        if kind in _PHASES:
            duration = row["duration_ns"]
            if duration < 0:
                raise ValueError(f"negative duration for WSE phase {seq}")
            event = {"ph": "X", "cat": "wse.scheduler.detail", "name": _PHASES[kind], "dur": duration / 1000}
            if "observations" in row:
                event = {"ph": "i", "s": "t", "cat": "wse.scheduler.detail", "name": _PHASES[kind]}
                args.update(
                    observations=row["observations"],
                    total_duration_ns=row["total_duration_ns"],
                    last_observation_end_monotonic_ns=row["last_end_ns"],
                )
        elif kind in _KERNEL_BEGIN:
            end = ends[seq]
            args["end_seq"] = end["seq"]
            if metadata.get("barrier_files"):
                (args["barrier_file"],) = metadata["barrier_files"]
            default_label = "Group" if tasks[task_id]["block_num"] > 1 else "SS"
            label = task_names.get(str(task_id), default_label)
            event = {
                "ph": "X",
                "name": f"{label} · T{task_id}",
                "cat": "wse.kernel",
                "dur": (end["monotonic_ns"] - stamp) / 1000,
            }
        elif kind in _SCHEDULER:
            if kind in ("INPUTS_READY", "READY") and tasks[task_id]["waits"]:
                args["predecessors"] = tasks[task_id]["waits"]
            event = {"ph": "i", "s": "t", "cat": "wse.scheduler", "name": _SCHEDULER[kind]}
        else:
            raise ValueError(f"unknown WSE PE record kind: {kind}")
        endpoint = {"pid": pid, "tid": tid, "ts": (stamp - origin) / 1000}
        for start, end, name in spans.get(seq, []):
            # Perfetto attaches an outgoing flow to the enclosing slice at its measured timestamp.
            if name == "Completion" and (done := publications.get(task_id)) is not None:
                if (
                    (done["core_id"], done["pe_id"]) == (core, pe)
                    and start["seq"] < done["seq"] < end["seq"]
                    and start["monotonic_ns"] <= done["monotonic_ns"] < end["monotonic_ns"]
                ):
                    covered_publications.add(done["seq"])
            events.append(
                {
                    **endpoint,
                    "ts": (start["monotonic_ns"] - origin) / 1000,
                    "ph": "X",
                    "cat": "wse.scheduler",
                    "name": name,
                    "dur": (end["monotonic_ns"] - start["monotonic_ns"]) / 1000,
                    "args": {**args, "seq": start["seq"], "end_seq": end["seq"]},
                }
            )
        if seq not in covered_publications:
            events.append({**event, **endpoint, "args": args})
        events.extend({**flow, **endpoint, "args": {"seq": seq}} for flow in flows.get(seq, ()))
    if level >= 2:
        for row in capture.get("calendar_sync", []):
            core, pe = row["core_id"], row["pe_id"]
            if not 0 <= core < cores or not (pe is None or (isinstance(pe, int) and 0 <= pe < pes)):
                raise ValueError("invalid calendar synchronization issuer")
            lv = 3 if row["operation"] == "load" and row["value"] != row["target"] else 2
            if lv <= level:
                events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "cat": "wse.sync.calendar",
                        "pid": lv,
                        "tid": _pe_tid(lv, cores, pes, core, pe),
                        "ts": (row["monotonic_ns"] - origin) / 1000,
                        "name": f"{row['role']} · {row['operation']} +{row['offset']:#x}",
                        "args": {k: v for k, v in row.items() if k != "monotonic_ns"},
                    }
                )
    _dma_tracks(events, dma_records, origin, cores, pes, dma_lanes, dma_targets)
    return {
        "traceEvents": events,
        "displayTimeUnit": "ns",
        "metadata": {**metadata, "timeline_origin_ns": origin, "chip_swimlane_level": level},
    }


def convert_recorded_swimlane(raw, directory, output, *, max_level, memory, task_names=None):
    trace = generate_wse_trace(raw, max_level=max_level, task_names=task_names)
    add_recorded_memory(trace, directory, memory, output)
    return trace
