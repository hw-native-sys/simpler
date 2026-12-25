# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Task/block timing lanes for device-side Calendar scheduling."""

from bisect import bisect_right
from collections import defaultdict
from functools import cache

from simpler_setup.tools.hbg.task_id import TaskId

INPUT_WAIT = "input_wait"

_HANDOFF_FUNCTIONS = {
    "handoff_cube_progress": "percounter_wait_cube_progress",
    "handoff_mix_arrival": "percounter_calendar_enter::wait_local",
    "handoff_prefetch_binding": "percounter_calendar_execute_lane",
    "handoff_signal_barrier": "percounter_signal_calendar_barrier",
    "handoff_relay_barrier": "percounter_signal_calendar_barrier",
    "handoff_spill_row": "percounter_append_l2_row",
    "handoff_load_binding": "percounter_load_calendar_binding",
    "handoff_wait_barrier": "percounter_wait_calendar_barrier",
}

_HANDOFF_CLASSES = {
    "handoff_cube_progress": "Notification wait",
    "handoff_mix_arrival": "Notification wait",
    "handoff_load_binding": "GM access",
    "handoff_prefetch_binding": "GM access",
    "handoff_spill_row": "GM access",
    "handoff_wait_barrier": "Notification wait",
    "handoff_signal_barrier": "Notification publish",
    "handoff_relay_barrier": "Notification wait + publish",
}

_HANDOFF_REGIONS = {
    "handoff_cube_progress": "SSBUF local Cube completion",
    "handoff_prefetch_binding": "Read and prefetch successor binding",
    "handoff_spill_row": "Spill L2 record to GM",
    "handoff_signal_barrier": "Signal barrier",
    "handoff_relay_barrier": "Wait for MIX arrivals and relay",
    "handoff_wait_barrier": "Wait for outgoing completion barrier",
}

_LABELS = {
    **_HANDOFF_FUNCTIONS,
    "row_begin": "Calendar row begins",
    "inputs_ready": "Inputs satisfied",
    "mix_release_observed": "Observe local MIX release",
    "ready": "Ready",
    "kernel_end": "Kernel return",
    "completion_issue": "DONE issued",
    "local_retired": "Row retired",
    "defer_registered": "Defer flag issued",
    "defer_poll_begin": "First defer poll",
    "defer_signal_ready": "Defer signal observed",
    "deferred_completion_issue": "Deferred DONE issued",
}

_WAIT_LABELS = {
    "initial_ready": "Inputs ready on initial check",
    "periodic_counter": "Inputs confirmed by periodic counter check",
    "direct_cnt_notify": "Inputs confirmed by direct CntNotify check",
    "hscb_group": "Inputs confirmed by HSCB Wait and WaitSpr",
    "ssbuf_mix_release": "Follower observed local MIX release",
    "ssbuf_vector_progress": "Cube observed local Vector barrier release",
    "ssbuf_cube_progress": "Vector observed local Cube barrier release",
    "gm_watermark": "Inputs confirmed by GM watermark",
    "hardware_barrier": "Inputs confirmed by hardware barrier",
    "deferred_completion": "Deferred input completion observed",
}

_BOUNDARY_LABELS = {
    "sync_all_issued": "Issue SyncAll",
    "sync_all_received": "Receive SyncAll",
    "calendar_exit_wait": "percounter_calendar_wait_exit",
}

_DEFER_EVENTS = {
    "defer_registered",
    "defer_poll_begin",
    "defer_signal_ready",
    "deferred_completion_issue",
}
_ROLES = ("C", "V0", "V1")


def calendar_subtask_slot(kernel_ids, cluster_lane):
    """Return the logical C/V role for a calendar row's physical cluster lane."""
    if (
        len(kernel_ids) != 3
        or any(type(kernel) is not int for kernel in kernel_ids)
        or type(cluster_lane) is not int
        or not 0 <= cluster_lane < len(kernel_ids)
    ):
        raise ValueError("invalid calendar task shape or physical lane")
    active = [role for role, kernel in enumerate(kernel_ids) if kernel >= 0]
    if len(active) == 1 and active[0] != 0 and cluster_lane != 0:
        # A standalone AIV task can use either physical Vector lane.
        return active[0]
    if cluster_lane in active:
        return cluster_lane
    raise ValueError(f"calendar lane {cluster_lane} does not execute a kernel in roles {active}")


def parse_graph_instances(rows, sequence):
    """Decode [shell, definition, template_index] rows before assigning Graph colors."""
    if not isinstance(rows, list):
        raise ValueError("invalid graph_instances section, recapture the trace")
    instances = []
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            shell = row[0] if isinstance(row, list) and row else None
            if isinstance(row, dict):
                shell = row.get("shell")
            raise ValueError(f"Graph shell {shell} requires [shell, definition, template_index], recapture the trace")
        shell, definition, index = row
        if type(shell) is not int or shell < 0 or shell in seen or not isinstance(definition, str) or not definition:
            raise ValueError(f"invalid or duplicate Graph shell {shell}, recapture the trace")
        if type(index) is not int or index < 0:
            raise ValueError(f"Graph shell {shell} requires a nonnegative template_index, recapture the trace")
        seen.add(shell)
        instances.append(dict(shell=shell, definition=definition, template_index=index, execution_sequence=sequence))
    return instances


def resolve_graph_kernels(tasks, instances, templates):
    """Resolve Graph members within one execution, before combining captures from different ranks."""
    if not instances or not isinstance(templates, list):
        raise ValueError("invalid graph_kernel_ids section, recapture the trace")
    by_shell = {}
    for row in instances:
        shell, index = row["shell"], row["template_index"]
        if index >= len(templates) or not isinstance(templates[index], list):
            raise ValueError(f"Graph shell {shell} has no kernel table for template {index}, recapture the trace")
        by_shell[shell] = templates[index]

    @cache
    def resolve(shell, token, lane):
        table = by_shell.get(shell)
        if table is None:
            raise ValueError(f"missing Graph shell {shell} in graph_instances, recapture the trace")
        local = TaskId(token).local_id()
        if local >= len(table) or not isinstance(table[local], list):
            raise ValueError(f"invalid kernel IDs for Graph shell {shell}, local task {local}, recapture the trace")
        ids = table[local]
        try:
            slot = calendar_subtask_slot(ids, lane)
        except ValueError as error:
            raise ValueError(f"Graph shell {shell}, local task {local}, {error}, recapture the trace") from error
        return slot, ids[slot]

    for task in tasks:
        shell = task.get("parent_task_id")
        if shell is not None:
            task["subtask_slot"], task["func_id"] = resolve(shell, task["task_id"], task["cluster_lane"])


def worker_lane(cluster, role):
    return f"Cluster {cluster:02d} · {_ROLES[role]}", cluster * len(_ROLES) + role


def parse_capture(section):
    if not isinstance(section, dict) or not isinstance(section.get("records"), list):
        raise ValueError("calendar_task_events must contain a records array")
    for field in ("dropped", "unmatched_deferred_updates"):
        if type(section.get(field)) is not int or section[field] < 0:
            raise ValueError(f"invalid calendar_task_events.{field}")
    for field in ("folded_task_ids", "inline_completed_task_ids"):
        ids = section.get(field)
        if not isinstance(ids, list) or any(type(task_id) is not int or task_id < 0 for task_id in ids):
            raise ValueError(f"invalid calendar_task_events.{field}")
    for row in section["records"]:
        _validate_task_event(row)
    boundaries = section.get("boundary_records")
    if not isinstance(boundaries, list):
        raise ValueError("calendar_task_events must contain a boundary_records array")
    for row in boundaries:
        if not isinstance(row, dict) or row.get("kind") not in _BOUNDARY_LABELS:
            raise ValueError("invalid calendar boundary event kind")
        for field in ("cycles", "worker_id", "cluster_index", "cluster_lane"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"invalid calendar boundary event {field}")
        if row["cluster_lane"] >= len(_ROLES) or row["cycles"] == 0:
            raise ValueError("invalid calendar boundary coordinates or timestamp")
        # A lane's final exit wait has no following SyncAll (ordinal zero).
        if (
            type(row.get("boundary")) is not int
            or row["boundary"] < 0
            or (row["boundary"] == 0 and row["kind"] != "calendar_exit_wait")
        ):
            raise ValueError("invalid calendar boundary index")
        if row["kind"] == "calendar_exit_wait":
            targets = row.get("wait_targets")
            if (
                type(row.get("end_cycles")) is not int
                or row["end_cycles"] <= row["cycles"]
                or not isinstance(targets, list)
                or not targets
                or any(
                    not isinstance(t, dict)
                    or type(t.get("task_id")) is not int
                    or t["task_id"] < 0
                    or type(t.get("target")) is not int
                    or t["target"] <= 0
                    for t in targets
                )
            ):
                raise ValueError("invalid calendar exit wait")
    return section


def parse_calendar_task_ranges(section):
    """Index physical task intervals by their first runtime-minted ID."""
    if not isinstance(section, list):
        raise ValueError("calendar_task_id_ranges must be an array")
    ranges = []
    for row in section:
        if not isinstance(row, list) or len(row) != 3 or any(type(value) is not int or value < 0 for value in row):
            raise ValueError("invalid calendar task ID range")
        first, end, token = row
        if not first < end or (ranges and first < ranges[-1][1]):
            raise ValueError("invalid calendar task ID interval")
        ranges.append((first, end, token))
    return ranges


def calendar_task_token(ranges, physical_id):
    index = bisect_right(ranges, (physical_id, float("inf"))) - 1
    if index >= 0:
        first, end, token = ranges[index]
        if physical_id < end:
            return token + physical_id - first
    return physical_id


def _validate_wait_observation(row):
    if row.keys().isdisjoint(
        (
            "wait_source",
            "wait_start_cycles",
            "inputs_ready_cycles",
            "wait_check_rounds",
            "wait_function",
        )
    ):
        return
    source = row.get("wait_source")
    if row["kind"] not in ("kernel_end", "completion_issue"):
        raise ValueError("invalid calendar wait observation event")
    if "wait_function" in row and (
        source != "hardware_barrier"
        or row["wait_function"] not in ("percounter_wait_calendar_barrier", "percounter_advance_calendar_barrier")
    ):
        raise ValueError("invalid calendar wait function")
    if source == "no_dependency":
        if any(key in row for key in ("wait_start_cycles", "inputs_ready_cycles", "wait_check_rounds")):
            raise ValueError("unexpected wait observation for a row without dependencies")
        return
    if type(source) is not str or source not in _WAIT_LABELS:
        raise ValueError("unknown calendar wait observation source")
    start, ready = row.get("wait_start_cycles"), row.get("inputs_ready_cycles")
    boundary = "kernel_start_cycles" if source == "hardware_barrier" else "dispatch_cycles"
    limit = row.get(boundary) if row["kind"] == "kernel_end" else row["cycles"]
    if type(start) is not int or type(ready) is not int or type(limit) is not int or not 0 < start <= ready <= limit:
        raise ValueError("invalid calendar wait observation timestamps")
    if "wait_check_rounds" in row and (type(row["wait_check_rounds"]) is not int or row["wait_check_rounds"] < 1):
        raise ValueError("invalid calendar wait probe round count")


def _validate_local_timing(row):
    if row["kind"] == "kernel_end":
        dispatch, start, finish = (
            row.get(name) for name in ("dispatch_cycles", "kernel_start_cycles", "finish_cycles")
        )
        if (
            type(dispatch) is not int
            or type(start) is not int
            or type(finish) is not int
            or not 0 < dispatch <= start <= row["cycles"] <= finish
        ):
            raise ValueError("invalid calendar execution checkpoints")
        if "run_task_completion_cycles" in row:
            raise ValueError("unexpected calendar completion field: run_task_completion_cycles")
        if "kernel_completion_cycles" in row:
            completion = row["kernel_completion_cycles"]
            if type(completion) is not int or completion < row["cycles"]:
                raise ValueError("invalid calendar kernel completion checkpoint")
        if "row_begin_cycles" in row and (
            type(row["row_begin_cycles"]) is not int or not 0 < row["row_begin_cycles"] <= dispatch
        ):
            raise ValueError("invalid local calendar row start")
        if "row_index" in row and (type(row["row_index"]) is not int or row["row_index"] < 0):
            raise ValueError("invalid calendar row index")
    if row["kind"] == "handoff_mix_arrival":
        mask = row.get("peer_lane_mask")
        if type(mask) is not int or not 0 < mask < 8 or mask & (1 << row["cluster_lane"]):
            raise ValueError("invalid MIX arrival peer-lane mask")
    if row["kind"] in _HANDOFF_FUNCTIONS:
        if type(row.get("end_cycles")) is not int or row["end_cycles"] < row["cycles"]:
            raise ValueError("invalid calendar handoff function interval")


def _validate_task_event(row):
    if not isinstance(row, dict) or not isinstance(row.get("kind"), str) or row["kind"] not in _LABELS:
        raise ValueError("invalid calendar task event kind")
    for field in (
        "cycles",
        "task_id",
        "worker_id",
        "cluster_index",
        "cluster_lane",
        "block_index",
        "block_count",
    ):
        if type(row.get(field)) is not int or row[field] < 0:
            raise ValueError(f"invalid calendar task event {field}")
    if not 0 <= row["block_index"] < row["block_count"] or row["cluster_lane"] >= 3 or row["cycles"] == 0:
        raise ValueError("invalid calendar task event coordinates or timestamp")
    _validate_local_timing(row)
    _validate_wait_observation(row)
    if row["kind"] in _DEFER_EVENTS:
        group = row.get("deferred_group")
        if type(group) is not int or group <= 0:
            raise ValueError("invalid calendar deferred group")
        if row["kind"] != "defer_registered":
            source = row.get("source_worker_id")
            if type(source) is not int or source < 0:
                raise ValueError("invalid calendar deferred producer")
    if row["kind"] in ("completion_issue", "deferred_completion_issue"):
        contribution = row.get("contribution")
        allowed = (0, 1) if row["kind"] == "completion_issue" else (1,)
        if type(contribution) is not int or contribution not in allowed:
            raise ValueError("invalid calendar completion contribution")


def decode_capture(section, to_us, *, sequence):
    return {
        **section,
        "boundary_records": [
            {
                **row,
                "execution_sequence": sequence,
                "time_us": to_us(row["cycles"]),
                **({"end_us": to_us(row["end_cycles"])} if "end_cycles" in row else {}),
            }
            for row in section["boundary_records"]
        ],
        "records": [
            {
                **row,
                "execution_sequence": sequence,
                "time_us": to_us(row["cycles"]),
                **(
                    {"dispatch_us": to_us(row["dispatch_cycles"]), "finish_us": to_us(row["finish_cycles"])}
                    if "dispatch_cycles" in row
                    else {}
                ),
                **(
                    {
                        "wait_start_us": to_us(row["wait_start_cycles"]),
                        "inputs_ready_us": to_us(row["inputs_ready_cycles"]),
                    }
                    if "wait_start_cycles" in row
                    else {}
                ),
                **({"kernel_start_us": to_us(row["kernel_start_cycles"])} if row["kind"] == "kernel_end" else {}),
                **({"end_us": to_us(row["end_cycles"])} if row["kind"] in _HANDOFF_FUNCTIONS else {}),
                **({"row_begin_us": to_us(row["row_begin_cycles"])} if "row_begin_cycles" in row else {}),
                **(
                    {"kernel_completion_us": to_us(row["kernel_completion_cycles"])}
                    if "kernel_completion_cycles" in row
                    else {}
                ),
            }
            for row in section["records"]
            if row["kind"] != "completion_issue" or row["contribution"] != 0
        ],
    }


def _meta(pid, name, args, tid=None):
    return {
        "cat": "__metadata",
        "ph": "M",
        "pid": pid,
        "name": name,
        "args": args,
        **({"tid": tid} if tid is not None else {}),
    }


def _block_completion_issue(rows, shares):
    """Return the last required lane credit for a fully recorded block."""
    immediate = []
    registered = set()
    settled = {}
    for row in rows:
        if row["kind"] == "completion_issue":
            immediate.append(row["time_us"])
        elif row["kind"] in ("defer_registered", "deferred_completion_issue"):
            group = row.get("deferred_group")
            if type(group) is not int or group <= 0:
                return None
            if row["kind"] == "defer_registered":
                if group in registered:
                    return None
                registered.add(group)
            else:
                if group in settled:
                    return None
                settled[group] = row["time_us"]

    if registered != settled.keys() or len(immediate) + len(settled) != shares:
        return None
    return max([*immediate, *settled.values()])


def _task_completion_issues(capture, blocks, producers, deps_kernel_map, deps_block_map):
    if (
        not producers
        or not deps_kernel_map
        or not deps_block_map
        or capture["dropped"]
        or capture["unmatched_deferred_updates"]
    ):
        return {}

    by_task = defaultdict(dict)
    for (sequence, task_id, block), rows in blocks.items():
        if task_id in producers:
            by_task[sequence, task_id][block] = rows

    issues = {}
    for key, task_blocks in by_task.items():
        task_id = key[1]
        block_count = deps_block_map.get(task_id)
        kernels = deps_kernel_map.get(task_id)
        if (
            kernels is None
            or block_count != len(task_blocks)
            or any(row["block_count"] != block_count for rows in task_blocks.values() for row in rows)
        ):
            continue
        # A dependency-only block contributes one share if it has an issue event.
        shares = max(1, sum(kernel >= 0 for kernel in kernels))
        times = [ts for rows in task_blocks.values() if (ts := _block_completion_issue(rows, shares)) is not None]
        if len(times) == len(task_blocks):
            issues[key] = max(times)
    return issues


def control_completions(capture, kernel_ids, block_counts):
    """Yield the recorded issue which satisfied each dependency-only task's last block."""
    controls = {ref for ref, kids in kernel_ids.items() if kids == [-1, -1, -1]}
    if not controls:
        return
    blocks = defaultdict(list)
    for row in capture["records"]:
        if row["task_id"] in controls:
            blocks[row["execution_sequence"], row["task_id"], row["block_index"]].append(row)
    issues = _task_completion_issues(capture, blocks, controls, kernel_ids, block_counts)
    for (sequence, task, _), rows in blocks.items():
        for row in rows:
            if (
                row["kind"] in ("completion_issue", "deferred_completion_issue")
                and row["contribution"] > 0
                and issues.get((sequence, task)) == row["time_us"]
            ):
                del issues[sequence, task]
                yield row


def capture_status(capture, pid):
    if capture["dropped"] or capture["unmatched_deferred_updates"]:
        yield _meta(pid, "thread_name", {"name": "Capture status"}, 0)
        yield {
            "pid": pid,
            "tid": 0,
            "cat": "calendar_task_timing",
            "ph": "i",
            "s": "t",
            "name": "Partial task timing capture",
            "ts": min((row["time_us"] for row in capture["records"]), default=0),
            "args": {key: capture[key] for key in ("dropped", "unmatched_deferred_updates")},
        }


def _row_spans(rows, include_output_fence):
    """Measured intervals within one physical lane's calendar row."""
    timestamps = {row["kind"]: row["time_us"] for row in rows}
    kernel = next((row for row in rows if row["kind"] == "kernel_end"), None)
    if kernel is not None:
        timestamps["kernel_start"] = kernel["kernel_start_us"]
        if include_output_fence:
            timestamps["fence_end"] = kernel["finish_us"]
    stages = (
        (INPUT_WAIT, "row_begin", "inputs_ready", "Read row and wait for inputs"),
        ("finalize_ready", "inputs_ready", "ready", "Finalize row readiness"),
        ("mix_release_wait", "row_begin", "mix_release_observed", "Read row and wait for local MIX release"),
        ("prepare_entry", "ready", "kernel_start", "Prepare kernel entry"),
        ("output_fence", "kernel_end", "fence_end", "Output fence"),
    )
    for kind, begin, end, label in stages:
        if begin in timestamps and end in timestamps and timestamps[begin] < timestamps[end]:
            yield kind, label, timestamps[begin], timestamps[end]
    finish = timestamps.get("fence_end", timestamps.get("kernel_end", timestamps.get("ready")))
    retired = timestamps.get("local_retired")
    if finish is not None and retired is not None and finish < retired:
        label = "Retire row"
        if "defer_registered" in timestamps:
            label = "Publish defer and retire"
        elif "completion_issue" in timestamps:
            label = "Issue DONE and retire"
        yield "retire_row", label, finish, retired


_L2_WAIT_LABELS = {
    "initial_ready": "Inputs ready on first check",
    "periodic_counter": "Periodic counter check",
    "direct_cnt_notify": "CntNotify direct check",
    "hscb_group": "HSCB group wait",
    "ssbuf_mix_release": "SSBUF release",
    "ssbuf_vector_progress": "SSBUF Vector barrier release",
    "ssbuf_cube_progress": "SSBUF Cube barrier release",
    "gm_watermark": "GM watermark",
    "hardware_barrier": "HWTS input barrier",
    "deferred_completion": "Deferred completion",
}


def _observed_wait_events(row, lane, task, *, l2, barrier=None):
    start, ready = row["wait_start_us"], row["inputs_ready_us"]
    args = {
        key: row[key]
        for key in ("execution_sequence", "task_id", "block_index", "block_count", "worker_id", "wait_source")
    }
    args.update({key: row[key] for key in ("wait_check_rounds", "wait_function") if key in row})
    args["role"] = _ROLES[row["cluster_lane"]]
    group = {"gm_watermark": "GM polling", "deferred_completion": "Deferred completion wait"}.get(
        row["wait_source"], "Notification wait"
    )
    args["operation_class"] = group
    args["inputs_ready_us"] = ready
    base = {**lane, "cat": "calendar_task_timing"}
    wait_label = _WAIT_LABELS[row["wait_source"]]
    if "wait_function" in row:
        wait_label = (
            "Signal and wait for input barrier"
            if row["wait_function"] == "percounter_advance_calendar_barrier"
            else "Wait for input barrier"
        )
        wait_label = f"{wait_label} · {row['wait_function']}"
    name = f"{task} · {group} · {wait_label}"
    end = ready
    if l2:
        args["handoff_phase"] = f"Wait {task}"
        name = f"{args['handoff_phase']} · {_L2_WAIT_LABELS[row['wait_source']]}"
        args.update(wait_start_cycles=row["wait_start_cycles"], inputs_ready_cycles=row["inputs_ready_cycles"])
    if barrier is not None:
        end = barrier["end_us"]
        args.update(
            interval_start_cycles=barrier["cycles"],
            interval_end_cycles=barrier["end_cycles"],
        )
    yield {
        **base,
        "ts": start,
        **({"ph": "X", "dur": end - start} if start < end else {"ph": "i", "s": "t"}),
        "name": name,
        "args": {**args, "kind": INPUT_WAIT},
    }


def _handoff_region(row):
    if row["kind"] == "handoff_mix_arrival":
        peers = (name for lane, name in enumerate(("AIC", "AIV0", "AIV1")) if row["peer_lane_mask"] & (1 << lane))
        return "Wait for SSBUF arrival from " + " + ".join(peers)
    return _HANDOFF_REGIONS.get(row["kind"])


def _l2_function_label(row, kernel, region, task):
    kind = row["kind"]
    if kind == "handoff_load_binding":
        return f"Prepare {task}", f"GM · {region}"
    if kind in ("handoff_mix_arrival", "handoff_cube_progress"):
        return f"Wait {task}", region
    if kind == "handoff_wait_barrier":
        if kernel and row["cycles"] >= kernel["cycles"]:
            return f"Finish {task}", "HWTS completion wait"
        return None, "HWTS barrier wait"
    if kind == "handoff_signal_barrier" and kernel and row["cycles"] >= kernel["cycles"]:
        return f"Finish {task}", "HWTS signal"
    return None, region


def _function_events(row, lane, task, kernel, *, first_binding, l2):
    kind = row["kind"]
    function = _HANDOFF_FUNCTIONS[kind]
    duration = row["end_us"] - row["time_us"]
    region = _handoff_region(row)
    if kind == "handoff_load_binding":
        preloaded = kernel is not None and row["end_cycles"] <= kernel.get("row_begin_cycles", 0)
        region = "Preload next row binding" if preloaded else "Load row binding"
        # Without a preloaded binding, the worker reads flags/mix_delta and
        # initializes the row before the first binding call. Both edges are recorded.
        if (
            kernel is not None
            and "row_begin_cycles" in kernel
            and first_binding
            and kernel["row_begin_cycles"] < row["cycles"] <= kernel["kernel_start_cycles"]
        ):
            yield {
                **lane,
                "cat": "calendar_row_metadata",
                "ph": "X",
                "ts": kernel["row_begin_us"],
                "dur": row["time_us"] - kernel["row_begin_us"],
                "name": (
                    f"Prepare {task} · GM · Read row flags and set up binding"
                    if l2
                    else f"{task} · GM access · Read row flags and set up binding · percounter_calendar_execute_lane"
                ),
                "args": {
                    "execution_sequence": row["execution_sequence"],
                    "worker_id": row["worker_id"],
                    "task_id": row["task_id"],
                    "block_index": row["block_index"],
                    "function": "percounter_calendar_execute_lane",
                    "operation_class": "GM access",
                    "start_cycles": kernel["row_begin_cycles"],
                    "end_cycles": row["cycles"],
                    "includes_local_setup": True,
                    **({"handoff_phase": f"Prepare {task}"} if l2 else {}),
                },
            }
    group = _HANDOFF_CLASSES.get(kind)
    label = f"{region} · {function}" if region else function
    if group:
        label = f"{group} · {label}"
    phase = None
    if kind == "handoff_wait_barrier" and kernel and row["end_cycles"] <= kernel["kernel_start_cycles"]:
        # The interval may include both signal and wait on the input path.
        phase = f"Wait {task}" if l2 else None
        label = "HWTS input barrier"
        function = None
    elif l2:
        phase, label = _l2_function_label(row, kernel, region, task)
        if kind == "handoff_wait_barrier" and (kernel is None or row["cycles"] < kernel["cycles"]):
            # Both wait-only and signal-and-wait input paths use this event kind.
            function = None
    yield {
        **lane,
        "cat": "calendar_handoff_function",
        **({"ph": "X", "dur": duration} if duration else {"ph": "i", "s": "t"}),
        "ts": row["time_us"],
        "name": f"{phase or task} · {label}",
        "args": {
            **row,
            **({"function": function} if function else {}),
            **({"operation_class": group} if group else {}),
            **({"handoff_phase": phase} if phase else {}),
        },
    }


def _execution_key(row):
    return row["execution_sequence"], row["worker_id"], row["task_id"], row["block_index"]


def _index_task_records(records, l2):
    row_entries = {_execution_key(r): r for r in records if r["kind"] == "kernel_end"}
    first_binding = {}
    input_barriers = {}
    explicit_markers = set()
    for record in records:
        if record["kind"] == "handoff_load_binding":
            key = _execution_key(record)
            first_binding[key] = min(first_binding.get(key, record["cycles"]), record["cycles"])
        elif l2 and record["kind"] in ("row_begin", "inputs_ready"):
            explicit_markers.add((_execution_key(record), record["kind"], record["cycles"]))
        elif l2 and record["kind"] == "handoff_wait_barrier":
            key = _execution_key(record)
            kernel = row_entries.get(key)
            # Both observations share a start. The outer clock is read after
            # readiness confirmation, including its profiling overhead.
            if (
                kernel is not None
                and kernel.get("wait_source") == "hardware_barrier"
                and kernel["wait_start_cycles"] == record["cycles"]
                and kernel["inputs_ready_cycles"] <= record["end_cycles"] <= kernel["kernel_start_cycles"]
            ):
                input_barriers[key] = record
    return row_entries, first_binding, input_barriers, explicit_markers


def _task_marker_label(task, kind, l2):
    if l2:
        if kind in ("kernel_end", "completion_issue", "local_retired"):
            return f"Finish {task} · {_LABELS[kind]}"
        if kind == "row_begin":
            return f"Begin processing {task} on this core"
        if kind == "inputs_ready":
            return f"Inputs ready for {task}"
    return f"{task} · {_LABELS[kind]}"


def _compact_checkpoints(row, task, lane, seen):
    key = _execution_key(row)
    for marker in ("row_begin", "inputs_ready"):
        cycles = row.get(f"{marker}_cycles")
        if cycles is None or (key, marker, cycles) in seen:
            continue
        seen.add((key, marker, cycles))
        args = {k: row[k] for k in ("execution_sequence", "worker_id", "task_id", "block_index")}
        yield {
            **lane,
            "cat": "calendar_task_timing",
            "ph": "i",
            "s": "t",
            "ts": row[f"{marker}_us"],
            "name": _task_marker_label(task, marker, True),
            "args": {**args, "kind": marker, "cycles": cycles},
        }


def trace_events(capture, pid, task_name, *, level=2):
    """Draw calendar transitions on the cores executing them."""
    yield _meta(pid, "process_name", {"name": "Scheduler View"})
    yield _meta(pid, "process_sort_index", {"sort_index": 3})
    lanes = {}
    ranges = capture.get("boundary_records", [])
    for row in capture["records"] + ranges:
        worker = row["worker_id"]
        if worker not in lanes:
            name, order = worker_lane(row["cluster_index"], row["cluster_lane"])
            lanes[worker] = {"pid": pid, "tid": order + 1}
            yield _meta(pid, "thread_name", {"name": name}, order + 1)
            yield _meta(pid, "thread_sort_index", {"sort_index": order}, order + 1)
    l2 = level == 2
    for event in _boundary_events(ranges, lanes):
        if l2:
            mechanism = "HWTS " if event["args"]["kind"] in ("sync_all_issued", "sync_all_received") else ""
            event["name"] = f"Calendar boundary · {mechanism}{event['name']}"
            event["args"] = {**event["args"], "handoff_phase": "Calendar boundary"}
        yield event
    rows_by_execution = defaultdict(list)
    deferred_by_group = defaultdict(dict)

    row_entries, first_binding, input_barriers, explicit_markers = _index_task_records(capture["records"], l2)
    for row in capture["records"]:
        worker = row["worker_id"]
        kind = row["kind"]
        key = _execution_key(row)
        task = f"{task_name(row['task_id'])} [{row['block_index']}]"
        kernel = row_entries.get(key)
        if kind in _HANDOFF_FUNCTIONS:
            if row is input_barriers.get(key):
                continue
            yield from _function_events(
                row,
                lanes[worker],
                task,
                kernel,
                first_binding=not capture["dropped"] and row["cycles"] == first_binding.get(key),
                l2=l2,
            )
            continue
        if "wait_start_us" in row:
            barrier = input_barriers.get(key) if kind == "kernel_end" else None
            yield from _observed_wait_events(row, lanes[worker], task, l2=l2, barrier=barrier)
        if l2:
            yield from _compact_checkpoints(row, task, lanes[worker], explicit_markers)
        if kind in _DEFER_EVENTS:
            deferred_by_group[row["execution_sequence"], row["deferred_group"]][kind] = row
        if kind not in _DEFER_EVENTS or kind == "defer_registered":
            rows_by_execution[row["execution_sequence"], row["task_id"], row["block_index"], worker].append(row)
        yield {
            **lanes[worker],
            "cat": "calendar_task_timing",
            "ph": "i",
            "s": "t",
            "ts": row["time_us"],
            "name": _task_marker_label(task, kind, l2),
            "args": {**row, "role": _ROLES[row["cluster_lane"]]},
            **({"id": _defer_marker_id(row)} if kind in _DEFER_EVENTS else {}),
        }
    for rows in rows_by_execution.values():
        row = rows[0]
        args = {key: row[key] for key in ("execution_sequence", "task_id", "block_index", "block_count", "worker_id")}
        args["role"] = _ROLES[row["cluster_lane"]]
        for kind, label, start, end in _row_spans(rows, level in (3, 4)):
            yield {
                **lanes[row["worker_id"]],
                "cat": "calendar_task_timing",
                "ph": "X",
                "ts": start,
                "dur": end - start,
                "name": f"{task_name(row['task_id'])} [{row['block_index']}] · {label}",
                "args": {**args, "kind": kind},
            }
    yield from _deferred_flows(deferred_by_group, lanes)
    if capture.get("dropped") or capture.get("unmatched_deferred_updates"):
        yield from capture_status(capture, pid)


def _deferred_flows(deferred_by_group, lanes):
    for (sequence, group), stages in deferred_by_group.items():
        registered = stages.get("defer_registered")
        first_poll = stages.get("defer_poll_begin")
        if registered is None or first_poll is None or first_poll["time_us"] < registered["time_us"]:
            continue
        for row, phase in ((registered, "s"), (first_poll, "f")):
            yield {
                **lanes[row["worker_id"]],
                "cat": "calendar_defer",
                "ph": phase,
                "ts": row["time_us"],
                "name": "Deferred completion ownership",
                "id": f"calendar-defer/{sequence}/{group}",
                "bind_id": _defer_marker_id(row),
                **({"bp": "e"} if phase == "f" else {}),
                "args": {"execution_sequence": sequence, "deferred_group": group},
            }


def _handoff_checkpoints(capture, edges_by_sequence, kernel_ids, block_counts):
    by_worker = defaultdict(list)
    by_block = defaultdict(list)
    kernel_ends = {}
    for row in capture["records"]:
        sequence, task = row["execution_sequence"], row["task_id"]
        by_block[sequence, task, row["block_index"]].append(row)
        if row["kind"] in ("kernel_end", "completion_issue"):
            by_worker[sequence, row["worker_id"]].append(row)
        if row["kind"] == "kernel_end":
            kernel_ends[sequence, task] = max(kernel_ends.get((sequence, task), float("-inf")), row["time_us"])

    # Only a fully accounted set of credits includes a deferred producer's actual release.
    producers = {source for edges in edges_by_sequence.values() for source in edges}
    issued = _task_completion_issues(capture, by_block, producers, kernel_ids, block_counts)
    latest_return = {}
    latest_issue = {}
    for sequence, edges in edges_by_sequence.items():
        for pred, consumers in edges.items():
            for times, latest in ((kernel_ends, latest_return), (issued, latest_issue)):
                timestamp = times.get((sequence, pred))
                if timestamp is None:
                    continue
                for consumer in consumers:
                    key = sequence, consumer
                    if key not in latest or timestamp > latest[key][0]:
                        latest[key] = timestamp, pred

    return by_worker, latest_return, latest_issue


def _measured_spans_by_lane(measured, pid):
    spans = defaultdict(list)
    for event in measured:
        if event["pid"] == pid and event["ph"] == "X":
            args = event["args"]
            function = args.get("function")
            phase = args.get("handoff_phase", "Other measured")
            lane = spans[args["execution_sequence"], event["tid"]]
            lane.append(
                (
                    round(event["ts"] * 1000),
                    round((event["ts"] + event["dur"]) * 1000),
                    function or "",
                    args.get("operation_class", ""),
                    phase,
                )
            )
    return spans


def _exclusive_phase_ns(edges):
    # A measured task operation inside a calendar-wide barrier takes precedence.
    # Among nested task intervals use the more specific (shorter) observation.
    active = defaultdict(int)
    totals = defaultdict(int)
    previous = None
    for tick, priority, delta in sorted(edges):
        if active and tick != previous:
            totals[min(active)[-1]] += tick - previous
        active[priority] += delta
        if not active[priority]:
            del active[priority]
        previous = tick
    return totals


def _handoff_breakdown(spans, index, start, end):
    # Spans are in start order. Count the union so nesting never inflates the
    # observed wall time, including when two measurements cover the same call.
    remaining = []
    last_end = start
    previous_call = None
    totals = defaultdict(int)
    ends = {}
    crosses_boundary = False
    phase_edges = []
    for i in range(index, len(spans)):
        begin, finish, function, group, phase = spans[i]
        if begin >= end:
            break
        if finish <= start or begin == finish:
            continue
        crosses_boundary |= begin < start or finish > end
        left, right = max(start, begin), min(end, finish)
        priority = (phase == "Other measured", phase == "Calendar boundary", finish - begin, phase)
        phase_edges.extend(((left, priority, 1), (right, priority, -1)))
        call = function or group or "measured interval"
        if last_end < left:
            remaining.append((last_end, left, previous_call, call))
        if right > last_end:
            last_end = right
            previous_call = call
        for kind, name in (("function", function), ("operation", group)):
            if name:
                key = kind, name
                prior = ends.get(key, start)
                totals[key] += max(0, right - max(prior, left))
                ends[key] = max(prior, right)
    if last_end < end:
        remaining.append((last_end, end, previous_call, None))
    detail = {
        "function_inclusive_us": {n: ns / 1000 for (kind, n), ns in totals.items() if kind == "function"},
        "operation_inclusive_us": {n: ns / 1000 for (kind, n), ns in totals.items() if kind == "operation"},
        "outside_measured_slices_us": sum(b - a for a, b, _, _ in remaining) / 1000,
    }
    return detail, remaining, crosses_boundary, _exclusive_phase_ns(phase_edges)


def _unbracketed_regions(previous, current, start, end, remaining):
    """Partition the caller remainder at local clock observations, without assigning it to an unmeasured callee."""
    marks = []
    start_label = "kernel return" if previous is not None else "row begin"
    if previous is not None and "kernel_completion_us" in previous:
        marks.append(
            ("return to completion checkpoint", round(previous["kernel_completion_us"] * 1000), "completion checkpoint")
        )
    if previous is not None and "row_begin_us" in current:
        label = "advance to next row"
        marks.append((label, round(current["row_begin_us"] * 1000), "row begin"))
    marks.extend(
        (
            ("row setup to dispatch", round(current["dispatch_us"] * 1000), "dispatch"),
            ("dispatch to kernel start", end, "kernel start"),
        )
    )
    for label, stop, stop_label in marks:
        if not start <= stop <= end:
            raise ValueError("out-of-order local calendar handoff checkpoints")
        for a, b, before, after in remaining:
            left, right = max(a, start), min(b, stop)
            if left < right:
                begin_at = start_label if left == start else f"{before} end"
                end_at = stop_label if right == stop else f"{after} begin"
                yield label, left, right, begin_at, end_at
        start, start_label = stop, stop_label


def handoff_events(capture, edges_by_sequence, kernel_ids, block_counts, measured, pid, task_name):
    """Summarize each return-to-launch interval above its measured worker calls."""
    if capture["dropped"] or capture["unmatched_deferred_updates"]:
        return

    by_worker, latest_return, latest_issue = _handoff_checkpoints(capture, edges_by_sequence, kernel_ids, block_counts)
    covered = _measured_spans_by_lane(measured, pid)

    for (sequence, worker), records in by_worker.items():
        rows = sorted((r for r in records if r["kind"] == "kernel_end"), key=lambda r: r["kernel_start_us"])
        if not rows:
            continue
        # Control and predicate-skipped rows can issue DONE without running a kernel.
        executed = {(r["task_id"], r["block_index"]) for r in rows}
        non_kernel_done = sorted(
            r["time_us"]
            for r in records
            if r["kind"] == "completion_issue" and (r["task_id"], r["block_index"]) not in executed
        )
        first = rows[0]
        _, order = worker_lane(first["cluster_index"], first["cluster_lane"])
        tid = order + 1
        occupied = sorted(covered[sequence, tid])
        index = 0
        for position, current in enumerate(rows):
            previous = rows[position - 1] if position else None
            begin = previous["time_us"] if previous is not None else current.get("row_begin_us")
            if begin is None:
                continue
            start, end = round(begin * 1000), round(current["kernel_start_us"] * 1000)
            if start >= end:
                continue
            while index < len(occupied) and occupied[index][1] <= start:
                index += 1
            breakdown, remaining, crosses, phase_ns = _handoff_breakdown(occupied, index, start, end)
            key = sequence, current["task_id"]
            identity = {
                "execution_sequence": sequence,
                "worker_id": worker,
                "to_task": current["task_id"],
                "to_block": current["block_index"],
                "dispatch_us": current["dispatch_us"],
                "kernel_start_us": current["kernel_start_us"],
                **({"row_begin_us": current["row_begin_us"]} if "row_begin_us" in current else {}),
                **{key: current[key] for key in ("wait_source", "inputs_ready_us") if key in current},
            }
            target = f"{task_name(current['task_id'])} [{current['block_index']}]"
            duration = (end - start) / 1000
            identity.update(breakdown)
            origin = None
            if previous is None:
                name = f"Prepare {target}"
                identity["first_row_setup_us"] = duration
            else:
                origin = f"{task_name(previous['task_id'])} [{previous['block_index']}]"
                name = f"{origin} → {target}"
                identity.update(from_task=previous["task_id"], from_block=previous["block_index"], handoff_us=duration)
                if "kernel_completion_us" in previous:
                    identity["kernel_completion_us"] = previous["kernel_completion_us"]
            adjacent = (
                previous is not None
                and "row_index" in previous
                and current.get("row_index") == previous["row_index"] + 1
                and bisect_right(non_kernel_done, begin) == bisect_right(non_kernel_done, current["kernel_start_us"])
            )
            regions = _unbracketed_regions(previous, current, start, end, remaining)
            region_ns = defaultdict(int)
            caller_regions = []
            for label, left, right, begin_at, end_at in regions:
                region_ns[label] += right - left
                owner = _caller_phase(label, origin, target, current, adjacent)
                phase_ns[owner] += right - left
                caller_regions.append((owner, label, left, right, begin_at, end_at))
            identity["phase_exclusive_us"] = {owner: ns / 1000 for owner, ns in phase_ns.items()}
            identity["unbracketed_code_regions_us"] = {label: ns / 1000 for label, ns in region_ns.items()}
            if "row_index" in current:
                identity["unbracketed_enclosing_function"] = "percounter_calendar_execute_lane"
            # Remote checkpoints describe the DAG, not the function running on this worker.
            if key in latest_return:
                identity["predecessor_last_kernel_return_us"], identity["last_return_task"] = latest_return[key]
            if key in latest_issue:
                identity["predecessor_last_done_issue_us"], identity["last_done_task"] = latest_issue[key]
            # An independently measured slice can straddle a kernel boundary. Keep
            # it intact and attach the summary to an instant in that case.
            yield {
                "pid": pid,
                "tid": tid,
                "cat": "calendar_handoff",
                "ts": start / 1000,
                **({"ph": "i", "s": "t"} if crosses else {"ph": "X", "dur": duration}),
                "name": name,
                "args": identity,
            }
            if "row_index" in current and breakdown["outside_measured_slices_us"] > 1:
                yield from _caller_intervals(pid, tid, caller_regions, identity)


def _caller_phase(label, origin, target, current, adjacent):
    if origin and label == "return to completion checkpoint":
        return f"Finish {origin}"
    if origin and label == "advance to next row":
        return f"Finish {origin}" if adjacent else "Unresolved row transition"
    if origin and label == "row setup to dispatch" and "row_begin_us" not in current:
        return "Unresolved row transition"
    return f"Prepare {target}"


def _caller_intervals(pid, tid, regions, identity):
    for owner, label, left, right, begin_at, end_at in regions:
        args = {
            k: identity[k]
            for k in ("execution_sequence", "worker_id", "from_task", "from_block", "to_task", "to_block")
            if k in identity
        }
        function = "percounter_run_task" if label == "dispatch to kernel start" else "percounter_calendar_execute_lane"
        yield {
            "pid": pid,
            "tid": tid,
            "cat": "calendar_handoff_caller",
            "ph": "X",
            "ts": left / 1000,
            "dur": (right - left) / 1000,
            "name": f"{owner} · {begin_at} → {end_at} · {function}",
            "args": {
                **args,
                "function": function,
                "region": label,
                "handoff_phase": owner,
                "begin_at": begin_at,
                "end_at": end_at,
            },
        }


def _defer_marker_id(row):
    return f"calendar-defer/{row['execution_sequence']}/{row['deferred_group']}/{row['kind']}"


def _boundary_events(rows, lanes):
    ranges = defaultdict(dict)
    for row in rows:
        worker, kind = row["worker_id"], row["kind"]
        if kind == "calendar_exit_wait":
            yield {
                **lanes[worker],
                "cat": "calendar_boundary",
                "ph": "X",
                "ts": row["time_us"],
                "dur": row["end_us"] - row["time_us"],
                "name": _BOUNDARY_LABELS[kind],
                "args": {**row, "function": "percounter_calendar_wait_exit", "operation_class": "Notification wait"},
            }
            continue
        index = row["boundary"]
        ranges[row["execution_sequence"], worker, index][kind] = row
        yield {
            **lanes[worker],
            "cat": "calendar_boundary",
            "ph": "i",
            "s": "t",
            "ts": row["time_us"],
            "name": f"Boundary {index} · {_BOUNDARY_LABELS[kind]}",
            "args": row,
        }
    for (_sequence, worker, _index), stages in ranges.items():
        begin, end = stages.get("sync_all_issued"), stages.get("sync_all_received")
        if begin is not None and end is not None and begin["time_us"] < end["time_us"]:
            yield {
                **lanes[worker],
                "cat": "calendar_boundary",
                "ph": "X",
                "ts": begin["time_us"],
                "dur": end["time_us"] - begin["time_us"],
                "name": "SyncAll",
                "args": begin,
            }
