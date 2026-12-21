# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Associate Serving steps with native runs using recorded submit identities."""

import argparse
import copy
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .strace_timing import _PIPELINE_IDENTITY_FIELDS

NATIVE_IDENTITY = ("os_pid", "host_invocation", *_PIPELINE_IDENTITY_FIELDS)


def _required(record, fields):
    if not isinstance(record.get("session_id"), str) or not record["session_id"]:
        raise ValueError("step/run evidence lacks a session identity")
    if not all(type(record.get(field)) is int and record[field] >= 0 for field in fields):
        raise ValueError("step/run evidence lacks integer identity fields")


def _mapping(records):
    engines = {}
    submissions = {}
    for record in records:
        kind = record.get("record_kind")
        if kind == "engine_step":
            _required(record, ("engine_pid", "step_id"))
            key = record["session_id"], record["step_id"]
            if key in engines and engines[key] != record["engine_pid"]:
                raise ValueError("ambiguous Engine origin for a step")
            engines[key] = record["engine_pid"]
        elif kind == "step_run_submit":
            _required(record, ("l3_pid", "step_id", "run_id", "native_worker_namespace", "pypto_dispatch_id"))
            key = record["session_id"], record["l3_pid"], record["run_id"]
            if key in submissions and any(
                submissions[key][k] != record[k] for k in ("step_id", "native_worker_namespace", "pypto_dispatch_id")
            ):
                raise ValueError("ambiguous submit identity for a native run")
            submissions[key] = record
        else:
            raise ValueError("unknown step/run evidence record kind")
    mappings = []
    for record in submissions.values():
        engine = engines.get((record["session_id"], record["step_id"]))
        if engine is not None:
            mappings.append(dict(record, engine_pid=engine))
    return mappings


def step_run_label(label, args):
    runs = args.get("correlated_run_ids")
    if not runs or args.get("correlation_session_id") is None:
        return label
    label = re.sub(r"^(?:step\d+ / )?run\d+ ", "", label)
    label = re.sub(r"^step\d+ ", "", label)
    return f"step{args['step_id']} / " + ",".join(f"run{run}" for run in runs) + " " + label


def _clear_annotation(event):
    args = event["args"]
    if "correlation_original_name" not in args:
        return
    event["name"] = args.pop("correlation_original_name")
    if args.pop("correlation_added_step_id", False):
        args.pop("step_id", None)
    for field in ("correlated_run_ids", "correlated_run_id", "correlation_session_id", "correlation_evidence"):
        args.pop(field, None)


def _annotate(event, choices):
    if not choices:
        return
    args = event["args"]
    sessions = {record["session_id"] for record in choices}
    steps = {record["step_id"] for record in choices}
    if len(sessions) != 1 or len(steps) != 1:
        raise ValueError("ambiguous event step/run association")
    step = next(iter(steps))
    for key in ("step", "step_id"):
        if args.get(key) is not None and args[key] != step:
            raise ValueError("recorded submission contradicts event step identity")
    runs = sorted({record["run_id"] for record in choices})
    args["correlation_added_step_id"] = "step_id" not in args
    args.update(
        step_id=step,
        correlated_run_ids=runs,
        correlation_session_id=next(iter(sessions)),
        correlation_evidence="Engine StepCommand.step_id and recorded returned native handle run ID",
    )
    if len(runs) == 1:
        args["correlated_run_id"] = runs[0]
    else:
        args.pop("correlated_run_id", None)
    original_name = args.setdefault("correlation_original_name", event["name"])
    event["name"] = step_run_label(original_name, args)


def correlate_host_steps(source, records) -> dict[str, Any]:
    """Join recorded identities without using timestamps, offsets or submission ordinals."""
    trace = copy.deepcopy(source)
    trace["traceEvents"] = [
        e for e in trace["traceEvents"] if e.get("cat") not in {"host_flow", "host_result_observation"}
    ]
    trace.setdefault("metadata", {}).pop("host_flows", None)
    for event in trace["traceEvents"]:
        args = event.get("args", {})
        if event.get("id") == args.get("host_block_id"):
            event.pop("id", None)
        for field in ("host_block_id", "incoming_dependencies", "outgoing_dependencies"):
            args.pop(field, None)
    mappings = _mapping(records)
    run_index = defaultdict(list)
    engine_index = defaultdict(list)
    serving_index = defaultdict(list)
    for record in mappings:
        run_index[record["l3_pid"], record["run_id"]].append(record)
        engine_index[record["engine_pid"], record["step_id"]].append(record)
        serving_index[record["l3_pid"], record["step_id"]].append(record)
    native_index = defaultdict(list)
    for native in trace.get("metadata", {}).get("host_async", {}).get("runs", []):
        choices = run_index.get((native.get("completion_pid"), native.get("run_id")), [])
        if all(type(native.get(k)) is int for k in NATIVE_IDENTITY):
            native_index[tuple(native[k] for k in NATIVE_IDENTITY)].extend(choices)
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        args = event.setdefault("args", {})
        _clear_annotation(event)
        if args.get("source_event_name", event["name"]).startswith("ext."):
            continue
        pid = args.get("os_pid", event["pid"])
        choices = []
        if all(type(args.get(k)) is int for k in NATIVE_IDENTITY):
            choices = native_index.get(tuple(args[k] for k in NATIVE_IDENTITY), [])
        elif args.get("run_id") is not None:
            choices = run_index.get((pid, args["run_id"]), [])
        else:
            step = args.get("step_id") if args.get("step_id") is not None else args.get("step")
            choices = engine_index.get((pid, step), []) or serving_index.get((pid, step), [])
        _annotate(event, choices)
    trace.setdefault("metadata", {})["step_run_correlation"] = dict(
        mappings=mappings,
        identity="session + Engine step and L3 PID/native handle run",
        association_method="explicit submission records",
        timestamp_matching=False,
    )
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for path in args.records for line in path.read_text().splitlines() if line.strip()]
    result = correlate_host_steps(json.loads(args.input.read_text()), records)
    stream = args.output.open("x")
    try:
        with stream:
            json.dump(result, stream, separators=(",", ":"))
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
