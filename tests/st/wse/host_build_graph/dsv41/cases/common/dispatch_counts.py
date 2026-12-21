# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare complete HBG invocations using the runner evidence and depgen captures."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def capture_counts(work):
    """Count one node per L3 task slot, even for grouped dispatches to many Devices."""
    work = Path(work)
    groups, dispatches, runs = {}, set(), set()
    per_device, kinds = Counter(), Counter()
    identities = {path.parent for path in work.glob("capture*/**/dispatch_identity.json")}
    if identities != {path.parent for path in work.glob("capture*/**/deps.json")}:
        raise ValueError(f"unmatched dispatch and dependency evidence at {work}")
    device_order = {}
    for directory in sorted(identities):
        path = directory / "dispatch_identity.json"
        identity = json.loads(path.read_text())
        run = (identity["owner_instance_id"], identity["run_id"])
        runs.add(run)
        node = (*run, identity["task_slot"])
        size, members = groups.setdefault(node, (identity["group_size"], set()))
        member = identity["group_index"]
        if size != identity["group_size"] or member in members:
            raise ValueError(f"duplicate or inconsistent group member at {path}")
        members.add(member)
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        if device_order.setdefault(identity["chip_rank"], device) != device:
            raise ValueError(f"inconsistent physical Device at {path}")
        key = (*run, device, identity["endpoint_dispatch_id"])
        if key in dispatches:
            raise ValueError(f"duplicate dispatch at {path}")
        dispatches.add(key)
        tasks = json.loads(path.with_name("deps.json").read_text())["tasks"]
        if not tasks or len({str(t["task_id"]) for t in tasks}) != len(tasks):
            raise ValueError(f"missing or duplicate tasks at {path}")
        per_device[device] += len(tasks)
        for task in tasks:
            kernels = {k for k in task["kernel_ids"] if k >= 0}
            if not kernels:
                raise ValueError(f"missing kernel identity at {path}")
            # These DSv41 IDs identify the shared row-copy and address-directory entries.
            kinds["copy" if kernels == {218} else "directory" if kernels == {219} else "compute"] += 1
    if not groups or any(members != set(range(size)) for size, members in groups.values()):
        raise ValueError(f"incomplete dispatch capture at {work}")
    return dict(
        runs=len(runs),
        next_level=len(groups),
        dispatches=len(dispatches),
        tasks=sum(per_device.values()),
        tasks_per_device=dict(sorted(per_device.items())),
        ordered_devices=[device_order[rank] for rank in sorted(device_order)],
        copy=kinds["copy"],
        directory=kinds["directory"],
        compute=kinds["compute"],
    )


def single_dispatch(counts, devices):
    return (
        counts["host_submissions"] == counts["runs"] == counts["next_level"] == counts["completion_waits"] == 1
        and counts["dispatches"] == len(devices)
        and set(counts["tasks_per_device"]) == set(devices)
    )


def summarize(path):
    evidence = json.loads((path / "evidence.json").read_text())
    counts = capture_counts(path)
    for field in ("host_submissions", "completion_waits"):
        counts[field] = evidence[field]
    if counts["runs"] != evidence["runs"] or counts["next_level"] != evidence.get("next_level", counts["next_level"]):
        raise ValueError("runner and captured dispatch counts differ")
    checks = evidence["checks"]
    if not checks or set(checks) != set(evidence["output_names"]):
        raise ValueError("missing output checks")
    return dict(
        case=evidence["case"],
        profile=evidence["runtime_sha256"],
        placements=evidence.get("stage_placements"),
        expected_sha256=sha256((path / "expected.npz").read_bytes()).hexdigest(),
        path=str(path),
        golden=all(row["passed"] for row in checks.values()),
        **counts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        before, after = summarize(args.before), summarize(args.after)
        for field in ("case", "profile", "ordered_devices", "placements", "expected_sha256"):
            if before[field] != after[field]:
                raise ValueError(f"{field} differs between captures")
        fields = (
            "host_submissions",
            "next_level",
            "dispatches",
            "completion_waits",
            "copy",
            "directory",
            "compute",
            "tasks",
        )
        delta = {field: after[field] - before[field] for field in fields}
        report = dict(before=before, after=after, delta=delta)
        lines = ["| Metric | Before | After | Delta |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {k} | {before[k]} | {after[k]} | {delta[k]:+d} |" for k in fields]
        lines += [
            f"| Golden | {before['golden']} | {after['golden']} | |",
            "",
            f"Evidence in `{args.before}` and `{args.after}`.",
        ]
    except (KeyError, OSError, ValueError) as exc:
        report = dict(unverified=str(exc))
        lines = [f"Unverified — {exc}"]
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    if "unverified" in report:
        raise SystemExit(lines[0])


if __name__ == "__main__":
    main()
