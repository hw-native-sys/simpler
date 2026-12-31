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

# A primary role is not a claim that a kernel performs no other work.
# Inspect mixed kernels for embedded preparation separately from their graph role.
COMPUTE = {1, 14, 17, 18, 20, 26, 60, 61, 101, 104, 130, 131, 132, 134, 136, 137, 138, 201, 234, 238, *range(244, 253)}
ROLES = {
    **dict.fromkeys(COMPUTE, "compute"),
    **dict.fromkeys((62, 216, 221, 226, 229), "communication"),
    218: "copy",
    219: "directory",
    232: "bind",
}
KINDS = ("copy", "directory", "bind", "communication", "compute", "unclassified")


def capture_counts(work):
    """Count one node per L3 task slot, even for grouped dispatches to many Devices."""
    work = Path(work)
    groups, dispatches, runs = {}, set(), set()
    per_device, kinds, blocks = Counter(), Counter(), Counter()
    by_kernel = {}
    identities = {path.parent for path in work.rglob("dispatch_identity.json")}
    if identities != {path.parent for path in work.rglob("deps.json")}:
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
            if len(kernels) != 1:
                raise ValueError(f"missing or ambiguous kernel identity at {path}")
            kernel = kernels.pop()
            count = task.get("block_num")
            if type(count) is not int or count <= 0:
                raise ValueError(f"invalid block_num at {path}")
            kind = ROLES.get(kernel, "unclassified")
            kinds[kind] += 1
            blocks[kind] += count
            entry = by_kernel.setdefault(str(kernel), dict(role=kind, tasks=0, blocks=0))
            entry["tasks"] += 1
            entry["blocks"] += count
    if not groups or any(members != set(range(size)) for size, members in groups.values()):
        raise ValueError(f"incomplete dispatch capture at {work}")
    return dict(
        runs=len(runs),
        next_level=len(groups),
        dispatches=len(dispatches),
        tasks=sum(per_device.values()),
        tasks_per_device=dict(sorted(per_device.items())),
        ordered_devices=[device_order[rank] for rank in sorted(device_order)],
        blocks=sum(blocks.values()),
        blocks_by_role=dict(blocks),
        by_kernel=by_kernel,
        **{kind: kinds[kind] for kind in KINDS},
    )


def verify_routed_sends(events, *, device, sender, receiver, sources, workspace, notify_slot):
    """Check one K136 external routed pair against ordered packed offsets and the receiver arena."""
    if len(events) != 3 or len(sources) != 3:
        raise ValueError("expected three routed transfers")
    if len(set(sources)) != 3 or sender == receiver:
        raise ValueError("invalid external packed sources")
    notify = workspace + 11968 + 8 * notify_slot
    if workspace < 0 or workspace % 64 or not 0 <= notify_slot < 32 or notify >= 1 << 32:
        raise ValueError("invalid K136 notification offset")
    for slot, (event, source) in enumerate(zip(events, sources, strict=True)):
        fields = dict(
            core_id=sender,
            pe_id=0,
            src_device_id=device,
            src_core=sender,
            dst_device_id=device,
            dst_core=receiver,
            src_offset=source,
            dst_offset=workspace + 16384 + 1024 * slot,
            rows=1,
            row_bytes=1024,
            dst_counter_offset=notify,
            notify_op="add_bytes",
            notify_bytes=1024,
            phases=["submit", "begin", "complete"],
        )
        for key, expected in fields.items():
            if event[key] != expected:
                raise ValueError(f"K136 slot {slot} {key}: {event[key]} != {expected}")
    return sum(event["notify_bytes"] for event in events)


def single_dispatch(counts, devices):
    return (
        counts["host_submissions"] == counts["runs"] == counts["next_level"] == counts["completion_waits"] == 1
        and counts["dispatches"] == len(devices)
        and counts["ordered_devices"] == list(devices)
        and len(set(devices)) == len(devices)
    )


def host_counts(path):
    """Report completed Worker calls within a single observation scope."""
    data = json.loads(path.read_text())
    operations = Counter(row["op"] for row in data["events"])
    copies = [row for row in data["events"] if row["op"] == "h2d"]
    cores = data["sram"]
    if any(core["high_water"] > core["capacity"] for core in cores.values()):
        raise ValueError(f"SRAM capacity exceeded at {path}")
    return dict(
        host_submissions=operations["submit"],
        completion_waits=operations["wait"],
        grouped=operations["submit_next_level_group"],
        singles=operations["submit_next_level"],
        h2d_calls=len(copies),
        h2d_bytes=sum(row["nbytes"] for row in copies),
        h2d_ns=sum(row["elapsed_ns"] for row in copies),
        gm_h2d_bytes=sum(row["nbytes"] for row in copies if row["memory"] == "gm"),
        gm_tensor_views=data["gm"].get("tensor", 0),
        unmatched_addresses=data["unknown"],
        sram_high_water=max((core["high_water"] for core in cores.values()), default=None),
        sram_per_core=cores,
    )


def synchronization_counts(directory, dispatches):
    """Count complete Group rounds across Devices once for a capture root."""
    from simpler_setup.tools.wse.group_trace import generate_group_trace  # noqa: PLC0415

    if not any(directory.rglob("wse_barriers.*.jsonl")):
        return dict(barrier_rounds=None, block_rounds=None)
    metadata = generate_group_trace(directory)["metadata"]
    if metadata["status"] != "complete" or metadata["dispatches"] != dispatches:
        raise ValueError(f"incomplete synchronization capture at {directory}")
    return {field: metadata[field] for field in ("barrier_rounds", "block_rounds")}


def summarize(path):
    evidence = json.loads((path / "evidence.json").read_text())
    counts = capture_counts(path)
    counts.update(host_counts(path / "measurement.json"))
    counts.update(synchronization_counts(path / "capture", counts["dispatches"]))
    if counts["next_level"] != counts["grouped"] + counts["singles"]:
        raise ValueError("Host and captured node counts differ")
    if any(counts[key] != evidence[key] for key in ("host_submissions", "runs", "next_level", "completion_waits")):
        raise ValueError("runner and captured dispatch counts differ")
    checks = evidence["checks"]
    if not checks or set(checks) != set(evidence["output_names"]):
        raise ValueError("missing output checks")
    return dict(
        case=evidence["case"],
        profile=evidence["runtime_sha256"],
        placements=evidence["stage_placements"],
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
            "runs",
            "next_level",
            "dispatches",
            "completion_waits",
            *KINDS,
            "tasks",
            "blocks",
            "h2d_calls",
            "h2d_bytes",
            "h2d_ns",
            "gm_h2d_bytes",
            "gm_tensor_views",
            "sram_high_water",
            "barrier_rounds",
            "block_rounds",
        )
        delta = {
            field: after[field] - before[field] if None not in (before[field], after[field]) else None
            for field in fields
        }
        report = dict(before=before, after=after, delta=delta)
        lines = ["| Metric | Before | After | Delta |", "| --- | ---: | ---: | ---: |"]
        for key in fields:
            change = "unverified" if delta[key] is None else f"{delta[key]:+d}"
            lines.append(f"| {key} | {before[key]} | {after[key]} | {change} |")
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
    if not before["golden"] or not after["golden"]:
        raise SystemExit("Golden checks failed")
    if after["case"] == "l0_swa" and not single_dispatch(after, after["ordered_devices"]):
        raise SystemExit("Basic L0 requires a single grouped dispatch")


if __name__ == "__main__":
    main()
