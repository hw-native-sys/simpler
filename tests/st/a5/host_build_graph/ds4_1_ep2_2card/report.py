# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify both ranks offline and export local dependencies and cross-rank notifications for simulation."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .graph import render
    from .verify import PHASES, check_exchange, traffic
else:
    from graph import render
    from verify import PHASES, check_exchange, traffic


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def nodes(deps, rank, names):
    result = []
    for task in deps["tasks"]:
        functions = list(dict.fromkeys(names[str(k)] for k in task["kernel_ids"] if k >= 0))
        result.append(
            dict(
                rank=rank,
                task=int(task["task_id"]),
                blocks=task["block_num"],
                kernel_ids=task["kernel_ids"],
                name=" + ".join(functions) or task.get("kind", "dummy"),
            )
        )
    # Recover allocation and dependency-only nodes that HBG lists only in edges.
    ids = {n["task"] for n in result}
    creators = {int(e["pred"]) for e in deps["edges"] if e["source"] == "creator"}
    for task_id in {int(e[k]) for e in deps["edges"] for k in ("pred", "succ")} - ids:
        result.append(dict(rank=rank, task=task_id, blocks=0, name="alloc" if task_id in creators else "dummy"))
    result.sort(key=lambda n: n["task"])
    by_id = {n["task"]: n for n in result}
    # PyPTO deduplicates notify and wait kernels. Identify their stage from the preceding send.
    for edge in deps["edges"]:
        pred, succ = by_id[int(edge["pred"])], by_id[int(edge["succ"])]
        if pred["name"].startswith("dispatch_push") and succ["name"] in ("combine_notify", "combine_wait"):
            succ["kernel"] = succ["name"]
            succ["name"] = "dispatch_publish_epoch" if succ["kernel"] == "combine_notify" else "dispatch_wait"
    return result


def communication(tasks):
    """Match each notification to its peer wait completion by layer order and source rank."""
    layers = [(key, i) for key, (count, *_) in PHASES.items() for i in range(count)]
    links = []
    volumes = {(v["model"], v["stage"], v["src"]): v for v in traffic()}
    for op, push, notify, wait, receive in (
        ("dispatch", "dispatch_push", "dispatch_publish_epoch", "dispatch_wait", "dispatch_gather"),
        ("combine", "combine_scatter", "combine_notify", "combine_wait", "combine_reduce"),
    ):
        for src in (0, 1):
            dst = 1 - src
            sends = [n for n in tasks[src] if n["name"].startswith(push)]
            signals = [n for n in tasks[src] if n["name"].startswith(notify)]
            consumers = [n for n in tasks[dst] if n["name"].startswith(receive)]
            if len(consumers) != len(layers):
                raise ValueError(f"Expected one {receive} task per layer")
            waits = [n for n in tasks[dst] if n["name"].startswith(wait)]
            if len(waits) != len(layers) * 2 or len(sends) != len(layers) or len(signals) != len(layers):
                raise ValueError(
                    f"{op} rank {src} send/notify/wait counts do not match the layer count "
                    f"({len(sends)}/{len(signals)}/{len(waits)})"
                )
            for i, (model, layer) in enumerate(layers):
                volume = volumes[model, op, src]
                links.append(
                    dict(
                        model=model,
                        rows=volume["rows_per_layer"],
                        payload_bytes=volume["data_bytes_per_layer"],
                        metadata_bytes=volume["metadata_bytes_per_layer"],
                        signal_bytes=volume["signal_bytes_per_layer"],
                        layer=layer,
                        stage=op,
                        src=src,
                        dst=dst,
                        send=sends[i]["task"],
                        notify=signals[i]["task"],
                        wait=waits[i * 2 + src]["task"],
                        consumer=consumers[i]["task"],
                    )
                )
    for link in links:
        other = tasks[link["dst"]]
        peer = next(n for n in other if n["task"] == link["wait"])
        peer["wait_for_rank"] = link["src"]
    for rank_tasks in tasks:
        for task in rank_tasks:
            if task["name"] in ("dispatch_wait", "combine_wait") and "wait_for_rank" not in task:
                task.setdefault("kernel", task["name"])
                task["name"] += "_local_skip"
    return links


def label_l2(filename, tasks, rank=None):
    # Label shared kernels by stage using their predecessors and retain the original kernel names.
    aliases = {(n["rank"], n["task"]): (n["kernel"], n["name"]) for group in tasks for n in group if "kernel" in n}
    document = json.loads(filename.read_text())
    for event in document["traceEvents"]:
        args = event.get("args", {})
        task_id = args.get("taskId")
        if task_id is None:
            continue
        key = (args.get("rank", rank), int(task_id))
        if key in aliases:
            old, label = aliases[key]
            if old in event.get("name", ""):
                args["device_kernel"] = old
                event["name"] = event["name"].replace(old, label)
    dump(filename, document)


def merge_l2(traces, out, links):
    """Bound the clock offset by message order, assuming a constant offset during this step."""
    records = [json.loads(path.read_text()) for path in traces]
    starts = [{}, {}]
    for rank, doc in enumerate(records):
        for event in doc["traceEvents"]:
            args = event.get("args", {})
            if event.get("pid") != 4 or event["ph"] != "X" or "kernel-duration-us" not in args:
                continue
            # Use the kernel start time to exclude scheduling delays.
            begin = event["ts"] + event["dur"] - args["kernel-duration-us"]
            key = (int(args["taskId"]), int(args["block_idx"]))
            starts[rank][key] = min(starts[rank].get(key, begin), begin)

    lower, upper = [], []
    for link in links:
        src, dst = link["src"], link["dst"]
        # Each notify block targets one rank. All peer gather or reduce blocks depend on wait completion.
        sent = starts[src][link["notify"], dst]
        seen = min(t for (tid, _), t in starts[dst].items() if tid == link["consumer"])
        if src == 0:
            lower.append(sent - seen)
        else:
            upper.append(seen - sent)
    lo, hi = round(max(lower), 6), round(min(upper), 6)
    if lo > hi:
        raise ValueError(f"Inconsistent cross-rank timing. Lower offset bound {lo} exceeds upper bound {hi}")
    offset = round((lo + hi) / 2, 6)
    alignment = {
        "method": "notify_start_before_peer_consumer_start",
        "assumption": "constant clock offset during this step",
        "constraints": len(links),
        "rank1_offset_us": offset,
        "offset_interval_us": [lo, hi],
        "half_width_us": round((hi - lo) / 2, 6),
        "cross_domain_latency_available": False,
    }
    events = []
    for rank, doc in enumerate(records):
        shift = max(0, offset if rank == 1 else -offset)
        for e in doc["traceEvents"]:
            e["pid"] = int(e["pid"]) + 1000 * rank
            if "ts" in e:
                e["ts"] = round(e["ts"] + shift, 6)
            if e["ph"] == "M" and e["name"] == "process_name":
                e["args"]["name"] = f"Rank {rank} / {e['args']['name']}"
            if e["ph"] == "M" and e["name"] == "process_sort_index":
                e["args"]["sort_index"] += 1000 * rank
            for field in ("id", "bind_id"):
                if field in e:
                    e[field] = f"r{rank}:{e[field]}"
            events.append(e)
    dump(out / "ep2-L2.json", {"traceEvents": events, "metadata": alignment})
    save_workers(events, out, alignment)
    return alignment


def save_workers(events, out, alignment):
    # Keep all kernel intervals in both Worker Views so stragglers remain visible in the compact trace.
    worker = []
    for event in events:
        if event["pid"] not in (4, 1004):
            continue
        if event["ph"] == "M":
            worker.append(event)
        elif event["ph"] == "X" and "kernel-duration-us" in event.get("args", {}):
            args = event["args"]
            short = {k: args[k] for k in ("taskId", "block_idx", "block_num", "cluster_lane", "kernel-duration-us")}
            worker.append({**event, "args": short})
    dump(out / "ep2-workers.json", {"traceEvents": worker, "metadata": alignment})


def convert(tool, source, target, names, *options):
    with target.with_suffix(".log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "simpler_setup.tools." + tool,
                source,
                "--func-names",
                names,
                "--output",
                target,
                *options,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def read_capture(directory, mode, program_id):
    run = json.loads((directory / "run.json").read_text())
    if run.get("capture") != mode:
        raise ValueError(f"Expected a {mode} capture in {directory}")
    if not program_id or run.get("program_id") != program_id:
        raise ValueError(f"{directory} does not match the prepared program")
    return run


def l2_summary(records, deps, rank):
    meta = records["metadata"]
    collection = meta["collection"]
    end = collection["execution_end"]
    if records["chip_swimlane_level"] != 2:
        raise ValueError(f"Rank {rank} requires an L2 capture")
    if (
        collection["verdict"] != "published"
        or not collection["processing_complete"]
        or not collection["metadata_complete"]
        or end["status"]
        or end["dropped_records"]
        or records["calendar_task_events"]["dropped"]
        or any(collection[k] for k in ("not_received_buffers", "unpublished_loss", "transport_retired_records"))
    ):
        raise ValueError(f"Rank {rank} has incomplete L2 records")

    blocks = records["aicore_tasks"]
    clock = meta["clock_freq_hz"]
    types = meta["core_types"]
    if not blocks or clock <= 0 or any(not 0 <= b[0] < len(types) or not 0 < b[3] <= b[4] for b in blocks):
        raise ValueError(f"Rank {rank} has invalid L2 worker or timing data")
    # MIX members share a block index. Count the AIC and both AIV slots independently.
    expected = Counter(
        (int(task["task_id"]), block, task["block_num"], "aic" if slot == 0 else "aiv")
        for task in deps["tasks"]
        for slot, kernel in enumerate(task["kernel_ids"])
        if kernel >= 0
        for block in range(task["block_num"])
    )
    actual = Counter((b[1], b[6], b[7], types[b[0]]) for b in blocks)
    if actual != expected:
        raise ValueError(
            f"Rank {rank} block or core type mismatch "
            f"({sum((expected - actual).values())} missing, {sum((actual - expected).values())} extra)"
        )
    return dict(
        rank=rank,
        wall_us=(max(b[4] for b in blocks) - min(b[3] for b in blocks)) * 1e6 / clock,
        tasks=len({b[1] for b in blocks}),
        executions=len(blocks),
        workers=len({b[0] for b in blocks}),
        executions_by_core_type=Counter(types[b[0]] for b in blocks),
    )


def report(program, graph, timing, out):
    meta = json.loads((program / "program.json").read_text())
    reference = read_capture(graph, "graph", meta["program_id"])
    if timing is not None:
        run = read_capture(timing, "l2", meta["program_id"])
        for key in ("accepted_ids", "accepted_counts", "first_query_positions"):
            if run[key] != reference[key]:
                raise ValueError(f"{key} differs between the graph and L2 captures")
    out.mkdir(parents=True, exist_ok=False)
    names = out / "kernel_names.json"
    dump(names, {"callable_id_to_name": meta["names"], "orchestrator_name": meta["model"]})
    tasks = []
    edges = []
    captures = []
    checks = {"graph": check_exchange(graph)}
    for rank in (0, 1):
        target = out / f"rank{rank}"
        target.mkdir(exist_ok=True)
        (deps_path,) = (graph / f"rank{rank}").rglob("deps.json")
        data = json.loads(deps_path.read_text())
        tasks.append(nodes(data, rank, meta["names"]))
        pairs = sorted({(int(e["pred"]), int(e["succ"])) for e in data["edges"]})
        edges.extend(dict(rank=rank, pred=a, succ=b) for a, b in pairs)
        convert("deps_viewer", deps_path, target / "deps.txt", names, "--format", "text")
        captures.append((target, deps_path, data))
    links = communication(tasks)
    rows = traffic()
    size = sum(r["total_bytes"] for r in rows)
    if size != sum(k["payload_bytes"] + k["metadata_bytes"] + k["signal_bytes"] for k in links):
        raise ValueError("Traffic totals by task and by stage differ")
    dump(out / "ep2-deps.json", {"tasks": tasks, "local_edges": edges, "notify_to_wait_completion": links})
    if shutil.which("dot"):
        render(tasks, edges, links, out / "ep2-deps.html")
    else:
        print("Graphviz dot unavailable. See ep2-deps.json for dependencies.", file=sys.stderr)
    with (out / "traffic.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        program_id=meta["program_id"],
        graph_devices=reference["devices"],
        accepted_counts=reference["accepted_counts"],
        first_query_positions=reference["first_query_positions"],
        validated_rows=checks,
        cross_rank_links=len(links),
        bytes=size,
    )
    if timing is not None:
        checks["l2"] = check_exchange(timing)
        summaries, traces = [], []
        for rank, (target, deps_path, data) in enumerate(captures):
            (records_path,) = (timing / f"rank{rank}").rglob("chip_swimlane_records.json")
            records = json.loads(records_path.read_text())
            summaries.append(l2_summary(records, data, rank))
            traces.append(target / "L2.json")
            convert("swimlane_converter", records_path, traces[-1], names, "--deps-json", deps_path)
            label_l2(traces[-1], tasks, rank)
        result["alignment"] = merge_l2(traces, out, links)
        result.update(l2_devices=run["devices"], timing=summaries)
    dump(out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "graph", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--l2", type=Path)
    args = parser.parse_args()
    report(args.program, args.graph, args.l2, args.out)
