# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Render one Simpler WSE dispatch (or one rank folder) as a self-contained report."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from capture import checked_dispatch, read, require, topology


def summarize(rank):
    edges = rank["edges"]
    tasks = rank["tasks"]
    by_id = {t["id"]: t for t in tasks}
    by_dest = {t["id"]: [] for t in tasks}
    level3 = rank["level"] >= 3
    for edge in edges:
        by_dest[edge["b"]].append(edge)
        blocks = by_id[edge["b"]]["blocks"]
        if level3 and edge["complete"]:
            edge["miss_cores"] = sorted({blocks[int(key.split("/")[0])]["c"] for key in edge["miss"]})
        else:
            edge["miss_cores"] = None

    def peak(t, phase):
        candidates = [(duration, q["c"], q["b"], p) for q in t["blocks"] for p, duration in q[phase].items()]
        if not candidates:
            return None
        ns, core, block, pe = max(candidates)
        return dict(ns=ns, core=core, block=block, pe=pe)

    for t in tasks:
        preds = by_dest[t["id"]]
        t["latest"] = []
        if preds and all(e["pub"] for e in preds):
            last = max(e["pub"][3] for e in preds)
            t["latest"] = [e["a"] for e in preds if e["pub"][3] == last]
        for phase in ("wait", "group"):
            t[phase + "_peak"] = peak(t, phase) if level3 else None

    def top(phase):
        observed = [t for t in tasks if t[phase + "_peak"]]
        observed.sort(key=lambda t: t[phase + "_peak"]["ns"], reverse=True)
        return [t["id"] for t in observed]

    return dict(
        wait=top("wait"),
        group=top("group"),
        longest=max(tasks, key=lambda t: t["z"] - t["a"])["id"],
        checked=sum(e["miss_cores"] is not None for e in edges),
        unfinished=sum(bool(e["miss_cores"]) for e in edges),
        annotated=[t["id"] for t in tasks if t["info"].get("communication")],
    )


def edge_origins(sources, call, cores):
    """One wait per pair, with all observable reasons retained."""
    found = set(sources)
    origins = []
    if call or cores:
        require("explicit" in found, "Composition edge lacks explicit evidence")
        if call:
            origins.append("call")
        if cores:
            origins.append("core")
    elif "explicit" in found:
        origins.append("explicit_unresolved")
    origins.extend(key for key in ("creator", "tensormap") if key in found)
    if found - {"explicit", "creator", "tensormap"}:
        origins.append("unknown")
    return origins


def timing(doc, tasks, relations, zero):
    sync = doc.get("calendar_sync", [])
    owners = {}
    published = {}
    for x in sync:
        if x["role"] != "completion":
            continue
        i = str(x["task_id"])
        require(i in tasks and type(x["target"]) is int and type(x["value"]) is int, "Invalid completion")
        require(owners.setdefault(x["offset"], (i, x["target"])) == (i, x["target"]), "Ambiguous completion word")
        require(
            type(x["core_id"]) is int
            and type(x["pe_id"]) is int
            and type(x.get("block_idx", 0)) is int
            and any(
                q["c"] == x["core_id"]
                and str(x["pe_id"]) in q["pe"]
                and ("block_idx" not in x or x["block_idx"] == q["b"])
                for q in tasks[i]["blocks"]
            ),
            "Invalid completion location",
        )
        if x["value"] == x["target"]:
            published[i] = [
                x["core_id"],
                x.get("block_idx"),
                x["pe_id"],
                x["monotonic_ns"] - zero,
            ]
    passed = defaultdict(set)
    for x in sync:
        if x["role"] != "predecessor":
            continue
        require(x["offset"] in owners, "Missing completion word")
        a, target = owners[x["offset"]]
        b = str(x["task_id"])
        require((a, b) in relations and type(x["value"]) is int and target == x["target"], "Unexpected predecessor")
        require(
            0 <= x["block_idx"] < len(tasks[b]["blocks"])
            and str(x["pe_id"]) in tasks[b]["blocks"][x["block_idx"]]["pe"],
            "Unknown predecessor PE",
        )
        e = relations[a, b]
        key = f"{x['block_idx']}/{x['pe_id']}"
        require(
            tasks[b]["blocks"][x["block_idx"]]["c"] == x["core_id"],
            "Mismatched sync Core",
        )
        first = [x["monotonic_ns"] - zero, x["value"], target]
        if key not in e["first"] or e["first"][key][0] > first[0]:
            e["first"][key] = first
        if x["value"] != x["target"]:
            e["miss"][key] += 1
        else:
            passed[a, b].add(key)
    for (a, b), e in relations.items():
        e["pub"] = published.get(a)
        expected = {f"{q['b']}/{p}" for q in tasks[b]["blocks"] for p in q["pe"]}
        e["complete"] = passed[a, b] == expected and bool(expected)
    phases = defaultdict(list)
    for x in doc["pe_records"]:
        role = {"WAIT_PREDECESSORS": "wait", "WAIT_GROUP_START": "group"}.get(x["kind"])
        if role:
            i = str(x["task_id"])
            require(0 <= x["block_idx"] < len(tasks[i]["blocks"]), "Invalid wait Block")
            q = tasks[i]["blocks"][x["block_idx"]]
            p = str(x["pe_id"])
            lo = x["monotonic_ns"] - zero
            hi = lo + x["duration_ns"]
            require(q["c"] == x["core_id"] and p in q["pe"] and lo <= hi <= q["pe"][p][0], "Invalid wait interval")
            q[role][p] += hi - lo
            phases[i, q["b"], role].append((lo, hi))
    for (i, b, role), ranges in phases.items():
        merged = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
            else:
                merged.append([lo, hi])
        tasks[i]["blocks"][b][role + "Ranges"] = merged


def analyze(folder, spec, device):
    raw = read(folder / "deps.json")
    doc = read(folder / "chip_swimlane_records.json")
    cal = read(folder / "calendar.json")
    meta = doc["metadata"]
    require(
        raw["runtime"] == "host_build_graph" and meta["scheduler_model"] == "calendar",
        "Expected WSE calendar",
    )
    require(cal["pe_start_ns"] == meta["pe_start_ns"], "Calendar and trace differ")
    require(type(device) is int and device >= 0, "Invalid Device")
    desc = spec.get("devices", {}).get(str(device), spec.get("default", {}))
    info = desc.get("tasks", {})
    require(type(doc["chip_swimlane_level"]) is int and doc["chip_swimlane_level"] in range(1, 5), "Invalid level")
    tasks = annotated_tasks(raw, info)
    actual, dep = dependencies(doc, raw, tasks)
    zero = placement(meta, cal, doc, tasks)
    attach_roles(tasks, spec.get("blocks", {}).get(str(device), {}))
    relations, reach, creach = classify(desc, tasks, actual, dep)
    timing(doc, tasks, relations, zero)
    known = all("call" in info.get(i, {}) for i in tasks)
    rank = dict(
        device=device,
        level=doc["chip_swimlane_level"],
        tasks=list(tasks.values()),
        edges=list(relations.values()),
        cores=len(cal["cores"]),
        known=known,
        tail=bool(desc.get("composition_order")),
        reachable=len(reach),
        callReach=len(creach) if known else None,
        added=sorted(reach - creach) if known else [],
        load=max(map(len, cal["cores"])),
    )
    rank["findings"] = summarize(rank)
    return rank


def attach_roles(tasks, roles):
    """Validate optional per-device execution notes against the actual launch."""
    for task_id, entries in roles.items():
        require(task_id in tasks and isinstance(entries, dict), f"Unknown role task T{task_id}")
        task = tasks[task_id]
        for key, note in entries.items():
            where = f"T{task_id} B{key}"
            require(key.isdecimal() and str(int(key)) == key and int(key) < len(task["blocks"]), where)
            block = task["blocks"][int(key)]
            require(
                isinstance(note, dict)
                and note.get("kernels") == task["k"]
                and type(note.get("core")) is int
                and note["core"] == block["c"],
                f"Role placement or kernel mismatch at {where}",
            )
            cards = note.get("cards")
            refs = note.get("refs")
            require(
                all(isinstance(note.get(k), str) and note[k].strip() for k in ("name", "steps", "note"))
                and isinstance(cards, list)
                and len(cards) == 3
                and all(isinstance(card, list) and card and all(isinstance(v, str) for v in card) for card in cards)
                and isinstance(refs, list)
                and refs
                and all(
                    isinstance(ref, list)
                    and len(ref) == 2
                    and all(isinstance(v, str) and v for v in ref)
                    and ref[1].startswith(("https://", "http://"))
                    for ref in refs
                ),
                f"Invalid role evidence at {where}",
            )
            block["explain"] = note


def annotated_tasks(raw, info):
    tasks = {}
    for task in raw["tasks"]:
        i = str(task["task_id"])
        ks = [v for v in task["kernel_ids"] if v >= 0]
        require(str(int(i)) == i and i not in tasks and task["block_num"] > 0, "Expected unique Block tasks")
        require(all(type(k) is int for k in ks), "Invalid Kernel ID")
        extra = info.get(i, {})
        require(not extra or extra["kernels"] == ks, f"Kernel mismatch at T{i}")
        tasks[i] = dict(id=i, k=ks, info=extra, blocks=[None] * task["block_num"])
    require(set(info) <= tasks.keys(), "Unknown task in annotation")
    for i, extra in info.items():
        for item in extra.get("communication", []):
            require(
                isinstance(item, dict)
                and all(
                    isinstance(item.get(k), str) and item[k].strip() for k in ("operation", "scope", "detail", "source")
                )
                and item["source"].startswith(("https://", "http://")),
                f"Invalid communication evidence T{i}",
            )
        for value in extra.get("inputs", []):
            require(
                str(value["task"]) in tasks and "tensor" in value,
                f"Invalid input on T{i}",
            )
    return tasks


def dependencies(doc, raw, tasks):
    dep = defaultdict(list)
    for edge in raw["edges"]:
        dep[str(edge["pred"]), str(edge["succ"])].append(edge["source"])
    require(
        {str(v["task_id"]) for v in doc["tasks"]} == set(tasks) and len(doc["tasks"]) == len(tasks),
        "Task sets differ",
    )
    actual = set()
    for t in doc["tasks"]:
        i = str(t["task_id"])
        require(len(tasks[i]["blocks"]) == t["block_num"], "Block count differs")
        require(len(set(map(str, t["waits"]))) == len(t["waits"]), "Duplicate wait")
        tasks[i].update(sync=t["sync_start"], order=list(map(str, t["waits"])))
        actual.update((str(p), i) for p in t["waits"])
    require(
        actual == set(dep),
        "deps and waits differ. Review host_done or control nodes separately",
    )
    return actual, dep


def plan(meta, cal, tasks):
    require(meta["core_count"] == len(cal["cores"]), "Core count differs")
    for c, row in enumerate(cal["cores"]):
        tick = -1
        for x in row:
            i, b = str(x["task"]), x["block"]
            blocks = tasks[i]["blocks"]
            require(
                0 <= b < len(blocks) and blocks[b] is None and tick < x["tick"],
                "Invalid calendar row",
            )
            tick = x["tick"]
            blocks[b] = dict(c=c, b=b, tick=tick, pe={}, wait=Counter(), group=Counter())
    require(len(cal["pes"]) == meta["core_count"], "Missing PE calendar")
    for c, lanes in enumerate(cal["pes"]):
        require(len(lanes) == meta["pes_per_core"], "Invalid PE calendar width")
        for p, lane in enumerate(lanes):
            last = -1
            for x in lane:
                task = tasks[str(x["task"])]
                b = x["block"]
                require(0 <= b < len(task["blocks"]), "Invalid PE calendar Block")
                q = task["blocks"][b]
                require(
                    q
                    and q["c"] == c == x["core_id"]
                    and p == x["pe_id"]
                    and last < x["tick"] == q["tick"]
                    and str(p) not in q["pe"],
                    "Invalid PE calendar placement",
                )
                require(
                    task["order"] == list(map(str, x["waits"])) and task["sync"] == x["sync_start"],
                    "Inconsistent PE calendar waits",
                )
                q["pe"][str(p)] = [None, None]
                last = x["tick"]


def placement(meta, cal, doc, tasks):
    plan(meta, cal, tasks)
    events = [x for x in doc["pe_records"] if x["kind"] in ("KERNEL_BEGIN", "KERNEL_END")]
    require(events, "No Kernel events")
    zero = min(x["monotonic_ns"] for x in events)
    for x in events:
        blocks = tasks[str(x["task_id"])]["blocks"]
        require(0 <= x["block_idx"] < len(blocks) and blocks[x["block_idx"]] is not None, "Invalid launch Block")
        q = blocks[x["block_idx"]]
        p = x["pe_id"]
        require(
            q["c"] == x["core_id"] and type(p) is int and str(p) in q["pe"],
            "Placement mismatch",
        )
        pair = q["pe"][str(p)]
        slot = int(x["kind"] == "KERNEL_END")
        require(pair[slot] is None, "Duplicate PE event")
        pair[slot] = x["monotonic_ns"] - zero
    for t in tasks.values():
        blocks = t["blocks"]
        for q in blocks:
            require(
                q and q["pe"] and all(a is not None and b is not None and a <= b for a, b in q["pe"].values()),
                "Missing PE events",
            )
            expected = t["info"].get("pe_count", len(q["pe"]))
            require(len(q["pe"]) == expected, "PE coverage mismatch")
            q.update(
                a=min(a for a, b in q["pe"].values()),
                z=max(b for a, b in q["pe"].values()),
            )
        t.update(
            a=min(q["a"] for q in blocks),
            z=max(q["z"] for q in blocks),
            lo=min(q["tick"] for q in blocks),
            hi=max(q["tick"] for q in blocks),
        )
        require(not t["sync"] or t["lo"] == t["hi"], "Split sync_start")
    return zero


def classify(desc, tasks, actual, dep):
    info = desc.get("tasks", {})
    reduced, reach = topology(tasks, actual)
    reduced = set(reduced)
    require(topology(tasks, reduced)[1] == reach, "Reduction changed reachability")
    tails = {}
    hits = defaultdict(list)
    order = list(map(str, desc.get("composition_order", [])))
    if order:
        require(
            set(order) == set(tasks) and len(order) == len(tasks),
            "Check Composition order",
        )
        position = {i: index for index, i in enumerate(order)}
        require(all(position[a] < position[b] for a, b in actual), "Composition order contradicts waits")
        for i in order:
            cores = {q["c"] for q in tasks[i]["blocks"]}
            for c in sorted(cores):
                if c in tails:
                    hits[tails[c], i].append(c)
            tails.update(dict.fromkeys(cores, i))
    calls = {(str(p), i) for i, t in info.items() for p in t.get("call", [])}
    require((calls | set(hits)) <= actual, "Declared call or core_tail missing from waits")
    creach = topology(tasks, calls)[1]
    relations = {}
    for a, b in sorted(actual, key=lambda x: (tasks[x[1]]["lo"], tasks[x[0]]["lo"], x)):
        require(
            tasks[a]["z"] <= tasks[b]["a"] and tasks[a]["hi"] < tasks[b]["lo"],
            "Order violation",
        )
        relations[a, b] = dict(
            a=a,
            b=b,
            call=(a, b) in calls,
            cores=hits[a, b],
            sources=dep[a, b],
            origins=edge_origins(dep[a, b], (a, b) in calls, hits[a, b]),
            kept=(a, b) in reduced,
            first={},
            miss=Counter(),
        )
    return relations, reach, creach


def transfers(spec, ranks):
    """Resolve receiver roles to rank-local Blocks and compute logical byte totals."""
    result = []
    count = len(ranks)
    tasks = [{t["id"]: t for t in rank["tasks"]} for rank in ranks]
    for item in spec.get("transfers", []):
        size = item["size"]
        require(type(size) is int and size > 0 and item["rows"], "Empty transfer")
        split = [0, 0, 0]
        matrix = [[0] * count for _ in ranks]
        rows = []
        task = str(item["task"])
        require(all(task in rank for rank in tasks), "Route requires matching local Task IDs")
        for name, (d, c), sources in item["rows"]:
            require(0 <= d < count and sources, "Invalid transfer endpoint")
            matches = [q["b"] for q in tasks[d][task]["blocks"] if q["c"] == c]
            require(len(matches) == 1, "Expected one receiver Block per Core for this route")
            for src, core in sources:
                require(0 <= src < count and 0 <= core < ranks[src]["cores"], "Invalid source Core")
                matrix[src][d] += size
                split[2 if src != d else int(core != c)] += size
            rows.append([name, [d, c], sources, matches[0]])
        result.append(
            dict(
                task=task,
                label=item["label"],
                rule=item.get("rule", ""),
                size=size,
                rows=rows,
                split=split,
                matrix=matrix,
            )
        )
    return result


def render(folder, spec, out):
    if (folder / "deps.json").is_file():
        ranks = [analyze(folder, spec, read(folder / "wse_sram.json")["device_id"])]
        checks = None
        summary = {}
    else:
        evidence, directories = checked_dispatch(folder)
        ranks = []
        for device, path in directories:
            rank = analyze(path, spec, device)
            require(len(rank["tasks"]) == evidence["tasks_per_device"][str(device)], "Device task count")
            ranks.append(rank)
        tasks = [t for r in ranks for t in r["tasks"]]
        require(
            len(tasks) == evidence["tasks"] and sum(len(t["blocks"]) for t in tasks) == evidence["blocks"],
            "Run totals differ",
        )
        checks = len(evidence["checks"])
        fields = (
            "runs next_level host_submissions completion_waits tasks blocks dispatches "
            "communication compute directory bind copy"
        )
        summary = {key: int(evidence[key]) for key in fields.split() if key in evidence}
    require(
        set(spec.get("blocks", {})) <= {str(rank["device"]) for rank in ranks},
        "Unknown role device",
    )
    data = dict(
        title=spec.get("title", "WSE"),
        version=spec.get("version", ""),
        ranks=ranks,
        checks=checks,
        summary=summary,
        transfers=transfers(spec, ranks),
        links=spec.get("links", []),
        subtitle=spec.get("subtitle", ""),
    )
    result = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).resolve().parents[1] / "assets/task_lanes.html"
    html = template.read_text(encoding="utf-8")
    for ext in ("css", "js"):
        html = html.replace(f"__LAYER_{ext.upper()}__", template.with_name(f"layer.{ext}").read_text(encoding="utf-8"))
    html = html.replace("__PAYLOAD__", result)
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "trace.json").exists() and not (out / "index.html").exists(), "Output exists")
    for name, content in [("trace.json", result), ("index.html", html)]:
        with (out / name).open("x", encoding="utf-8") as output:
            output.write(content)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path, help="Checked case directory or one dN directory")
    ap.add_argument("--spec", type=Path, help="Task and Tensor annotations")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render(args.capture, read(args.spec) if args.spec else {}, args.out)
    print(args.out / "index.html")


if __name__ == "__main__":
    main()
