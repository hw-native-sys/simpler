# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Join a split Qwen application's recorded transfers and sync observations to its own PE calendar."""

import json
import os
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from simpler_setup.tools.wse.swimlane import convert_recorded_swimlane

GLOBAL, HOST, SYNC = -1, -2, -3
PRIVATE = (1 << 64) - 1
SPLIT = {"OUTPUT_PROJECTION", "GATE_UP", "DOWN"}
CALENDAR_ROLES = {
    "completion": "Calendar completion",
    "predecessor": "Calendar predecessor",
    "block_join": "Calendar Group join",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(run, name):
    return json.loads((run / (name + ".json")).read_bytes())


def lane_rows(run, kind):
    files = sorted((run / "transfers").glob(f"{kind}-core*-pe*.tsv"))
    check(files, f"missing {kind} captures")
    for path in files:
        lane = re.fullmatch(rf"{kind}-core(\d+)-pe(\d+)\.tsv", path.name)
        if lane is None:
            raise ValueError(f"Invalid WSE capture filename {path.name}")
        actor = tuple(map(int, lane.groups()))
        with path.open() as stream:
            for lineno, line in enumerate(stream, 1):
                record = tuple(map(int, line.split()))
                check(record[4:6] == actor, f"{path.name}:{lineno} PE differs from capture filename")
                yield record


class Calendar:
    def __init__(self, run):
        raw = load(run, "chip_swimlane_records")
        calendar = load(run, "calendar")
        self.plan = {row["task_id"]: row for row in load(run, "phase_names")}
        self.names = load(run, "name_map_qwen")["task_id_to_name"]
        self.rows = {(r["task"], r["core_id"], r["pe_id"]): r for core in calendar["pes"] for pe in core for r in pe}
        self.words = {w["offset"]: w for w in calendar["sync_words"]}
        self.sync = raw.get("calendar_sync", ())
        self.epoch = raw["metadata"]["run_epoch"]
        self.times = defaultdict(dict)
        lanes = defaultdict(list)
        self.first = {}
        self.last = 0
        self.cores, self.pes = (raw["metadata"][k] for k in ("core_count", "pes_per_core"))
        check(raw["metadata"]["device_clock_domain"] == "host_monotonic_ns", "unknown clock domain")
        check(calendar["epoch"] == self.epoch, "swimlane and calendar epochs differ")
        check(
            set(self.plan) == {int(k) for k in self.names} == {t["task_id"] for t in raw["tasks"]},
            "task tables disagree",
        )
        for x in raw["pe_records"]:
            if x["kind"] == "TASK_DONE":
                continue
            k = x["task_id"], x["core_id"], x["pe_id"]
            check(k in self.rows and self.rows[k]["block"] == x["block_idx"], f"PE row missing for {k}")
            check(x["kind"] not in self.times[k], f"duplicate {k} {x['kind']}")
            self.times[k][x["kind"]] = x["monotonic_ns"]
        check(set(self.rows) == set(self.times), "scheduled and observed PE rows differ")
        for (t, c, p), v in self.times.items():
            a, b = v["KERNEL_BEGIN"], v["KERNEL_END"]
            check(v.get("ROW_BEGIN", a) <= a <= b <= v.get("ROW_RETIRED", b), f"inconsistent PE row {(t, c, p)}")
            lanes[c, p].append((a, b, t))
            self.first[t] = min((a, c, p), self.first.get(t, (a, c, p)))
            self.last = max(self.last, b)
        self.lanes = {}
        for actor, seq in lanes.items():
            seq.sort()
            check(all(a[1] <= b[0] for a, b in zip(seq, seq[1:])), f"overlapping kernels on {actor}")
            self.lanes[actor] = ([e[0] for e in seq], seq)

    def lookup(self, begin, end, layer, stage, core, pe):
        starts, intervals = self.lanes[core, pe]
        i = bisect_right(starts, begin) - 1
        check(i >= 0, f"event before kernel C{core}/PE{pe} at {begin}")
        a, b, task = intervals[i]
        check(a <= begin <= end <= b, f"event outside kernel T{task} C{core}/PE{pe} at {begin}..{end}")
        plan = self.plan[task]
        check(
            (plan["layer"], 3 if plan["name"] in SPLIT else plan["stage"]) == (layer, stage),
            f"event phase mismatch T{task} C{core}/PE{pe} at {begin}: {plan} vs {(layer, stage)}",
        )
        return task


def swimlane_for_replay(run, output, calendar):
    standard = run / "merged_swimlane.json"
    if standard.is_file():
        metadata = load(run, "merged_swimlane")["metadata"]
        check(metadata["run_epoch"] == calendar.epoch, "converted swimlane and calendar epochs differ")
        return standard, metadata["timeline_origin_ns"]
    standard = output / "merged_swimlane.json"
    trace = convert_recorded_swimlane(
        load(run, "chip_swimlane_records"),
        run,
        standard,
        max_level=None,
        memory=None,
        task_names=calendar.names,
    )
    standard.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
    return standard, trace["metadata"]["timeline_origin_ns"]


def initial_address_track(start, end, allocations):
    parts = ['<div class="address-track">']
    for low, high, label, color in allocations:
        low, high = max(start, low), min(end, high)
        if low < high:
            left = 100 * (low - start) / (end - start)
            width = 100 * (high - low) / (end - start)
            parts.append(
                f'<span class="allocation" title="{label} [{low:#x}, {high:#x})" '
                f'style="left:{left:g}%;width:{width:g}%;background-color:var(--memory-{color})"></span>'
            )
    parts.append(f'</div><small class="address-scale"><code>{start:#x}</code><code>{end:#x}</code></small>')
    return "".join(parts)


def initial_core_cards(cores, physical_cores):
    cards = []
    for core_id, core in enumerate(cores):
        capacity, reserve = physical_cores[core_id]
        allocations = []
        if core:
            capacity = core["capacity"]
            scratch_start = core["scratch_offset"]
            scratch_end = scratch_start + core["scratch_bytes"]
            allocations.append((scratch_start, scratch_end, "Scratch allocation", "activation"))
        reserve_start = core["application_bytes"] if core else capacity - reserve
        allocations.append((reserve_start, capacity, "Runtime reserve", "control"))
        idle_class = "" if core else " idle"
        idle_label = "" if core else "<small>Idle</small>"
        full_track = initial_address_track(0, capacity, allocations)
        scratch_track = initial_address_track(scratch_start, scratch_end, allocations) if core else ""
        cards.append(
            f'<div class="core{idle_class}" id="memory-{core_id + 4}">'
            f'<div class="window-heading"><b>Core {core_id}</b>{idle_label}</div>'
            f"{full_track}{scratch_track}</div>"
        )
    return "\n".join(cards)


def build(run, output):
    layout, sram = load(run, "layout"), load(run, "wse_sram")
    cal = Calendar(run)
    output.mkdir(parents=True, exist_ok=True)
    standard, origin = swimlane_for_replay(run, output, cal)
    sync = sram["sync_memory"]
    check({w["offset"]: w for w in sync["words"]} == cal.words, "calendar words and SRAM allocation differ")
    cores = [None] * cal.cores
    for core in layout["cores"]:
        cid = core["core_id"]
        window = {
            k: core[k]
            for k in (
                "capacity",
                "weight_bytes",
                "weight_end",
                "scratch_offset",
                "scratch_bytes",
                "application_bytes",
                "metadata_bytes",
            )
        }
        window["first_weight"] = min((w["offset"] for w in core["weights"]), default=core["weight_end"])
        cores[cid] = window
    app = {cid: c["application_bytes"] for cid, c in enumerate(cores) if c}
    gm = layout["global_kv"]
    app[GLOBAL] = gm["offset"] + gm["bytes"]
    bounds = {c: (gm["offset"] if c == GLOBAL else 0, end) for c, end in app.items()}
    categories, ids, rows = [], {}, []
    op_counts, byte_counts = Counter(), Counter()

    def add(span, task, kind, route, actor, offsets, size, op, semantic=None):
        begin, end = span
        if kind not in ids:
            ids[kind] = len(categories)
            categories.append(kind)
        rows.append([end - origin, begin - origin, task, ids[kind], *route, *actor, *offsets, size, op, semantic])
        op_counts[op] += 1
        byte_counts[op] += size

    for cid, window in [(c["core_id"], c) for c in layout["cores"]] + [(GLOBAL, gm)]:
        upload = window["host_copy"]
        check(0 <= upload["offset"] and upload["offset"] + upload["bytes"] <= app[cid], f"upload exceeds {cid}")
        add(
            (upload["begin_ns"], upload["end_ns"]),
            -1,
            "Host upload",
            (HOST, cid),
            (HOST, -1),
            (None, upload["offset"]),
            upload["bytes"],
            "upload",
        )
    for x in layout["logits_readbacks"]:
        check(0 <= x["offset"] and x["offset"] + x["bytes"] <= app[x["core_id"]], "readback exceeds source")
        add(
            (x["begin_ns"], x["end_ns"]),
            -1,
            "Logits readback",
            (x["core_id"], HOST),
            (HOST, -1),
            (x["offset"], None),
            x["bytes"],
            "readback",
            [x["token_begin"], x["token_end"]],
        )

    for begin, end, layer, stage, c, p, src, so, dst, do, size in lane_rows(run, "transfer"):
        t = cal.lookup(begin, end, layer, stage, c, p)
        check(size > 0 and c in (src, dst), f"invalid transfer endpoints {t, c, p, src, dst, size}")
        for endpoint, offset in ((src, so), (dst, do)):
            low, high = bounds[endpoint]
            if offset == PRIVATE:
                check(endpoint == dst == c and src != c and do == PRIVATE, "private PE destination sentinel misuse")
            else:
                check(low <= offset <= high - size, f"transfer exceeds window {t, c, p, endpoint, offset, size}")
        if src == dst:
            op = "local copy"
        elif GLOBAL in (src, dst):
            op = "global read" if src == GLOBAL else "global write"
        else:
            op = "remote read" if c == dst else "remote write"
        add(
            (begin, end),
            t,
            cal.plan[t]["name"] + " copy",
            (src, dst),
            (c, p),
            (so, None if do == PRIVATE else do),
            size,
            op,
        )

    for x in cal.sync:
        t, c, p = x["task_id"], x["core_id"], x["pe_id"]
        row = cal.rows[t, c, p]
        stamp, off, size = (x[k] for k in ("monotonic_ns", "offset", "bytes"))
        times = cal.times[t, c, p]
        check(
            times["ROW_BEGIN"] <= stamp <= times["ROW_RETIRED"] and x["block_idx"] == row["block"],
            f"calendar sync outside row {t, c, p}",
        )
        word = cal.words[off]
        check(
            sync["calendar_offset"] <= off <= sync["dma_offset"] - size
            and word["bytes"] == size
            and word["target"] == x["target"],
            f"invalid calendar word at {off}",
        )
        read = x["operation"] == "load"
        if x["role"] == "predecessor":
            check(
                read and word in row["sync_waits"] and word["task_id"] in row["waits"],
                f"undeclared predecessor in {t, c, p} at {off}",
            )
        else:
            check(
                x["operation"] == "add"
                and word["role"] == x["role"]
                and word["task_id"] == t
                and (word.get("block_idx", row["block"]) == row["block"]),
                f"calendar publication word mismatch {t, c, p, off}",
            )
        op = "sync read" if read else "sync add"
        add(
            (stamp, stamp),
            t,
            CALENDAR_ROLES[x["role"]],
            (SYNC if read else c, c if read else SYNC),
            (c, p),
            (off if read else None, None if read else off),
            size,
            op,
            [x["value"], x["target"], x.get("previous"), None, row["tick"], row["block"], word["task_id"]],
        )

    kernel_events = 0
    allocation = layout["sync"]
    check(
        0 <= allocation["offset"] and allocation["offset"] + allocation["bytes"] <= sync["kernel_bytes"],
        "kernel words exceed shared sync region",
    )
    for begin, end, layer, stage, c, p, off, publish, value in lane_rows(run, "sync"):
        t = cal.lookup(begin, end, layer, stage, c, p)
        check(
            publish in (0, 1)
            and off % 4 == 0
            and allocation["offset"] <= off <= allocation["offset"] + allocation["bytes"] - 4
            and 0 <= value < 2**32,
            f"out-of-range application sync access T{t} C{c}/PE{p} at {off}",
        )
        row = cal.rows[t, c, p]
        add(
            (end, end),
            t,
            "Kernel sync " + ("publication" if publish and value else "clear" if publish else "observation"),
            (c if publish else SYNC, SYNC if publish else c),
            (c, p),
            (None if publish else off, off if publish else None),
            4,
            "sync write" if publish and value else "sync clear" if publish else "sync read",
            [value, None, None, begin - origin, row["tick"], row["block"], None],
        )
        kernel_events += 1

    for task, (start, c, p) in cal.first.items():
        add((start, start), task, "Kernel begin", (c, c), (c, p), (None, None), 0, "kernel")
    rows.sort(key=lambda r: (r[1], r[0]))
    execution = [min(t[0] for t in cal.first.values()) - origin, cal.last - origin]
    summary = {
        "capture": run.parent.name + "/" + run.name,
        "calendar_tasks": len(cal.first),
        "pe_rows": len(cal.rows),
        "origin_ns": origin,
        "execution_ns": execution[1] - execution[0],
        "kernel_sync": kernel_events,
        "calendar_sync": dict(Counter(x["role"] for x in cal.sync)),
        "observations_by_operation": dict(op_counts),
        "bytes_by_operation": dict(byte_counts),
        "shared_sync_base": hex(sync["base"]),
    }
    data = dict(
        rows=rows,
        categories=categories,
        task_names=cal.names,
        execution=execution,
        cores=cores,
        physical_cores=[[c["capacity"], c["reserve"]] for c in sram["cores"]],
        global_kv={k: gm[k] for k in ("bytes", "offset", "window_bytes")},
        sync={
            "capacity": sync["bytes"],
            "calendar_offset": sync["calendar_offset"],
            "dma_offset": sync["dma_offset"],
            "base": sync["base"],
        },
        scratch=layout["scratch"],
        summary=summary,
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    replacements = {
        "__DATA__": payload,
        "__TRACE_URL__": escape(quote(os.path.relpath(standard, output)), quote=True),
        "__CORE_CARDS__": initial_core_cards(cores, data["physical_cores"]),
        "__TOPOLOGY__": f"{len(layout['cores'])} deployed cores / {cal.cores} simulated cores · {cal.pes} PEs per core",
    }
    html = re.sub(r"__DATA__|__TRACE_URL__|__CORE_CARDS__|__TOPOLOGY__", lambda match: replacements[match[0]], template)
    (output / "memory-replay.html").write_text(html, encoding="utf-8")
    print(output.resolve() / "memory-replay.html")
    return summary
