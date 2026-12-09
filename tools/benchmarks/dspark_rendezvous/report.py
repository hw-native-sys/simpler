# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check and summarize a DSpark rendezvous benchmark arm."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev

WARMUPS = 5
ROUNDS = 25
SPAN = re.compile(r"\[STRACE\].*?\bpid=(\d+).*?\binv=(\d+).*? name=(\S+) ts=(\d+) dur=(\d+)(.*)")
KEYS = {
    "chip.run": "host",
    "chip.run.bind": "bind",
    "chip.run.runner_run.aicpu_launch": "launch",
    "chip.run.runner_run.device_wall": "device",
}


def ordered_jsonl(path):
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    if [entry["round"] for entry in entries] != list(range(1, ROUNDS + 1)):
        raise ValueError(f"Expected {ROUNDS} ordered rounds in {path}")
    return entries


def read_spans(path):
    spans = defaultdict(dict)
    for line in path.read_text().splitlines():
        match = SPAN.search(line)
        if not match:
            continue
        pid, inv, name, ts, duration, attrs = match.groups()
        if name in KEYS:
            spans[int(inv), pid][KEYS[name]] = (int(ts), int(duration))
            if name == "chip.run.runner_run.device_wall":
                rank = re.search(r"\bdev_id=(\d+)", attrs)
                if rank is None:
                    raise ValueError(f"Missing device ID in invocation {inv} for process {pid}")
                spans[int(inv), pid]["rank"] = int(rank[1])
    by_round = defaultdict(dict)
    for (inv, _), spans_for_rank in spans.items():
        required = set(KEYS.values()) | {"rank"}
        if not required <= spans_for_rank.keys():
            raise ValueError(f"Incomplete timing spans in invocation {inv}")
        rank = spans_for_rank["rank"]
        if rank in by_round[inv]:
            raise ValueError(f"Duplicate rank {rank} in invocation {inv}")
        by_round[inv][rank] = spans_for_rank
    if set(by_round) != set(range(1, ROUNDS + 1)):
        raise ValueError("Invalid round count in rank spans")
    return by_round


def describe(values):
    return {
        "median_ms": round(median(values), 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "stdev_ms": round(stdev(values), 4),
    }


def main(directory, mode):
    case = directory / "k5"
    receipt = json.loads((case / "run.json").read_text())
    if not (receipt["passed"] and receipt["full_accuracy"] and receipt["rounds"] == ROUNDS):
        raise ValueError(f"DSpark full output checks failed or used a different round count: {receipt}")
    parent = ordered_jsonl(directory / "worker-runs.jsonl")
    spans = read_spans(case / "strace.log")
    gates = None
    if mode == "rendezvous":
        gates = [ordered_jsonl(directory / f"rendezvous-rank-{rank}.jsonl") for rank in (0, 1)]
    samples = []
    for i, parent_run in enumerate(parent):
        rank_spans = spans[i + 1]
        if set(rank_spans) != {0, 1}:
            raise ValueError(f"Missing rank in round {i + 1}")
        launches = [rank_spans[rank]["launch"][0] for rank in (0, 1)]
        host_starts = [rank_spans[rank]["host"][0] for rank in (0, 1)]
        host_ends = [sum(rank_spans[rank]["host"]) for rank in (0, 1)]
        if parent_run["start_ns"] > min(host_starts) or parent_run["end_ns"] < max(host_ends):
            raise ValueError(f"Rank timings escaped parent call in round {i + 1}")
        row = {
            "round": i + 1,
            "launch_skew": abs(launches[0] - launches[1]) / 1e6,
            "bind": max(rank["bind"][1] for rank in rank_spans.values()) / 1e6,
            "device": max(rank["device"][1] for rank in rank_spans.values()) / 1e6,
            "rank_host": max(rank["host"][1] for rank in rank_spans.values()) / 1e6,
            "host": (parent_run["end_ns"] - parent_run["start_ns"]) / 1e6,
        }
        if gates is not None:
            records = [gates[rank][i] for rank in (0, 1)]
            if records[0]["epoch"] != records[1]["epoch"]:
                raise ValueError(f"Ranks rendezvoused on different epochs in round {i + 1}")
            arrivals = [record["arrived_ns"] for record in records]
            for rank, record in enumerate(records):
                if not (
                    record["rank"] == rank
                    and sum(rank_spans[rank]["bind"]) <= arrivals[rank]
                    and max(arrivals) <= record["released_ns"] <= launches[rank]
                ):
                    raise ValueError(f"Rendezvous order violated in round {i + 1}, rank {rank}")
            row["rendezvous_wait"] = max(record["released_ns"] - record["arrived_ns"] for record in records) / 1e6
        samples.append(row)

    result = {
        "passed": True,
        "mode": mode,
        "warmups": WARMUPS,
        "samples": samples,
        "stats": {
            metric: describe([row[metric] for row in samples[WARMUPS:]]) for metric in samples[0] if metric != "round"
        },
    }
    (directory / "rendezvous-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(directory.name, json.dumps(result["stats"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
