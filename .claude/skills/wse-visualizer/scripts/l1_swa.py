# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Render the default DSv4.1 L1 SWA example from a matching four-rank capture."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from capture import read, read_run, require

REVISION = "79f1bcc8a08646030bd3d970fb861f2610dca105"
BASE = Path("tests/st/wse/host_build_graph/dsv41")
SOURCES = {
    104: ("engram", "incore/kernel.cpp"),
    201: ("hc_qa", "incore/norm.cpp"),
    229: ("mla_prolog", "incore/hidden.cpp"),
    1: ("hc_qa", "incore/kernel.cpp"),
    18: ("window_qkv", "incore/kernel.cpp"),
    14: ("qa_norm", "orchestration/deploy.py"),
    20: ("window_cache", "incore/kernel.cpp"),
    226: ("mla_prolog", "incore/qr.cpp"),
    17: ("window_qkv", "incore/kernel.cpp"),
    216: ("mla_prolog", "incore/query.cpp"),
    221: ("window_cache", "incore/replicas.cpp"),
    134: ("sparse_attn", "orchestration/deploy.py"),
    26: ("wo_input", "incore/kernel.cpp"),
    101: ("wo_projection", "orchestration/deploy.py"),
    234: ("hc_ffn", "incore/kernel.cpp"),
    238: ("gate", "incore/kernel.cpp"),
    244: ("ffn", "incore/kernel.cpp"),
}


def down_reads(audit, cores):
    """Default common/deployment.py balanced_expert_placement and EXPERT_UP."""
    owners = {30 * d: (d, 0) for d in range(4)}
    counts = [1, 1, 1, 0]
    next_core = [1] * 4
    for rank in range(120):
        if rank == 80:
            counts[3] += 1
        if rank not in owners:
            device = min(range(4), key=counts.__getitem__)
            owners[rank] = (device, next_core[device])
            next_core[device] += 1
            counts[device] += 1
    for device in range(4):
        expected = [owners[r][1] for r in range(120) if owners[r][0] == device]
        require(cores[238][device] == cores[244][device] == expected, f"Rank {device}: expert placement mismatch")
    up = [set(range(root, root + 24)) for root in (0, 30, 60)]
    up.append(set(range(90, 120)) | {24, 25, 54, 55, 84, 85})
    for slot, local in enumerate(up):
        down = range(80) if slot < 3 else range(80, 120)
        remote = sorted(set(down) - local)
        require(len(remote) * 8 == audit[f"{slot}_activation"], f"Slot {slot}: count payload mismatch")
        for rank in remote:
            yield f"Slot {slot} · rank {rank}", owners[rank], [(slot, 0)]


def routes(cores, audit):
    """Each row identifies a receiver role, its owner and every contributing shard."""

    def striped(kernel, rank):
        return rank % 4, cores[kernel][rank % 4][rank // 4]

    def attention(token, half, lane):
        return token // 2, cores[134][token // 2][10 * (token % 2) + 5 * half + lane]

    def route(kernel, label, size, rows):
        matrix = [[0] * 4 for _ in range(4)]
        split = [0] * 3
        rows = list(rows)
        for _, (d, c), sources in rows:
            require(c in cores[kernel][d], f"K{kernel}: inactive receiver D{d}/C{c}")
            for s, core in sources:
                matrix[s][d] += size
                split[2 if s != d else int(core != c)] += size
        return dict(k=kernel, label=label, size=size, rows=rows, matrix=matrix, split=split)

    sites = [(t, h, lane) for t in range(8) for h in range(2) for lane in range(5)]
    return [
        route(
            229,
            "HC → KV · Hidden",
            1024,
            ((f"KV {r}", striped(18, r), [striped(201, 2 * r + j) for j in range(2)]) for r in range(40)),
        ),
        route(
            226,
            "QA Norm → Q · QR",
            132,
            ((f"Head {r}", striped(17, r), [striped(14, j) for j in range(80)]) for r in range(64)),
        ),
        route(
            216,
            "Q → SWA · Query",
            1024,
            (
                (f"T{t} · Half {h} · Lane {lane}", attention(t, h, lane), [striped(17, 32 * h + j) for j in range(32)])
                for t, h, lane in sites
            ),
        ),
        route(
            221,
            "KV → SWA · Window",
            136,
            (
                (f"T{t} · Half {h} · Lane {lane}", attention(t, h, lane), [striped(20, j) for j in range(32)])
                for t, h, lane in sites
            ),
        ),
        route(
            26,
            "SWA → WO · O",
            1024,
            (
                (f"Head {r}", (d, cores[26][d][8 * (r // 32) + r % 8]), [attention(t, r // 32, 0) for t in range(8)])
                for r in range(64)
                for d in [(r % 32) // 8]
            ),
        ),
        route(
            238,
            "HC FFN → Gate · Xffn",
            1024,
            ((f"Slot {d}", (d, 0), [striped(234, j) for j in range(80)]) for d in range(4)),
        ),
        route(244, "Gate → FFN · count", 8, down_reads(audit, cores)),
    ]


def layer_data(source, folder):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    require(revision == REVISION, f"Use the L1 source checkout at {REVISION}")
    subprocess.run(["git", "-C", source, "diff", "--quiet", "HEAD", "--", "tests/st/wse"], check=True)
    for op, path in SOURCES.values():
        require((source / BASE / "operators" / op / "kernels" / path).is_file(), f"Missing {op}/{path}")

    e, ranks = read_run(folder)
    require((e["layer"], e["case"]) == (1, "with_engram"), "Expected L1 SWA with Engram")
    require(e["stage_placements"] is None and not e["functional"]["engram"]["bypass"], "Expected default layout")
    config = source / "tests/st/wse/configs" / Path(e["runtime_config"]).name
    require(sha256(config.read_bytes()).hexdigest() == e["runtime_sha256"], "Runtime config mismatch")
    require(len(ranks) == 4 and e["single_dispatch"], "Expected four ranks and a single dispatch")
    cores = {k: [] for k in SOURCES}
    checked = read(folder / "graph-checks.json")
    for d, rank in enumerate(ranks):
        graph = checked[f"capture/rank{d}/d0/deps.json"]
        edges = {(int(pair["pred"]), int(pair["succ"])) for pair in graph["explicit_edges"]}
        require(set(map(int, graph["task_ids"])) == rank["tasks"].keys(), f"Rank {d}: unexpected Task IDs")
        require(edges == set(rank["edges"]), f"Rank {d}: unexpected dependencies")
        require((rank["cores"], rank["pes"]) == (30, 4), "Unexpected Core or PE count")
        require(all(len(t["kernels"]) == 1 for t in rank["tasks"].values()), "Expected one kernel per task")
        by_kernel = {t["kernels"][0]: t["owners"] for t in rank["tasks"].values()}
        require(by_kernel.keys() == SOURCES.keys() and len(rank["tasks"]) == len(SOURCES), "Unexpected L1 tasks")
        for k, owners in by_kernel.items():
            cores[k].append(owners)
    for k, blocks in cores.items():
        require(sum(map(len, blocks)) == e["by_kernel"][str(k)]["blocks"], f"K{k}: inconsistent Blocks")
    require(len(e["checks"]) == 111, "Incomplete L1 numerical checks")
    require(e["ordered_devices"] == e["device_ids"], "Unexpected dispatch order")
    require(
        all(e[key] == 1 for key in ("runs", "next_level", "host_submissions", "completion_waits")),
        "Expected one Run, grouped submission and wait",
    )
    for d in range(4):
        require(
            cores[134][d] == [6 * lane + offset for offset in (0, 1, 3, 4) for lane in range(5)],
            f"Rank {d}: unexpected attention placement",
        )
    audit = read(folder / "audit.json")["ffn"]["shared_payload_bytes"]
    fields = (
        "runs",
        "next_level",
        "host_submissions",
        "completion_waits",
        "tasks",
        "blocks",
        "dispatches",
        "communication",
        "compute",
        "directory",
        "bind",
        "copy",
    )
    return dict(
        summary={f: int(e[f]) for f in fields},
        checks=len(e["checks"]),
        ranks=ranks,
        sources=SOURCES,
        routes=routes(cores, audit),
        revision=revision,
        base=BASE.as_posix(),
        communication=[int(k) for k, info in e["by_kernel"].items() if info["role"] == "communication"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Clean Simpler checkout at " + REVISION)
    parser.add_argument("--capture", required=True, type=Path, help="Case directory containing evidence.json")
    parser.add_argument("--output", required=True, type=Path, help="New HTML file")
    args = parser.parse_args()
    data = layer_data(args.source, args.capture)
    template = Path(__file__).resolve().parents[1] / "assets" / "report.html"
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    with args.output.open("x", encoding="utf-8") as out:
        out.write(template.read_text(encoding="utf-8").replace("__REPORT_DATA__", payload))
    print(args.output, data["summary"], "checks", data["checks"])


if __name__ == "__main__":
    main()
