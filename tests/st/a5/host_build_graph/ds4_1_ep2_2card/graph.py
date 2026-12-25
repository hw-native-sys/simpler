# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Show each MoE layer on both ranks with the original task IDs and local dependencies."""

import json
import subprocess


def render(tasks, edges, links, dest):
    groups = {}
    for link in links:
        groups.setdefault((link["model"], link["layer"]), []).append(link)
    diagrams = []
    for (model, layer), messages in groups.items():
        lines = [
            "digraph G {",
            'graph [bgcolor="white", rankdir=TB, nodesep=0.14, ranksep=0.23, compound=true]',
            'node [fontname="DejaVu Sans", shape=box, style="rounded,filled", color="#b7c6d6", '
            'fillcolor="#f1f5f9", fontsize=10, height=.29, margin=.07]',
            'edge [color="#8ea3b5", arrowsize=.56]',
        ]
        for rank in (0, 1):
            send = next(m["send"] for m in messages if m["src"] == rank and m["stage"] == "dispatch")
            first = max(t["task"] for t in tasks[rank] if t["task"] < send and t["name"].startswith("_gate_quant"))
            last = min(t["task"] for t in tasks[rank] if t["task"] > send and t["name"].startswith("hc_post"))
            lines.append(f'subgraph cluster{rank} {{ label="Rank {rank}"; color="#c7d6e2"; style=rounded')
            for t in tasks[rank]:
                tid = t["task"]
                if not first <= tid <= last:
                    continue
                name = t["name"].split(" + ")[0].removesuffix("__2")
                if " + " in t["name"]:
                    name = name.replace("_nz_cube", "_mix")
                color = "#f1f5f9"
                if name.startswith(("dispatch_", "combine_")):
                    color = "#d0f1e9" if name.startswith("dispatch_") else "#ffebca"
                    if name.endswith("_wait") and not any(m["dst"] == rank and m["wait"] == tid for m in messages):
                        name = "local_skip"
                        color = "#f1f5f9"
                label = json.dumps(f"t{tid}  {name}")
                lines.append(f'r{rank}t{tid} [label={label}, fillcolor="{color}"]')
            for edge in edges:
                if edge["rank"] == rank and first <= edge["pred"] <= last and first <= edge["succ"] <= last:
                    lines.append(f"r{rank}t{edge['pred']} -> r{rank}t{edge['succ']}")
            lines.append("}")
        for m in messages:
            lines.append(
                f"r{m['src']}t{m['notify']} -> r{m['dst']}t{m['wait']} "
                '[color="#b82456", style=dashed, penwidth=1.7, constraint=false]'
            )
        lines.append("}")
        svg = subprocess.check_output(["dot", "-Tsvg"], input="\n".join(lines), text=True)
        svg = svg.replace(' id="', f' id="{model}-{layer}-')
        title = ("Target" if model == "target" else "Draft") + f" L{layer}"
        rows = "".join(
            f"<tr><td>{m['stage']}</td><td>Rank {m['src']} → {m['dst']}</td>"
            f"<td>t{m['send']}</td><td>t{m['notify']} → t{m['wait']}</td>"
            f"<td>{m['payload_bytes'] + m['metadata_bytes']:,} B</td></tr>"
            for m in messages
        )
        diagrams.append(
            f"<details{' open' if title == 'Target L0' else ''}><summary>{title}</summary>"
            "<table><tr><th>Stage</th><th>Direction</th><th>Send task</th><th>Notify → Wait completion</th>"
            f"<th>Data and descriptors</th></tr>{rows}</table>" + svg[svg.index("<svg") :] + "</details>"
        )
    dest.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>DS4.1 EP2 dependencies on two devices</title>
<style>body{font:15px/1.6 system-ui;margin:2em auto;max-width:1200px;color:#18354c;padding:0 1rem}
h1{font-size:24px}summary{cursor:pointer;font-weight:650;padding:.5em;border-bottom:1px solid #e4ebf0}
table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:4px 10px}th{background:#edf3f8}
svg{width:100%;height:auto;margin:1em auto}details{margin:6px 0}b{color:#b82456}</style>
<h1>DS4.1 EP2 · MoE dependencies by layer</h1>
<p>B1 per device · DSpark 5 · 128K history. Select a layer to expand it. Gray lines show recorded local dependencies.
<b>Dashed red lines link a notification on one rank to the completion of a wait on its peer.</b>
The protocol implies these edges. A wait can register early. Each edge adds a 4 B signal to the bytes shown.
Local routes (local_skip) require no wait. Diagrams cover Gate through HC Post. See the full graphs for
<a href="rank0/deps.txt">Rank 0</a> and <a href="rank1/deps.txt">Rank 1</a>.</p>"""
        + "".join(diagrams)
        + "</html>"
    )
