# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Account for physical GM domains in one multi-Device capture."""

import json
import os
from collections import defaultdict
from html import escape
from urllib.parse import quote

from . import selected_tasks
from .memory_events import KINDS, _footprint, _integer, _span


def _range_union(spans):
    runs = []
    for lo, hi in sorted(spans):
        if runs and lo <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], hi)
        else:
            runs.append([lo, hi])
    return runs


def _place_objects(domains, annotations):
    for region in (annotations or {}).get("regions", []):
        if region["memory"] != "global":
            continue
        domain = _integer(region, "gm_domain_id")
        if domain not in domains:
            raise ValueError(f"annotation identifies an uncaptured GM domain {domain}")
        _, hi = _span(region)
        if region["kind"] not in KINDS or not isinstance(region["name"], str) or not region["name"]:
            raise ValueError(f"invalid GM object annotation: {region}")
        if hi > domains[domain]["capacity_bytes"]:
            raise ValueError(f"declared range for {region['name']} exceeds GM domain {domain}")
        domains[domain]["regions"].append({k: region[k] for k in ("name", "kind", "offset", "bytes")})
    for row in domains.values():
        row["declared_bytes"] = sum(hi - lo for lo, hi in _range_union(_span(r) for r in row["regions"]))


def _domains(devices):
    domains = {}
    mappings = {}
    for stream in devices:
        home = _integer(stream, "gm_domain_id")
        device = _integer(stream, "device_id")
        visible = set()
        for window in stream["windows"]:
            if window["memory"] != "global":
                continue
            domain = _integer(window, "gm_domain_id") if "gm_domain_id" in window else home
            offset = _integer(window, "backing_offset") if "backing_offset" in window else 0
            size = _integer(window, "bytes", minimum=1)
            file = (_integer(stream, "backing_device"), _integer(stream, "backing_inode", minimum=1))
            extent = file, offset, offset + size
            if domain in visible or mappings.setdefault(domain, extent) != extent:
                raise ValueError(f"inconsistent or duplicate mapping of GM {domain} on Device {device}")
            visible.add(domain)
            if domain not in domains:
                domains[domain] = {
                    "gm_domain_id": domain,
                    "capacity_bytes": size,
                    "device_ids": [],
                    "mapped_device_ids": [],
                    "regions": [],
                    "traffic": [],
                }
            domains[domain]["mapped_device_ids"].append(device)
            if domain == home:
                domains[domain]["device_ids"].append(device)
        if visible and home not in visible:
            raise ValueError(f"Device {device} has no mapping for its home GM {home}")
    extents = sorted(mappings.values())
    for left, right in zip(extents, extents[1:]):
        if left[0] == right[0] and left[2] > right[1]:
            raise ValueError("distinct GM domains have overlapping physical backing")
    return domains


def summarize(capture, annotations):
    if capture["mode"] != "all" or capture["tile_detail"] == "tile_only":
        raise ValueError("measuring shared global memory requires an all-access capture with executed operands")
    tasks = selected_tasks(capture)
    domains = _domains(capture["devices"])
    spans = defaultdict(set)
    traffic = defaultdict(lambda: {"read_bytes": 0, "write_bytes": 0})
    for stream in capture["devices"]:
        if stream.get("complete") is not True or stream["capture_id"] != capture["capture_id"]:
            raise ValueError("incomplete Device stream or mismatched capture ID")
        if selected_tasks(stream) != tasks:
            raise ValueError("Device stream and GM report have different task selections")
        device = stream["device_id"]
        for access in stream["accesses"]:
            if access["memory"] != "global":
                continue
            target = access.get("gm_domain_id", stream["gm_domain_id"])
            if target not in domains or device not in domains[target]["mapped_device_ids"]:
                raise ValueError(f"Device {device} accessed unmapped GM {target}")
            core, pe = access.get("issuer_core_id"), access.get("pe_id")
            tally = traffic[target, device, core, pe]
            spans[target, device, core, pe, access["op"]].update(_footprint(access))
            tally[access["op"] + "_bytes"] += access.get("measured_bytes", access["bytes"])
    _place_objects(domains, annotations)
    for (domain, device, core, pe), tally in traffic.items():
        ranges = {op + "_ranges": _range_union(spans[domain, device, core, pe, op]) for op in ("read", "write")}
        domains[domain]["traffic"].append({"device_id": device, "core_id": core, "pe_id": pe, **tally, **ranges})
    return {
        "capture_id": capture["capture_id"],
        **({"selected_tasks": sorted(tasks)} if tasks else {}),
        "domains": [domains[d] for d in sorted(domains)],
    }


def write(summary, directory, destination):
    layout_path = directory / "wse_gm_layout.json"
    if layout_path.resolve() == destination.resolve():
        raise ValueError("report output collides with GM layout")
    rows, objects, traffic = [], [], []
    for domain in summary["domains"]:
        label = f"GM {domain['gm_domain_id']}"
        devices = ", ".join(str(i) for i in domain["device_ids"])
        mapped = ", ".join(str(i) for i in domain["mapped_device_ids"])
        rows.append((label, devices, mapped, domain["capacity_bytes"], domain["declared_bytes"]))
        for obj in domain["regions"]:
            offset, size = obj["offset"], obj["bytes"]
            objects.append((label, obj["name"], obj["kind"], f"[{offset:#x}, {offset + size:#x})", size))
        for entry in domain["traffic"]:
            actor = "Host" if entry["core_id"] is None else f"Core {entry['core_id']} / PE {entry['pe_id']}"
            for op in ("read", "write"):
                ranges = entry[op + "_ranges"]
                if ranges:
                    offsets = ", ".join(f"[{lo:#x}, {hi:#x})" for lo, hi in ranges)
                    traffic.append((label, entry["device_id"], actor, op, entry[op + "_bytes"], offsets))

    def table(title, columns, values):
        cells = "".join(f"<th>{heading}</th>" for heading in columns)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in values)
        return f"<h2>{title}</h2><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"

    scope = ""
    if "selected_tasks" in summary:
        ids = ", ".join(str(t) for t in summary["selected_tasks"])
        scope = f"<p>Measured PE traffic covers task IDs {ids}. Host transfers cover the run.</p>"
    record_url = quote(os.path.relpath(directory / "memory_accesses.json", destination.parent))
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Shared global memory</title>'
        "<style>body{font:16px system-ui;color:#192f31;max-width:1000px;margin:3rem auto;padding:0 1rem}"
        "table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:.6rem;border-bottom:1px solid #ccd8d2}"
        "h2{margin-top:2rem}</style><h1>Shared global memory</h1>"
        + table(
            "Physical capacity",
            ("Domain", "Home Devices", "Mapped by Devices", "Capacity (B)", "Declared range union (B)"),
            rows,
        )
        + table("Declared objects", ("Domain", "Name", "Data class", "Byte range", "Size (B)"), objects)
        + scope
        + table(
            "Measured accesses",
            ("Target GM", "Issuing Device", "Issuer", "Access", "Measured (B)", "Touched byte ranges"),
            traffic,
        )
        + f'<p><a href="{record_url}">Captured operations, offsets and timestamps</a></p></html>'
    )
    layout_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    destination.write_text(html, encoding="utf-8")
