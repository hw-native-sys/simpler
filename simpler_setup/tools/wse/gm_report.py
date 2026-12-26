# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Account for physical GM domains and SRAM owners in one multi-Device capture."""

import json
import os
from collections import defaultdict
from html import escape
from urllib.parse import quote

from . import event_tasks, traffic_bytes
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
    # Capacity belongs to an owned home window, never to an imported alias.
    for stream in devices:
        home = _integer(stream, "gm_domain_id")
        device = _integer(stream, "device_id")
        visible = set()
        for window in stream["windows"]:
            if window["memory"] != "global" or window.get("mapping_id"):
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
    _add_grants(devices, domains, mappings)
    for domain in domains.values():
        domain["device_ids"].sort()
        domain["mapped_device_ids"].sort()
    return domains


def _add_grants(devices, domains, mappings):
    """Validate partial aliases against their source windows without adding capacity."""
    for stream in devices:
        device = _integer(stream, "device_id")
        seen = set()
        for window in stream["windows"]:
            if window["memory"] != "global" or not window.get("mapping_id"):
                continue
            token = _integer(window, "mapping_id", minimum=1)
            domain = _integer(window, "gm_domain_id")
            origin = _integer(window, "source_byte_origin")
            size = _integer(window, "bytes", minimum=1)
            if token in seen or domain not in domains or window.get("read_only") != 1:
                raise ValueError("invalid or duplicate GM grant")
            seen.add(token)
            file, offset, end = mappings[domain]
            if (
                file != (stream["backing_device"], stream["backing_inode"])
                or window["backing_offset"] != offset + origin
                or origin + size > end - offset
            ):
                raise ValueError("GM grant does not match its source backing/range")
            if device not in domains[domain]["mapped_device_ids"]:
                domains[domain]["mapped_device_ids"].append(device)


def summarize(capture, annotations):
    if capture["mode"] != "all" or capture["tile_detail"] == "tile_only":
        raise ValueError("shared global memory totals require an all-access capture with traffic counts")
    tasks = event_tasks(capture)
    domains = _domains(capture["devices"])
    spans = defaultdict(set)
    traffic = defaultdict(lambda: {"read_bytes": 0, "write_bytes": 0})
    if not capture["devices"]:
        raise ValueError("shared GM report requires at least one Device")
    sync_capture = capture.get("sync_capture", "sync_accesses" in capture["devices"][0])
    for stream in capture["devices"]:
        if ("sync_accesses" in stream) != sync_capture:
            raise ValueError("Device streams have different synchronization collection settings")
        if stream.get("complete") is not True or stream["capture_id"] != capture["capture_id"]:
            raise ValueError("incomplete Device stream or mismatched capture ID")
        if event_tasks(stream) != tasks or stream.get("selected_tasks") != capture.get("selected_tasks"):
            raise ValueError("Device stream and GM report have different task selections")
        device = stream["device_id"]
        for access in stream["accesses"]:
            if access["memory"] == "global":
                target = access.get("gm_domain_id", stream["gm_domain_id"])
                if target not in domains or device not in domains[target]["mapped_device_ids"]:
                    raise ValueError(f"Device {device} accessed unmapped GM {target}")
            elif access["memory"] == "local":
                target = (access.get("source_device_id", device), _integer(access, "core_id"))
            else:
                continue
            core, pe = access.get("issuer_core_id"), access.get("pe_id")
            actor = access["actor"]
            tally = traffic[target, device, actor, core, pe]
            spans[target, device, actor, core, pe, access["op"]].update(_footprint(access))
            field = access["op"] + "_bytes"
            size = traffic_bytes(access)
            tally[field] += size
            if access.get("footprint_source") == "semantic":
                tally["logical_" + field] = tally.get("logical_" + field, 0) + size
    _place_objects(domains, annotations)
    sram_traffic = []
    for (domain, device, actor, core, pe), tally in traffic.items():
        ranges = {op + "_ranges": _range_union(spans[domain, device, actor, core, pe, op]) for op in ("read", "write")}
        entry = {"device_id": device, "actor": actor, "core_id": core, "pe_id": pe, **tally, **ranges}
        if isinstance(domain, tuple):
            sram_traffic.append(dict(entry, source_device_id=domain[0], source_core_id=domain[1]))
        else:
            domains[domain]["traffic"].append(entry)
    return {
        "capture_id": capture["capture_id"],
        "sync_capture": sync_capture,
        **{k: capture[k] for k in ("selected_tasks", "projected_tasks") if k in capture},
        "domains": [domains[d] for d in sorted(domains)],
        "sram_traffic": sram_traffic,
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

    def add_traffic(label, entries, rows):
        for entry in entries:
            actor = "Host"
            if entry["actor"] == "pe":
                lane = "Executor" if entry["pe_id"] is None else f"PE {entry['pe_id']}"
                actor = f"Core {entry['core_id']} / {lane}"
            elif entry["actor"] == "dma":
                actor = f"Core {entry['core_id']} DMA (requested by PE {entry['pe_id']})"
            for op in ("read", "write"):
                ranges = entry[op + "_ranges"]
                if ranges:
                    offsets = ", ".join(f"[{lo:#x}, {hi:#x})" for lo, hi in ranges)
                    total = entry[op + "_bytes"]
                    logical = entry.get("logical_" + op + "_bytes", 0)
                    rows.append((label, entry["device_id"], actor, op, total, logical, offsets))

    for domain in summary["domains"]:
        add_traffic(f"GM {domain['gm_domain_id']}", domain["traffic"], traffic)
    sram = []
    for entry in summary["sram_traffic"]:
        add_traffic(f"Device {entry['source_device_id']} / Core {entry['source_core_id']}", [entry], sram)

    def table(title, columns, values):
        cells = "".join(f"<th>{heading}</th>" for heading in columns)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in values)
        return f"<h2>{title}</h2><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"

    scope = ""
    if "selected_tasks" in summary:
        ids = ", ".join(str(t) for t in summary["selected_tasks"])
        scope = f"<p>PE traffic covers task IDs {ids}. Host transfers cover the run.</p>"
    if "projected_tasks" in summary:
        ids = ", ".join(str(t) for t in summary["projected_tasks"])
        recorded = ", ".join(str(t) for t in summary["selected_tasks"]) if "selected_tasks" in summary else "all tasks"
        scope = f"<p>Recorded PE scope: {recorded}. Exported PE task IDs: {ids}. Host transfers cover the run.</p>"
    record_url = quote(os.path.relpath(directory / "memory_accesses.json", destination.parent))
    columns = ("Issuing Device", "Issuer", "Access", "Total (B)", "Logical Tile (B)", "Touched byte ranges")
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Device SRAM and shared global memory</title>'
        "<style>body{font:16px system-ui;color:#192f31;max-width:1000px;margin:3rem auto;padding:0 1rem}"
        "table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:.6rem;border-bottom:1px solid #ccd8d2}"
        "h2{margin-top:2rem}</style><h1>Device SRAM and shared global memory</h1>"
        + f"<p>Capture {escape(summary['capture_id'])} · Kernel sync collection "
        + ("enabled" if summary["sync_capture"] else "disabled")
        + "</p>"
        + table(
            "Physical capacity",
            ("Domain", "Home Devices", "Mapped by Devices", "Capacity (B)", "Declared range union (B)"),
            rows,
        )
        + table("Declared objects", ("Domain", "Name", "Data class", "Byte range", "Size (B)"), objects)
        + scope
        + "<p>Traffic includes measured transfers and logical Tile bytes. Each active Tile lane contributes "
        "its width, including repeated addresses. Ranges show unique bytes.</p>"
        + table("Global memory accesses", ("Target GM", *columns), traffic)
        + table("Application SRAM accesses", ("Target SRAM", *columns), sram)
        + f'<p><a href="{record_url}">Captured operations, offsets and timestamps</a></p></html>'
    )
    layout_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    destination.write_text(html, encoding="utf-8")
