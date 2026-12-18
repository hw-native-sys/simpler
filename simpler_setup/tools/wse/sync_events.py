# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Interpret chip synchronization word measurements and application-declared publication protocols."""

from collections import defaultdict


def _overlaps(row, offset, size):
    return row["offset"] < offset + size and offset < row["offset"] + row["bytes"]


def _identity(row):
    return row["issuer_core_id"], row["pe_id"]


def _actor(spec):
    if not isinstance(spec, dict) or any(type(spec.get(k)) is not int or spec[k] < 0 for k in ("core_id", "pe_id")):
        raise ValueError(f"invalid synchronization protocol PE: {spec!r}")
    return spec["core_id"], spec["pe_id"]


def _coverage(ranges, start, end):
    cursor = start
    for lo, hi in sorted(ranges):
        if lo > cursor:
            break
        cursor = max(cursor, hi)
    return cursor >= end


def _app_capacity(capture, source_device=None):
    for w in capture["windows"]:
        if w["memory"] == "sync" and w.get("source_device_id") == source_device:
            capacity = w.get("app_bytes")
            if type(capacity) is not int or not 0 <= capacity <= w["bytes"]:
                raise ValueError("invalid application synchronization SRAM extent")
            return capacity
    return 0


def _competing_publication(capture, store, load):
    """Check the original capture before Device and dispatch filtering."""
    words = capture.get("sync_write_words", {})
    offset, width = store["offset"], store["bytes"]
    for word in range(offset & ~3, offset + width, 4):
        for row in words.get(word, ()):
            if row is store or row["monotonic_ns"] > load["end_ns"] or not _overlaps(row, offset, width):
                continue
            if (row["offset"], row["bytes"]) != (offset, width) or row.get("written") in (None, store["written"]):
                return True
    return False


def _data_window(stream, row):
    if row["memory"] == "global":
        return "global", row.get("gm_domain_id", stream["gm_domain_id"])
    return "local", row.get("source_device_id", stream["device_id"]), row["core_id"]


def protocol_writes(streams):
    """Index physical data windows once, keeping each writing Device distinct."""
    writes = defaultdict(lambda: defaultdict(list))
    for stream in streams:
        for row in stream["accesses"]:
            if row["op"] == "write":
                writes[_data_window(stream, row)][stream["device_id"]].append(row)
    return writes


def _peer_overwrite(capture, data, first, last):
    writes = capture.get("protocol_writes")
    if not writes:
        return False
    start, size = data["offset"], data["bytes"]
    for device, rows in writes.get(_data_window(capture, data), {}).items():
        if device == capture["device_id"]:
            continue
        for row in rows:
            stamp = row["monotonic_ns"]
            # The process-wide DMA trace only records completion. Its start can precede the last read.
            if row.get("end_ns", stamp) < first or (stamp > last and row["actor"] != "dma"):
                continue
            if "operands" in row:
                if any(first <= op["monotonic_ns"] <= last and _overlaps(op, start, size) for op in row["operands"]):
                    return True
            elif "ranges" in row:
                if any(lo < start + size and start < lo + length for lo, length in row["ranges"]):
                    return True
            elif _overlaps(row, start, size):
                return True
    return False


def _protocol_check(spec, capture, synced, accesses, origin, window_key, dma_notifications):  # noqa: PLR0912
    name, offset, width, target = (spec[k] for k in ("name", "offset", "bytes", "target"))
    capacity = _app_capacity(capture)
    if (
        not isinstance(name, str)
        or not name
        or type(offset) is not int
        or type(width) is not int
        or type(target) is not int
        or width not in (1, 2, 4, 8)
        or offset < 0
        or offset % width
        or offset + width > capacity
        or not 0 <= target < (1 << (8 * width))
    ):
        raise ValueError(f"invalid synchronization protocol word: {spec!r}")
    producer, consumer = _actor(spec["producer"]), _actor(spec["consumer"])
    data = spec["data"]
    if not isinstance(data, dict) or type(data.get("offset")) is not int or type(data.get("bytes")) is not int:
        raise ValueError(f"invalid protected data interval: {data!r}")
    key, start, end = window_key(data), data["offset"], data["offset"] + data["bytes"]
    data_capacity = next((w["bytes"] for w in capture["windows"] if window_key(w) == key), 0)
    if key == "sync" or not 0 <= start < end <= data_capacity:
        raise ValueError(f"invalid protected data interval: {data!r}")
    touching = [(i, r) for i, r in enumerate(synced) if "source_device_id" not in r and _overlaps(r, offset, width)]
    exact = [(i, r) for i, r in touching if (r["offset"], r["bytes"]) == (offset, width)]
    hits = [(i, r) for i, r in exact if _identity(r) == consumer and r.get("observed") == target]
    protected = []
    for r in accesses:
        if r["actor"] != "pe" or r["window"] != key:
            continue
        if not any(lo < end and start < hi for lo, hi in r.get("ranges", [(r["start"], r["end"])])):
            continue
        if "footprint_bytes" in r:
            if "operands" not in r:
                return "warning", "Use --tile-detail operands to establish exact protected Tile accesses.", None
            for operand in r["operands"]:
                lo, hi = operand["offset"], operand["offset"] + operand["bytes"]
                if lo < end and start < hi:
                    op = {**r, "stamp": operand["monotonic_ns"] - origin, "duration_ns": 0}
                    protected.append((op, [(lo, hi)]))
        else:
            protected.append((r, [(r["start"], r["end"])]))
    reads = [r for r, ranges in protected if ranges and (r["core"], r["pe"]) == consumer and r["op"] == "read"]
    writes = [
        (r, ranges) for r, ranges in protected if ranges and (r["core"], r["pe"]) == producer and r["op"] == "write"
    ]
    if not reads or capture["mode"] != "all" or capture["tile_detail"] == "tile_only":
        return "warning", "Full data access coverage is required.", None
    actors = (producer, consumer)
    scope_counts = [sum((s["core_id"], s["pe_id"]) == actor for s in capture["kernel_scopes"]) for actor in actors]
    if scope_counts != [1, 1]:
        return "warning", "Multiple or missing invocations of a declared PE; slot lifetime is ambiguous.", None
    first = min(reads, key=lambda r: r["stamp"])
    last_read_end = max(r["stamp"] + r.get("duration_ns", 0) for r in reads)
    # A PE's earlier observation may belong to a previous invocation reusing this same address.
    observed = [
        (i, r)
        for i, r in hits
        if (r["task_id"], r["block_idx"]) == (first["task"], first["block"]) and r["end_ns"] <= origin + first["stamp"]
    ]
    if not observed:
        if any(
            _identity(r) == consumer
            and r["op"] != "write"
            and "observed" not in r
            and r["end_ns"] <= origin + first["stamp"]
            for _, r in exact
        ):
            return "warning", "A consumer access discarded its observed value before the protected read.", None
        return "error", "Protected data read before observing the target.", None
    acquired = [(i, r) for i, r in observed if r["order"] in ("acquire", "acq_rel")]
    if not acquired:
        return "warning", "The value was observed but ordering of the relaxed access is unknown.", None
    load_index, load = acquired[0]
    writes_before = [
        (i, r)
        for i, r in touching
        if r["monotonic_ns"] <= load["end_ns"] and r["op"] != "read" and r.get("success") is not False
    ]
    candidates = [
        (i, r) for i, r in writes_before if r.get("written") == target and r["offset"] == offset and r["bytes"] == width
    ]
    for event in dma_notifications:
        args = event["args"]
        word = args["notify_offset"]
        if (
            word < offset + width
            and offset < word + 4
            and origin + round(event["ts"] * 1000) <= load["end_ns"]
            and ((word, 4) != (offset, width) or args["notify_value"] == target)
        ):
            return "warning", "A DMA notification may also have supplied the observed value.", None
    if target == 0:
        return "warning", "The observed zero may have come from Worker initialization.", None
    if len(candidates) != 1:
        return "warning", "The observed value has no unique measured publication.", None
    store_index, store = candidates[0]
    if _competing_publication(capture, store, load):
        return "warning", "Another write to the physical sync word may have supplied the observed value.", None
    if any(
        i != store_index and ("written" not in r or (r["offset"], r["bytes"]) != (offset, width))
        for i, r in writes_before
    ):
        return "warning", "Another write may have supplied the same value.", None
    if _identity(store) != producer:
        return "error", "The recorded publication came from a different PE.", None
    if store["order"] not in ("release", "acq_rel"):
        return "warning", "The producer wrote the value but ordering of the relaxed write is unknown.", None
    before = [
        (lo, hi)
        for r, ranges in writes
        if origin + r["stamp"] + r.get("duration_ns", 0) <= store["monotonic_ns"]
        and (r["task"], r["block"]) == (store["task_id"], store["block_idx"])
        for lo, hi in ranges
    ]
    if not _coverage(before, start, end):
        return "error", "Release precedes a full producer write of the protected range.", None
    first_write = min(r["stamp"] for r, _ in writes)
    if _peer_overwrite(capture, data, origin + first_write, origin + last_read_end):
        return "warning", "Another Device may have overwritten the protected range before the last consumer read.", None
    if any(
        r["stamp"] <= last_read_end
        and (
            origin + r["stamp"] + r.get("duration_ns", 0) > store["monotonic_ns"]
            or ((r["core"], r["pe"]) != producer and r["stamp"] + r.get("duration_ns", 0) >= first_write)
        )
        for r, ranges in protected
        if ranges and r["op"] == "write"
    ):
        return "warning", "Protected range may be overwritten before the last consumer read.", None
    if any(
        r["actor"] == "dma"
        and r["op"] == "write"
        and r["window"] == key
        and r["dma_begin_ns"] <= last_read_end
        and first_write <= r["stamp"]
        and any(lo < end and start < hi for lo, hi in r["ranges"])
        for r in accesses
    ):
        return "warning", "A DMA write to the protected range overlapped the exchange.", None
    if any(
        r["actor"] == "host"
        and r["op"] == "write"
        and r["window"] == key
        and r["start"] < end
        and start < r["end"]
        and first_write <= r["stamp"] <= last_read_end
        for r in accesses
    ):
        return "warning", "Host overwrote the protected range during the exchange.", None
    return (
        "ok",
        "Producer wrote the range and published the value before the consumer used it.",
        (store_index, load_index),
    )


def kernel_sync_evidence(
    capture, annotations, accesses, origin, indexed, scopes, window_key, complete, dma_completions
):
    records = capture.get("sync_accesses", [])
    for r in records:
        capacity = _app_capacity(capture, r.get("source_device_id"))
        if r.get("memory") != "sync" or not 0 <= r["offset"] < r["offset"] + r["bytes"] <= capacity:
            raise ValueError("application access overlaps private calendar synchronization SRAM")
    for r in records:
        key = (r["task_id"], r["block_idx"], r["issuer_core_id"], r["pe_id"])
        begin, end = r["monotonic_ns"] - origin, r["end_ns"] - origin
        if len([i for i in indexed[key] if i in scopes and scopes[i][0] <= begin <= end <= scopes[i][1]]) != 1:
            raise ValueError(f"synchronization access outside a unique measured PE invocation: {key}")
    completions = list(dma_completions)
    notifications = [event for event in completions if "notify_offset" in event["args"]]
    has_unobserved_notifications = any(event.get("cat") == "wse.memory.dma" for event in completions)
    results = []
    declarations = annotations.get("sync_protocols", [])
    if not isinstance(declarations, list):
        raise ValueError("expected a list of synchronization protocols")
    for spec in declarations:
        if not isinstance(spec, dict):
            raise ValueError("expected an application synchronization protocol")
        if not complete:
            status, detail, edge = "warning", "The data or PE interval capture is incomplete.", None
        elif has_unobserved_notifications:
            status, detail, edge = "warning", "DMA notification targets were not recorded.", None
        elif "sync_accesses" in capture:
            status, detail, edge = _protocol_check(spec, capture, records, accesses, origin, window_key, notifications)
        else:
            status, detail, edge = "warning", "Kernel synchronization capture was disabled.", None
        results.append({"name": spec["name"], "status": status, "message": detail, "edge": edge})
    return records, results


def _track_map(events, level):
    return {
        e["args"]["name"]: e["tid"]
        for e in events
        if e.get("ph") == "M" and e["name"] == "thread_name" and e["pid"] == level
    }


def sync_write_words(streams, device):
    """Collect competing stores by physical target before splitting into dispatches."""
    words = defaultdict(list)
    for stream in streams:
        for row in stream.get("sync_accesses", ()):
            if row.get("source_device_id", stream["device_id"]) != device:
                continue
            if row["op"] != "read" and row.get("success") is not False:
                for word in range(row["offset"] & ~3, row["offset"] + row["bytes"], 4):
                    words[word].append(row)
    return words


def _dma_notifications(events, records, origin, competing_words=(), *, device_id=None):
    """Link an observed value transition only when exactly one recorded DMA could publish it."""
    writes = defaultdict(list)
    for event in events:
        args = event.get("args", {})
        if event.get("cat") == "wse.dma" and args.get("phase") == "complete" and "notify_offset" in args:
            writes[args["notify_offset"]].append(event)
    candidates = {offset: entries[0] for offset, entries in writes.items() if len(entries) == 1}
    for offset in competing_words:
        candidates.pop(offset, None)
    if not candidates:
        return {}
    # The collector admits only application sync words; calendar SRAM is disjoint and
    # Host copies to sync SRAM are rejected. Any observed overlapping kernel write is ambiguous.
    for r in records:
        if device_id is not None and r.get("source_device_id", device_id) != device_id:
            continue
        if r["op"] != "read" and r.get("success") is not False:
            for word in range(r["offset"] & ~3, r["offset"] + r["bytes"], 4):
                candidates.pop(word, None)
    prior, edges = set(), {}
    for i, r in enumerate(records):
        if "source_device_id" in r:
            continue
        done = candidates.get(r["offset"])
        if done is None or r["op"] != "read" or r["bytes"] != 4 or r["order"] != "acquire" or "observed" not in r:
            continue
        key = (r["offset"], r["task_id"], r["block_idx"], *_identity(r))
        if r["observed"] != done["args"]["notify_value"]:
            prior.add(key)
        elif key in prior and r["end_ns"] - origin >= round(done["ts"] * 1000):
            edges[i] = done
            prior.remove(key)
    return edges


def append_kernel_sync(trace, joined, *, competing_words=(), device_id=None):
    records, checks = joined["sync_accesses"], joined["sync_protocols"]
    level = trace["metadata"]["chip_swimlane_level"]
    if not records:
        return
    events, origin = trace["traceEvents"], trace["metadata"]["timeline_origin_ns"]
    primary = 2 if level >= 2 else 1
    tracks = {lv: _track_map(events, lv) for lv in range(primary, max(primary, min(level, 3)) + 1)}
    edges = defaultdict(list)
    flow_id = max((e["id"] for e in events if isinstance(e.get("id"), int)), default=0)
    for check in checks:
        if check["edge"]:
            src, dst = check["edge"]
            flow_id += 1
            flow = {"id": flow_id, "cat": "flow", "name": check["name"]}
            edges[src].append({**flow, "ph": "s"})
            edges[dst].append({**flow, "ph": "f", "bp": "e"})
    dma_notifications = _dma_notifications(events, records, origin, competing_words, device_id=device_id)
    last, displayed = {}, {}
    for index, r in enumerate(records):
        core, pe = _identity(r)
        signature = (
            r["task_id"],
            r["block_idx"],
            r["pc"],
            r["op"],
            r["order"],
            r["offset"],
            r.get("source_device_id"),
            r["bytes"],
            r.get("observed"),
        )
        repeat = r["op"] == "read" and last.get((core, pe)) == signature
        last[core, pe] = signature
        for lv, tids in tracks.items():
            if lv == primary and repeat and index not in edges and index not in dma_notifications:
                previous = displayed[core, pe]
                previous["observations"] = previous.get("observations", 1) + 1
                previous["last_observation_end_monotonic_ns"] = str(r["end_ns"])
                continue
            args = {
                k: str(v) if isinstance(v, int) and abs(v) >= 2**53 else v
                for k, v in r.items()
                if k not in ("monotonic_ns", "end_ns")
            }
            endpoint = {"pid": lv, "tid": tids[f"Core {core} / PE {pe}"], "ts": (r["monotonic_ns"] - origin) / 1000}
            events.append(
                {
                    **endpoint,
                    "ph": "X",
                    "dur": (r["end_ns"] - r["monotonic_ns"]) / 1000,
                    "cat": "wse.sync.kernel",
                    "name": (f"Device {r['source_device_id']} / " if "source_device_id" in r else "")
                    + f"Sync {r['op']} · +{r['offset']:#x}",
                    "args": args,
                }
            )
            if lv == primary:
                displayed[core, pe] = args
                if (source := dma_notifications.get(index)) is not None:
                    flow_id += 1
                    flow = {"id": flow_id, "cat": "flow", "name": "DMA notification observed"}
                    events.append({**flow, "ph": "s", "pid": source["pid"], "tid": source["tid"], "ts": source["ts"]})
                    events.append({**endpoint, **flow, "ph": "f", "bp": "e", "ts": (r["end_ns"] - origin) / 1000})
                for flow in edges.get(index, ()):
                    # Store and load instruction intervals can overlap on different PEs.
                    stamp = r["monotonic_ns"] if flow["ph"] == "s" else r["end_ns"]
                    events.append({**endpoint, **flow, "ts": (stamp - origin) / 1000})
