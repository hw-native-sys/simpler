# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reconstruct the live SRAM intervals independently of the backbone planner."""

import json
from collections import Counter


def _usage(ranges, capacity, reserve):
    """Charge whole aligned allocations, including unused header tails."""
    end = used = 0
    for start, size, name in sorted([*ranges, (capacity - reserve, reserve, "runtime")]):
        assert start >= end and size > 0, (name, start, size, end)
        end = start + size
        assert end <= capacity, (name, end, capacity)
        used += size
    return used


def _resident(model):
    for shards in model.features.values():
        for ep in shards:
            yield "hidden", ep, 1024
    for cache in model.caches.values():
        main, index = cache.main_cache, cache.index_cache
        split, combined = index["split_table"].size, index["combined_table"].size
        sizes = dict(
            split_k=split * 128 * 64,
            split_s=split * 128 * 4,
            combined_k=combined * 16 * 544,
            split_pages=split * 4,
            combined_pages=combined * 4,
        )
        pages = main["pages"]["endpoints"]
        assert len(pages) == len(cache.key.targets)
        for ep in pages.values():
            yield "main_pages", ep, main["table"].nbytes
        spans = []
        for name, size in sizes.items():
            replicas = index[name]["endpoints"]
            assert len(replicas) == 8
            for ep in replicas.values():
                spans.append((ep.address.base, ep.address.base + size))
                yield name, ep, size
        for row in cache.key.targets:
            for ep in row:
                assert any(lo <= ep.address.base and ep.address.base + ep.nbytes <= hi for lo, hi in spans)
    for layer, scan in model.scans.items():
        # C2 headers are slices of live allocator frames. Charge their frames only once.
        if layer < 20:
            roots = scan.output_addresses["selected_positions"]
            assert len(roots) == 8
            for ep in roots.values():
                frame, origin, _, _ = model.worker._fixed_allocations[ep.address.identity]
                assert origin == model.windows[model.core_index[ep.core]].identity
                assert ep.nbytes == 513 * 4 and 0 <= ep.address.base - frame.base <= frame.nbytes - ep.nbytes
        headers = {}
        for name, count, words in (("selection_fa", 80, 513), ("cand_pool", 120, 2049)):
            outputs = scan.outputs.get(name, {})
            assert len(outputs) == (count if layer == 20 or name == "selection_fa" else 0)
            for ep in outputs.values():
                if layer < 20:
                    # C2 replicas are Scan frame slices. Check ownership and bounds, but charge the frame once.
                    frame, origin, _, _ = model.worker._fixed_allocations[ep.address.identity]
                    assert origin == model.windows[model.core_index[ep.core]].identity
                    assert 0 <= ep.address.base - frame.base <= frame.nbytes - ep.nbytes
                    continue
                headers[name, ep.address.base] = words * 4
                yield name, ep, words * 4
        for region in scan.writable_writes():
            (start,) = region.starts
            capacity = headers.pop((region.name, start), 0)
            assert 0 < region.size <= capacity, region
        assert not headers


def audit_sram(model, config=None):
    windows = {w.identity: w for w in model.windows}
    if config is not None:
        profile = json.loads(config.read_text())
        capacity = profile["hardware"]["sram_bytes_per_core"]
        reserve = profile["runtime"]["sram_reserve_bytes_per_core"]
    else:
        capacity = model.windows[0].nbytes
        reserve = 0
    assert len(windows) == 120 and all(w.nbytes + reserve == capacity for w in windows.values())
    spans = {key: [(model.application_bytes, model.receiver_bytes, "receivers")] for key in windows}
    for buffer, origin, offset, size in model.worker._fixed_allocations.values():
        assert buffer.base == windows[origin].base + offset and 0 < buffer.nbytes <= size
        spans[origin].append((offset, size, "allocation"))
    # Operator slices can share an allocation. Check them for aliases without charging them twice.
    slices = {key: [] for key in windows}
    for layer in model.layers:
        for name, count in (("wo_input", 64), ("hc_ffn", 80)):
            workspace = layer.stages[name]["workspace"]
            assert len(workspace) == count
            for (_, core), view in workspace.items():
                key = model.windows[model.core_index[core]].identity
                assert view.window.identity == key and view.nbytes == 64 << 10
                _, origin, start, size = model.worker._fixed_allocations[view.address.identity]
                assert origin == key and start <= view.offset <= start + size - view.nbytes
                slices[key].append((view.offset, view.nbytes, name))
    for name, ep, size in _resident(model):
        window = model.windows[model.core_index[ep.core]]
        frame, origin, _, _ = model.worker._fixed_allocations[ep.address.identity]
        assert origin == window.identity and ep.nbytes == size, name
        assert frame.base == ep.address.base and frame.nbytes == size, name
        slices[origin].append((ep.address.base - window.base, size, name))
    for ranges in slices.values():
        _usage(ranges, capacity, reserve)
    used = [_usage(spans[w.identity], capacity, reserve) for w in model.windows]
    return dict(cores=used, peak_bytes=max(used), min_free_bytes=capacity - max(used), reserve_bytes=reserve)


def audit_reuse(values, calendar):
    """Prove each overlapping reuse follows every prior user in the completion DAG."""
    ancestors = []
    for task, waits in enumerate(calendar["waits"]):
        parents = set(waits)
        for parent in waits:
            assert 0 <= parent < task, (task, parent)
            parents.update(ancestors[parent])
        ancestors.append(parents)

    # Both QR slices retain the root base, including the scale view at byte 10240.
    accesses = {v["address"]: set() for v in values}
    for task in calendar["bindings"]:
        for block in task["blocks"]:
            for view in block["views"]:
                if view["base"] in accesses:
                    accesses[view["base"]].add(task["task"])

    slots = {}
    for v in sorted(values, key=lambda item: item["first_task"]):
        first, last = v["first_task"], v["last_task"]
        remaining = accesses[v["address"]]
        users = {task for task in remaining if first <= task <= last}
        assert first < last and {first, last} <= users, (v, users)
        remaining.difference_update(users)
        prior = slots.setdefault(v["core"], [])
        for other, readers in prior:
            if other["offset"] < v["offset"] + v["reserved"] and v["offset"] < other["offset"] + other["reserved"]:
                missing = readers - ancestors[first]
                assert not missing, f"Core {v['core']} task {first} reuses SRAM before tasks {sorted(missing)} complete"
        prior.append((v, users))
    assert not any(accesses.values()), "receiver access outside its recorded lifetime"


def audit_receivers(directory, model):
    """Match each physical allocation to a planned MLA destination."""
    trace = json.loads((directory / "wse_sram.json").read_bytes())
    pools = {p["core"]: p for p in trace["hbg_pools"]}
    assert set(pools) == set(model.cores)
    values = trace["intermediates"]
    if not model.receiver_bytes:
        assert not values
        return dict(count=0, reused=0, peak=0)
    expected = Counter()
    for layer in model.layers:
        front = layer.stages["front"]
        for name, cores, size in (
            ("hidden", front["qkv"]["kv_cores"], 2048),
            ("qr", front["qkv"]["query_cores"], 10560),
            ("query", front["outputs"]["query"]["cores"], 32768),
        ):
            targets, sources = front["delivery"][name]
            assert not targets
            owners = [core for row in cores for core in row] if name == "query" else cores
            assert len(owners) == {"hidden": 40, "qr": 64, "query": 80}[name]
            assert len(sources) == {"hidden": 80, "qr": 80, "query": 64}[name]
            expected.update((core, size) for core in owners)
    assert Counter((v["core"], v["bytes"]) for v in values) == expected
    for v in values:
        p = pools[v["core"]]
        assert p["bytes"] == model.receiver_bytes
        assert v["address"] == p["base"] + v["offset"]
        assert 0 <= v["offset"] and v["offset"] + v["reserved"] <= model.receiver_bytes
    audit_reuse(values, json.loads((directory / "calendar.json").read_bytes()))
    reused = sum(bool(v["reused_from"]) for v in values)
    assert reused > 0
    return dict(count=len(values), reused=reused, peak=max(v["peak"] for v in values))
