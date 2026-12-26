# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Recover the physical Indexer roles from submitted native bindings and WSE task captures."""

import json
import os
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from ...common.exchange.native import upload
from .dispatch_counts import capture_counts
from .native_validation import read

SEND = struct.Struct("<5I")
ROUTE = ("qr", "qb", "rope", "post", "latent", "weight")


@dataclass(frozen=True)
class Stage:
    name: str
    kernel: int
    sites: tuple
    group: int | None = None
    rounds: int = 0


def decode(record, role, child, devices):
    scalars, tensors = record["scalars"], record["tensors"]
    if not scalars:
        assert not tensors, f"{role} has no native placement"
        return None

    def row(count, first):
        result = tuple((scalars[first + i // 12] >> (5 * (i % 12))) & 31 for i in range(count))
        assert len(set(result)) == count and all(site < 30 for site in result), f"{role} invalid Core placement"
        return result

    if role in ("idx_qb", "idx_post", "qb", "post"):
        count, phase, kernel = scalars[:3]
        assert phase == (2 if role.endswith("post") else 1)
        assert len(scalars) in (6, 12)
        if len(scalars) == 12:
            assert count == 30 and phase == 2 and tuple(scalars[7:11]) == tuple(devices)
            assert scalars[11] >> 30 == 0
        stage = Stage(
            role, kernel, row(count, 3), scalars[6] if len(scalars) == 12 else None, 1 if len(scalars) == 12 else 0
        )
        expected = [(core, tag) for core in stage.sites for tag in (2, 0, 0)]
    elif role in ("idx_weights", "weights"):
        assert len(scalars) == 20 and scalars[:2] == [20, 0] and tuple(scalars[4:8]) == tuple(devices)
        stage = Stage(role, scalars[2], row(20, 8 + 3 * child), scalars[3], 1)
        expected = [(core, tag) for core in stage.sites for tag in (2, 0)]
    elif role == "key":
        assert child == 0
        if len(scalars) == 4:
            stage = Stage(role, 0, row(1, 1))
            expected = [(stage.sites[0], tag) for tag in (0,) * 5 + (2,) * 5]
        else:
            assert len(scalars) == 12 and scalars[0] == 8 and scalars[6] == scalars[8] == 0
            stage = Stage(role, scalars[5], row(8, 9), scalars[4], 1)
            expected = [(core, tag) for core in stage.sites for tag in (2, 0)]
    elif role == "qa":
        assert len(scalars) == 6 and scalars[0] == child
        n = (10 * scalars[2] + 3 - child) // 4
        stage = Stage(role, 14, row(n, 3))
        expected = [(stage.sites[i % n], tag) for tag in (2, 0) for i in range(20)]
    else:
        assert len(scalars) == 8 and tuple(scalars[4:8]) == tuple(devices)
        stage = Stage(role, scalars[0], tuple(range(30)), scalars[1], 1)
        mask = scalars[3]
        assert mask >> 30 == 0
        expected = [(core, 0) for core in range(30)]
        expected.extend((core, 0) for core in range(30) if mask & (1 << core))
        assert all(t["shapes"][0] >= 128 and t["shapes"][0] % 64 == 0 for t in tensors[:30])
        assert all(t["shapes"][0] % 24 == 0 for t in tensors[30:])
    assert len(tensors) == len(expected), f"{role} wrong argument count"
    for i, (view, (core, tag)) in enumerate(zip(tensors, expected, strict=True)):
        assert view["window"] == core, f"{role}[{i}] nonlocal operand or wrong execution Core"
        assert view["tag"] == tag, f"{role}[{i}] wrong input/output direction"
    return stage if stage.sites else None


def plan(root, child, devices):
    manifest = root.abi.records
    if "idx_post" in manifest:
        order = ("idx_weights", "idx_qb", "idx_post")
    elif "qb" in manifest:
        order = ("qa", "producer", *ROUTE, "weights", "deliver", "key")
    elif "key" in manifest:
        order = ("producer", "deliver", "key", "publish")
    else:
        order = ("norm", "weights")
    assert set(manifest) <= set(order), "unexpected Indexer stage"
    stages = []
    for role in order:
        if role not in manifest:
            continue
        stage = decode(manifest[role][child], role, child, devices)
        if stage is not None:
            stages.append(stage)
    return tuple(stages)


def required_edges(stages):
    tails = {}
    edges = set()
    for stage in stages:
        for core in stage.sites:
            if core in tails:
                edges.add((tails[core], stage.name))
            tails[core] = stage.name
    names = [s.name for s in stages]
    if "idx_post" in names:
        edges.update({("idx_weights", "idx_post"), ("idx_qb", "idx_post")})
    sequences = (("qa", "producer", *ROUTE), ("norm", "weights"), ("deliver", "key"))
    if "key" in names and "weights" not in names:
        sequences = (("producer", "deliver", "key", "publish"),)
    elif "publish" in names:
        sequences = (("producer", "deliver", "publish"),)
    for sequence in sequences:
        present = [s for s in sequence if s in names]
        edges.update(zip(present, present[1:]))
    return edges


def check_graph(document, stages):
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    assert len(tasks) == len(stages), "unexpected Indexer task count"
    by_id = {}
    for task, stage in zip(tasks, stages, strict=True):
        task_id = str(task["task_id"])
        assert task_id and task_id not in by_id, "duplicate Indexer task ID"
        assert [k for k in task["kernel_ids"] if k >= 0] == [stage.kernel], f"{stage.name} wrong kernel"
        assert task["block_num"] == len(stage.sites), f"{stage.name} wrong Block count"
        by_id[task_id] = stage.name
    required = required_edges(stages)
    direct = set()
    for edge in document["edges"]:
        pred, succ = str(edge["pred"]), str(edge["succ"])
        assert pred in by_id and succ in by_id, "absent Indexer endpoint"
        pair = by_id[pred], by_id[succ]
        assert pair in required, f"unexpected Indexer dependency {pair}"
        if edge.get("source") == "explicit":
            assert pair not in direct, f"duplicate Indexer dependency {pair}"
            direct.add(pair)
    assert direct == required, f"missing Indexer dependencies {required - direct}"
    return by_id


def _synchronization(path, folders, stages, mapping):
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == len(folders), issues
    expected = set()
    members = defaultdict(set)
    sync = {}
    for d, local in stages.items():
        for stage in local:
            for block, k in enumerate(stage.sites):
                for pe in range(4):
                    expected.add((stage.name, d, block, k, pe))
                    if stage.group is not None:
                        key = stage.name, stage.group
                        members[key].add((d, k, pe))
                        sync[key] = stage.rounds
    seen = set()
    for begin, _ in kernels.values():
        d, k, pe = endpoint(begin)
        seen.add((mapping[d, str(begin["task_id"])], d, begin["block_idx"], k, pe))
    assert len(kernels) == len(seen) and seen == expected, "wrong Indexer physical Block or PE"
    observed = Counter()
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        if sample["kind"] != "group":
            continue
        role = mapping[sample["device_id"], str(sample["task_id"])]
        key = (role, sample["group_id"])
        assert barrier["complete"] and key in members, "incomplete or unknown Indexer Group"
        actual = set()
        for rank, event in barrier["arrivals"].items():
            actual.add(endpoint(event))
            assert endpoint(barrier["releases"][rank]) == endpoint(event)
            assert mapping[event["device_id"], str(event["task_id"])] == role
        assert actual == members[key], f"{role} wrong Group membership"
        observed[key] += 1
    assert observed == sync, f"unexpected Indexer Group rounds {observed} vs {sync}"
    return [{"stage": role, "group": group, "rounds": count} for (role, group), count in observed.items()]


def _transfers(binding):
    if hasattr(binding, "q_binding"):
        yield from binding.q_binding.transfers
        yield binding.k_binding.delivery
    elif hasattr(binding, "qa") and hasattr(binding, "fixture"):
        yield binding.fixture
        yield from binding.transfers
    elif hasattr(binding, "pipeline"):
        yield binding.producer
        yield binding.delivery
        yield binding.writeback
    elif hasattr(binding, "transfers"):
        yield binding.transfers


def check_replaced_input(binding, registration, ep):
    """Replace one byte after the final observation and reject replay before submission."""
    worker = binding.root.batch.worker
    last = ep.slice(ep.nbytes - 1, 1)
    value = int(read(worker, last, "u1", (1,))[0])
    upload(worker, last.address, bytes([value ^ 1]))
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(worker, "submit", lambda *_, **kw: pytest.fail("stale Indexer input reached submit"))
        with pytest.raises(ValueError, match="generation"):
            binding.validate()
        with pytest.raises(ValueError, match="generation"):
            registration.launch(binding)


def check_send_list(raw, expected):
    assert Counter(SEND.iter_unpack(raw)) == Counter(expected), "wrong Indexer physical endpoint or shard order"


def check_sends(worker, plans, transfers):
    """Verify each deployed exchange plan (standard collective or AllToAllV) against logical routes."""
    assert len(plans) == 120
    transfers = list(transfers)
    ordered = sorted(plans, key=lambda ep: (ep.device_id, ep.core))
    ranks = {(ep.child, ep.core): i for i, ep in enumerate(ordered)}
    assert len(ranks) == 120
    first_mode = struct.unpack_from("<I", read(worker, ordered[0], "u1", (ordered[0].nbytes,)).tobytes())[0]
    if first_mode == 1:
        if ordered[0].nbytes == 640:
            active_bcast = 0
            expected_n = None
            for ep in ordered:
                raw = read(worker, ep, "u1", (ep.nbytes,)).tobytes()
                mode, in_b, size, payload = struct.unpack_from("<4I", raw)
                assert mode == 1
                if in_b:
                    active_bcast += 1
                    expected_n = size
                    assert 2 <= size <= 16 and payload == transfers[0][0].nbytes
            assert expected_n is not None and active_bcast == expected_n
        else:
            gathers = reps = scatters = receivers = 0
            for ep in ordered:
                raw = read(worker, ep, "u1", (ep.nbytes,)).tobytes()
                mode, hb, in_g, is_r, in_s, sc_n, _, is_rec = struct.unpack_from("<8I", raw)
                assert mode == 1 and hb in (128, 256)
                gathers += in_g
                reps += is_r
                scatters += in_s
                receivers += is_rec
                if in_s:
                    assert sc_n in (8, 9)
            assert gathers == 64 and reps == 8 and scatters in (8, 9) and receivers > 0
        return sum(ep.nbytes for ep in plans)

    bases = [worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core).base for ep in ordered]
    notify = [ep.address.base - base + ep.nbytes for ep, base in zip(ordered, bases, strict=True)]
    sends = [Counter() for _ in ordered]
    incoming = Counter()
    for src, dst in transfers:
        a, b = ranks[src.child, src.core], ranks[dst.child, dst.core]
        assert src.nbytes == dst.nbytes
        if a != b:
            incoming[b] += src.nbytes
        sends[a][
            b, src.address.base - bases[a], dst.address.base - bases[b], src.nbytes, notify[b] if a != b else 0
        ] += 1
    for rank, ep in enumerate(ordered):
        raw = read(worker, ep, "u1", (ep.nbytes,)).tobytes()
        mode, n, offset, total = struct.unpack_from("<4I", raw)
        assert mode == 0
        assert (offset, total) == (notify[rank] if incoming[rank] else 0, incoming[rank])
        assert n == sends[rank].total()
        check_send_list(raw[16 : 16 + n * SEND.size], sends[rank])
    return sum(ep.nbytes for ep in plans)


def check_post_sends(worker, producer, weight):
    transfers = []
    for (token, stripe), (target, sources) in producer.tables.items():
        frame = producer.frames[target.child, target.core]
        assert frame.query == (token, stripe)
        for src in producer.frames.values():
            if src.rank is not None and src is not frame:
                half = src.half(token)
                assert half.nbytes in (128, 256)
                transfers.append((half, frame.endpoint("rope").slice(half.nbytes * src.rank, half.nbytes)))
        if (target.child, target.core) != (weight.child, weight.core):
            transfers.append((weight.slice(token * 64, 64), frame.endpoint("weight_row")))
    return check_sends(worker, producer.send_plans, transfers)


def check_qw_tables(worker, binding, counts):
    producer = binding.projection
    stages = {}
    for site, frame in producer.frames.items():
        if frame.rank is None:
            continue
        control = read(worker, frame.endpoint("qb_ctl"), "<u4", (16,))
        assert tuple(control[:3]) == (1, 1280, 64 * frame.rank)
        assert frame.rank not in stages
        stages[frame.rank] = (site, frame.arena, control[8:])
    assert set(stages) == set(range(64))
    weight = binding.delivery.weight
    for (token, stripe), (target, sources) in producer.tables.items():
        site = (target.child, target.core)
        f = producer.frames[site]
        assert f.query == (token, stripe)
        assert binding.scan_inputs["scan_q"][token, stripe] == f.endpoint("record")
        expected = []
        for rank in range(64):
            owner, arena, offsets = stages[rank]
            src = arena.slice(int(offsets[token]), 128)
            if site == owner:
                assert src == f.endpoint("rope").slice(rank * 128, 128)
            else:
                expected.append(src)
                counts["post_half"] += 128
        if site != (weight.child, weight.core):
            expected.append(weight.slice(64 * token, 64))
            counts["post_weight"] += 64
            assert binding.scan_inputs["scan_weights"][token, stripe] == f.endpoint("weight_row")
        else:
            assert binding.scan_inputs["scan_weights"][token, stripe] == weight.slice(64 * token, 64)
        assert tuple(expected) == sources, "avoidable Indexer copy or wrong half-head shard"
    counts["directory"] += check_post_sends(worker, producer, weight)
    consumers = {(ep.child, ep.core) for ep in binding.scan_inputs["scan_q"].values()}
    assert len(consumers) == len(producer.tables)
    assert counts["post_half"] == 128 * (64 * len(consumers) - len(consumers & {row[0] for row in stages.values()}))
    assert counts["post_weight"] == 64 * (len(consumers) - int((weight.child, weight.core) in consumers))


def _audit_tables(binding):
    worker = binding.root.batch.worker
    counts = Counter()
    for transfer in _transfers(binding):
        if transfer is None:
            continue
        wanted = defaultdict(list)
        for record in transfer.transfers:
            src, dst = record[:2]
            if len(record) == 3:
                wanted[dst.child, dst.core].append((dst.address.base, record[2].address.base, src.nbytes, 0))
            kind = "peer" if src.child != dst.child else "other_core" if src.core != dst.core else "local"
            counts[kind] += src.nbytes
            counts["stores"] += src.nbytes * (len(record) - 1)
        counts["directory"] += check_sends(worker, transfer.tables[:120], (rec[:2] for rec in transfer.transfers))
        assert len(transfer.tables) == 120 + len(wanted)
        for table in transfer.tables[120:]:
            raw = read(worker, table, "u1", (table.nbytes,)).tobytes()
            assert list(struct.iter_unpack("<QQII", raw)) == wanted.pop((table.child, table.core))
            counts["directory"] += table.nbytes
        assert not wanted
    if hasattr(binding, "projection"):
        check_qw_tables(worker, binding, counts)
        assert counts["post_half"] == 974848 and counts["post_weight"] == 7616
    return dict(counts)


def inspect_projection(path, devices, binding, entry):
    path = Path(path)
    root = binding.root
    counts = capture_counts(path)
    assert counts["runs"] == counts["next_level"] == 1, "Indexer requires one real grouped invocation"
    assert counts["dispatches"] == len(root.children)
    assert counts["ordered_devices"] == [devices[c] for c in root.children]
    stages = {}
    mapping = {}
    folders = []
    for file in dispatch_files(path, "dispatch_identity.json"):
        data = json.loads(file.read_bytes())
        child = data["chip_rank"]
        assert child in root.children
        assert data["callable_digest"] == entry.digest.hex(), "wrong registered Indexer callable"
        assert data["group_size"] == len(root.children) and data["group_index"] == root.children.index(child)
        device = devices[child]
        expected = plan(root, child, devices)
        ids = check_graph(json.loads(file.with_name("deps.json").read_bytes()), expected)
        mapping.update({(device, task): role for task, role in ids.items()})
        stages[device] = expected
        folders.append(file.parent)
    assert len(mapping) == counts["tasks"]
    assert counts["blocks"] == sum(len(t.sites) for local in stages.values() for t in local)
    classification = {}
    for local in stages.values():
        for stage in local:
            kind = (
                "communication"
                if stage.name in {"producer", "deliver", "qr", "rope", "latent", "weight", "publish", "norm"}
                else "compute"
            )
            label = str(stage.kernel)
            assert classification.setdefault(label, kind) == kind
    assert set(classification) == set(counts["by_kernel"])
    evidence = dict(counts=counts, verified_roles=classification, logical_exchange_bytes=_audit_tables(binding))
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        evidence["groups"] = _synchronization(path, folders, stages, mapping)
    (path / "indexer-checks.json").write_text(json.dumps(evidence, indent=2))
    return evidence
