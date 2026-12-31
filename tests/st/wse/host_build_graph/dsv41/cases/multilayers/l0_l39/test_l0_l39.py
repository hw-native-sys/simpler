# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Short-history backbone, one EP rank and one launch for all forty layers."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection, TensorArgType

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L0_L39_CONFIG, build_profile, digest, profile_digest
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import owner_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    LI_GROUPS,
    expert_owners,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    tensor_endpoint,
)
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import Reference
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.golden import nrms
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.program import deploy, schedule

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture(autouse=True)
def chain_fixtures(tmp_path, monkeypatch):
    if "DSV41_FIXTURES" not in os.environ:
        monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))


@pytest.fixture(scope="module")
def wse_backbone_profile(tmp_path_factory):
    selected = os.environ.get("DSV41_PROFILE")
    if selected:
        profile = json.loads(Path(selected).read_text())
        # The manifest records the effective (defaults + overrides) profile, not the override file.
        if profile.get("config_sha256") == profile_digest(L0_L39_CONFIG):
            for path, sha in profile["binaries"].items():
                if digest(path) != sha:
                    raise ValueError("selected runtime binary differs from its recorded SHA256: " + path)
            return profile
    root = tmp_path_factory.mktemp("dsv41-l0-l39-profile")
    return build_profile(L0_L39_CONFIG, root)


@pytest.fixture(name="wse_backbone_worker")
def _backbone_worker(st_platform, st_device_ids, wse_backbone_profile):
    previous = RuntimeBuilder._LIB_DIR
    worker = None
    try:
        RuntimeBuilder._LIB_DIR = Path(wse_backbone_profile["lib_dir"])
        worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=119).nbytes == (160 << 20) - (2 << 20)
        yield worker
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            RuntimeBuilder._LIB_DIR = previous


def _usage(ranges, capacity, reserve):
    """Charge whole aligned allocations, including unused header tails."""
    end = used = 0
    for start, size, name in sorted([*ranges, (capacity - reserve, reserve, "runtime")]):
        assert start >= end and size > 0, (name, start, size, end)
        end = start + size
        assert end <= capacity, (name, end, capacity)
        used += size
    return used


def audit_reuse(values, calendar):
    """Prove each new access follows every old Block via Task completion or local execution order."""
    ancestors = []
    for task, waits in enumerate(calendar["waits"]):
        parents = set(waits)
        for parent in waits:
            assert 0 <= parent < task, (task, parent)
            parents.update(ancestors[parent])
        ancestors.append(parents)

    # A Core retires Blocks in row order. Neither ticks nor Tensor Ready imply remote completion.
    positions = {}
    for core, rows in enumerate(calendar["cores"]):
        for index, row in enumerate(rows):
            key = row["task"], row["block"]
            assert key not in positions
            positions[key] = core, index

    # Both QR slices retain the root base, including the scale view at byte 10240.
    accesses = {v["address"]: set() for v in values}
    for task in calendar["bindings"]:
        for rank, block in enumerate(task["blocks"]):
            for view in block["views"]:
                if view["base"] in accesses:
                    core, index = positions[task["task"], rank]
                    assert core == block["core"]
                    accesses[view["base"]].add((task["task"], core, index))

    slots = {}
    for v in sorted(values, key=lambda item: item["first_task"]):
        first, last = v["first_task"], v["last_task"]
        remaining = accesses[v["address"]]
        users = {access for access in remaining if first <= access[0] <= last}
        assert first < last and {first, last} <= {task for task, _, _ in users}, (v, users)
        remaining.difference_update(users)
        prior = slots.setdefault(v["core"], [])
        for other, readers in prior:
            if other["offset"] < v["offset"] + v["reserved"] and v["offset"] < other["offset"] + other["reserved"]:
                for task, core, index in users:
                    for old, source, previous in readers:
                        assert old in ancestors[task] or (source == core and previous < index), (
                            f"Task {task} on Core {core} row {index} reuses SRAM on Core {v['core']} "
                            f"before task {old} on Core {source} row {previous} completes"
                        )
        prior.append((v, users))
    assert not any(accesses.values()), "receiver access outside its recorded lifetime"


def check_capture(document, steps, capture):
    """No K230 may become a predecessor of the next layer, even indirectly."""
    by_id = sorted(document["tasks"], key=lambda t: int(t["task_id"]))
    tasks = [int(t["task_id"]) for t in by_id]
    assert tasks == list(range(len(tasks)))
    kernels = [t["kernel_ids"][0] for t in by_id]
    parents = defaultdict(set)
    for edge in document["edges"]:
        a, b = int(edge["pred"]), int(edge["succ"])
        assert 0 <= a < b < len(tasks)
        parents[b].add(a)
    combines = [i for i, k in enumerate(kernels) if k == 136]
    assert len(combines) == len(steps)
    taps = [i + 1 for step, i in zip(steps, combines, strict=True) if capture and step.layer in (36, 37, 38)]
    assert [i for i, k in enumerate(kernels) if k == 230] == taps
    for tap in taps:
        assert parents[tap] == {tap - 1}
        assert all(tap not in incoming for incoming in parents.values())


def audit_sram(model, directory):
    """Charge original reservations and the injected pools once, including alignment and counter bytes."""
    trace = json.loads((directory / "wse_sram.json").read_bytes())
    profile = json.loads(L0_L39_CONFIG.read_text())
    capacity = profile["hardware"]["sram_bytes_per_core"]
    reserve = profile["runtime"]["sram_reserve_bytes_per_core"]
    used = []
    layout = sorted(trace["hbg_layout"], key=lambda x: x["core"])
    assert [p["core"] for p in layout] == [30 * r + c for r in range(4) for c in range(30)]
    for p in layout:
        assert p["application_bytes"] + reserve == capacity
        assert p["pool_reserved"] == p["pool_bytes"] == 43392
        assert 0 <= p["counter_bytes"] <= 43392
        ranges = [(p["pool_base"] - p["application_base"], 43392, "pool")]
        for entry in p["fixed_ranges"]:
            if entry["kind"] == "bound_input":
                continue
            assert entry["base"] == p["application_base"] + entry["offset"]
            assert 0 < entry["bytes"] <= entry["reserved"] and not (entry["offset"] % 128 or entry["reserved"] % 128)
            ranges.append((entry["offset"], entry["reserved"], entry["kind"]))
        used.append(_usage(ranges, capacity, reserve))
    assert trace["device_id"] == model.device
    return dict(cores=used, peak_bytes=max(used), min_free_bytes=capacity - max(used), reserve_bytes=reserve)


def audit_receivers(directory, model):
    _check_columns(model)
    trace = json.loads((directory / "wse_sram.json").read_bytes())
    pools = {p["core"]: p for p in trace["hbg_pools"]}
    values = trace["intermediates"]
    expected = Counter()
    for query, kv, _ in model.projections.values():
        expected.update((c, 2048) for c in kv)
        expected.update((c, 10560) for c in query)
        expected.update((c, 32768) for c in range(120) if c % 3 != 2)
    assert len(values) == 184 * len(model.steps)
    assert Counter((v["core"], v["bytes"]) for v in values) == expected
    for v in values:
        p = pools[v["core"]]
        assert p["bytes"] == 43392
        assert v["address"] == p["base"] + v["offset"]
        assert 0 <= v["offset"] and v["offset"] + v["reserved"] <= 43392
    calendar = json.loads((directory / "calendar.json").read_bytes())
    audit_reuse(values, calendar)
    _check_mla_targets(model, values, calendar)
    _check_bindings(model, calendar, values)
    dependencies = directory / "deps.json"
    if dependencies.exists():
        check_capture(json.loads(dependencies.read_bytes()), model.steps, model.capture)
    reused = sum(bool(v["reused_from"]) for v in values)
    assert reused > 0
    return dict(count=len(values), reused=reused, peak=max(v["peak"] for v in values))


def _check_columns(model):
    private = (
        "WO.",
        "HCFFN.",
        "QKV.",
        "Window.shard",
        "Combine.landing",
        "QANorm.packet",
        "Indexer.Post.record",
        "Indexer.Post.wrow",
        "Indexer.W.result",
        "K221.gather_mask",
        "HCQA.work",
        "fa_result",
        "fa_length",
        "fa_meta",
        "fa_mask",
        "K.X",
        "C2.kg",
        "C2.records",
        "Gate.dispatch.",
        "FFN.packed.routed",
        "C1.candidate",
        "C2.fa",
    )
    assert not any(column.name.startswith(private) for column in model.columns)
    assert model.args.tensor_count() == len(model.signature) == len(model.caches) + len(model.columns)
    for slot, col in enumerate(model.columns, len(model.caches)):
        assert model.args.tensor(slot) == col.tensor
        assert model.args.tag(slot) == col.tag
        if col.name == "ModelWeights":
            assert col.tag == TensorArgType.INPUT and model.signature[slot] == ArgDirection.IN
        elif col.name == "layer_workspace":
            assert col.tag == TensorArgType.INOUT and model.signature[slot] == ArgDirection.INOUT
        elif col.name in ("C2.root", "C1.fa"):
            assert col.tag == TensorArgType.OUTPUT_EXISTING and model.signature[slot] == ArgDirection.OUT


def _check_mla_targets(model, values, calendar):
    """Check each receiver against its writer and every reader of this generation."""
    accesses = {v["address"]: [] for v in values}
    workspaces = {c.core: native_span(c.tensor) for c in model.columns if c.name == "layer_workspace"}
    for task in calendar["bindings"]:
        for rank, block in enumerate(task["blocks"]):
            for slot, view in enumerate(block["views"]):
                if view["base"] in accesses:
                    accesses[view["base"]].append((task["task"], block["core"], rank, slot, view))

    # The same physical address can hold successive layers' results.
    compact = tuple(30 * (t // 2) + 3 * (t % 2) + h + 6 * lane for t in range(8) for h in range(2) for lane in range(5))
    for size in (2048, 10560, 32768):
        writers = sorted({v["first_task"] for v in values if v["bytes"] == size})
        for step, writer in zip(model.steps, writers, strict=True):
            query, kv, _ = model.projections[step.layer]
            cores = {2048: kv, 10560: query, 32768: compact}[size]
            roots = {v["core"]: v for v in values if v["first_task"] == writer}
            assert set(roots) == set(cores)
            for rank, core in enumerate(cores):
                root = roots[core]
                users = defaultdict(list)
                for task, endpoint, block, slot, view in accesses[root["address"]]:
                    if writer <= task <= root["last_task"]:
                        assert endpoint == core and (task == writer or block == rank)
                        assert view["span"] == view["bytes"]
                        users[task].append((slot, view["offset"], view["bytes"], view["version"]))
                ((_, _, _, version),) = users[writer]
                whole = [(1, 0, size, version)]
                # K226 consumes the QA packet before its workspace and QR destination.
                writer_slot = 2 if size == 10560 else 1
                assert users.pop(writer) == [(writer_slot, 0, size, version)]
                expected = [whole]
                if size == 10560 and step.family in ("c2_full", "c1_full", "c1_reindex"):
                    # C1 odd ranks consume the packed record. Other QB ranks split codes and scales.
                    split = [(1, 0, 10240, version), (2, 10240, 320, version)]
                    expected.append(whole if step.family != "c2_full" and rank % 2 else split)
                assert sorted(users.values()) == sorted(expected), (step.layer, core, size, users)
                if size in (2048, 10560):
                    # Hidden has one KV reader. QR also feeds the Indexer, which writes a smaller result.
                    targets = [calendar["bindings"][t]["blocks"][rank]["views"][0] for t in users]
                    (target,) = [v for v in targets if size == 2048 or v["bytes"] == 8192]
                    base, extent = workspaces[core]
                    assert target["base"] == base and target["offset"] % 128 == 0
                    assert 0 < target["span"] == target["bytes"] <= extent - target["offset"]


def _check_ffn_targets(model, layer, hc, gate, combine, workspaces, regions):
    """Match K234 writes to Gate and K136 operands on the actual receiver Cores."""

    def span(view):
        return view["base"] + view["offset"], view["bytes"]

    gate_reads = {span(v) for block in gate for v in block["views"]}
    for writer, receiver in zip(hc[:80], combine[:80], strict=True):
        core = receiver["core"]
        assert writer["core"] == core
        post, hidden, coeff = writer["views"][5:8]
        scratch, landing = receiver["views"][:2]
        reads = {span(v) for v in receiver["views"][4:]}
        assert span(post) in reads and span(coeff) in reads and span(hidden) in gate_reads
        workspace = workspaces[core]
        for view, size in ((post, 4096), (hidden, 1024), (coeff, 768), (scratch, 32768), (landing, 1024)):
            offset = view["offset"]
            assert view["base"] == workspace.address.base and view["span"] == view["bytes"] == size
            assert offset % 128 == 0 and 0 <= offset <= workspace.nbytes - size
            regions[core].append((offset, offset + size))
    for rank, source in enumerate(model.endpoints(layer, "FFN.packed.shared", expert_owners()[80:])):
        packed = read(model.worker, source, "u1", (8, 2, 128))
        for half in range(2):
            receiver = combine[2 * rank + half]
            landing = receiver["views"][1]
            target = workspaces[receiver["core"]].slice(landing["offset"], landing["bytes"])
            np.testing.assert_array_equal(read(model.worker, target, "u1", (8, 128)), packed[:, half])


def _target(block, view, size, workspaces, regions, alignment=128):
    core = block["core"]
    workspace = workspaces[core]
    offset = view["offset"]
    assert view["base"] == workspace.address.base and view["span"] == view["bytes"] == size
    assert offset % alignment == 0 and 0 <= offset <= workspace.nbytes - size
    regions[core].append((offset, offset + size))
    return workspace.slice(offset, size)


def _addr(view):
    return view["base"] + view["offset"]


def _norm_inputs(hc, readers, workspaces, regions):
    inputs = {b["core"]: b["views"][1] for b in readers if b["views"][1]["bytes"] == 1024}
    assert len(inputs) == len(hc) == 80
    shards = []
    for rank, block in enumerate(hc):
        core = block["core"]
        assert core == 30 * (rank % 4) + rank // 4
        frame = block["views"][0]
        view = inputs[core]
        assert _addr(frame) <= _addr(view) <= _addr(frame) + frame["bytes"] - 1024
        shards.append(_target(block, view, 1024, workspaces, regions, alignment=64))
    return shards


def _check_routed(experts, combine, workspaces, regions):
    senders = {b["core"]: b for b in combine}
    assert set(senders) == set(range(120))
    external = {b["core"] for b in combine[80:]}
    (routed_sender,) = external.intersection(expert_owners()[:80])
    for core, writer in zip(expert_owners()[:80], experts[:80], strict=True):
        assert writer["core"] == core
        (packed,) = [v for v in writer["views"] if v["bytes"] == 3072]
        source = _target(writer, packed, 3072, workspaces, regions)
        base = source.address.base
        slices = [(_addr(v) - base, v["bytes"]) for v in senders[core]["views"] if base <= _addr(v) < base + 3072]
        cursor = 0
        for offset, size in slices:
            assert offset == cursor and size > 0
            cursor += size
        assert cursor == 3072
        if core == routed_sender:
            assert len(senders[core]["views"]) == 12
            assert slices == [(256 * part, 256) for part in range(12)]


def _check_window(model, layer, tasks, workspaces, regions):
    # The local K20 writer and K221 gather read must name the same live shard.
    (writers,) = (t["blocks"] for t in tasks if len(t["blocks"]) == 32 and len(t["blocks"][0]["views"]) == 4)
    shards = {b["core"]: b["views"][3] for b in writers}
    assert len(shards) == 32
    (readers,) = (
        t["blocks"]
        for t in tasks
        if len(t["blocks"]) == 120
        and len(t["blocks"][0]["views"]) == 4
        and _addr(t["blocks"][0]["views"][1]) == model.rows[layer, "slots", 0].address.base
    )
    for block in readers:
        core = block["core"]
        _, slots, _, source = block["views"]
        if core % 3 != 2:
            assert _addr(slots) == model.rows[layer, "slots", core].address.base
            assert slots["span"] == slots["bytes"] == 32
        else:
            _target(block, slots, 4, workspaces, regions)
        if core in shards:
            shard = shards.pop(core)
            _target(block, shard, 136, workspaces, regions)
            assert (source["base"], source["offset"]) == (shard["base"], shard["offset"])
            assert source["span"] == source["bytes"] == 136
    assert not shards


def _check_key(model, step, tasks):
    if step.family not in ("c1_full", "c2_full"):
        return
    layer = step.layer
    # The compressor publishes a prefix. K132/K250 reads the padded tile from the same root.
    size = 1024 if layer == 20 else 512
    for core in range(8):
        target = model.rows[layer, "K.workspace", core]
        views = [
            (slot, view)
            for t in tasks
            for b in t["blocks"]
            if b["core"] == core
            for slot, view in enumerate(b["views"])
            if _addr(view) == target.address.base
        ]
        assert [(slot, v["bytes"]) for slot, v in views] == [(6, size), (1, 16384)]
        assert views[0][1]["base"] == views[1][1]["base"]
        assert all(v["span"] == v["bytes"] <= target.nbytes for _, v in views)


def _check_scan(tasks, scan, workspaces, regions, active):
    post = tasks[-1]["blocks"]
    writers = {b["core"]: b for b in post if b["views"][1]["bytes"] == 2176}
    readers = {b["core"]: b for b in scan if b["views"][1]["bytes"] == 2176}
    assert len(writers) == active and writers.keys() == readers.keys()
    # K131 writes the complete weight matrix on the first active projection owner.
    owner = next(30 * (r % 4) + r // 4 for r in range(80) if 30 * (r % 4) + r // 4 in readers)
    (home,) = (
        b
        for t in tasks
        if len(t["blocks"]) == 80
        for b in t["blocks"]
        if b["core"] == owner and len(b["views"]) == 8 and b["views"][5]["bytes"] == 512
    )
    result = home["views"][5]
    _target(home, result, 512, workspaces, regions)
    for core, writer in writers.items():
        record = writer["views"][1]
        query, row = readers[core]["views"][1:3]
        _target(writer, record, 2176, workspaces, regions)
        assert (_addr(query), query["bytes"]) == (_addr(record), 2176)
        assert row["span"] == row["bytes"] == 64
        if core == owner:
            token = 2 * (core // 30) + (core % 6) // 3
            assert row["base"] == result["base"] and _addr(row) == _addr(result) + 64 * token
        else:
            (weight,) = (v for v in writer["views"] if _addr(v) == _addr(row) and v["bytes"] == 64)
            _target(writer, weight, 64, workspaces, regions)
    return {b["core"]: b["views"][7] for b in scan}


def _check_c2_roots(model, layer, scan, workspaces, regions):
    """Match each K138 root output and its ten replicas to the published prefix."""
    blocks = {block["core"]: block for block in scan}
    assert len(blocks) == len(scan) == 120
    for token, group in enumerate(LI_GROUPS):
        core = physical_core_id(group[0])
        block = blocks[core]
        view = block["views"][6]
        live = 4 * (1 + (token + 2) // 2)
        if len(model.steps) == 40:
            source = model.rows[layer, "C2.root", core]
            assert (_addr(view), view["span"], view["bytes"]) == (source.address.base, live, live)
            source = source.slice(0, live)
        else:
            source = _target(block, view, live, workspaces, regions)
        expected = read(model.worker, source, "u1", (live,))
        for owner in group[:10]:
            receiver = blocks[physical_core_id(owner)]
            replica = _target(receiver, receiver["views"][7], live, workspaces, regions)
            np.testing.assert_array_equal(read(model.worker, replica, "u1", (live,)), expected)


def _check_candidates(model, layer, scan, candidates, workspaces, regions):
    assert len(scan) == 120
    for block in scan:
        core = block["core"]
        token = 2 * (core // 30) + (core % 6) // 3
        visible = (640 if model.long_history else 8) + token + 1
        size = 4 * (1 + (visible + 7) // 8)
        view = block["views"][6]
        if layer == 20:
            candidates[core] = _target(block, view, size, workspaces, regions)
        source = candidates[core]
        stripe = 5 * (core % 3) + (core % 30) // 6
        # With two candidate blocks only stripes 7 and 14 score rows. Stripe 0 merges them.
        if layer != 20 and not model.long_history and stripe not in (0, 7, 14):
            assert (
                _addr(view) + view["span"] <= source.address.base or _addr(view) >= source.address.base + source.nbytes
            )
            continue
        assert view["base"] == workspaces[core].address.base
        assert (_addr(view), view["bytes"], view["span"]) == (source.address.base, size, size)
    assert len(candidates) == 120


def _check_attention(model, step, heads, pack, headers, workspaces, regions):
    assert len(heads) == 80
    roots = []
    for index, block in enumerate(heads):
        token, lane = divmod(index, 10)
        core = physical_core_id(LI_GROUPS[token][lane])
        assert block["core"] == core
        views = block["views"]
        _target(block, views[2], 64, workspaces, regions, alignment=8)
        if lane % 5 == 0:
            roots.append(_target(block, views[7], 32768, workspaces, regions))
        lanes = 4 if model.long_history and step.layer >= 20 else 1
        if step.cache is not None and 1 <= lane <= lanes:
            assert _addr(views[5]) == model.caches[step.cache].address.base
            header = headers[step.selection][core]
            # Static C2 skips Count. Dynamic C1 reads Count and the prefix through its own lane.
            start = 4 if step.layer < 20 else 0
            count = 1 + token // 2 if step.layer < 20 else 1 + (128 * lane if model.long_history else 9 + token)
            view = views[6]
            assert view["base"] == header["base"] and _addr(view) == _addr(header) + start
            assert view["span"] == view["bytes"] == 4 * count <= header["bytes"] - start
        if step.layer >= 20 and 1 <= lane - 5 <= lanes:
            view = views[6]
            header = headers[step.selection][core]
            assert view["base"] == header["base"] and _addr(view) == _addr(header)
            assert view["span"] == view["bytes"] == 4
    assert len(pack) >= 64
    for b, block in enumerate(pack[:64]):
        rank = (b % 16 // 8) * 32 + (b // 16) * 8 + b % 8
        for token, view in enumerate(block["views"][3:11]):
            root = roots[2 * token + rank // 32]
            assert (_addr(view), view["bytes"]) == (root.address.base + 1024 * (rank % 32), 1024)
        assert len(block["views"][3:11]) == 8


def _check_bindings(model, calendar, values):
    """Match actual task operands to the producer's physical row, including equal-content generations."""

    def addresses(block):
        return {v["base"] + v["offset"] for v in block["views"]}

    bindings = calendar["bindings"]
    memory = model.worker.device_memory()
    workspaces = {
        c.core: tensor_endpoint(c.tensor, memory, child=0, core=c.core, device_id=model.device)
        for c in model.columns
        if c.name == "layer_workspace"
    }
    regions = defaultdict(list)
    owners = defaultdict(list)
    for task in bindings:
        for block in task["blocks"]:
            for addr in addresses(block):
                owners[addr].append(task["task"])
    previous = None
    last = -1
    captures = []
    headers, candidates = {}, {}
    model.norm_inputs = {}
    for step in model.steps:
        n = step.layer
        x = model.endpoints(n, "Combine.x")
        combine = min(owners[x[0].address.base])
        blocks = bindings[combine]["blocks"]
        assert len(blocks) == 120
        gate = min(owners[model.rows[n, "Gate.selection", 0].address.base])
        assert last < gate - 1 < gate < combine
        _check_ffn_targets(
            model, n, bindings[gate - 1]["blocks"], bindings[gate]["blocks"], blocks, workspaces, regions
        )
        _check_routed(bindings[combine - 1]["blocks"], blocks, workspaces, regions)
        mix0 = model.rows[0, "first.pre_mix", 0] if not n else model.rows[previous, "Combine.pre_mix", 0]
        front = min(i for i in owners[mix0.address.base] if i > last)
        model.norm_inputs[n] = _norm_inputs(
            bindings[front]["blocks"], bindings[front + 1]["blocks"], workspaces, regions
        )
        for b, ep in zip(blocks[:80], x, strict=True):
            assert b["core"] == ep.core and ep.address.base in addresses(b)
        if previous is not None:
            # K201 reads pre_mix directly. K104 receives x when Engram is active.
            mix = model.endpoints(previous, "Combine.pre_mix")
            inputs = model.endpoints(previous, "Combine.x")
            hc = min(i for i in owners[mix[0].address.base] if i > last)
            assert hc < combine
            for b, ep in zip(bindings[hc]["blocks"], mix, strict=True):
                assert ep.address.base in addresses(b)
            reader = hc - 1 if n in model.engram else hc
            for b, ep in zip(bindings[reader]["blocks"], inputs, strict=True):
                assert ep.address.base in addresses(b)
        if model.capture and n in (36, 37, 38):
            capture = combine + 1
            captures.append(capture)
            feature = model.endpoints(n, "Capture.F")
            for b, src, dst in zip(bindings[capture]["blocks"], x, feature, strict=True):
                assert b["core"] == src.core == dst.core
                assert addresses(b) == {src.address.base, dst.address.base}
        # K134 consumes the compact query and writes the sixteen WO sources.
        (fa,) = {v["last_task"] for v in values if v["bytes"] == 32768 and front < v["first_task"] < gate}
        _check_window(model, n, bindings[front:fa], workspaces, regions)
        _check_key(model, step, bindings[front:fa])
        if step.selection == n:
            scan = bindings[fa - 1]["blocks"]
            if n >= 20:
                _check_candidates(model, n, scan, candidates, workspaces, regions)
            else:
                _check_c2_roots(model, n, scan, workspaces, regions)
            active = 8 if n < 20 else 120 if model.long_history else 16
            headers[n] = _check_scan(bindings[front : fa - 1], scan, workspaces, regions, active)
        _check_attention(model, step, bindings[fa]["blocks"], bindings[fa + 1]["blocks"], headers, workspaces, regions)
        previous, last = n, combine
    for core, ranges in regions.items():
        ranges.sort()
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), core
    for tap in captures:
        assert calendar["waits"][tap] == [tap - 1]
        assert not any(tap in waits for waits in calendar["waits"])
    assert len(captures) == (3 if model.capture else 0)


def _matched_reference(local, step, model, inp, remote):
    """Mirror the SWA/C2 front reduction only on the post-run pass. Preserve the CPU recurrence."""
    if step.layer >= 20:
        return local.advance(step, inp, remote)[1], None

    norms = []
    hc = layer_math.hc_pre_rms if step.family == "swa" else layer_math._recipes_hc_pre_rms
    front_gamma = inp.front[0][3]

    def with_owner_norm(x, pre, fn, gamma, *args, **kwargs):
        mix = hc(x, pre, fn, gamma, *args, **kwargs)
        if gamma is front_gamma:
            norm = owner_norm(mix["y"], gamma)
            norms.append((mix["norm"], norm))
            mix["norm"] = norm
        return mix

    # Only the attention input uses the front gamma.
    prior = local.boundary, local.cache
    with patch.object(layer_math, hc.__name__, with_owner_norm):
        _, expected = local.advance(step, inp, remote)
    ((original, norm),) = norms
    shards = model.norm_inputs[step.layer]
    actual = np.concatenate([read(model.worker, shards[i], "bf16", (8, 64)) for i in range(80)], axis=1)
    np.testing.assert_array_equal(actual, norm, err_msg=f"L{step.layer} HC Norm")
    if np.array_equal(original, norm):
        return expected, None
    # Keep the unmodified reference result visible when a BF16 midpoint is crossed.
    baseline = Reference()
    baseline.boundary, baseline.cache = prior
    return expected, baseline.advance(step, inp, remote)[1]


def _check(step, model, expected, independent, baseline=None):
    def collect(name, dtype, shape):
        return np.stack([read(model.worker, ep, dtype, shape) for ep in model.endpoints(step.layer, "Combine." + name)])

    x = collect("x", "bf16", (32, 64))
    pre = collect("pre_mix", "<f4", (8, 4))
    choices = np.stack(
        [
            read(model.worker, ep.slice(0, 24), "<i4", (6,))
            for ep in model.endpoints(step.layer, "Gate.selection", (0, 30, 60, 90, 1, 31, 61, 91))
        ]
    )
    assert x.shape == (80, 32, 64) and pre.shape == (80, 8, 4)
    assert np.isfinite(x).all() and np.isfinite(pre).all()
    assert np.array_equal(pre, np.broadcast_to(pre[0], pre.shape))
    ids_ok = None
    if step.family in ("c1_full", "c1_reindex", "c2_full"):
        ids_ok = True
        roots = tuple(
            model.rows[step.layer, "C2.root" if step.layer < 20 else "C1.fa", physical_core_id(group[0])]
            for group in LI_GROUPS
        )
        for root, ids in zip(roots, expected["ids"], strict=True):
            header = read(model.worker, root, "<i4", (513,))
            ids_ok &= bool(header[0] == len(ids) and np.array_equal(header[1 : 1 + len(ids)], ids))
            np.testing.assert_array_equal(header[1 + len(ids) :], -1)
    owner_errors = np.array([nrms(actual, ref) for actual, ref in zip(x, expected["x"], strict=True)])
    worst_owner = int(owner_errors.argmax())
    max_owner_nrms = float(owner_errors[worst_owner])
    pre_error = float(nrms(pre[0], expected["pre_mix"]))
    gate_ok = np.array_equal(choices, expected["choices"])
    pre_ok = np.allclose(pre[0], expected["pre_mix"], atol=0.002, rtol=0.012)
    chain_error = float(nrms(x, independent["x"]))
    assert np.isfinite(chain_error)
    report = dict(
        layer=step.layer,
        family=step.family,
        output_sha256=hashlib.sha256(x.tobytes() + pre.tobytes() + choices.tobytes()).hexdigest(),
        x_nrms=float(nrms(x, expected["x"])),
        max_owner_nrms=max_owner_nrms,
        worst_owner=worst_owner,
        pre_nrms=pre_error,
        chain_nrms=chain_error,
        choices=gate_ok,
        ids=ids_ok,
        passed=bool(ids_ok is not False and gate_ok and max_owner_nrms <= 0.008 and pre_error <= 0.008 and pre_ok),
    )
    if baseline is not None:
        report["unsharded_x_nrms"] = float(nrms(x, baseline["x"]))
        report["unsharded_pre_nrms"] = float(nrms(pre[0], baseline["pre_mix"]))
    return report, (x.reshape(80, 8, 4, 64).transpose(1, 2, 0, 3).reshape(8, 4, 5120), pre[0])


def test_backbone(wse_backbone_worker, st_device_ids, tmp_path):
    steps = schedule()
    assert len(steps) == 40
    assert [s.layer for s in steps] == list(range(40))
    assert [s.family for s in steps[:2]] == ["swa", "swa"]
    for source in (2, 8, 14):
        group = steps[source : source + 6]
        assert [s.family for s in group] == ["c2_full"] + ["c2_reuse"] * 5
        assert all(s.cache == s.selection == source for s in group)
    for source in (20, 24, 28, 32, 36):
        group = steps[source : source + 4]
        assert [s.family for s in group] == ["c1_full" if source == 20 else "c1_reindex"] + ["c1_reuse"] * 3
        assert all(s.cache == 20 and s.selection == source for s in group)

    root = Path(os.environ.get("DSV41_MULTI_WORK", str(tmp_path))) / "l0_l39"
    root.mkdir(parents=True, exist_ok=True)
    worker = wse_backbone_worker
    sequential, local = Reference(), Reference()
    inputs = []
    records = []

    def samples():
        # An independent recurrence provides the missing EP ranks once, before launch.
        for step in steps:
            inp = make_inputs(step, root / f"l{step.layer}")
            if step.cache is not None and step.cache != step.layer:
                assert not np.array_equal(inp.attention["table"], inputs[step.cache][0].attention["table"])
            remote, expected = sequential.advance(step, inp)
            inputs.append((inp, remote, expected))
            yield inp, remote

    start = monotonic()
    with (
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        deploy(
            worker, samples(), device_ids=st_device_ids, build_dir=root / "build", dispatch_dir=root / "dispatch"
        ) as model,
    ):
        assert model.run.finalized
        submit.assert_called_once()
        assert (
            len(model.steps) == 40
            and model.args.tensor_count() == 1289
            and not model.args.scalar_count()
            and len(model.peak_bytes) == 120
        )
        assert set(model.caches) == {2, 8, 14, 20}
        assert set(model.scans) == {2, 8, 14, 20, 24, 28, 32, 36}
        receivers = audit_receivers(root / "dispatch", model)
        summary = dict(
            receivers=receivers,
            submissions=submit.call_count,
            elapsed=monotonic() - start,
            sram_bound=max(model.peak_bytes.values()),
            fixed_and_runtime=(2 << 20) + 43392,
            **audit_sram(model, root / "dispatch"),
        )
        (root / "summary.json").write_text(json.dumps(summary) + "\n")
        # Read only after the unique terminal wait. A second CPU pass consumes each
        # observed input with the exact same external returns as the native program.
        with (root / "layers.jsonl").open("w") as log:
            for step, (inp, remote, independent) in zip(model.steps, inputs, strict=True):
                expected, baseline = _matched_reference(local, step, model, inp, remote)
                record, local.boundary = _check(step, model, expected, independent, baseline)
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                records.append(record)
    assert model.closed
    assert all(row["passed"] for row in records), [row for row in records if not row["passed"]]
