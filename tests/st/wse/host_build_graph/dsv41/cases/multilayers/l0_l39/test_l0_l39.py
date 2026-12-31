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

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L0_L39_CONFIG, build_profile, digest, profile_digest
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import owner_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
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
    """Prove reuse by task completion or the serial Block order on the owning Core."""
    ancestors = []
    for task, waits in enumerate(calendar["waits"]):
        parents = set(waits)
        for parent in waits:
            assert 0 <= parent < task, (task, parent)
            parents.update(ancestors[parent])
        ancestors.append(parents)

    # Both QR slices retain the root base, including the scale view at byte 10240.
    local_order = []
    for rows in calendar["cores"]:
        order = {row["task"]: i for i, row in enumerate(rows)}
        assert len(order) == len(rows), "expected one Block per task on each Core"
        local_order.append(order)

    owners = {v["address"]: v["core"] for v in values}
    accesses = {address: set() for address in owners}
    for task in calendar["bindings"]:
        for block in task["blocks"]:
            for view in block["views"]:
                if view["base"] in accesses:
                    assert block["core"] == owners[view["base"]]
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
                order = local_order[v["core"]]
                missing = {r for r in readers - ancestors[first] if order[r] >= order[first]}
                assert not missing, f"Core {v['core']} task {first} reuses SRAM before tasks {sorted(missing)} complete"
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
    trace = json.loads((directory / "wse_sram.json").read_bytes())
    pools = {p["core"]: p for p in trace["hbg_pools"]}
    values = trace["intermediates"]
    expected = Counter()
    for query, kv, _ in model.projections.values():
        expected.update((c, 2048) for c in kv)
        expected.update((c, 10560) for c in query)
        expected.update((c, 32768) for c in range(120) if c % 30 < 30 and c % 3 != 2)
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
    _check_bindings(model, calendar)
    dependencies = directory / "deps.json"
    if dependencies.exists():
        check_capture(json.loads(dependencies.read_bytes()), model.steps, model.capture)
    reused = sum(bool(v["reused_from"]) for v in values)
    assert reused > 0
    return dict(count=len(values), reused=reused, peak=max(v["peak"] for v in values))


def _check_mla_targets(model, values, calendar):
    """Check each receiver against its writer and every reader of this generation."""
    accesses = {v["address"]: [] for v in values}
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


def _supplies_routed_rows(model, layer, block):
    """Match an external sender that reads three ordered 1024-byte rows on its expert owner Core."""
    row = model.rows.get((layer, "FFN.packed.routed", block["core"]))
    if row is None:
        return False
    base = row.address.base
    return [(v["base"] + v["offset"], v["bytes"]) for v in block["views"]] == [
        (base + 1024 * slot + 256 * part, 256) for slot in range(3) for part in range(4)
    ]


def _check_bindings(model, calendar):
    """Match actual task operands to the producer's physical row, including equal-content generations."""

    def addresses(block):
        return {v["base"] + v["offset"] for v in block["views"]}

    bindings = calendar["bindings"]
    owners = defaultdict(list)
    for task in bindings:
        for block in task["blocks"]:
            for addr in addresses(block):
                owners[addr].append(task["task"])
    previous = None
    last = -1
    captures = []
    for step in model.steps:
        n = step.layer
        x = model.endpoints(n, "Combine.x")
        combine = min(owners[x[0].address.base])
        blocks = bindings[combine]["blocks"]
        assert len(blocks) == 120
        # The 120-Core die has no spare sender Core: the one external routed sender runs on its expert owner.
        (sender,) = (b for b in blocks[80:] if _supplies_routed_rows(model, n, b))
        assert sender["core"] < 120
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
        if step.cache is not None:
            # The K134 block reading each selection must reference the right generation of the same pool.
            result = model.rows[n, "fa_result", 0]
            fa = min(owners[result.address.base])
            all_views = set().union(*(addresses(b) for b in bindings[fa]["blocks"]))
            assert model.caches[step.cache].address.base in all_views
            name = "C2.fa" if n < 20 else "C1.fa"
            headers = {b["core"]: b["views"][6] for b in bindings[fa]["blocks"]}
            for t in range(8):
                for lane in range(1, 5 if model.long_history and n >= 20 else 2):
                    c = 30 * (t // 2) + 3 * (t % 2) + 6 * lane
                    # C2 has a fixed count and loads IDs only. C1 reads Count and the selected prefix.
                    header = headers[c]
                    row = model.rows[step.selection, name, c]
                    start = 4 if n < 20 else 0
                    count = 1 + t // 2 if n < 20 else 1 + (128 * lane if model.long_history else 9 + t)
                    assert header["base"] + header["offset"] == row.address.base + start
                    assert header["span"] == header["bytes"] == 4 * count <= row.nbytes - start
        previous, last = n, combine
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
    shards = [e.slice(5248, 1024) for e in model.endpoints(step.layer, "HCQA.work")]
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
        assert not any(column.name.startswith("WO.") for column in model.columns)
        assert (
            len(model.steps) == 40
            and model.args.tensor_count() == 2631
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
