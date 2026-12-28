# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resident EP2 backbone with real cross-device dispatch and combine."""

import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L0_L39_CONFIG
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39 import test_l0_l39 as backbone
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import Reference
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.sram import audit_sram
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39_ep2.golden import make_inputs, reference_inputs
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.ep2 import deploy_ep2
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.program import schedule

wse_backbone_profile = backbone.wse_backbone_profile

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(2),
]


@pytest.fixture
def ep2_worker(st_platform, st_device_ids, wse_backbone_profile, tmp_path, monkeypatch):
    devices = tuple(sorted(st_device_ids))
    assert len(devices) == len(set(devices)) == 2
    trace = tmp_path / "urma.jsonl"
    monkeypatch.setenv("SIMPLER_WSE_URMA_TRACE", str(trace))
    previous = RuntimeBuilder._LIB_DIR
    try:
        RuntimeBuilder._LIB_DIR = Path(wse_backbone_profile["lib_dir"])
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices])
        worker = Worker(spec, platform=st_platform, runtime="host_build_graph")
        try:
            worker.init()
            yield worker, devices, trace
        finally:
            worker.close()
    finally:
        RuntimeBuilder._LIB_DIR = previous


def _traffic(trace, devices, steps):
    # Match both endpoints independently: submitting a write does not prove delivery.
    expected = Counter()
    totals = []
    for step in steps:
        for src, dst in (devices, devices[::-1]):
            for slot in range(3):
                base = 1 + 9 * step.layer + 3 * slot
                expected[src, dst, base + 2, 0, 1, 42304] += 1
            for owner in range(80):
                notice = 502 + 3 * owner
                expected[src, dst, notice, 0, step.layer + 1, 3072] += 1
                expected[src, dst, notice, 4, step.layer + 1, 0] += 1
            totals.append(dict(layer=step.layer, src=src, dst=dst, dispatch=3 * 42304, combine=80 * 3072))
    events = {name: Counter() for name in ("submit", "rx_write", "notify", "release")}
    consumed = Counter()
    runs = set()
    with trace.open() as stream:
        for line in stream:
            item = json.loads(line)
            runs.add(item["run"])
            name = item["event"]
            assert name not in ("cancel", "timeout"), item
            if name == "consume":
                consumed[item["dst"], item["notify"], item["offset"], item["epoch"]] += 1
            if name in events:
                assert item["op"] == "write" and item["src_memory"] == item["dst_memory"] == "sram"
                key = tuple(item[k] for k in ("src", "dst", "notify", "offset", "epoch", "bytes"))
                events[name][key] += 1
    assert len(runs) == 1
    for name, actual in events.items():
        assert actual == expected, name
    assert consumed == Counter(key[1:5] for key in expected.elements())
    return totals


def _audit(model, steps):
    assert tuple(model.steps) == steps and len(model.layers) == len(steps)
    assert set(model.caches) == {s.cache for s in steps if s.cache is not None}
    assert set(model.scans) == {s.selection for s in steps if s.selection is not None}
    assert len(model.peak_bytes) == 120
    assert model.worker.device_memory().get_base_addr(coreid=143).nbytes == (160 << 20) - (2 << 20)
    return audit_sram(model, L0_L39_CONFIG)


@pytest.mark.parametrize("depth", [1, 4, 40])
def test_backbone_ep2(ep2_worker, tmp_path, depth):
    worker, devices, trace = ep2_worker
    steps = schedule()[:depth]
    assert [s.layer for s in steps] == list(range(depth))
    root = Path(os.environ.get("DSV41_MULTI_WORK", str(tmp_path))) / f"l0_l39_ep2_{depth}"
    root.mkdir(parents=True, exist_ok=True)
    inputs = []

    def samples():
        for step in steps:
            pair = make_inputs(step, root / f"l{step.layer}", devices)
            assert not np.array_equal(pair[0].front[0][0], pair[1].front[0][0])
            assert pair[0].options["expert_seed"] != pair[1].options["expert_seed"]
            for rank, inp in enumerate(pair):
                assert inp.ep_mx is None and inp.remote_expert_outputs is None
                if step.cache is not None and step.cache != step.layer:
                    assert not np.array_equal(inp.attention["table"], inputs[step.cache][rank].attention["table"])
            inputs.append(pair)
            yield pair

    records = []
    with (
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        deploy_ep2(worker, samples(), device_ids=devices, build_dir=root / "build", depth=depth) as (model0, model1),
    ):
        submit.assert_called_once()
        assert model0.run is model1.run and model0.run.finalized
        assert model0.worker is not model1.worker
        models = (model0, model1)
        audits = [_audit(model, steps) for model in models]
        traffic = _traffic(trace, devices, steps)
        summary = dict(devices=devices, sram=audits, traffic=traffic, trace=str(trace))
        (root / "summary.json").write_text(json.dumps(summary) + "\n")
        # No CPU expert returns exist until the two-device launch has finished.
        sequential = (Reference(), Reference())
        local = (Reference(), Reference())
        with (root / "layers.jsonl").open("w") as log:
            assert len(steps) == len(inputs)
            for step, pair in zip(steps, inputs):
                for rank, model in enumerate(models):
                    layer = model.layers[step.layer]
                    assert layer.worker is model.worker
                    if step.layer:
                        backbone._handoff(model.layers[step.layer - 1], layer)
                    if step.family.endswith("_reuse"):
                        backbone._check_reuse(model, step, layer)
                    inp, peer = reference_inputs(pair, rank)
                    _, independent = sequential[rank].advance(step, inp, peer)
                    expected, baseline = backbone._matched_reference(local[rank], step, layer, inp, peer)
                    record, local[rank].boundary = backbone._check(step, layer, expected, independent, baseline)
                    record.update(rank=rank, device=devices[rank])
                    print(json.dumps(record, allow_nan=False), file=log, flush=True)
                    records.append(record)
                assert records[-2]["output_sha256"] != records[-1]["output_sha256"], step
    assert not worker._fixed_allocations
    assert len(records) == 2 * depth
    assert all(row["passed"] for row in records), [row for row in records if not row["passed"]]
