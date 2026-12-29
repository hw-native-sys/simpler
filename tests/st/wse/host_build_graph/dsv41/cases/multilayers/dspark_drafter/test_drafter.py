# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import os
import uuid
from unittest.mock import patch

import numpy as np
import pytest
from simpler.task_interface import CallConfig, RunPreparationRefused, TaskArgs, Tensor, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter import golden, graph
from tests.st.wse.host_build_graph.dsv41.multilayers.dspark_drafter import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def capture(monkeypatch, tmp_path):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    config = CallConfig()
    config.output_prefix = str(tmp_path / "capture")
    config.enable_dep_gen = True
    return config


def _check_rejections(worker, prepared):
    batch, entry, args, _, layers, head, _ = prepared
    tags = [args.tag(i) for i in range(args.tensor_count())]
    assert tags.count(TensorArgType.OUTPUT_EXISTING) == 120
    assert tags.count(TensorArgType.INPUT) >= 120
    assert tags.count(TensorArgType.INOUT) >= 120
    assert all(args.tensor(i).shapes[0] < 158 << 20 for i in range(len(tags)))
    ranges = {}
    for i, tag in enumerate(tags):
        tensor = args.tensor(i)
        start = tensor.byte_offset
        ranges.setdefault(tensor.buffer.identity, []).append((start, start + tensor.shapes[0], tag))
    for segments in ranges.values():
        segments.sort()
        assert all(a[1] <= b[0] for a, b in zip(segments, segments[1:], strict=False))

    def check_access(endpoints, expected):
        for ep in endpoints:
            core = batch.worker.device_memory().get_base_addr(coreid=ep.core)
            offset = ep.address.base - core.base
            assert [
                tag for start, end, tag in ranges[core.identity] if start <= offset and offset + ep.nbytes <= end
            ] == [expected]

    check_access(head["w"], TensorArgType.INPUT)
    check_access(head["logits"], TensorArgType.OUTPUT_EXISTING)
    for attn, tail in layers:
        for key in ("gate_w", "up_w", "down_w", "remote"):
            check_access(tail[key], TensorArgType.INPUT)
        for key in ("post_z", "xffn", "ffn_coeff"):
            check_access(attn[key], TensorArgType.INOUT)
    for n in (0, 9, 1):
        bad = TaskArgs()
        for i, tag in enumerate(tags):
            tensor = args.tensor(i)
            if n == 1 and i == 0:
                tensor = Tensor(tensor.buffer, tensor.byte_offset, (tensor.shapes[0] - 1,), (1,), tensor.dtype)
            bad.add_tensor(tensor, tag)
        for i in range(args.scalar_count()):
            bad.add_scalar(n if i == 15 else args.scalar(i))
        with pytest.raises(RunPreparationRefused, match="dispatch_id=0"):
            worker.submit(entry, bad, CallConfig()).wait(timeout=300)


def _check(actual, expected, weights, n, worker, device, folder):
    assert len(actual["application_bytes"]) == 120
    assert max(actual["application_bytes"].values()) <= worker.device_memory().get_base_addr(coreid=0).nbytes
    graph.check_graph(folder, device=device)
    assert not worker._fixed_allocations
    metrics = golden.check_logits(actual["logits"], expected["logits"])
    (folder / "logits.json").write_text(json.dumps(metrics))
    np.testing.assert_array_equal(actual["c"], expected["c"])
    for key in ("h", "z"):
        golden.check_rows(actual[key], expected[key], 0.01)
    for index, (record, ref) in enumerate(zip(actual["layers"], expected["layers"], strict=True)):
        np.testing.assert_array_equal(record["choices"], ref["choices"])
        golden.check_rows(record["weights"], ref["weights"], 0.008)
        for key in ("x", "pre_mix"):
            golden.check_rows(record[key], ref[key], 0.01)
        p = weights["layers"][index]["attention"]
        slots = p["slots"]
        np.testing.assert_array_equal(record["history"], ref["history"][slots[: 8 + n]])
        keep = np.ones(256, bool)
        keep[slots[16:]] = False
        np.testing.assert_array_equal(record["window"][keep], ref["history"][keep])


def _check_middle_weight(actual, changed):
    np.testing.assert_array_equal(changed["c"], actual["c"])
    for index in (0, 2):
        np.testing.assert_array_equal(changed["layers"][index]["history"], actual["layers"][index]["history"])
    np.testing.assert_array_equal(changed["layers"][0]["x"], actual["layers"][0]["x"])
    diff = changed["layers"][1]["history"] != actual["layers"][1]["history"]
    np.testing.assert_array_equal(np.flatnonzero(diff.any(axis=1)), np.arange(8, 12))
    assert not np.array_equal(changed["layers"][1]["x"], actual["layers"][1]["x"])
    assert not np.array_equal(changed["logits"][:7], actual["logits"][:7])


def test_three_layers(capture, wse_chain_worker, st_device_ids, tmp_path):
    worker = wse_chain_worker
    f = bf16(np.random.default_rng(979).normal(size=(8, 15360)))
    with (
        patch.object(program, "_compile", wraps=program._compile) as compile_entry,
        patch.object(worker, "register", wraps=worker.register) as register,
        program.deploy(worker, build_dir=tmp_path / "build") as request,
    ):
        for n in (1, 4, 8):
            weights, expected = golden.fixture(29, f, n, wo_exponent=118 if n == 8 else 120)
            features = f.copy()
            features[n:] = np.nan
            block = program.prepare(29, features, n)
            if n == 1:
                with request(block, weights) as prepared:
                    _check_rejections(worker, prepared)
                assert not worker._fixed_allocations
            folder = tmp_path / f"capture-{n}"
            capture.output_prefix = str(folder)
            with graph.single_run(worker):
                actual = program.run(request, block, weights, config=capture, diagnostics=True)
            _check(actual, expected, weights, n, worker, st_device_ids[0], folder)
            if n == 4:
                middle = weights["layers"][1]["attention"]
                middle["qkv"]["wkv"] ^= np.uint8(0x80)
                with graph.single_run(worker):
                    changed = program.run(request, block, weights, diagnostics=True)
                _check_middle_weight(actual, changed)
                middle["qkv"]["wkv"] ^= np.uint8(0x80)
                with graph.single_run(worker):
                    restored = program.run(request, block, weights, diagnostics=True)
                np.testing.assert_array_equal(restored["logits"], actual["logits"])
                for before, after in zip(actual["layers"], restored["layers"], strict=True):
                    np.testing.assert_array_equal(before["window"], after["window"])
        compile_entry.assert_called_once()
        register.assert_called_once()
    assert not worker._fixed_allocations
    with pytest.raises(RuntimeError, match="deployment unavailable"), request(block, weights):
        pytest.fail("a closed deployment cannot accept another request")
