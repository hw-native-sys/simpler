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
from collections import defaultdict
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, RunPreparationRefused, TaskArgs, Tensor, TensorArgType, get_element_size
from simpler.wse import SramBinding

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import graph_dependencies as task_barrier
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.test_dspark_swa import (
    check_attention_tasks,
    check_moe_tasks,
)
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter import golden, inputs
from tests.st.wse.host_build_graph.dsv41.multilayers.dspark_drafter import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def draft_worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=119).nbytes > 0
        yield worker


@pytest.fixture
def capture(monkeypatch, tmp_path):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    config = CallConfig()
    config.output_prefix = str(tmp_path / "capture")
    config.enable_dep_gen = True
    return config


@contextmanager
def single_run(worker):
    submissions, waits = [], []
    submit = worker._submit_locked
    wait = SramBinding.wait
    copy_from = worker.copy_from

    def observe(*args, **kwargs):
        run = submit(*args, **kwargs)
        submissions.append(run)
        return run

    def finish(batch, run, *args, **kwargs):
        wait(batch, run, *args, **kwargs)
        assert run.finalized
        waits.append(run)

    def read(*args, **kwargs):
        assert len(waits) == 1, "intermediate Draft Host read"
        return copy_from(*args, **kwargs)

    with (
        patch.object(worker, "_submit_locked", side_effect=observe),
        patch.object(SramBinding, "wait", finish),
        patch.object(worker, "copy_from", side_effect=read),
    ):
        yield submissions
    assert len(submissions) == 1 and waits == submissions
    assert not worker._fixed_allocations


def check_graph(folder, *, device=None, valid_rows=None):
    graph = json.loads((folder / "deps.json").read_bytes())
    tasks = sorted(graph["tasks"], key=lambda t: int(t["task_id"]))
    assert len(tasks) == 68
    ids = defaultdict(list)
    for task in tasks:
        ids[task["kernel_ids"][0]].append(str(task["task_id"]))
    for kernel in (236, 233, 253, 255, 2):
        assert len(ids[kernel]) == 1
    for kernel in (231, 201, 229, 134, 234, 238, 244, 136):
        assert len(ids[kernel]) == 3
    assert len(ids[221]) == 6
    predecessors = defaultdict(set)
    for edge in graph["edges"]:
        predecessors[str(edge["succ"])].add(str(edge["pred"]))

    chains = []
    for i in range(3):
        chains.extend(
            (
                [ids[236][0], ids[231][i], ids[221][2 * i], ids[134][i]],
                [ids[233][0] if not i else ids[136][i - 1], ids[201][i], ids[229][i], ids[221][2 * i + 1], ids[134][i]],
                [ids[k][i] for k in (134, 234, 238, 244, 136)],
            )
        )
    chains.append([ids[136][-1], ids[253][0], ids[255][0], ids[2][0]])
    for chain in chains:
        for start, end in zip(chain, chain[1:], strict=False):
            pending, seen = [end], set()
            while pending:
                task = pending.pop()
                seen.add(task)
                pending.extend(predecessors[task] - seen)
            assert start in seen, (start, end, predecessors[end])
    if device is None:
        return
    rows, headers, issues = read_records(
        folder, folders=[folder], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1, issues
    intervals = defaultdict(list)
    for begin, end in kernels.values():
        assert endpoint(begin) == endpoint(end)
        intervals[str(begin["task_id"])].append((begin, end))
    for task in tasks:
        spans = intervals[str(task["task_id"])]
        assert len(spans) == task["block_num"] * 4 == len({endpoint(a) for a, _ in spans})
    for chain in chains:
        task_barrier._ordered([(tid, task_barrier._bounds(intervals[tid])) for tid in chain])
    check_moe_tasks(graph, kernels, rounds, device)
    check_attention_tasks(graph, kernels, rounds, device, valid_rows=valid_rows)


def _check_rejections(worker, prepared):
    batch, entry, args, _, layers, head, _ = prepared
    tags = [args.tag(i) for i in range(args.tensor_count())]
    assert tags.count(TensorArgType.OUTPUT_EXISTING) == 1608
    assert tags.count(TensorArgType.INPUT) == 648
    assert tags.count(TensorArgType.INOUT) == 1792
    assert args.scalar_count() == 30
    ranges = {}
    for i, tag in enumerate(tags):
        tensor = args.tensor(i)
        width = get_element_size(tensor.dtype)
        extent = width * (
            1 + sum((dim - 1) * stride for dim, stride in zip(tensor.shapes, tensor.strides, strict=True))
        )
        start = tensor.byte_offset
        ranges.setdefault(tensor.buffer.identity, []).append((start, start + extent, tag))
    for segments in ranges.values():
        segments.sort()
        assert all(a[1] <= b[0] for a, b in zip(segments, segments[1:], strict=False))

    def check_access(endpoints, expected):
        for ep in endpoints:
            tensor = ep.tensor()
            offset = tensor.byte_offset
            assert [
                tag
                for start, end, tag in ranges[tensor.buffer.identity]
                if start <= offset and offset + ep.nbytes <= end
            ] == [expected]

    check_access(head["w"], TensorArgType.INPUT)
    check_access(head["logits"], TensorArgType.OUTPUT_EXISTING)
    for attn, tail in layers:
        for key in ("gate_w", "up_w", "down_w", "remote"):
            check_access(tail[key], TensorArgType.INPUT)
        for key in ("post_z", "xffn", "ffn_coeff"):
            check_access(attn[key], TensorArgType.OUTPUT_EXISTING)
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


def _stage_metrics(actual, expected):
    """Per-row error metrics for a resident stage tensor."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return dict(shape=list(actual.shape), expected_shape=list(expected.shape), finite=False)
    finite = bool(np.isfinite(actual).all())
    if not finite:
        return dict(shape=list(actual.shape), finite=False)
    if len(actual) == 0:
        return dict(shape=list(actual.shape), finite=True, nrms=[], max_abs=[])
    error = (actual.astype(np.float64) - expected.astype(np.float64)).reshape(len(actual), -1)
    reference = expected.astype(np.float64).reshape(len(expected), -1)
    lengths = np.linalg.norm(reference, axis=1)
    norms = np.linalg.norm(error, axis=1)
    nrms = norms / np.where(lengths > 0, lengths, 1.0)
    return dict(
        shape=list(actual.shape),
        finite=True,
        nrms=nrms.tolist(),
        max_abs=np.max(np.abs(error), axis=1).tolist(),
    )


def _write_stage_diagnostics(actual, expected, weights, n, path):
    """Persist enough stage data to locate the first high-gain divergence."""
    report = dict(
        n=n,
        c_exact=bool(np.array_equal(actual["c"], expected["c"])),
        h=_stage_metrics(actual["h"], expected["h"]),
        z=_stage_metrics(actual["z"], expected["z"]),
        logits=_stage_metrics(actual["logits"], expected["logits"]),
        layers=[],
    )
    for index, (record, ref) in enumerate(zip(actual["layers"], expected["layers"], strict=True)):
        slots = weights["layers"][index]["attention"]["slots"]
        keep = np.ones(256, bool)
        keep[slots[16:]] = False
        keys = ("swa", "wo", "attention_coeff", "post_z", "xffn", "ffn_coeff", "x", "pre_mix", "weights")
        if "local" in record and "local" in ref:
            keys += ("local", "shared")
        stages = {key: _stage_metrics(record[key], ref[key]) for key in keys}
        report["layers"].append(
            dict(
                layer=index,
                choices_exact=bool(np.array_equal(record["choices"], ref["choices"])),
                history_exact=bool(np.array_equal(record["history"], ref["history"][slots[: 8 + n]])),
                window_exact=bool(np.array_equal(record["window"][keep], ref["history"][keep])),
                stages=stages,
            )
        )
    path.write_text(json.dumps(report, allow_nan=False) + "\n")
    return report


def _check(actual, expected, weights, n, worker, device, folder):
    assert len(actual["application_bytes"]) == 120
    assert max(actual["application_bytes"].values()) <= worker.device_memory().get_base_addr(coreid=0).nbytes
    check_graph(folder, device=device, valid_rows=n)
    assert not worker._fixed_allocations
    metrics = golden.check_logits(actual["logits"], expected["logits"])
    (folder / "logits.json").write_text(json.dumps(metrics))
    np.testing.assert_array_equal(actual["c"], expected["c"])
    for key in ("h", "z"):
        golden.check_rows(actual[key], expected[key], 0.01)
    for index, (record, ref) in enumerate(zip(actual["layers"], expected["layers"], strict=True)):
        np.testing.assert_array_equal(record["history_counters"], np.full((40, 2), 2048))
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
    for layer in changed["layers"]:
        np.testing.assert_array_equal(layer["history_counters"], np.full((40, 2), 2048))
    np.testing.assert_array_equal(changed["c"], actual["c"])
    for index in (0, 2):
        np.testing.assert_array_equal(changed["layers"][index]["history"], actual["layers"][index]["history"])
    np.testing.assert_array_equal(changed["layers"][0]["x"], actual["layers"][0]["x"])
    diff = changed["layers"][1]["history"] != actual["layers"][1]["history"]
    np.testing.assert_array_equal(np.flatnonzero(diff.any(axis=1)), np.arange(8, 12))
    assert not np.array_equal(changed["layers"][1]["x"], actual["layers"][1]["x"])
    assert not np.array_equal(changed["logits"][:7], actual["logits"][:7])


def test_three_layers(capture, draft_worker, st_device_ids, tmp_path):
    worker = draft_worker
    f = bf16(np.random.default_rng(979).normal(size=(8, 15360)))
    with (
        patch.object(program, "_compile", wraps=program._compile) as compile_entry,
        patch.object(worker, "register", wraps=worker.register) as register,
        program.deploy(worker, build_dir=tmp_path / "build") as request,
    ):
        for n in (1, 4, 8):
            weights, expected = inputs.fixture(29, f, n, wo_exponent=118 if n == 8 else 120)
            features = f.copy()
            features[n:] = np.nan
            block = program.prepare(29, features, n)
            if n == 1:
                with request(block, weights) as prepared:
                    _check_rejections(worker, prepared)
                assert not worker._fixed_allocations
            folder = tmp_path / f"capture-{n}"
            capture.output_prefix = str(folder)
            with single_run(worker):
                actual = program.run(request, block, weights, config=capture, diagnostics=True)
            if n == 8:
                _write_stage_diagnostics(actual, expected, weights, 8, folder / "high_gain_diagnostics.json")
            _check(actual, expected, weights, n, worker, st_device_ids[0], folder)
            if n == 4:
                middle = weights["layers"][1]["attention"]
                middle["qkv"]["wkv"] ^= np.uint8(0x80)
                with single_run(worker):
                    changed = program.run(request, block, weights, diagnostics=True)
                _check_middle_weight(actual, changed)
                middle["qkv"]["wkv"] ^= np.uint8(0x80)
                with single_run(worker):
                    restored = program.run(request, block, weights, diagnostics=True)
                np.testing.assert_array_equal(restored["logits"], actual["logits"])
                for before, after in zip(actual["layers"], restored["layers"], strict=True):
                    np.testing.assert_array_equal(before["window"], after["window"])
                    np.testing.assert_array_equal(after["history_counters"], np.full((40, 2), 2048))
        high_weights, high_expected = inputs.fixture(29, f, 8, seed=41095, wo_exponent=120)
        high_block = program.prepare(29, f, 8)
        high_folder = tmp_path / "high-gain-120"
        capture.output_prefix = str(high_folder)
        with single_run(worker):
            high_actual = program.run(request, high_block, high_weights, config=capture, diagnostics=True)
        _write_stage_diagnostics(
            high_actual, high_expected, high_weights, 8, high_folder / "high_gain_diagnostics.json"
        )
        _check(high_actual, high_expected, high_weights, 8, worker, st_device_ids[0], high_folder)
        compile_entry.assert_called_once()
        register.assert_called_once()
    assert not worker._fixed_allocations
    with pytest.raises(RuntimeError, match="deployment unavailable"), request(block, weights):
        pytest.fail("a closed deployment cannot accept another request")
