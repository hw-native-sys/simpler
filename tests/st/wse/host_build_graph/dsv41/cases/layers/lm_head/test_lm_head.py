# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Whole LM head on one Device."""

import json
from collections import Counter

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, RunPreparationRefused, TaskArgs, TensorArgType, TensorTransfer
from simpler.worker import RunHandle, RunReclamationUnconfirmed
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import vocabulary
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import from_bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.lm_head import application
from tests.st.wse.host_build_graph.dsv41.cases.lm_head.runner import compare, run_case
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.layers.lm_head import program
from tests.st.wse.host_build_graph.dsv41.operators.lm_head.kernels.orchestration.deploy import BOUNDARIES, WIDTHS
from tests.st.wse.host_build_graph.dsv41.operators.sampling.program import read_result

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_compilation_cache"),
]


@pytest.mark.parametrize("case", application.cases)
def test_lm_head(case, tmp_path, st_platform, st_device_ids):
    run_case(case, tmp_path, st_platform, st_device_ids, program=program)


def test_target_projection_bf16(tmp_path, st_platform, st_device_ids):
    x = np.full((8, 4, 5120), 2**-13, np.float32)
    x[:, 1, -256:] *= -1
    pre = np.eye(4, dtype=np.float32)[np.arange(8) % 2]
    gamma = np.ones(5120, np.float32)
    weight = np.zeros((129280, 5120), np.uint16)
    weight[1071:1073, 0] = 0x4110  # 9.0
    weight[1072, 1] = 0x3A80  # 2**-10, below the BF16 rounding point at 9.0
    chip = program.build_head(target=True, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        p, h, z = program.run_head(worker, x, pre, gamma, weight, target=True, chip=chip, debug=True)
        assert not worker._fixed_allocations
        np.testing.assert_array_equal(p, np.full(8, 1071, dtype=np.int32), strict=True)
        golden, _, _ = vocabulary.reference_head(x, pre, gamma, weight, target=True)
        np.testing.assert_array_equal(golden, p, strict=True)
        # 9 + (5 ± 1)/128 alternates between rounding up and a midpoint rounding to even.
        weight[1072, 1] = 0x3D20
        weight[1072, -1] = 0x3C00
        rounded, _, _ = program.run_head(worker, x, pre, gamma, weight, target=True, chip=chip)
        assert not worker._fixed_allocations and not storage.quarantined(worker)
    np.testing.assert_array_equal(rounded, np.array([1072, 1071] * 4, dtype=np.int32), strict=True)
    golden, _, _ = vocabulary.reference_head(x, pre, gamma, weight, target=True)
    np.testing.assert_array_equal(golden, rounded, strict=True)
    # The sign change in stream 1 makes the one-hot pre_mix selection observable.
    expected = x[np.arange(8), np.arange(8) % 2]
    np.testing.assert_array_equal(h, expected)
    np.testing.assert_array_equal(z, np.sign(expected))


def head_data():
    rng = np.random.default_rng(1218)
    x = rng.normal(0, 0.5, (8, 4, 5120)).astype(np.float32)
    pre = rng.uniform(0, 1, (8, 4)).astype(np.float32)
    gamma = rng.uniform(0.75, 1.25, 5120).astype(np.float32)
    return x, pre, gamma, vocabulary.make_inputs("full_vocabulary")["w"]


@pytest.mark.parametrize("remap", [False, True])
def test_draft_head(tmp_path, st_platform, st_device_ids, remap):
    x, pre, gamma, weight = head_data()
    placement = (143, *DEFAULT_CORE_IDS[1:-1], 142) if remap else None
    x[0] = 0
    x[1] = 2**-13
    pre[1] = [1, 0, 0, 0]
    gamma[:] = 1
    expected, h_ref, z_ref = vocabulary.reference_head(x, pre, gamma, weight, target=False)
    np.testing.assert_array_equal(z_ref[0], 0)
    np.testing.assert_array_equal(z_ref[1], 1)
    if remap:
        x[7] = 1000
        pre[7] = 2000
    chip = program.build_head(target=False, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        u, h, z = program.run_head(
            worker, x, pre, gamma, weight, target=False, chip=chip, placement=placement, debug=True
        )
    np.testing.assert_array_equal(h, h_ref)
    np.testing.assert_array_equal(z[0], 0)
    np.testing.assert_array_equal(z[1], 1)
    for tensor in (u, h, z):
        np.testing.assert_array_equal(tensor[7], 0)
    compare(z, z_ref, atol=0.002, rtol=0.016, max_nrms=0.008)
    compare(u[:7], expected[:7], atol=0.002, rtol=0.016, max_nrms=0.008)


def test_target_placement(tmp_path, st_platform, st_device_ids, monkeypatch):
    x, pre, gamma, weight = head_data()
    expected, h_ref, z_ref = vocabulary.reference_head(x, pre, gamma, weight, target=True)
    placement = (143, *DEFAULT_CORE_IDS[1:-1], 142)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    chip = program.build_head(target=True, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with program.prepare_head(worker, x, pre, gamma, weight, target=True, chip=chip, placement=placement) as (
            batch,
            entry,
            calls,
            views,
            args,
        ):
            result = views["result"][0]
            assert result.core == 143
            roles = [TensorArgType.INPUT] * 360 + [TensorArgType.OUTPUT_EXISTING] * 400
            roles += [TensorArgType.INOUT] * 240 + [TensorArgType.OUTPUT_EXISTING]
            assert (args.tensor_count(), args.scalar_count()) == (len(roles), 15)
            for index, direction in enumerate(roles):
                assert args.tag(index) == direction and args.transfer(index) == TensorTransfer.NONE
                assert not args.no_dep(index)
            bad = TaskArgs()
            for i in range(args.tensor_count()):
                bad.add_tensor(args.tensor(i), TensorArgType.INPUT if i == 1000 else args.tag(i))
            for i in range(args.scalar_count()):
                bad.add_scalar(args.scalar(i))
            with pytest.raises(ValueError, match="direction.*conflicts"):
                worker.submit(entry, bad, CallConfig()).wait(timeout=300)

            waits = []
            wait = batch.wait

            def wait_once(run, timeout):
                waits.append(run)
                if len(waits) == 1:
                    raise TimeoutError
                return wait(run, timeout=timeout)

            monkeypatch.setattr(batch, "wait", wait_once)
            run = batch.launch(entry, args, config)
            calls.complete(run, batch=batch, retry_timeout=True)
            assert waits == [run, run]
            np.testing.assert_array_equal(read_result(worker, result), expected, strict=True)

            h, z = (
                np.concatenate([read(worker, ep, "bf16", (8, 64)) for ep in views[name]], axis=1) for name in ("h", "z")
            )
            np.testing.assert_array_equal(h, h_ref)
            compare(z, z_ref, atol=0.002, rtol=0.016, max_nrms=0.008)
            for rank, width in enumerate(WIDTHS):
                start = BOUNDARIES[rank]
                source = views["replicas"][rank]
                assert source.core == placement[30 * (rank % 4) + rank // 4]
                np.testing.assert_array_equal(read(worker, source, "bf16", (8, 5120)), z)
                actual = read(worker, views["logits"][rank], "bf16", (8, width))
                # Apply the FP32 reduction tolerance before rounding the interval endpoints.
                scores = z @ from_bf16(weight[start : start + width]).T
                error = 1e-5 + 1e-5 * np.abs(scores)
                lower, upper = bf16(scores - error), bf16(scores + error)
                assert np.all((lower <= actual) & (actual <= upper)), rank

    calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
    active = {i: [job["task"] for job in row] for i, row in enumerate(calendar["cores"]) if row}
    assert set(active) == set(placement)
    deps = json.loads((tmp_path / "capture/deps.json").read_text())
    assert [task["kernel_ids"][0] for task in deps["tasks"]] == [253, 255, 2, 254]
    assert all(e["source"] == "tensormap" for e in deps["edges"])
    assert Counter((e["pred"], e["succ"], e["consumer_shape"][0]) for e in deps["edges"]) == {
        ("0", "1", 1024): 80,
        ("1", "2", 81920): 120,
        ("2", "3", 17152): 80,
        ("2", "3", 17408): 40,
    }
    for rank, ep in enumerate(views["w"]):
        assert active[ep.core] == ([0, 1, 2, 3] if rank < 80 else [1, 2, 3])


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_target_failed_wait(tmp_path, st_platform, st_device_ids, monkeypatch, unconfirmed):
    """Inject the terminal outcome at the real device fence before any prediction read."""
    x = np.ones((8, 4, 5120), np.float32)
    pre = np.full((8, 4), 0.25, np.float32)
    gamma = np.ones(5120, np.float32)
    weight = np.zeros((129280, 5120), np.uint16)
    cause = RuntimeError("injected terminal failure")
    error = RunReclamationUnconfirmed(cause) if unconfirmed else cause
    terminal = []
    wait = RunHandle.wait

    def fail_at_fence(run, timeout=None):
        wait(run, timeout=timeout)
        assert run.finalized
        terminal.append(run)
        raise error

    def reject_read(*args, **kwargs):
        pytest.fail("read predictions after an unsuccessful wait")

    chip = program.build_head(target=True, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with monkeypatch.context() as fault:
            fault.setattr(RunHandle, "wait", fail_at_fence)
            fault.setattr(worker, "copy_from", reject_read)
            with pytest.raises(type(error)) as caught:
                program.run_head(worker, x, pre, gamma, weight, target=True, chip=chip)
        assert caught.value is error
        assert len(terminal) == 1
        assert storage.quarantined(worker) == unconfirmed
        if unconfirmed:
            assert worker._fixed_allocations
            with pytest.raises(RuntimeError, match="cleanup is unconfirmed"), SramBinding(worker):
                pytest.fail("unconfirmed SRAM reused")
        else:
            assert not worker._fixed_allocations


def test_target_preflight(tmp_path, st_platform, st_device_ids):
    """Reject the last projection or sampling shard before even initializing K253 tables."""
    x = np.ones((8, 4, 5120), np.float32)
    pre = np.full((8, 4), 0.25, np.float32)
    gamma = np.ones(5120, np.float32)
    weight = np.zeros((129280, 5120), np.uint16)
    chip = program.build_head(target=True, build_dir=tmp_path)
    draft = program.build_head(target=False, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with program.prepare_head(worker, x, pre, gamma, weight, target=True, chip=chip) as (
            batch,
            entry,
            calls,
            views,
            args,
        ):
            first = views["workspace"][0]
            wrong = worker.register(draft)
            try:
                with pytest.raises((ValueError, RuntimeError)):
                    worker.submit(wrong, args, CallConfig()).wait(timeout=300)
            finally:
                worker.unregister(wrong)
            with pytest.raises((ValueError, RuntimeError)):
                worker.submit(entry, TaskArgs(), CallConfig()).wait(timeout=300)
            for name, index in (("logits", 639), ("sampling", 999)):
                last = views[name][-1]
                bad = TaskArgs()
                for i in range(args.tensor_count()):
                    view = last.slice(0, last.nbytes - 1).tensor() if i == index else args.tensor(i)
                    bad.add_tensor(view, args.tag(i))
                for i in range(args.scalar_count()):
                    bad.add_scalar(args.scalar(i))
                with pytest.raises(RunPreparationRefused, match="dispatch_id=0"):
                    worker.submit(entry, bad, CallConfig()).wait(timeout=300)
                np.testing.assert_array_equal(read(worker, first, "u1", (first.nbytes,)), 0)
            run = batch.launch(entry, args, CallConfig())
            calls.complete(run, batch=batch)
            np.testing.assert_array_equal(read_result(worker, views["result"][0]), 0)
        assert not worker._fixed_allocations and not storage.quarantined(worker)
