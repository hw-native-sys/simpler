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
from simpler.wse import SramBinding, exclusive

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import from_bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.layers.lm_head import golden, inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.lm_head.golden import compare
from tests.st.wse.host_build_graph.dsv41.cases.operators.lm_head.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.layers.lm_head import program
from tests.st.wse.host_build_graph.dsv41.operators.dspark_target_hidden import program as hidden
from tests.st.wse.host_build_graph.dsv41.operators.lm_head import program as projection
from tests.st.wse.host_build_graph.dsv41.operators.lm_head.program import BOUNDARIES, WIDTHS
from tests.st.wse.host_build_graph.dsv41.operators.sampling.program import read_result

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", inputs.cases)
def test_lm_head(case, tmp_path, st_platform, st_device_ids):
    sample = make_inputs(case)
    expected = golden.reference(sample)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with projection.prepare(worker, sample) as binding:
            golden.check_operands(binding)
            config = CallConfig()
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / "capture")
            chip = projection.build(build_dir=tmp_path / "build")
            actual = projection.run(binding, chip, config)
            calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
            assert {job["task"] for row in calendar["cores"] for job in row} == {0}
            assert [i for i, row in enumerate(calendar["cores"]) if row] == sorted(
                core for _, core, _ in binding.placement
            )
            for name, value in expected.items():
                compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)


def test_target_projection_bf16(tmp_path, st_platform, st_device_ids):
    x, pre, gamma, weight = inputs.rounding_data()
    chip = program.build_head(target=True, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        p, h, z = program.run_head(worker, x, pre, gamma, weight, target=True, chip=chip, debug=True)
        assert not worker._fixed_allocations
        np.testing.assert_array_equal(p, np.full(8, 1071, dtype=np.int32), strict=True)
        prediction, _, _ = golden.reference_head(x, pre, gamma, weight, target=True)
        np.testing.assert_array_equal(prediction, p, strict=True)
        # 9 + (5 ± 1)/128 alternates between rounding up and a midpoint rounding to even.
        weight[1072, 1] = 0x3D20
        weight[1072, -1] = 0x3C00
        rounded, _, _ = program.run_head(worker, x, pre, gamma, weight, target=True, chip=chip)
        with exclusive(worker):
            assert not worker._fixed_allocations
    np.testing.assert_array_equal(rounded, np.array([1072, 1071] * 4, dtype=np.int32), strict=True)
    prediction, _, _ = golden.reference_head(x, pre, gamma, weight, target=True)
    np.testing.assert_array_equal(prediction, rounded, strict=True)
    # The sign change in stream 1 makes the one-hot pre_mix selection observable.
    expected = x[np.arange(8), np.arange(8) % 2]
    np.testing.assert_array_equal(h, expected)
    np.testing.assert_array_equal(z, np.sign(expected))


@pytest.mark.parametrize("remap", [False, True])
def test_draft_head(tmp_path, st_platform, st_device_ids, remap):
    x, pre, gamma, weight = inputs.head_data()
    placement = (143, *DEFAULT_CORE_IDS[1:-1], 142) if remap else None
    x[0] = 0
    x[1] = 2**-13
    pre[1] = [1, 0, 0, 0]
    gamma[:] = 1
    expected, h_ref, z_ref = golden.reference_head(x, pre, gamma, weight, target=False)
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
    x, pre, gamma, weight = inputs.head_data()
    expected, h_ref, z_ref = golden.reference_head(x, pre, gamma, weight, target=True)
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
            program.wait_head(batch, run)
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
    x, pre, gamma, weight = inputs.uniform_data()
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
        assert not getattr(worker, "_dsv41_lost_registration", ())
        assert (getattr(worker, "_dsv41_pending", None) is not None) == unconfirmed
        if unconfirmed:
            assert worker._fixed_allocations
            with pytest.raises(RuntimeError, match="teardown"):
                hidden.extract(worker, x, chip=None)
            with pytest.raises(RuntimeError, match="cleanup is unconfirmed"), SramBinding(worker):
                pytest.fail("unconfirmed SRAM reused")
        else:
            with exclusive(worker):
                assert not worker._fixed_allocations


def test_target_preflight(tmp_path, st_platform, st_device_ids):
    """Reject the last projection or sampling shard before even initializing K253 tables."""
    x, pre, gamma, weight = inputs.uniform_data()
    chip = program.build_head(target=True, build_dir=tmp_path)
    draft = program.build_head(target=False, build_dir=tmp_path)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with program.prepare_head(worker, x, pre, gamma, weight, target=True, chip=chip) as (
            batch,
            entry,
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
            batch.wait(run, timeout=1200)
            np.testing.assert_array_equal(read_result(worker, views["result"][0]), 0)
        with exclusive(worker):
            assert not worker._fixed_allocations
