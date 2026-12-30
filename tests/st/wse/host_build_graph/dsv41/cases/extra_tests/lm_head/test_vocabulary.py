# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.operators.lm_head.golden import compare
from tests.st.wse.host_build_graph.dsv41.operators.lm_head import program
from tests.st.wse.host_build_graph.dsv41.operators.sampling import program as sampling

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_vocabulary_boundaries():
    """All C++ consumers and the Python upload slicing must agree at every N16 boundary."""
    assert len(program.BOUNDARIES) == 121
    checks = "\n".join(
        f"static_assert(dsv41::vocab::boundary({rank}) == {edge});" for rank, edge in enumerate(program.BOUNDARIES)
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-x",
            "c++",
            "-fsyntax-only",
            "-I",
            str(Path(program.__file__).parent / "kernels/orchestration"),
            "-",
        ],
        input='#include "vocabulary.h"\n' + checks,
        text=True,
        check=True,
    )


def test_equal_width_shards():
    scores = np.zeros((2, 8, 1072), np.float32)
    scores[0, :, -1] = 1
    scores[1, :, 0] = 2
    with pytest.raises(AssertionError):
        compare(scores[::-1], scores, atol=0.002, rtol=0.016, max_nrms=0.008)


def test_weight_shard_endpoints():
    """The upper half distinguishes token IDs above 65535."""
    ids = np.arange(129280, dtype="<u4")
    pairs = ids.view("<u2").reshape(-1, 2)
    # One marker per row keeps the input small even with a logical hidden width of 5120.
    for column in (0, 1):
        weight = np.broadcast_to(pairs[:, column : column + 1], (129280, 5120))
        for rank, payload in zip(range(120), program.weight_payloads(weight), strict=True):
            first, stop = (16 * (8080 * r // 120) for r in (rank, rank + 1))
            rows = np.frombuffer(payload, "<u2").reshape(stop - first, 5120)
            np.testing.assert_array_equal(rows[:, 0], pairs[first:stop, column])
            np.testing.assert_array_equal(rows[:, -1], pairs[first:stop, column])


@pytest.mark.parametrize("invalid", [-1, 144, 1])
def test_invalid_core_placement(invalid):
    with pytest.raises(ValueError, match="distinct"):
        program.physical_core_words((invalid, *range(1, 120)))


def test_resident_weight_owners(st_platform, st_device_ids):
    """Equal-width weights cannot move between ranks or outlive the owning batch."""
    owners = (143, *(36 * (i // 30) + i % 30 for i in range(1, 120)))
    x = np.zeros((8, 5120), np.uint16)
    w = np.zeros((129280, 5120), np.uint16)
    w[1071, -1], w[1072, 0] = 0x3F80, 0x4000
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, {"x": x, "w": w}, placement=owners)
        try:
            weights = {r: binding.fields[r, "w"] for r in range(120)}
            assert weights[0].core == 143 and weights[1].core == 36
            swapped = {**weights, 0: weights[1], 1: weights[0]}
            with pytest.raises(ValueError, match="rank"):
                program.prepare(worker, {"x": x, "w": swapped}, placement=owners)
            with pytest.raises(ValueError, match="physical owner"):
                program.prepare(worker, {"x": x, "w": weights})

            binding = program.prepare(worker, {"x": x, "w": weights}, placement=owners)
            for r, weight in weights.items():
                assert binding.fields[r, "w"] is weight
            assert program.read_bytes(worker, weights[0].address + (weights[0].nbytes - 2), 2) == b"\x80\x3f"
            assert program.read_bytes(worker, weights[1].address, 2) == b"\x00\x40"
        finally:
            binding.batch.close()
        assert not worker._fixed_allocations
        with pytest.raises(ValueError, match="expired"):
            program.prepare(worker, {"x": x, "w": weights}, placement=owners)


@pytest.mark.parametrize("phase", ["upload", "launch", "close"])
def test_unregister_failure_blocks_projection(st_platform, st_device_ids, monkeypatch, phase):
    """A failed sampling release cannot be retried or obscure an earlier upload or submission error."""
    logits = np.zeros((8, 129280), np.float32)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        original = ValueError(phase)
        lost = RuntimeError("unregister failed")
        handle = object()
        register = Mock(return_value=handle)
        unregister = Mock(side_effect=lost)
        with monkeypatch.context() as fault:
            fault.setattr(worker, "register", register)
            fault.setattr(worker, "unregister", unregister)
            if phase == "upload":
                fault.setattr(worker, "copy_to", Mock(side_effect=original))
            if phase == "launch":
                fault.setattr(worker, "_submit_locked", Mock(side_effect=original))
            expected = lost if phase == "close" else original
            with pytest.raises(type(expected)) as caught:
                with sampling.prepare(worker, logits, chip=object()) as (run, _):
                    if phase == "launch":
                        run()
            assert caught.value is expected
            assert not worker._fixed_allocations
            assert getattr(worker, "_dsv41_pending", None) is None
            assert worker._dsv41_lost_registration == [(handle, "RuntimeError", str(lost))]
            with pytest.raises(RuntimeError, match="registration.*teardown"):
                program.prepare(worker, {})
            register.assert_called_once()
            unregister.assert_called_once_with(handle)


@pytest.mark.parametrize("phase", ["submit", "wait"])
def test_unconfirmed_projection_blocks_sampling(st_platform, st_device_ids, monkeypatch, phase):
    """Fail past the L2 submission boundary. The Worker retains the registration and its SRAM together."""
    sample = dict(x=np.zeros((8, 5120), np.uint16), w=np.zeros((129280, 5120), np.uint16))
    cause = RuntimeError("lost submission acknowledgement") if phase == "submit" else TimeoutError("not finalized")
    run = Mock(finalized=False)
    run.wait.side_effect = cause

    def submitted(*args, before_l2_launch, **kwargs):
        before_l2_launch((), {})
        if phase == "submit":
            raise cause
        return run

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = object()
        register, unregister = Mock(return_value=handle), Mock()
        with monkeypatch.context() as fault:
            fault.setattr(worker, "register", register)
            fault.setattr(worker, "unregister", unregister)
            fault.setattr(worker, "_submit_locked", submitted)
            with pytest.raises(type(cause)) as caught:
                with program.prepare(worker, sample) as binding:
                    program.run(binding, object(), None)
            assert caught.value is cause
            if phase == "wait":
                run.wait.assert_called_once_with(timeout=1200)
            else:
                run.wait.assert_not_called()
            assert worker._dsv41_pending == (binding.batch, handle)
            assert not getattr(worker, "_dsv41_lost_registration", ())
            assert worker._fixed_allocations
            with pytest.raises(RuntimeError, match="reclamation.*teardown"):
                program.run(binding, object(), None)
            with pytest.raises(RuntimeError, match="reclamation.*teardown"):
                with sampling.prepare(worker, np.zeros((8, 129280), np.float32), chip=object()):
                    pytest.fail("reused an unconfirmed Worker")
            register.assert_called_once()
            unregister.assert_not_called()


def test_projection_rejection_preserves_first_error(st_platform, st_device_ids, monkeypatch):
    """A refused submission releases SRAM, even if the registration cannot be retired."""
    sample = dict(x=np.zeros((8, 5120), np.uint16), w=np.zeros((129280, 5120), np.uint16))
    original = ValueError("submission rejected")
    lost = RuntimeError("lost registration acknowledgement")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = object()
        register, unregister = Mock(return_value=handle), Mock(side_effect=lost)
        with monkeypatch.context() as fault:
            fault.setattr(worker, "register", register)
            fault.setattr(worker, "unregister", unregister)
            fault.setattr(worker, "_submit_locked", Mock(side_effect=original))
            with pytest.raises(ValueError) as caught:
                with program.prepare(worker, sample) as binding:
                    program.run(binding, object(), None)
            assert caught.value is original
            assert getattr(worker, "_dsv41_pending", None) is None
            assert worker._dsv41_lost_registration == [(handle, "RuntimeError", str(lost))]
            assert not worker._fixed_allocations
            with pytest.raises(RuntimeError, match="registration.*teardown"):
                program.run(binding, object(), None)
            register.assert_called_once()
            unregister.assert_called_once_with(handle)
