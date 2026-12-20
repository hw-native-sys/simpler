#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware-only coverage of AICore fault reporting and bounded cleanup.

The AIC kernel either spins until the STARS watchdog fires or raises a trap.
Run each case in an isolated process. Simulators have no STARS watchdog and
would wedge on the spin kernel.
"""

import logging
import os
import re
import time
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup import TaskArgsBuilder, TensorArg
from simpler_setup.scene_test import _build_l2_ref_args, compile_chip_callable_spec

HERE = os.path.dirname(os.path.abspath(__file__))
PREFETCH_INPUTS = Path(__file__).resolve().parents[3] / "build" / "aicore_op_timeout" / "prefetch.pt"
RUNTIME = "tensormap_and_ringbuffer"
ORCH_SRC = os.path.join(HERE, "kernels/orchestration/aicore_op_timeout_orch.cpp")


def _fault_kernel(platform, fault, *, cache_only):
    source = os.path.join(HERE, f"kernels/aic/kernel_{fault}.cpp")
    spec = {
        "orchestration": {"source": ORCH_SRC, "function_name": "aicpu_orchestration_entry", "signature": []},
        "incores": [{"func_id": 0, "source": source, "core_type": "aic", "signature": []}],
    }
    return compile_chip_callable_spec(
        spec, platform, RUNTIME, ("aicore_op_timeout", fault, platform, RUNTIME), cache_only=cache_only
    )


def _prefetch(platform, *, cache_only):
    from examples.a2a3.tensormap_and_ringbuffer.prefetch_async_demo.test_prefetch_async_demo import (  # noqa: PLC0415
        TestPrefetchAsyncDemo,
    )

    return TestPrefetchAsyncDemo.compile_chip_callable(platform, cache_only=cache_only)


def _prepare_fault_kernels(platform):
    _fault_kernel(platform, "hang", cache_only=False)
    if platform == "a2a3":
        _fault_kernel(platform, "trap", cache_only=False)
        _prefetch(platform, cache_only=False)
        PREFETCH_INPUTS.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            (torch.arange(128, dtype=torch.float32), torch.full((128,), -1.0, dtype=torch.float32)), PREFETCH_INPUTS
        )


def _check_prefetch(worker, handle):
    # Failed prefetch leaves the uploaded sentinel untouched, even on reused device memory.
    src, out = torch.load(PREFETCH_INPUTS, weights_only=True)
    tensors = TaskArgsBuilder(TensorArg("src", src), TensorArg("out", out))
    args, _ = _build_l2_ref_args(tensors, [D.IN, D.INOUT], worker)
    worker.run(handle, args, CallConfig())
    assert torch.equal(tensors.src, tensors.out)


def _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, *, fault, run_prefetch):
    chip_callable = _fault_kernel(st_platform, fault, cache_only=True)
    prefetch = _prefetch(st_platform, cache_only=True) if run_prefetch else None
    worker = Worker(
        level=2,
        platform=st_platform,
        runtime=RUNTIME,
        device_id=int(st_device_ids[0]),
    )
    try:
        handle = worker.register(chip_callable)
        prefetch_handle = worker.register(prefetch) if run_prefetch else None
        worker.init()
    except BaseException as init_error:
        try:
            worker.close()
        except BaseException as close_error:
            raise init_error from close_error
        raise

    try:
        if run_prefetch:
            _check_prefetch(worker, prefetch_handle)
        config = CallConfig()
        # Keep device-backed DFX buffers alive through the injected failure.
        # Fatal cleanup must stop the host threads and forget those mappings
        # without unregistering/freeing buffers on the poisoned card.
        config.enable_chip_swimlane = 1
        config.output_prefix = str(tmp_path)

        t0 = time.monotonic()
        # Stream synchronization can return an ACL timeout (507046), AICPU exception
        # (507018) or runtime error (507000) even when the scheduler published its own timeout.
        scheduler_timeout = -200201 if st_platform == "a2a3" else -100
        native_run_error = rf"finalize_native_run failed with code ({scheduler_timeout}|507(046|018|000))\b"
        with pytest.raises(RuntimeError, match=native_run_error):
            worker.run(handle, None, config)
        elapsed = time.monotonic() - t0

        # CI-tight env keeps the timeout chain short; default local values are
        # intentionally larger for production workloads.
        # If this fires, the timeout chain is broken (or absent).
        assert elapsed < 15, f"run() took {elapsed:.1f}s — timeout chain did not fire"
    finally:
        close_t0 = time.monotonic()
        worker.close()
        close_elapsed = time.monotonic() - close_t0

    # Allow the slower A5 reset path, while catching the 150/300 s stalls of #1425.
    close_limit = 60 if st_platform == "a5" else 30
    assert close_elapsed < close_limit, (
        f"Worker.close() took {close_elapsed:.1f}s after {fault} with run_prefetch={run_prefetch}"
    )


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(180)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
@pytest.mark.usefixtures("st_fault_timeouts")
def test_aicore_op_timeout_surfaces_as_runtime_error(st_platform, st_device_ids, tmp_path):
    _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, fault="hang", run_prefetch=False)


@pytest.mark.sdma
@pytest.mark.sdma_fault
@pytest.mark.platforms(["a2a3"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(90)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
@pytest.mark.usefixtures("st_fault_timeouts")
@pytest.mark.parametrize("run_prefetch", [False, True], ids=["workspace-only", "after-prefetch"])
@pytest.mark.parametrize("fault", ["hang", "trap"], ids=["timeout", "exception"])
def test_sdma_worker_aicore_fault_teardown_is_bounded(
    st_platform, st_device_ids, tmp_path, fault, run_prefetch, capfd, caplog, drain_host_log
):
    """Bound cleanup for an idle SDMA workspace and after a completed transfer."""
    with caplog.at_level(logging.WARNING, logger="simpler"):
        _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, fault=fault, run_prefetch=run_prefetch)
    # The final run error can describe the scheduler or AICPU, even for an AICore fault.
    log = drain_host_log(capfd)
    expected = {"hang": 507014, "trap": 507015}[fault]
    notice = rf"device fault reported: device_id={st_device_ids[0]} .*?error_code={expected}\b"
    drain = rf"bounded device drain failed: {expected}\b"
    assert re.search(notice, log) or re.search(drain, log), log

    # This runtime does not publish teardown reports. Count calls separately
    # from successful probes so a failed first reset cannot go unnoticed.
    reset = f"aclrtResetDeviceForce({st_device_ids[0]})"
    assert log.count(f"force_reset_device: calling {reset}") == 1, log
    assert f"{reset} established a usable device generation (probe confirmed)" in log, log
    assert "DeviceRunner finalized after fatal device failure" in log, log
