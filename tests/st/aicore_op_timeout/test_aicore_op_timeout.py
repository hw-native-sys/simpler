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
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.teardown_report import TeardownPath, TeardownResetStage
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
    assert src.shape == out.shape == (128,)
    assert src.dtype == out.dtype == torch.float32
    tensors = TaskArgsBuilder(TensorArg("src", src), TensorArg("out", out))
    args, _ = _build_l2_ref_args(tensors, [D.IN, D.INOUT], worker)
    worker.run(handle, args, CallConfig())
    assert torch.equal(tensors.src, tensors.out)


def _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, *, fault, run_prefetch):
    chip_callable = _fault_kernel(st_platform, fault, cache_only=True)
    prefetch = _prefetch(st_platform, cache_only=True) if run_prefetch else None
    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=RUNTIME)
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

    evidence = f"{fault=} {run_prefetch=}"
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
        with pytest.raises(RuntimeError) as error:
            worker.run(handle, None, config)
        elapsed = time.monotonic() - t0
        evidence += f" run={elapsed:.3f}s error={error.value}"
    finally:
        close_t0 = time.monotonic()
        try:
            worker.close()
        except BaseException:
            print(f"{evidence} close failed after {time.monotonic() - close_t0:.3f}s", flush=True)
            raise
        close_elapsed = time.monotonic() - close_t0

    return error.value, elapsed, close_elapsed


def _check_aicore_fault(platform, fault, result, log=""):
    error, elapsed, close_elapsed = result
    evidence = f"{fault=} run={elapsed:.3f}s close={close_elapsed:.3f}s error={error}\n{log}"
    print(evidence.splitlines()[0], flush=True)
    # A STOP stream can expose the failure at the Event or at finalization.
    match = re.search(r"\b(?:wait_native_run_completion|finalize_native_run) failed with code (-?\d+)\b", str(error))
    assert match is not None, evidence
    scheduler_timeout = -200201 if platform == "a2a3" else -100
    device_fault = 507015 if fault == "trap" else 507014
    assert int(match[1]) in {scheduler_timeout, device_fault, 507046, 507018, 507000}, evidence
    assert elapsed < 15, evidence
    # Allow the slower A5 reset path, while catching the 150/300 s stalls of #1425.
    close_limit = 60 if platform == "a5" else 30
    assert close_elapsed < close_limit, evidence
    return evidence


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(180)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
@pytest.mark.usefixtures("st_fault_timeouts")
def test_aicore_op_timeout_surfaces_as_runtime_error(st_platform, st_device_ids, tmp_path):
    result = _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, fault="hang", run_prefetch=False)
    _check_aicore_fault(st_platform, "hang", result)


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
    """Bound cleanup with idle or used SDMA, then verify a new L2 Worker on the same card."""
    with caplog.at_level(logging.WARNING, logger="simpler"):
        result = _exercise_aicore_fault(st_platform, st_device_ids, tmp_path, fault=fault, run_prefetch=run_prefetch)
    # STOP can report the device fault directly at the Event. For a hang
    # the scheduler can detect the stalled core before the device watchdog.
    log = drain_host_log(capfd)
    evidence = _check_aicore_fault(st_platform, fault, result, log)
    expected = {"hang": 507014, "trap": 507015}[fault]
    notice = rf"device fault reported: device_id={st_device_ids[0]} .*?error_code={expected}\b"
    event = rf"Run device failure: device={st_device_ids[0]} .*?rc={expected}\b"
    stalled = fault == "hang" and "scheduler timeout sub_class=S1:running-stalled" in log
    assert re.search(notice, log) or re.search(event, log) or stalled, evidence

    # This runtime does not publish teardown reports. Count calls separately
    # from successful probes so a failed first reset cannot go unnoticed.
    reset = f"aclrtResetDeviceForce({st_device_ids[0]})"
    assert log.count(f"force_reset_device: calling {reset}") == 1, evidence
    assert f"{reset} established a usable device generation (probe confirmed)" in log, evidence
    assert "DeviceRunner finalized after fatal device failure" in log, evidence

    try:
        spec = WorkerSpec(2, device_id=int(st_device_ids[0]))
        with Worker(spec, platform=st_platform, runtime=RUNTIME) as fresh:
            probe = fresh.register(_prefetch(st_platform, cache_only=True))
            fresh.init()
            _check_prefetch(fresh, probe)
    except BaseException:
        print(evidence, flush=True)
        raise


@pytest.mark.manual(["a2a3"])
@pytest.mark.platforms(["a2a3"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(85)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
@pytest.mark.usefixtures("st_fault_timeouts")
def test_isolated_program_rebuild_after_aicore_trap(st_platform, st_device_ids):
    """The application must be able to replace the entire failed tree on the same device."""
    device = int(st_device_ids[0])

    @contextmanager
    def start(chip):
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=device)])
        with Worker(spec, platform=st_platform, runtime=RUNTIME, transport="mailbox") as worker:
            target = worker.register(chip)

            def graph(orch, args, cfg):
                orch.submit_next_level(target, args, cfg, worker=0)

            handle = worker.register(graph, kind="orch")
            worker.init()
            yield worker, handle

    prefetch = _prefetch(st_platform, cache_only=True)
    src, out = torch.load(PREFETCH_INPUTS, weights_only=True)
    with start(_fault_kernel(st_platform, "trap", cache_only=True)) as (old, fault):
        pid = old._chip_pids[0]
        with pytest.raises(RuntimeError, match=r"code=507015\b"):
            old.submit(fault, TaskArgs()).wait(20)
    report = old.teardown_reports()[pid]
    assert report.committed and report.path == TeardownPath.FATAL and report.teardown_rc == 507015
    assert report.reset_stage == TeardownResetStage.NOT_ATTEMPTED and not report.reset_api_invoked
    assert old._cleanup_journal.empty

    with start(prefetch) as (fresh, probe):
        assert fresh._chip_pids[0] != pid
        args = TaskArgs()
        source, result = fresh.create_buffer(src.nbytes), fresh.create_buffer(out.nbytes)
        source.shm.buf[: src.nbytes] = src.numpy().tobytes()
        result.shm.buf[: out.nbytes] = out.numpy().tobytes()
        args.add_tensor(source.tensor(tuple(src.shape), DataType.FLOAT32), TensorArgType.INPUT)
        args.add_tensor(result.tensor(tuple(out.shape), DataType.FLOAT32), TensorArgType.INOUT)
        fresh.submit(probe, args).wait(20)
        assert result.shm.buf[: out.nbytes] == src.numpy().tobytes()
