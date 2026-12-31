#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bound the effect of a real Worker-owned export on a single A5 chip's joined launch."""

import ctypes
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from simpler.comm_region import WaitCmp, WorkerOwnedRegionReason
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import _ACTIVATE, _FRAME_STAGED, _NATIVE_PREPARED, _TASK_ACCEPTED, _TASK_LAUNCHED, Worker

from simpler_setup import SceneTestCase, scene_test
from tests.st.a2a3.tensormap_and_ringbuffer.dfx_joined_launch.notify import NativeNotifications, build_notify_helper
from tests.st.a2a3.tensormap_and_ringbuffer.dfx_joined_launch.process import device_worker, run_isolated
from tests.st.a5.tensormap_and_ringbuffer.early_enqueue.test_early_enqueue import (
    _CaseRuns,
    _coherent_snapshot,
    _frame_views,
)
from tests.st.automatic_admission_support import until
from tests.st.early_enqueue_evidence import RunTrace, await_records, established_pairs
from tests.st.worker.comm_region.recursive_single_owner._helpers import (
    _NUMEL,
    _RUNTIME,
    LOGGER,
    install_lifecycle_recorder,
)
from tests.st.worker.comm_region.recursive_single_owner.test_worker_owned_cross_run import (
    _assert_live_imports,
    _events_through_close,
)

_TIMEOUT = 10.0
_GROUPS = ("before", "unrelated", "descriptor", "released")


def _submit(worker, chip, prefix, slot, region=None):
    # Distinct host buffers stay live through result delivery, even on the joined path.
    buffers = [worker.create_buffer(_NUMEL * torch.float32.itemsize) for _ in range(2)]
    source, output = [torch.frombuffer(b.shm.buf, dtype=torch.float32, count=_NUMEL) for b in buffers]
    source.fill_(slot + 1)
    output.fill_(-1)
    config = CallConfig()
    config.output_prefix = str(prefix)

    def graph(orch, _args, _config):
        args = TaskArgs()
        for buffer, direction in zip(buffers, (TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)):
            args.add_tensor(buffer.tensor((_NUMEL,), DataType.FLOAT32), direction)
        args.add_scalar(slot + 1 if region is not None else 0)
        for value in region.descriptor_scalars() if region is not None else (0,) * 6:
            args.add_scalar(int(value))
        orch.submit_next_level(chip, args, config, worker=0)
        LOGGER.info("%s host admitted slot=%d", prefix, slot)

    handle = worker.submit(worker.register(graph, kind="orch"))
    # A failed handle can retain this frame via its traceback. Only hold
    # the buffers across waits, never a live CPU view of their storage.
    return handle, buffers


def _deliver(submission, slot):
    handle, buffers = submission
    run_id = handle._run_id
    handle.wait(_TIMEOUT)
    LOGGER.info("run=%d completed", run_id)
    output = torch.frombuffer(buffers[1].shm.buf, dtype=torch.float32, count=_NUMEL)
    assert torch.all(output == slot + 8)
    LOGGER.info("run=%d delivered slot=%d value=%d", run_id, slot, slot + 8)


def _activation(gates, submission):
    event = gates.await_activation(submission[0]._run_id, _TIMEOUT)
    assert event["activated"] and event["disposition"] == _NATIVE_PREPARED, event
    LOGGER.info("native prepared %s", event)
    return event


def _inject_fault(worker, handle, fault):
    # Use the same two native paths as graph submission failure and hierarchical
    # parent cancellation. Neither transition may drop an already launched slot.
    if fault == "failure":
        message = "injected first submission failure"
        worker._orch._fail_run_submission(handle._run_id, message)
    else:
        assert fault == "cancel"
        message = "parent dispatch failed"
        worker._orch._request_parent_cancel(handle._run_id)
    assert not handle.done
    LOGGER.info("run=%d %s issued with fence still pending", handle._run_id, fault)
    return message


def _pair(worker, chip, gates, prefix, recorder, export=None, *, fault=None):
    access = export if prefix.name == "descriptor" else None
    gate = gates.gate(prefix / "first")
    trace = RunTrace(worker)
    with _frame_views(worker) as frames:
        runs = _CaseRuns(frames)
        try:
            first = _submit(worker, chip, prefix / "first", 0, access)
            gate.wait_entered(_TIMEOUT)
            ahead = _activation(gates, first)
            assert ahead["launched"] and ahead["identity"] == gate.entered["identity"]
            LOGGER.info("gate entered %s", gate.entered)
            second = _submit(worker, chip, prefix / "second", 1, access)
            behind = _activation(gates, second)
            assert ahead["identity"][1] != behind["identity"][1]
            assert not first[0].done and not second[0].done
            if export is None:
                launched = gates.await_launch(second[0]._run_id, _TIMEOUT)
                assert launched["identity"] == behind["identity"] and launched["launched"]

            # The child's launch notification precedes publishing TASK_LAUNCHED.
            def published():
                rows = _coherent_snapshot(frames)
                if not rows:
                    return None
                pending = {tuple(ahead["identity"])}
                if export is None:
                    pending.add(tuple(behind["identity"]))
                for identity, state, accepted in rows:
                    if state == _TASK_LAUNCHED and accepted == _TASK_ACCEPTED:
                        pending.discard(tuple(identity))
                return rows if not pending else None

            snapshot = until(published, "mailbox launch publication", _TIMEOUT)
            runs.note(snapshot)
            states = {tuple(identity): (state, accepted) for identity, state, accepted in snapshot}
            assert states[tuple(ahead["identity"])] == (_TASK_LAUNCHED, _TASK_ACCEPTED)
            keys = runs.sorted_keys()
            assert keys == [(e["identity"][3], e["identity"][1]) for e in (ahead, behind)]
            successor = states[tuple(behind["identity"])]
            LOGGER.info("held pair=%s successor state,accepted=%s", keys, successor)
            if export is None:
                assert successor == (_TASK_LAUNCHED, _TASK_ACCEPTED)
                # The Host writer may publish the receipt after the mailbox state.
                records = []
                assert await_records(
                    trace, records, _TIMEOUT, lambda seen: tuple(keys) in established_pairs(seen, runs, ahead["pid"])
                ), records
                LOGGER.info("joined while predecessor unfired %s", records)
            else:
                # First-dispatch authorization leaves FRAME_STAGED until launch.
                # A later grant changes the same entry to ACTIVATE.
                assert not behind["launched"]
                assert successor in ((_FRAME_STAGED, 0), (_ACTIVATE, 0)), successor
                if fault:
                    error = _inject_fault(worker, first[0], fault)
                with pytest.raises(RuntimeError, match="still in flight"):
                    worker._release_owned_worker_chip_region(export)
                _assert_live_imports(worker, export, export._instance.provider_resource_id, recorder.events())
        finally:
            gate.release()
        LOGGER.info("gate released %s", prefix)
        if fault:
            with pytest.raises(RuntimeError, match=error):
                first[0].wait(_TIMEOUT)
            LOGGER.info("first fence settled, fault=%s", fault)
        else:
            _deliver(first, 0)
        _deliver(second, 1)
        gate.close()
    if export is None:
        trace.assert_ordered(keys, _TIMEOUT, records=records)
    else:
        trace.assert_serial(runs, _TIMEOUT)
        LOGGER.info("FIFO claim release=%s runner launches=%s", trace.claim_releases, trace.runner_runs)
        _assert_live_imports(worker, export, export._instance.provider_resource_id, recorder.events())
        if fault:
            # A failed run makes the region unusable, but still owned until release.
            assert export._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
            return
        with worker._worker_chip_region_host_access():
            for slot in range(2):
                expected = slot + 1 if access is not None else 0
                assert export.counter(slot * 64).test(expected, WaitCmp.EQ).matched
    LOGGER.info("ordered device intervals %s", trace.device_walls)


def _owner(payload, device, directory, library, groups, fault):
    root = Path(directory)
    prefixes = {name: root / name for name in groups}
    gates = NativeNotifications([p / "first" for p in prefixes.values()], library, gate_scheduler=True)
    options = dict(platform="a5", runtime=_RUNTIME, transport="mailbox")
    original = Worker.init
    recorders = []

    def init(worker):
        # Install before the fork so both real provider releases are recorded too.
        recorders.append(install_lifecycle_recorder(worker))
        return original(worker)

    with (
        gates.observe(),
        patch.object(Worker, "init", init),
        device_worker(payload, device, root, options=options) as (worker, chip),
    ):
        (recorder,) = recorders
        gates.pids = set(worker._chip_pids)
        _deliver(_submit(worker, chip, root / "warmup", 0), 0)
        assert worker._orch._o._admissible_depth >= 2
        LOGGER.info("device=%d pid=%s grant=%s", device, gates.pids, worker._chip_run_resource_set_counts)
        if not fault:
            _pair(worker, chip, gates, prefixes["before"], recorder)
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=128, counter_bytes=128)
        resource = region._instance.provider_resource_id
        for name in ("unrelated", "descriptor"):
            if name in groups:
                _pair(worker, chip, gates, prefixes[name], recorder, region, fault=fault)
        worker._release_owned_worker_chip_region(region)
        assert recorder.events() == _events_through_close(resource)
        LOGGER.info("released resource=%d events=%s", resource, recorder.events())
        if not fault:
            _pair(worker, chip, gates, prefixes["released"], recorder)
        gates.close()
    assert recorder.events() == _events_through_close(resource)
    recorder.restore()


@pytest.mark.usefixtures("device_strace")
@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestWorkerOwnedJoinedLaunch(SceneTestCase):
    CALLABLE = {
        "callables": [
            {
                "name": "transform",
                "orchestration": {
                    "source": "kernels/orchestration/worker_owned_joined_orch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.OUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/kernel_transform.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    }
                ],
            }
        ]
    }
    CASES = [
        {
            "name": "worker_owned_joined_launch",
            "platforms": ["a5"],
            "manual": ["a5"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        }
    ]

    @classmethod
    def _compile_l3_callables(cls, platform):
        if platform == "a5":
            build_notify_helper()
        return super()._compile_l3_callables(platform)

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        from tests.st.worker.comm_region.recursive_single_owner.test_worker_owned_joined_launch import (  # noqa: PLC0415
            _owner as owner,
        )

        target = worker._resolve_handle(compiled_callables["transform"], expected_namespace="LOCAL_CHIP").target
        payload = ctypes.string_at(int(target.buffer_ptr()), int(target.buffer_size()))
        library = build_notify_helper()
        env = os.environ.copy()
        env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(library), env.get("LD_PRELOAD"))))
        # Keep all four controls on one ChipWorker. Use fresh owners for the
        # fault injections so a preceding failure cannot influence the next.
        scenarios = [(_GROUPS, None)]
        scenarios.extend(((group,), fault) for group in ("unrelated", "descriptor") for fault in ("failure", "cancel"))
        for groups, fault in scenarios:
            with tempfile.TemporaryDirectory(prefix="worker-owned-launch-") as root:
                args = (payload, worker._config["device_ids"][0], root, str(library), groups, fault)
                run_isolated(owner, args, root, environment=env)
