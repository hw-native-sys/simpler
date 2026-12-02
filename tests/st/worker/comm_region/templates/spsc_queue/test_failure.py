#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scene-layer SPSC queue construction and poison failures. Sim-only."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import TaskArgs
from simpler.worker import Worker

from simpler_setup.scene_test import scene_level
from simpler_setup.tools.mpi_chip_evidence import local_chip_pids

from ._helpers import (
    _SMALL_ECHO,
    _TIMEOUT_S,
    FAULT_PLATFORMS,
    close_owned_workers,
    create_queue,
    echo_payload,
    enqueue_bytes,
    make_l3_worker,
    stream_config,
    submit_queue,
)


def _exception_text(exc: BaseException) -> str:
    parts = [str(exc)]
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(str(current))
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return "\n".join(parts)


_CHIP_QUEUE_FATAL = re.compile(
    r"finalize_native_run failed with code -9 "
    r"\(run_id=[1-9]\d* slot=\d+ generation=[1-9]\d* dispatch_id=[1-9]\d* run_epoch=[1-9]\d*\)"
)


def _assert_poisoned_job(request, platform, devices):
    topology = MpiDirectTopology.local(platform, "tensormap_and_ringbuffer", device_ids=devices)
    xml = request.getfixturevalue("tmp_path") / "rank-pytest.xml"
    reports = {}
    status = run_supervisor(
        topology,
        "pytest:console_main",
        controller_entry="app",
        app_args=(*request.config.invocation_params.args, f"--junitxml={xml}"),
        cleanup_reports=reports,
    )
    (case,) = ET.parse(xml).findall(".//testcase")
    assert case.get("name") == request.node.name
    assert all(case.find(tag) is None for tag in ("skipped", "error", "failure"))
    properties = {p.get("name"): p.get("value") for p in case.findall("properties/property")}
    failure = properties["spsc_chip_failure"]
    assert _CHIP_QUEUE_FATAL.fullmatch(failure), failure
    assert set(reports) == {0, 1}
    controller, leaf = reports[0], reports[1]
    assert (controller.role, controller.sequence, controller.command, controller.cleanup) == (
        "L3",
        2,
        "not_observed",
        "succeeded",
    ), controller
    assert not controller.failures, controller
    assert (leaf.role, leaf.worker_id, leaf.sequence, leaf.command) == ("L2", 0, 2, "observed"), leaf
    if leaf.cleanup == "succeeded":
        assert status == 0 and not leaf.failures, (status, leaf)
        assert leaf.chip_teardown is not None and leaf.chip_teardown[0] == int(properties["spsc_chip_pid"]), leaf
    else:
        assert status == 1 and leaf.cleanup == "failed", (status, leaf)
        assert leaf.failures == (f"L2 Worker.close: RuntimeError: chip run lane is poisoned: {failure}",), leaf


def _record_chip_failure(request, worker, error):
    text = _exception_text(error)
    observed = _CHIP_QUEUE_FATAL.search(text)
    assert observed is not None, text
    (pid,) = local_chip_pids(worker)
    request.node.user_properties.extend([("spsc_chip_failure", observed.group()), ("spsc_chip_pid", str(pid))])
    return text


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@scene_level(3)
def test_timeout_is_nonterminal(st_platform, st_device_ids):
    worker, _chip_handle = make_l3_worker(st_platform, int(st_device_ids[0]))
    primary = None
    try:

        def orch(orch_handle, _args, cfg):
            queue = create_queue(orch_handle)
            with pytest.raises(TimeoutError, match="timed out"):
                queue.output.peek(timeout=0.2)
            assert queue.input.try_enqueue(_SMALL_ECHO, len(_SMALL_ECHO)) is True
            queue.free()

        worker.run(orch, args=None, config=stream_config())
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.mpi_owns_launcher
@scene_level(3)
def test_peer_rejects_zero_transaction(st_platform, st_device_ids, request):
    if not Worker._in_mpi_application():
        return _assert_poisoned_job(request, st_platform, st_device_ids)

    worker, chip_handle = make_l3_worker(st_platform, int(st_device_ids[0]))
    primary = None
    try:

        def orch(orch_handle, _args, cfg):
            queue = create_queue(orch_handle)
            scalars = list(queue.chip_task_arg_scalars())
            scalars[2] = 0
            task_args = TaskArgs()
            for value in scalars:
                task_args.add_scalar(int(value))
            orch_handle.submit_next_level(chip_handle, task_args, cfg, worker=0)

        with pytest.raises(RuntimeError) as excinfo:
            worker.run(orch, args=None, config=stream_config())
        text = _record_chip_failure(request, worker, excinfo.value)
        assert "transaction=" not in text
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.mpi_owns_launcher
@scene_level(3)
def test_peer_rejects_wrong_magic(st_platform, st_device_ids, request):
    if not Worker._in_mpi_application():
        return _assert_poisoned_job(request, st_platform, st_device_ids)

    worker, chip_handle = make_l3_worker(st_platform, int(st_device_ids[0]))
    primary = None
    try:

        def orch(orch_handle, _args, cfg):
            queue = create_queue(orch_handle)
            scalars = list(queue.chip_task_arg_scalars())
            scalars[0] = 0x4C33513200010001
            task_args = TaskArgs()
            for value in scalars:
                task_args.add_scalar(int(value))
            orch_handle.submit_next_level(chip_handle, task_args, cfg, worker=0)

        with pytest.raises(RuntimeError) as excinfo:
            worker.run(orch, args=None, config=stream_config())
        text = _record_chip_failure(request, worker, excinfo.value)
        assert "transaction=" not in text
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@scene_level(3)
def test_malformed_descriptor_poisons_with_identity(st_platform, st_device_ids):
    worker, chip_handle = make_l3_worker(st_platform, int(st_device_ids[0]))
    primary = None
    try:

        def orch(orch_handle, _args, cfg):
            queue = create_queue(orch_handle)
            enqueue_bytes(queue, echo_payload(b"bad-seq"))
            smashed = bytearray(8)
            struct.pack_into("<Q", smashed, 0, 99)
            queue.region.payload_write(queue.layout.input_desc_offset, smashed, 8)
            submit_queue(orch_handle, chip_handle, queue, cfg)
            queue.output.peek(timeout=_TIMEOUT_S)

        with pytest.raises(BaseException) as excinfo:  # noqa: PT011
            worker.run(orch, args=None, config=stream_config())
        text = _exception_text(excinfo.value)
        assert "remote abort" in text
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.mpi_owns_launcher
@scene_level(3)
def test_stale_release_poisons_locally(st_platform, st_device_ids, request):
    if not Worker._in_mpi_application():
        return _assert_poisoned_job(request, st_platform, st_device_ids)

    worker, chip_handle = make_l3_worker(st_platform, int(st_device_ids[0]))
    primary = None
    saw_local_poison = False
    try:

        def orch(orch_handle, _args, cfg):
            nonlocal saw_local_poison
            queue = create_queue(orch_handle)
            submit_queue(orch_handle, chip_handle, queue, cfg)
            enqueue_bytes(queue, echo_payload(b"once"))
            message = queue.output.peek(timeout=_TIMEOUT_S)
            queue.output.release(message)
            with pytest.raises(RuntimeError, match="not active"):
                queue.output.release(message)
            saw_local_poison = True

        with pytest.raises(RuntimeError) as excinfo:
            worker.run(orch, args=None, config=stream_config())
        assert saw_local_poison
        _record_chip_failure(request, worker, excinfo.value)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close_owned_workers(primary, worker)
