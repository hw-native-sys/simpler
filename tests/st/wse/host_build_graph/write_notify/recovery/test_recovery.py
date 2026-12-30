# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check managed Block retirement, PE failure and a second run on the same Device."""

import ctypes
import json
import os
import selectors
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph import scene_helpers as scenes

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

# WseEventKind values in wse_events.jsonl.
TASK_DONE, THREAD_BEGIN, THREAD_END, ROW_RETIRED, COMM_SUBMITTED, COMM_ARRIVED = 6, 16, 17, 28, 29, 30
PRODUCER_FAULT, CANCEL_IN_FLIGHT = 1, 2


def _program(platform):
    return scenes.build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
        [("probe.cpp", [D.OUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR])],
        pools=((6, 4096), (36, 4096), (72, 4096)),
    )


def _check_trace(path):
    calendar = json.loads((path / "calendar.json").read_text())
    assert calendar["waits"] == [[], [0], [], [2], []]
    # T2 and its only successor T3 are serialized on Core 6, even on different PEs.
    rows = calendar["cores"][6]
    assert [r["task"] for r in rows if 0 in r["thread_pes"]] == [0, 2, 4]
    assert not next(r for r in rows if r["task"] == 3)["sync_waits"]
    assert not any(w["task_id"] == 2 for w in calendar["sync_words"])
    _, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())

    def seq(task, pe, kind):
        (event,) = [e for e in events if e["task"] == task and e["kind"] == kind and (pe is None or pe == e["pe"])]
        return event["seq"]

    assert seq(0, 0, COMM_SUBMITTED) < seq(0, None, ROW_RETIRED) < seq(2, 0, THREAD_BEGIN)
    assert seq(0, None, COMM_ARRIVED) < seq(1, 0, THREAD_BEGIN)
    last = seq(2, 3, THREAD_END)
    assert seq(2, 0, THREAD_END) < last
    retired = seq(2, None, ROW_RETIRED)
    assert last < seq(2, None, TASK_DONE) < retired
    assert retired < seq(4, 0, THREAD_BEGIN)
    assert retired < seq(3, 1, COMM_SUBMITTED) < seq(3, None, COMM_ARRIVED)


def _receive(fd):
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        assert selector.select(30), "PE witness missing"
        return os.read(fd, 1)


def _verify_witness(run, notices, release, fail, memory, source):
    expected = {b"E", b"P"} if fail else {b"E"}
    assert {_receive(notices) for _ in expected} == expected
    with pytest.raises(TimeoutError):
        run.wait(timeout=0)
    os.write(release, b"x")
    if not fail:
        run.wait(timeout=60)
        return

    assert _receive(notices) == b"F"
    # PE 2 observed cancellation but still holds the run open.
    with pytest.raises(TimeoutError):
        run.wait(timeout=0)
    with pytest.raises(RuntimeError, match="in-flight"):
        memory.free_local([source])
    os.write(release, b"x")
    with pytest.raises(RuntimeError):
        run.wait(timeout=60)


def _cancel_in_flight(run, notices, release, dma_gate, memory, source):
    state = ctypes.CDLL(None).wse_dma_state
    idle, pending, draining = 0, 1, 2

    def wait_transition(before, after):
        deadline = time.monotonic() + 30
        while (current := state()) == before:
            assert time.monotonic() < deadline, f"DMA state stuck at {before}"
        assert current == after

    def observe():
        try:
            wait_transition(pending, draining)
            assert not run.finalized
            with pytest.raises(RuntimeError, match="in-flight"):
                memory.free_local([source])
        finally:
            os.write(dma_gate, b"x")

    assert _receive(notices) == b"E"
    wait_transition(idle, pending)
    os.write(release, b"x")
    # The owner drives the blocking drain. Only the observer releases the DMA gate.
    with ThreadPoolExecutor(max_workers=1) as pool:
        observed = pool.submit(observe)
        with pytest.raises(RuntimeError):
            run.wait(timeout=60)
        observed.result()


def _run(program, platform, device, path, *, fault=0):
    path.mkdir()
    with ExitStack() as resources:
        notices = os.pipe()
        release = os.pipe()
        for fd in (*notices, *release):
            resources.callback(os.close, fd)
        worker, dma_gate = resources.enter_context(scenes.dma_worker(platform, device, gated=fault == CANCEL_IN_FLIGHT))
        handle = worker.register(program)
        memory = worker.device_memory()
        source, first, second = memory.alloc_local([6, 36, 72], shape=(64,), dtype=DataType.UINT8)
        resources.callback(memory.free_local, (source, first, second))
        data = bytearray(range(64))
        worker.copy_to(source, data)
        guard = bytearray([255] * 64)
        worker.copy_to(first, guard)
        worker.copy_to(second, guard)
        args = scenes.byte_args((source, first, second), fault, notices[1], release[0])
        config = scenes.capture_config(path)
        resources.callback(os.write, release[1], b"xx")
        run = worker.submit(handle, args, config)
        if dma_gate is not None:
            _cancel_in_flight(run, notices[0], release[1], dma_gate, memory, source)
        else:
            _verify_witness(run, notices[0], release[1], fault, memory, source)
        if not fault:
            _check_trace(path)
        result = bytearray(64)
        expected = guard if fault else bytearray(reversed(data))
        for dst, reference in ((first, data), (second, expected)):
            worker.copy_from(result, dst)
            assert result == reference


def test_managed_join(tmp_path, st_platform, st_device_ids):
    _run(_program(st_platform), st_platform, st_device_ids[0], tmp_path / "join")


def test_managed_dma_abort(tmp_path, st_platform, st_device_ids, capfd):
    program = _program(st_platform)
    _run(program, st_platform, st_device_ids[0], tmp_path / "fault", fault=PRODUCER_FAULT)
    assert "injected producer fault" in capfd.readouterr().err
    # A post-launch kernel fault poisons the lane. Reopen the same Device.
    _run(program, st_platform, st_device_ids[0], tmp_path / "retry")


@pytest.mark.skipif(sys.platform != "linux", reason="The DMA copy gate uses Linux LD_PRELOAD")
def test_cancel_in_flight(tmp_path, st_platform, st_device_ids, pytestconfig):
    result = scenes.run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0])
    assert "injected producer fault" in result.stderr


if __name__ == "__main__":
    platform, device, root = scenes.dma_scene_args()
    program = _program(platform)
    _run(program, platform, device, root / "pending", fault=CANCEL_IN_FLIGHT)
    _run(program, platform, device, root / "retry")
