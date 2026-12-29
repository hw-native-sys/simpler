# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check managed Block retirement, PE failure and a second run on the same Device."""

import json
import os
import selectors
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph import scene_helpers as scenes

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

# WseEventKind values in wse_events.jsonl.
TASK_DONE, THREAD_BEGIN, THREAD_END, ROW_RETIRED, COMM_SUBMITTED, COMM_ARRIVED = 6, 16, 17, 28, 29, 30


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

    assert seq(0, 0, COMM_SUBMITTED) < seq(2, 0, THREAD_BEGIN)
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


def _verify_witness(run, notices, release, dma_gate, memory, source):
    expected = {b"E", b"P"} if dma_gate is not None else {b"E"}
    assert {_receive(notices) for _ in expected} == expected
    with pytest.raises(TimeoutError):
        run.wait(timeout=0)
    os.write(release, b"x")
    if dma_gate is None:
        run.wait(timeout=60)
        return

    assert _receive(notices) == b"F"
    # Cancellation has reached PE 2. The first DMA is still pending.
    with pytest.raises(TimeoutError):
        run.wait(timeout=0)
    with pytest.raises(RuntimeError, match="in-flight"):
        memory.free_local([source])
    os.write(dma_gate, b"x")
    with pytest.raises(RuntimeError):
        run.wait(timeout=60)


def _run(program, platform, device, path, *, fail=False):
    path.mkdir()
    with ExitStack() as resources:
        notices = os.pipe()
        release = os.pipe()
        for fd in (*notices, *release):
            resources.callback(os.close, fd)
        worker, dma_gate = resources.enter_context(scenes.dma_worker(platform, device, gated=fail))
        handle = worker.register(program)
        memory = worker.device_memory()
        source, first, second = memory.alloc_local([6, 36, 72], shape=(64,), dtype=DataType.UINT8)
        resources.callback(memory.free_local, (source, first, second))
        data = bytearray(range(64))
        worker.copy_to(source, data)
        guard = bytearray([255] * 64)
        worker.copy_to(second, guard)
        args = TaskArgs()
        args.add_tensor(source.tensor((64,), DataType.UINT8), TensorArgType.INPUT)
        for dst in (first, second):
            args.add_tensor(dst.tensor((64,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        for scalar in (int(fail), notices[1], release[0]):
            args.add_scalar(scalar)
        config = scenes.capture_config(path)
        resources.callback(os.write, release[1], b"x")
        run = worker.submit(handle, args, config)
        _verify_witness(run, notices[0], release[1], dma_gate, memory, source)
        if not fail:
            _check_trace(path)
        result = bytearray(64)
        expected = guard if fail else bytearray(reversed(data))
        for dst, reference in ((first, data), (second, expected)):
            worker.copy_from(result, dst)
            assert result == reference


def test_managed_join(tmp_path, st_platform, st_device_ids):
    _run(_program(st_platform), st_platform, st_device_ids[0], tmp_path / "join")


@pytest.mark.skipif(sys.platform != "linux", reason="The DMA copy gate uses Linux LD_PRELOAD")
def test_managed_dma_abort(tmp_path, st_platform, st_device_ids, pytestconfig):
    result = scenes.run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0])
    assert "injected producer fault" in result.stderr


if __name__ == "__main__":
    platform, device, root = scenes.dma_scene_args()
    program = _program(platform)
    _run(program, platform, device, root / "fault", fail=True)
    # A post-launch kernel fault poisons the lane. Reopen the same Device.
    _run(program, platform, device, root / "retry")
