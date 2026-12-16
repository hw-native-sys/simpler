# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent orchestration counters publish payloads without Group bindings."""

import json
import os
import uuid
from array import array
from functools import lru_cache
from pathlib import Path

import pytest
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


@lru_cache
def build(platform):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "counter_primitives_orchestration.cpp",
        [D.INOUT, D.INOUT, *([D.SCALAR] * 5)],
        [("counter_primitives.cpp", [D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR])],
    )


@pytest.mark.device_count(1)
def test_local_counter(tmp_path, st_platform):
    run_exchange(tmp_path, st_platform, [0])


def run_exchange(output, platform, devices, *, mode=0):
    worker = Worker(level=3, platform=platform, runtime="host_build_graph", device_ids=devices, num_sub_workers=0)
    try:
        worker.init()
        entry = worker.register(build(platform))
        arguments, results = [], []
        for child, physical in enumerate(devices):
            memory = worker.device_memory(worker_id=child)
            gm = memory.get_base_addr(memory="global") + 4096
            local = memory.get_base_addr(coreid=2)
            a = TaskArgs()
            a.add_tensor(gm.tensor(shapes=(2 * len(devices),), dtype=DataType.UINT32), TensorArgType.INOUT)
            a.add_tensor(local.tensor(shapes=(6,), dtype=DataType.UINT32), TensorArgType.INOUT)
            a.add_scalar(len(devices))
            a.add_scalar(physical)
            a.add_scalar(child)
            a.add_scalar(sum(1 << d for d in devices))
            a.add_scalar(mode)
            arguments.append(a)
            results.append(local)
        config = CallConfig()
        config.output_prefix = str(output)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, arguments, config, workers=list(range(len(devices))))

        sentinel = array("I", [0xDEADBEEF] * (2 * len(devices))).tobytes()
        for child in range(len(devices)):
            memory = worker.device_memory(worker_id=child)
            buffer = worker.create_buffer(len(sentinel))
            try:
                buffer.shm.buf[:] = sentinel
                worker.copy_to(memory.get_base_addr(memory="global") + 4096, buffer)
            finally:
                worker.release_buffer(buffer)
        for _ in range(2):
            try:
                worker.submit(launch).wait(timeout=90)
            except (RuntimeError, ValueError):
                if mode in (2, 3, 7):
                    for child in range(len(devices)):
                        memory = worker.device_memory(worker_id=child)
                        buffer = worker.create_buffer(len(sentinel))
                        try:
                            worker.copy_from(buffer, memory.get_base_addr(memory="global") + 4096)
                            assert bytes(buffer.shm.buf) == sentinel
                        finally:
                            worker.release_buffer(buffer)
                raise
            directory = worker._device_group_directory  # Native control storage must drain before close.
            assert directory is not None
            assert not list((Path(directory.name) / "counters").glob("*"))
            for address in results:
                host = worker.create_buffer(24)
                try:
                    worker.copy_from(host, address)
                    actual = array("I", bytes(host.shm.buf)).tolist()
                finally:
                    worker.release_buffer(host)
                n = 2 * len(devices)
                if mode == 10:
                    n = len(devices)
                expected = (
                    [r * n for r in (1, 2, 3)] if mode == 8 else [100 * r * n + n * (n - 1) // 2 for r in (1, 2, 3)]
                )
                assert actual == expected * 2
    finally:
        worker.close()


@pytest.mark.parametrize("devices", [[1, 0], [0, 1, 2, 3], [3, 1], [7, 4]])
def test_cross_device_counter(tmp_path, st_platform, devices):
    run_exchange(tmp_path, st_platform, devices)


def test_counters_do_not_consume_group_ids(tmp_path, st_platform):
    run_exchange(tmp_path, st_platform, [0, 1, 2, 3], mode=1)


@pytest.mark.parametrize(
    "mode",
    [2, 3, 4, 5, 6, 7],
    ids=[
        "conflicting-initial",
        "unknown-device",
        "wait-timeout",
        "overflow",
        "producer-failure",
        "missing-declaration",
    ],
)
def test_counter_failure(tmp_path, st_platform, mode, capfd, monkeypatch):
    if mode in (2, 3, 7):
        enable_native_sync_trace(monkeypatch)
    with pytest.raises((RuntimeError, ValueError)):
        run_exchange(tmp_path, st_platform, [0, 1], mode=mode)
    capture = capfd.readouterr()
    expected = {
        2: "conflicting WSE counter declaration",
        3: "outside this Worker",
        7: "declaration missing",
        4: "WSE counter timeout",
        5: "WSE counter overflow",
        6: "injected counter producer failure",
    }
    assert expected[mode] in capture.out + capture.err + "".join(
        p.read_text() for p in tmp_path.rglob("wse_counter_error.txt")
    )
    if mode in (2, 3, 7):
        paths = list(tmp_path.rglob("wse_barriers.*.jsonl"))
        assert paths
        rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
        assert not any(r.get("kind") == "kernel" and r.get("phase") == "begin" for r in rows)


def test_counter_across_gm_domains(tmp_path, st_platform):
    # Synchronization is Worker-scoped; data address visibility is unchanged.
    run_exchange(tmp_path, st_platform, [3, 4], mode=8)


def test_counter_across_kernel_nodes(tmp_path, st_platform):
    run_exchange(tmp_path, st_platform, [0, 1, 2, 3], mode=9)


def enable_native_sync_trace(monkeypatch):
    """Observe native synchronization without a memory instrumentation client."""
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")


@pytest.mark.device_count(4)
@pytest.mark.parametrize("mode", [0, 8, 10], ids=["four-devices", "different-gm-domains", "producer-consumer"])
def test_counter_sync_trace(tmp_path, st_platform, monkeypatch, mode):
    enable_native_sync_trace(monkeypatch)
    devices = [3, 4] if mode == 8 else [0, 1, 2, 3]
    run_exchange(tmp_path, st_platform, devices, mode=mode)
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete", trace["metadata"]
    events = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.counter"]
    waits, arrivals = {0: (96, 96), 8: (72, 48), 10: (48, 48)}[mode]
    assert len([e for e in events if e["ph"] == "X"]) == waits
    assert len([e for e in events if e["ph"] == "i"]) == arrivals
    assert {e["args"]["device_id"] for e in events} == set(devices)
    assert all(e["args"]["observed"] >= e["args"]["threshold"] for e in events if e["ph"] == "X")
    if mode == 10:
        assert {e["args"]["task_id"] for e in events} == {0, 1}
    (tmp_path / "counters.perfetto.json").write_text(json.dumps(trace))


def test_independent_producer_consumer_tasks(tmp_path, st_platform):
    run_exchange(tmp_path, st_platform, [0, 1, 2, 3], mode=10)
