# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-local groups with independent IDs and selected physical PEs."""

import json
import os
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


def run_case(output, st_platform, mode=0, reverse=False, repeats=1, diagnostics=True):
    devices = list(range(4 if mode == 4 else 2))
    if reverse:
        devices.reverse()
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = worker.register(
        build_callable(
            st_platform,
            Path(__file__).parent / "kernels",
            "orchestration.cpp",
            [D.INOUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
            [("exchange.cpp", [D.INOUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR])],
        )
    )
    try:
        worker.init()
        args = []
        outputs = []
        for index, rank in enumerate(devices):
            memory = worker.device_memory(worker_id=index)
            gm = memory.get_base_addr(memory="global") + 4096 + rank * 32768
            local = memory.get_base_addr(coreid=2)
            a = TaskArgs()
            a.add_tensor(gm.tensor(shapes=(8 if mode == 13 else 4,), dtype=DataType.UINT32), TensorArgType.INOUT)
            a.add_tensor(
                local.tensor(shapes=(12 if mode == 13 else 6,), dtype=DataType.UINT32), TensorArgType.OUTPUT_EXISTING
            )
            a.add_scalar(mode)
            a.add_scalar(rank)
            a.add_scalar(0)
            args.append(a)
            outputs.append(local)
        config = CallConfig()
        if diagnostics:
            config.enable_chip_swimlane = 2
            config.output_prefix = str(output)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, args, config, workers=list(range(len(devices))))

        for invocation in range(repeats):
            if diagnostics:
                config.output_prefix = str(output / str(invocation))
            (worker.submit(entry, args[0], config) if len(devices) == 1 else worker.submit(launch)).wait(timeout=90)
        for local in outputs:
            result = worker.create_buffer(48 if mode == 13 else 24)
            worker.copy_from(result, local)
            actual = array("I", bytes(result.shm.buf)).tolist()
            worker.release_buffer(result)
            members = 4 if mode == 13 else 2
            expected = [100 * g * members + sum(range(members)) for g in (1, 2, 3)]
            assert actual == expected * members
    finally:
        worker.close()


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("mode", [0, 1, 4, 13], ids=["two-reticles", "eight-ids", "four-reticles", "all-pes-one-id"])
def test_group_exchange(tmp_path, mode, st_platform):
    run_case(tmp_path, st_platform, mode)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        assert not list(tmp_path.rglob("wse_barriers.*.jsonl"))
        return
    trace = generate_group_trace(tmp_path)
    assert trace["metadata"]["status"] == "complete"
    assert trace["metadata"]["barrier_rounds"] == ((27 if mode == 1 else 6) * (4 if mode == 4 else 2))
    assert trace["metadata"]["kernel_intervals"] == (8 if mode in (4, 13) else 4)
    (tmp_path / "groups.perfetto.json").write_text(json.dumps(trace))


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(2, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(3, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(5, marks=pytest.mark.manual(["wsesim"])),
        6,
        pytest.param(9, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(10, marks=pytest.mark.manual(["wsesim"])),
    ],
    ids=["duplicate", "cross-device", "ninth-id", "member-failure", "wrong-pe", "unknown-device"],
)
def test_group_rejects_invalid(tmp_path, mode, capfd, st_platform):
    with pytest.raises((RuntimeError, ValueError)):
        run_case(tmp_path, st_platform, mode)
    captured = capfd.readouterr()
    expected = {
        2: "duplicate",
        3: "ordered WSE group membership",
        5: "ID in [0,8)",
        6: "injected group member failure",
        9: "concurrently resident",
        10: "outside this Worker system",
    }
    details = captured.out + captured.err + "".join(p.read_text() for p in tmp_path.rglob("wse_group_error.txt"))
    assert expected[mode] in details


def test_group_reordered_devices_and_reuse(tmp_path, st_platform):
    run_case(tmp_path, st_platform, reverse=True, repeats=3)


@pytest.mark.manual(["wsesim"])
def test_block_group_selected_pes(tmp_path, st_platform):
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    handle = worker.register(
        build_callable(
            st_platform, Path(__file__).parent / "kernels", "block_orch.cpp", [D.INOUT], [("block.cpp", [D.INOUT])]
        )
    )
    try:
        worker.init()
        address = worker.device_memory().get_base_addr(coreid=2)
        args = TaskArgs()
        args.add_tensor(address.tensor(shapes=(4,), dtype=DataType.UINT32), TensorArgType.INOUT)
        config = CallConfig()
        config.output_prefix = str(tmp_path)
        worker.submit(handle, args, config).wait(timeout=60)
        result = worker.create_buffer(16)
        worker.copy_from(result, address)
        values = array("I", bytes(result.shm.buf)).tolist()
        worker.release_buffer(result)
        assert values[:2] == [83, 82] and values[2:] == [165, 165]
    finally:
        worker.close()


def run_lanes(tmp_path, devices, st_platform, chip_level=2):
    worker = (
        Worker(
            WorkerSpec(2, device_id=devices[0]),
            platform=st_platform,
            runtime="host_build_graph",
        )
        if len(devices) == 1
        else Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
            platform=st_platform,
            runtime="host_build_graph",
        )
    )
    entry = worker.register(
        build_callable(
            st_platform,
            Path(__file__).parent / "kernels",
            "lanes_orch.cpp",
            [D.INOUT, D.OUT, D.OUT, D.SCALAR],
            [("lanes.cpp", [D.INOUT, D.OUT, D.SCALAR, D.SCALAR])],
        )
    )
    try:
        worker.init()
        args = []
        outputs = []
        for index in range(len(devices)):
            memory = worker.device_memory() if len(devices) == 1 else worker.device_memory(worker_id=index)
            a = TaskArgs()
            shared = memory.get_base_addr(memory="global") + 8192 + devices[index] * 32768
            a.add_tensor(shared.tensor(shapes=(8 * len(devices),), dtype=DataType.UINT32), TensorArgType.INOUT)
            for core in (2, 6):
                local = memory.get_base_addr(coreid=core)
                a.add_tensor(local.tensor(shapes=(4,), dtype=DataType.UINT32), TensorArgType.OUTPUT_EXISTING)
                outputs.append(local)
            a.add_scalar(len(devices))
            args.append(a)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(tmp_path)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, args, config, workers=list(range(len(devices))))

        (worker.submit(entry, args[0], config) if len(devices) == 1 else worker.submit(launch)).wait(timeout=90)
        for local in outputs:
            result = worker.create_buffer(16)
            worker.copy_from(result, local)
            actual = array("I", bytes(result.shm.buf)).tolist()
            worker.release_buffer(result)
            n = 2
            assert actual == [1000 * n + 10 * sum(range(n)) + n * pe for pe in range(4)]
    finally:
        worker.close()


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("devices", [[0], [1, 0], [0, 1, 2, 3]], ids=["one-reticle", "two-reticles", "four-reticles"])
def test_block_and_independent_lanes(tmp_path, devices, st_platform):
    run_lanes(tmp_path, devices, st_platform)


@pytest.mark.manual(["wsesim"])
def test_group_exchange_without_diagnostics(tmp_path, st_platform, monkeypatch):
    import simpler.worker as worker_module  # noqa: PLC0415

    directories = []
    create_directory = worker_module.tempfile.TemporaryDirectory

    def track_directory(*args, **kwargs):
        directory = create_directory(*args, **kwargs)
        if kwargs.get("prefix") == "simpler-device-group-":
            directories.append(Path(directory.name))
        return directory

    monkeypatch.setattr(worker_module.tempfile, "TemporaryDirectory", track_directory)
    run_case(tmp_path, st_platform, repeats=2, diagnostics=False)
    assert len(directories) == 1 and not directories[0].exists()
    assert not list(tmp_path.rglob("dispatch_identity.json"))
    assert not list(tmp_path.rglob("wse_barriers.*.jsonl"))
