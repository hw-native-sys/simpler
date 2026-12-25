# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check A5 computation and per-rank cleanup on actual MPI executors."""

import ctypes
import json
import struct
from argparse import Namespace
from functools import partial

import pytest
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker
from simpler.worker_spec import WorkerSpec

from examples.workers.l2.framework_kernel.value_arguments import _compile
from examples.workers.l4.direct_mpi_tasks.hbg import run
from simpler_setup import SceneTestLevel, scene_level


def _prepare(platform):
    return _compile("host_build_graph", platform, host_control=True)


def _check_tree(
    capfd, platform, devices, *, nested, local_host="127.0.0.1", remote_host=None, remote_devices=None, python=None
):
    options = Namespace(
        platform=platform,
        devices=devices,
        nested=nested,
        local_host=local_host,
        remote_host=remote_host,
        remote_devices=remote_devices,
        rounds=3,
    )
    chip = _prepare(platform)
    run(options, chip, mpi_python=python)
    output = capfd.readouterr().out
    if nested:
        identities = set()
        groups = (devices, remote_devices) if remote_host else (devices[::2], devices[1::2])
        for target, assigned in enumerate(groups):
            prefix = f"L3 target={target} "
            seen = [line.removeprefix(prefix) for line in output.splitlines() if line.startswith(prefix)]
            assert len(seen) == options.rounds * len(assigned) and len(set(seen)) == 1, output
            identities.add(seen[0])
        assert len(identities) == 2, output
    chips = len(devices) + len(remote_devices or ())
    expected = ["L4", "L3", "L3"] + ["SUB"] * chips if nested else ["L3"]
    _check_cleanup(output, expected + ["L2"] * chips)
    with capfd.disabled():
        print(output)


def _check_cleanup(output, expected):
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in output.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert sorted(r["role"] for r in reports) == sorted(expected), output
    assert sorted(r["rank"] for r in reports) == list(range(len(expected))), output
    assert all(r["cleanup"] == "succeeded" for r in reports), output


def _submit_burst(orch, args, cfg):
    # Even a single-slot endpoint must negotiate the advertised capability.
    assert orch._worker._mpi_direct_session.hub.staging_grant >= 1
    for start in range(0, args.tensor_count(), 2):
        task = TaskArgs()
        task.add_tensor(args.tensor(start), TensorArgType.INPUT)
        task.add_tensor(args.tensor(start + 1), TensorArgType.OUTPUT_EXISTING)
        for scalar in (ctypes.c_float(2), ctypes.c_int8(3), ctypes.c_uint64(1), ctypes.c_double(0)):
            task.add_scalar(scalar)
        orch.submit_next_level(args.handle(0), task, cfg, worker=0)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "nested"])
@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(name, marks=[pytest.mark.runtime(name), pytest.mark.precompile(prepare=partial(_compile, name))])
        for name in ("tensormap_and_ringbuffer", "host_build_graph")
    ],
)
def test_a5_mpi_same_endpoint_burst(st_platform, st_device_ids, require_mpi, capfd, runtime, nested):
    """Queue four independent transforms on one L2, then reuse the buffers with new inputs."""
    require_mpi(native=True, default_mpich=True)
    program = _compile(runtime, st_platform)
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=st_device_ids[0])])
    tree = WorkerSpec(4, children=[stage]) if nested else stage
    with Worker(tree, platform=st_platform, runtime=runtime, transport="mpi") as worker:
        chip = worker.register(program)
        if nested:
            target = worker.register("tests.st.worker.test_a5_direct_mpi:_submit_burst", kind="orch", level=3)

            def forward(orch, args, cfg):
                orch.submit_next_level(target, args, cfg, worker=0)

            entry = worker.register(forward, kind="orch")
        else:
            entry = worker.register(_submit_burst, kind="orch")
        worker.init()
        tile = struct.Struct("<4096f")
        buffers = [worker.create_buffer(tile.size) for _ in range(8)]
        for generation in range(2):
            runs = []
            width = len(buffers) if nested else 2
            for first in range(0, len(buffers), width):
                args = TaskArgs()
                args.add_handle(chip)
                for index in range(first, first + width):
                    buffer = buffers[index]
                    value = generation * 16 + index // 2 if index % 2 == 0 else -77
                    with buffer.host_view() as view:
                        view[:] = tile.pack(*([value] * 4096))
                    tag = TensorArgType.INPUT if index % 2 == 0 else TensorArgType.OUTPUT_EXISTING
                    args.add_tensor(buffer.tensor((64, 64), DataType.FLOAT32), tag)
                runs.append(worker.submit(entry, args=args))
            for handle in runs:
                handle.result()
            for slot, buffer in enumerate(buffers[1::2]):
                with buffer.host_view() as view:
                    assert tile.unpack(view) == (2 * (generation * 16 + slot) + 4,) * 4096
        for buffer in buffers:
            worker.release_buffer(buffer)
    _check_cleanup(capfd.readouterr().out, ["L4", "L3", "L2"] if nested else ["L3", "L2"])


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_prepare)
@pytest.mark.parametrize("nested", [False, True], ids=["resident_l3", "nested_l4"])
def test_a5_hbg_mpi(st_platform, st_device_ids, capfd, require_mpi, nested):
    require_mpi(native=True, default_mpich=True)
    _check_tree(capfd, st_platform, st_device_ids, nested=nested)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a5"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_prepare)
def test_a5_hbg_mpi_remote(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    capfd,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    local_host, python = network1_mpi
    _check_tree(
        capfd,
        st_platform,
        st_device_ids,
        nested=True,
        local_host=local_host,
        remote_host=st_network1_peer.host,
        remote_devices=st_network1_remote_device_ids,
        python=python,
    )
