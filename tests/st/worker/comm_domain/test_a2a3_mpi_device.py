# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Same-host Direct MPI Device windows, including A2 without Fabric V2."""

import struct
from functools import partial

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from examples.workers.l4.global_tload_mixed_l3.main import COUNT, _build_tload_callable
from simpler_setup import SceneTestLevel, scene_level
from simpler_setup.hardware import verify_l2_transport

_TMR = "tensormap_and_ringbuffer"
_HBG = "host_build_graph"
_VECTOR = struct.Struct(f"<{COUNT}f")
pytestmark = [pytest.mark.platforms(["a2a3"]), pytest.mark.device_count(2), pytest.mark.direct_mpi]


def _exercise_local_peers(platform, devices, runtime):
    program = _build_tload_callable(platform, runtime)
    members = [25, 7]
    tree = WorkerSpec(3, children=[WorkerSpec(2, device_id=d, worker_id=w) for d, w in zip(devices, [7, 25])])
    with Worker(tree, platform=platform, runtime=runtime, transport="mpi") as worker:
        chip = worker.register(program)
        worker.init()
        verify_l2_transport(worker, "mpi", 2)
        outputs = [worker.create_buffer(_VECTOR.size) for _ in members]
        domains = []
        refs = []

        def graph(orch, _args, cfg):
            domain = orch.get_or_allocate_domain(
                name="tp",
                members=members,
                window_size=4096,
                buffers=[CommBufferSpec("input", "float32", COUNT, _VECTOR.size)],
                retain_after_run=True,
            )
            domains.append(domain)
            refs.append(domain.ref)
            for rank, value in enumerate(values):
                data = _VECTOR.pack(*([value] * COUNT))
                orch.copy_to_domain(domain, rank, data, buffer="input")
                assert orch.copy_from_domain(domain, rank, len(data), buffer="input") == data
            for rank, target in enumerate(members):
                assert domain.member(rank).local_worker_id == target
                task = TaskArgs()
                source = domain.member(rank).buffers["input"]
                task.add_tensor(source.tensor((COUNT,), DataType.FLOAT32), TensorArgType.INPUT)
                task.add_tensor(outputs[rank].tensor((COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                task.add_scalar(len(members))
                task.add_domain_context(domain, rank)
                orch.submit_next_level(chip, task, cfg, worker=target)
            if len(domains) > 1:
                domain.release()
                assert domain.released and not domain.freed

        entry = worker.register(graph, kind="orch")
        for values in ((3.0, 11.0), (11.0, 3.0), (5.0, 17.0)):
            for output in outputs:
                with output.host_view() as view:
                    view[:] = bytes(_VECTOR.size)
            worker.run(entry)
            for rank, output in enumerate(outputs):
                with output.host_view() as view:
                    # TLOAD sums the local vector and the peer vector.
                    assert tuple(x - values[rank] for x in _VECTOR.unpack(view)) == (values[1 - rank],) * COUNT
            if len(domains) > 1:
                assert domains[-1].freed and not worker.live_domains
        assert domains[0] is domains[1] and refs[2] != refs[0]
        for output in outputs:
            worker.release_buffer(output)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime(_TMR)
@pytest.mark.precompile(prepare=partial(_build_tload_callable, runtime=_TMR))
def test_mpi_device_peers_tmr(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _exercise_local_peers(st_platform, st_device_ids, _TMR)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime(_HBG)
@pytest.mark.precompile(prepare=partial(_build_tload_callable, runtime=_HBG))
def test_mpi_device_peers_hbg(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _exercise_local_peers(st_platform, st_device_ids, _HBG)
