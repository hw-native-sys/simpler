# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 Fabric and co-located native domains on the Direct MPI control path."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import AddressSpace, DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level

_TMR = "tensormap_and_ringbuffer"
_HBG = "host_build_graph"
pytestmark = [
    pytest.mark.platforms(["a5"]),
    pytest.mark.device_count(2),
    pytest.mark.direct_mpi,
    pytest.mark.manual(["a5"]),
]


def _worker(platform, devices, runtime):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices[:2]]),
        platform=platform,
        runtime=runtime,
        transport="mpi",
    )


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime(_TMR)
@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("device", marks=pytest.mark.requires_capability("a5_fabric")),
        pytest.param("sdma", marks=pytest.mark.sdma),
        "urma",
    ],
)
def test_mpi_device_domain(st_platform, st_device_ids, require_mpi, engine):
    from examples.a5.tensormap_and_ringbuffer.sdma_async_completion_demo import (  # noqa: PLC0415
        test_sdma_async_completion_demo as sdma,
    )
    from examples.a5.tensormap_and_ringbuffer.urma_deferred_completion_demo import (  # noqa: PLC0415
        test_urma_deferred_completion_demo as urma,
    )
    from tests.st.worker.comm_domain.async_notify import test_async_notify as notify  # noqa: PLC0415

    require_mpi(native=True, default_mpich=True)
    scene = {
        "device": notify.TestAsyncNotifyDemo,
        "sdma": sdma.TestSdmaAsyncCompletionDemo,
        "urma": urma.TestUrmaDeferredCompletionDemo,
    }[engine]()
    _run_device_scene(scene, st_platform, st_device_ids)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime(_HBG)
@pytest.mark.parametrize("engine", [pytest.param("sdma", marks=pytest.mark.sdma), "urma_get", "urma_put"])
def test_mpi_hbg_device_domain(st_platform, st_device_ids, require_mpi, engine):
    from tests.st.a5.host_build_graph.sdma_defer_wait import test_sdma_defer_wait as sdma  # noqa: PLC0415
    from tests.st.a5.host_build_graph.urma_device import test_urma_device as urma  # noqa: PLC0415

    require_mpi(native=True, default_mpich=True)
    scene = {
        "sdma": sdma.TestSdmaDeferWaitTwoRanks,
        "urma_get": urma.TestHbgUrmaGet,
        "urma_put": urma.TestHbgUrmaPut,
    }[engine]()
    _run_device_scene(scene, st_platform, st_device_ids)


def _run_device_scene(scene, st_platform, st_device_ids):
    with _worker(st_platform, st_device_ids, scene._st_runtime) as worker:
        handles = {
            name: chip if name.endswith("_sig") else worker.register(chip)
            for name, chip in scene._compile_l3_callables(st_platform).items()
        }
        worker.init()
        assert worker._mpi_direct_worker_ids == [0, 1]
        scene._run_and_validate_l3(worker, handles, {}, scene.CASES[0])
        assert not worker.live_domains


@scene_level(SceneTestLevel.NODE)
@pytest.mark.parametrize(
    "runtime",
    [pytest.param(_TMR, marks=pytest.mark.runtime(_TMR)), pytest.param(_HBG, marks=pytest.mark.runtime(_HBG))],
)
@pytest.mark.parametrize("borrow", [False, True], ids=["allocated", "borrowed"])
def test_native_mpi_host_mte(st_platform, st_device_ids, require_mpi, runtime, borrow):
    from examples.a5.host_mte_domain import run as mte  # noqa: PLC0415
    from examples.a5.host_mte_domain.test_host_mte_domain import TestHostMteHbg, TestHostMteTmr  # noqa: PLC0415

    require_mpi(native=True, default_mpich=True)
    inputs = mte.generate_inputs()
    members = mte.DOMAIN_MEMBERS["reverse"]
    scene = TestHostMteHbg if runtime == _HBG else TestHostMteTmr
    with _worker(st_platform, st_device_ids, runtime) as worker:
        entry = scene.CALLABLE["callables"][0]
        chip = worker.register(scene._compile_l3_chip_callable(st_platform, entry))
        worker.init()
        assert worker._mpi_direct_worker_ids == [0, 1]
        outputs = [[worker.create_buffer(mte.NBYTES) for _ in range(2)] for _ in members]
        domains = []
        windows = None
        if borrow:
            windows = {i: worker.create_buffer(mte.PREFIX_BYTES + mte.NBYTES) for i in members}
            for member, window in windows.items():
                with window.host_view() as data:
                    data[mte.PREFIX_BYTES :] = inputs[mte._input_key("reverse", member, 1)].tobytes()

        def read_peer(orch, _args, config):
            domain = orch.get_or_allocate_domain(
                name="host_mte",
                members=members,
                window_size=mte.PREFIX_BYTES + mte.NBYTES,
                buffers=mte._specs(),
                memory_source=AddressSpace.HOST,
                window_buffers=windows,
                retain_after_run=True,
            )
            domains.append(domain)
            if not borrow or len(domains) > 1:
                mte._write_host(domain, "reverse", len(domains), inputs)
            tasks = []
            for rank, pair in enumerate(outputs):
                args = TaskArgs()
                buf = domain.member(rank).buffers["payload"]
                args.add_tensor(buf.tensor((mte.COUNT,), DataType.FLOAT32), TensorArgType.INPUT)
                for result in pair:
                    args.add_tensor(result.tensor((mte.COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_domain_context(domain, rank)
                args.add_scalar(0)
                tasks.append(args)
            orch.submit_next_level_group(chip, tasks, config, workers=list(members))

        read_entry = worker.register(read_peer, kind="orch")
        for generation in (1, 2):
            worker.run(read_entry)
            assert domains[-1] is domains[0]
            for rank, pair in enumerate(outputs):
                expected = inputs[mte._input_key("reverse", members[1 - rank], generation)]
                for increment, result in enumerate(pair):
                    with result.host_view() as data:
                        np.testing.assert_array_equal(np.frombuffer(data, dtype=np.float32), expected + increment)
        mapping = domains[0].member(0).buffers["payload"].shm
        domains[0].release()
        assert domains[0].freed and mapping.buf is None
        if windows:
            for member, window in windows.items():
                with window.host_view() as data:
                    assert data[mte.PREFIX_BYTES :] == inputs[mte._input_key("reverse", member, 2)].tobytes()
                worker.release_buffer(window)
        for pair in outputs:
            for result in pair:
                worker.release_buffer(result)
