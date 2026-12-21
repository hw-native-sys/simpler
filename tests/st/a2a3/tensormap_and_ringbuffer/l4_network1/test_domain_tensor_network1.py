# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The same domain Tensor and context flow on local and Direct MPI L3s."""

import pytest
from simpler.worker import Worker

from examples.workers.l3.multi_chip_dispatch.main import build_chip_callable
from examples.workers.l4.global_tload_mixed_l3.main import _build_tload_callable
from examples.workers.l4.two_host import make_worker
from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.test_domain_tensor_remote import exercise_domain_tensors

pytestmark = [
    pytest.mark.platforms(["a2a3"]),
    pytest.mark.runtime("tensormap_and_ringbuffer"),
    pytest.mark.device_count(2),
    pytest.mark.network1_remote_device_count(2),
    pytest.mark.precompile(prepare=build_chip_callable),
    pytest.mark.precompile(prepare=_build_tload_callable),
]


@scene_level(SceneTestLevel.NETWORK1)
def test_domain_tensor_local(st_platform, st_device_ids, st_network1_logs):
    with Worker(level=4, num_sub_workers=0) as worker:
        child = Worker(
            level=3,
            platform=st_platform,
            runtime="tensormap_and_ringbuffer",
            device_ids=st_device_ids,
            num_sub_workers=0,
            comm_profile="a3-fabric-v1",
            global_device_ranks=(0, 1),
        )
        chips = tuple(
            child.register(obj) for obj in (build_chip_callable(st_platform), _build_tload_callable(st_platform))
        )
        node = worker.add_worker(child)
        exercise_domain_tensors(worker, [(node, 0), (node, 1)], st_platform, local=(node, chips))


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.direct_mpi
def test_domain_tensor_network1(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    network1_mpi,
    require_mpi,
):
    require_mpi(native=True, default_mpich=True)
    host, python = network1_mpi
    worker, members = make_worker(
        platform=st_platform,
        runtime="tensormap_and_ringbuffer",
        local_host=host,
        remote_host=st_network1_peer.host,
        python_executable=python,
        local_devices=",".join(map(str, st_device_ids)),
        remote_devices=",".join(map(str, st_network1_remote_device_ids)),
        startup_timeout=st_network1_peer.session_timeout_s,
        session_timeout=st_network1_peer.session_timeout_s,
    )
    with worker:
        exercise_domain_tensors(worker, members, st_platform)
