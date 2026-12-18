# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the domain Tensor and context flow on local Fabric and across two MPI hosts."""

import pytest
from simpler import Worker, WorkerSpec

from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.test_domain_tensor_remote import domain_node, exercise_domain_tensors


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.network1_remote_device_count(2)
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_domain_tensor_network1(
    transport,
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    network1_mpi,
    require_mpi,
):
    host, python = network1_mpi
    nodes = [domain_node(25, st_device_ids)]
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
        nodes.append(domain_node(7, st_network1_remote_device_ids, st_network1_peer.host))
    worker = Worker(
        WorkerSpec(4, host=host, children=nodes),
        platform=st_platform,
        transport=transport,
        comm_profile="a3-fabric-v1",
        mpi_python_executable=python if transport == "mpi" else None,
        startup_timeout_s=st_network1_peer.session_timeout_s,
        session_timeout_s=st_network1_peer.session_timeout_s,
    )
    exercise_domain_tensors(worker, st_platform)
