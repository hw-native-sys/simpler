# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Domain Tensor and context flow on same-host and cross-host MPI worker trees."""

import pytest

from examples.workers.l4.mpi_tree import run_tree
from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.test_domain_tensor_remote import CONTROLLER

pytestmark = [
    pytest.mark.platforms(["a2a3"]),
    pytest.mark.runtime("tensormap_and_ringbuffer"),
    pytest.mark.device_count(2),
    pytest.mark.network1_remote_device_count(2),
]


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.parametrize("cross_host", [False, True])
def test_domain_tensor_network1(cross_host, st_network1_mpi, st_network1_logs):
    config = dict(st_network1_mpi)
    if not cross_host:
        del config["remote_devices"], config["remote_host"]
    assert run_tree(CONTROLLER, parameters={"cached": True}, **config) == 0
