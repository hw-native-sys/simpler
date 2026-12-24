# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Network1 ST for examples/workers/l4/global_tload_mixed_l3."""

import pytest

from simpler_setup import SceneTestLevel, scene_level

from .main import _build_tload_callable, run


def _device_spec(device_ids) -> str:
    return ",".join(str(device_id) for device_id in device_ids)


def _prepare_hbg(platform):
    _build_tload_callable(platform, "host_build_graph")


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.direct_mpi
@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[
                pytest.mark.platforms(["a2a3", "a5"]),
                pytest.mark.runtime("tensormap_and_ringbuffer"),
                pytest.mark.device_count(2),
                pytest.mark.network1_remote_device_count(2),
                pytest.mark.precompile(prepare=_build_tload_callable),
            ],
        ),
        pytest.param(
            "host_build_graph",
            marks=[
                pytest.mark.platforms(["a5"]),
                pytest.mark.runtime("host_build_graph"),
                pytest.mark.device_count(1),
                pytest.mark.network1_remote_device_count(1),
                pytest.mark.precompile(prepare=_prepare_hbg),
            ],
        ),
    ],
)
def test_global_tload_mixed_l3(
    runtime,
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
    rc = run(
        cache_only=True,
        runtime=runtime,
        local_host=host,
        remote_host=st_network1_peer.host,
        python_executable=python,
        local_devices=_device_spec(st_device_ids),
        remote_devices=_device_spec(st_network1_remote_device_ids),
        platform=st_platform,
        session_timeout=st_network1_peer.session_timeout_s,
        startup_timeout=st_network1_peer.session_timeout_s,
    )
    assert rc == 0
