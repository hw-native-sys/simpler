# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check A5 HBG computation and per-rank cleanup on actual MPI executors."""

import json
from argparse import Namespace

import pytest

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
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in output.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    chips = len(devices) + len(remote_devices or ())
    expected = ["L4", "L3", "L3"] + ["SUB"] * chips if nested else ["L3"]
    expected.extend(["L2"] * chips)
    assert sorted(r["role"] for r in reports) == sorted(expected), output
    assert sorted(r["rank"] for r in reports) == list(range(len(expected))), output
    assert all(r["cleanup"] == "succeeded" for r in reports), output
    with capfd.disabled():
        print(output)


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
