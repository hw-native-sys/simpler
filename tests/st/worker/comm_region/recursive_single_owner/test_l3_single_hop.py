#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private L3→L2 single-hop delegated-region scene test."""

from __future__ import annotations

import pytest
from simpler import WorkerSpec
from simpler.worker import Worker

from ._helpers import (
    _COUNTER_BYTES,
    _PAYLOAD_BYTES,
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _assert_clean_session,
    _assert_delegated_live_region,
    _chip_task_args,
    _handshake,
    _install_release_probe,
    build_chip_callable,
    close_owned_workers,
    create_live_region,
    install_lifecycle_recorder,
    make_l3_submit,
    run_two_lifecycles,
)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
def test_l3_single_hop_two_lifecycles(st_platform, st_device_ids):
    _check_l3_lifecycles(st_platform, st_device_ids, "mailbox")


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.direct_mpi
def test_mpi_l3_single_hop_two_lifecycles(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _check_l3_lifecycles(st_platform, st_device_ids, "mpi" if st_platform.startswith("a5") else None)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.device_count(2)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.direct_mpi
def test_mpi_endpoint_failure_identifies_one_provider(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    chip = build_chip_callable(st_platform)
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids[:2]]),
        transport="mpi",
        platform=st_platform,
        runtime=_RUNTIME,
    ) as worker:
        handle = worker.register(chip)
        worker.init()
        releases = _install_release_probe(worker)
        regions = []

        def submit(orch, _args, config):
            for i in range(2):
                regions.append(
                    orch.create_worker_chip_region(
                        worker_id=i, payload_bytes=_PAYLOAD_BYTES, counter_bytes=_COUNTER_BYTES
                    )
                )
            # Each rank is serving its first allocation. Only the second
            # kernel dereferences a counter past the end of the mapping.
            args = _chip_task_args(regions[1], data_ready_counter=_COUNTER_BYTES)
            orch.submit_next_level(handle, args, config, worker=1)

        probe = worker.register(lambda *_: pytest.fail("entered a draining worker"), kind="orch")
        with pytest.raises(RuntimeError, match="L3-L2 endpoint error") as error:
            worker.run(worker.register(submit, kind="orch"))
        assert regions[0].region_id != regions[1].region_id
        assert f"region={regions[1].region_id} " in str(error.value)
        assert regions[0]._instance.data_plane_error is None
        assert regions[1]._instance.data_plane_error is not None
        assert len(releases) == 2
        assert not worker._region_instance_registry._instances
        with pytest.raises(RuntimeError, match="no further work is admitted"):
            worker.run(probe)


def _check_l3_lifecycles(st_platform, st_device_ids, transport):
    chip_callable = build_chip_callable(st_platform)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        transport=transport or "auto",
        platform=st_platform,
        runtime=_RUNTIME,
    )
    recorder = None
    primary = None
    try:
        recorder = install_lifecycle_recorder(worker)
        chip_handle = worker.register(chip_callable)
        worker.init()
        if transport != "mailbox":
            assert worker._mpi_direct_worker_ids == [0]
        run_two_lifecycles(
            worker,
            provider_path="L3/L2[0]",
            submit_chip=make_l3_submit(chip_handle),
            recorder=recorder,
            provider_forked=transport == "mailbox",
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.direct_mpi
def test_mpi_region_reuses_device_after_host_failure(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    device = int(st_device_ids[0])
    chip = build_chip_callable(st_platform)
    provider = "L3/L2[0]"
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mpi",
    ) as worker:
        worker.register(chip)
        worker.init()
        releases = _install_release_probe(worker)

        def fail_after_region_commit(orch, _args, _config):
            region = create_live_region(orch, provider)
            _assert_delegated_live_region(region, provider.encode("ascii"), 1)
            raise RuntimeError("controlled host failure after Region commit")

        with pytest.raises(RuntimeError, match="controlled host failure after Region commit"):
            worker.run(worker.register(fail_after_region_commit, kind="orch"))
        _assert_clean_session(worker, next_transaction_id=2, releases=releases)

    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mpi",
    ) as worker:
        submit = make_l3_submit(worker.register(chip))
        worker.init()
        releases = _install_release_probe(worker)

        def reuse(orch, _args, config):
            region = create_live_region(orch, provider)
            _assert_delegated_live_region(region, provider.encode("ascii"), 1)
            submit(orch, region, config)
            _handshake(orch, region, 1)

        worker.run(worker.register(reuse, kind="orch"))
        _assert_clean_session(worker, next_transaction_id=2, releases=releases)
