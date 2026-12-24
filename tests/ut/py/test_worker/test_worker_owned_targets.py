# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Logical targeting and transport boundaries of Worker-owned L3-L2 exports."""

from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_provider_control import parse_request
from simpler.comm_region import RegionInstanceState

from test_worker.test_committed_memory_sim import _sim_binaries


def _mailbox_worker(first, second):
    _sim_binaries("a2a3sim")
    spec = WorkerSpec(
        3,
        children=[
            WorkerSpec(2, name="first", worker_id=first, device_id=3),
            WorkerSpec(2, name="second", worker_id=second, device_id=1),
        ],
    )
    return Worker(spec, transport="mailbox", platform="a2a3sim", runtime="tensormap_and_ringbuffer")


def _create(worker, worker_id, *, queue):
    if queue:
        return worker._create_owned_worker_chip_queue(
            worker_id=worker_id, depth=4, input_arena_bytes=128, output_arena_bytes=128
        )
    return worker._create_owned_worker_chip_region(worker_id=worker_id, payload_bytes=64, counter_bytes=128)


@pytest.mark.parametrize("ids", [(25, 7), (25, 1), (1, 0)])
@pytest.mark.parametrize("queue", [False, True], ids=["region", "queue"])
def test_worker_export_resolves_logical_id_once(ids, queue, monkeypatch):
    with _mailbox_worker(*ids) as worker:
        worker.init()
        dispatch = worker._dispatch_delegated_allocate
        paths = []

        def observe(staged):
            paths.append(parse_request(staged).provider_path)
            return dispatch(staged)

        monkeypatch.setattr(worker, "_dispatch_delegated_allocate", observe)
        # Native slots follow ascending logical ID, even for reverse declarations.
        # ID 1 in (25, 1) would silently hit the other chip if treated as a slot.
        for slot, logical_id in enumerate(reversed(ids)):
            resource = _create(worker, logical_id, queue=queue)
            region = resource.region if queue else resource
            assert region._instance.worker_id == slot
            assert region._instance.provider_device_id == (1, 3)[slot]
            if queue:
                worker._release_owned_worker_chip_queue(resource)
            else:
                worker._release_owned_worker_chip_region(resource)
        assert paths == [b"L3/L2[0]", b"L3/L2[1]"]


@pytest.mark.parametrize("queue", [False, True], ids=["region", "queue"])
def test_worker_export_rejects_unknown_and_boolean_targets_before_allocation(queue, monkeypatch):
    with _mailbox_worker(25, 7) as worker:
        worker.init()
        allocate = Mock(wraps=worker._dispatch_delegated_allocate)
        monkeypatch.setattr(worker, "_dispatch_delegated_allocate", allocate)
        with pytest.raises(ValueError, match="unknown NEXT_LEVEL"):
            _create(worker, 0, queue=queue)
        for invalid in (True, False):
            with pytest.raises(TypeError):
                _create(worker, invalid, queue=queue)
        allocate.assert_not_called()


@pytest.mark.direct_mpi
@pytest.mark.parametrize("queue", [False, True], ids=["region", "queue"])
def test_mpi_only_accepts_run_owned_exports(queue, require_mpi, monkeypatch):
    require_mpi(native=True, default_mpich=True)
    _sim_binaries("a2a3sim")
    with Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), platform="a2a3sim", transport="mpi") as worker:
        worker.init()
        assert worker._is_remote_chip(0)
        allocate = Mock(wraps=worker._dispatch_delegated_allocate)
        release = Mock(wraps=worker._dispatch_delegated_release)
        monkeypatch.setattr(worker, "_dispatch_delegated_allocate", allocate)
        monkeypatch.setattr(worker, "_dispatch_delegated_release", release)
        with pytest.raises(RuntimeError, match="local mailbox"):
            _create(worker, 0, queue=queue)
        allocate.assert_not_called()
        release.assert_not_called()
        instances = []

        def run(orch, _args, _config):
            if queue:
                region = orch.create_worker_chip_queue(
                    worker_id=0, depth=4, input_arena_bytes=128, output_arena_bytes=128
                ).region
            else:
                region = orch.create_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
            instances.append(region._instance)
            assert region._instance.state is RegionInstanceState.LIVE
            assert region._instance._mpi_provider

        worker.run(worker.register(run, kind="orch"))
        allocate.assert_called_once()
        release.assert_called_once()
        assert instances[0].state is RegionInstanceState.CLOSED
