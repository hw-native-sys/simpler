#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private L4→L3→L2 two-hop delegated-region scene test."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType
from simpler.worker_chip_orch_comm import NotifyOp

from ._helpers import (
    _DATA_READY_COUNTER,
    _HEADER,
    _HEADER_BYTES,
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    _write_header,
    build_chip_callable,
    create_live_region,
    install_lifecycle_recorder,
    l3_forward,
    make_l4_submit,
    run_two_lifecycles,
)


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.direct_mpi
def test_mpi_l4_two_hop_two_lifecycles(mpi_two_hop):
    worker, submit, recorder = mpi_two_hop
    run_two_lifecycles(
        worker,
        provider_path="L4/L3[0]/L2[0]",
        submit_chip=submit,
        recorder=recorder,
        provider_forked=False,
    )


@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.direct_mpi
def test_mpi_l4_two_hop_provider_drain(mpi_two_hop, st_platform):
    worker, submit, recorder = mpi_two_hop

    def fail_provider(orch, _args, cfg):
        region = create_live_region(orch, "L4/L3[0]/L2[0]")
        header = orch.alloc([_HEADER_BYTES], DataType.UINT8)
        _write_header(header, seq=1, opcode=3)
        region.payload_write(0, header, nbytes=_HEADER.size)
        region.counter(_DATA_READY_COUNTER).notify(1, NotifyOp.Set)
        submit(orch, region, cfg)

    probe = worker.register(lambda *_: pytest.fail("L4 admitted work after its L2 provider drained"), kind="orch")
    expected = "failed with code -9" if st_platform == "a5sim" else "channel unknown opcode"
    with pytest.raises(RuntimeError, match=expected):
        worker.run(worker.register(fail_provider, kind="orch"))
    assert recorder.events()[-1][0] == _LifecycleEventKind.RELEASE_RESULT
    assert not worker._region_instance_registry._instances
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker.run(probe)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
def test_l4_two_hop_two_lifecycles(st_platform, st_device_ids):
    with _two_hop(st_platform, st_device_ids[0], "mailbox") as (worker, submit, recorder):
        run_two_lifecycles(worker, provider_path="L4/L3[0]/L2[0]", submit_chip=submit, recorder=recorder)


@pytest.fixture
def mpi_two_hop(st_platform, st_device_ids, monkeypatch, require_mpi):
    require_mpi(native=True, default_mpich=True)
    package_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([package_root, os.environ.get("PYTHONPATH", "")]))
    with _two_hop(st_platform, st_device_ids[0], "mpi") as fixture:
        yield fixture


@contextmanager
def _two_hop(platform, device, transport):
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(2, device_id=int(device))])
    with Worker(WorkerSpec(4, children=[stage]), platform=platform, runtime=_RUNTIME, transport=transport) as worker:
        ref = worker.child("stage")
        chip = ref.register(build_chip_callable(platform))
        forward = ref.register(l3_forward, kind="orch")
        recorder = install_lifecycle_recorder(worker)
        try:
            worker.init()
            yield worker, make_l4_submit(forward, chip), recorder
        finally:
            if recorder.restore is not None:
                recorder.restore()
