# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit retained-domain lookup across runs through the existing vector-add callable."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable, Worker

from examples.workers.l3.multi_chip_dispatch.main import N_COLS, N_ROWS, build_chip_callable
from simpler_setup.scene_test import scene_level

_RUNTIME = "tensormap_and_ringbuffer"
_NUMEL = N_ROWS * N_COLS
_NBYTES = _NUMEL * 4


@pytest.mark.platforms(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.parametrize("cached", [pytest.param(False, marks=pytest.mark.manual(["a2a3", "a5"])), True])
@scene_level(3)
def test_retained_domain_reaches_chip_in_second_run(st_platform, st_device_ids, cached):
    worker = Worker.current()
    chip = worker.register(build_chip_callable(st_platform))
    request = dict(
        name="tp",
        members=[0],
        window_size=_NBYTES,
        buffers=[CommBufferSpec("payload", "float32", _NUMEL, _NBYTES)],
        retain_after_run=True,
    )
    saved, cached_args = [], []
    try:
        output = worker.create_buffer(_NBYTES)

        def first(orch, _args, _cfg):
            domain = orch.get_or_allocate_domain(**request)
            orch.copy_to_domain(domain, 0, struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL)), buffer="payload")
            saved.append(domain)
            args = TaskArgs()
            payload = domain.member(0).buffers["payload"]
            for _ in range(2):
                args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            cached_args.append(args)

        worker.run(first)
        domain = saved[0]

        def second(orch, _args, cfg):
            domain = saved[0] if cached else orch.get_domain("tp")
            assert domain is saved[0]
            payload = domain.local_context(0).buffers["payload"]
            args = TaskArgs()
            args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args = cached_args[0] if cached else args
            orch.submit_next_level(chip, args, cfg, worker=0)
            if not cached:
                resources = worker._building_run_resources
                assert resources is not None and resources.live_domains.get("tp") is domain
                assert resources.requires_ordered_cleanup
                domain.release()
                assert domain.released and not domain.freed

        run = worker.submit(second)
        if cached:
            assert run._resources.live_domains.get("tp") is domain and run._resources.requires_ordered_cleanup
            domain.release()
            assert domain.released and not domain.freed
        run.wait()
        assert domain.freed
        assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL
    finally:
        worker.close()


def forward(orch, args, cfg):
    chip = get_inner_handle(b"".join(int(args.scalar(i)).to_bytes(8, "little") for i in range(1, 5)).hex())
    payload = orch.get_global_domain(int(args.scalar(0)))[0].buffers["payload"]
    chip_args = TaskArgs()
    chip_args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
    chip_args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(0), TensorArgType.OUTPUT_EXISTING)
    orch.submit_next_level(chip, chip_args, cfg, worker=0)


@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
def test_l4_reuse_keeps_domain_until_child_kernel_completes(st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    common = dict(host="localhost", platform=st_platform, runtime=_RUNTIME, worker_id=0)
    topology = MpiDirectTopology.from_dict(
        dict(
            controller_platform=st_platform,
            executor_ranks=[
                dict(rank=1, level=3, parent_rank=0, **common),
                dict(rank=2, level=2, parent_rank=1, device_ids=[int(st_device_ids[0])], **common),
            ],
        )
    )
    assert run_supervisor(topology, "test_unified_domain:retained_controller") == 0


def retained_controller(context):
    st_platform = context.topology.controller_platform
    worker = context.create_worker(platform=st_platform, runtime=_RUNTIME)
    try:
        chip = worker.register(build_chip_callable(st_platform))
        node = context.topology.children_of(0)[0].worker_id
        forward_handle = worker.register(RemoteCallable("test_unified_domain:forward"), workers=[node])
        request = dict(
            name="tp",
            members=[(node, 0)],
            window_size=_NBYTES,
            buffers=[CommBufferSpec("payload", "float32", _NUMEL, _NBYTES)],
            retain_after_run=True,
        )
        saved = []
        worker.init()
        output = worker.create_buffer(_NBYTES)

        def first(orch, _args, _cfg):
            domain = orch.get_or_allocate_domain(**request)
            orch.copy_to_domain(domain, 0, struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL)), buffer="payload")
            saved.append(domain)

        worker.run(first)
        allocation_count = worker._next_alloc_id
        assert not saved[0].released and not saved[0].freed

        def second(orch, _args, cfg):
            domain = orch.get_or_allocate_domain(**request)
            assert domain is saved[0] and worker._next_alloc_id == allocation_count
            args = TaskArgs()
            args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(domain.domain_id)
            for start in range(0, 32, 8):
                args.add_scalar(int.from_bytes(chip.digest[start : start + 8], "little"))
            orch.submit_next_level(forward_handle, args, cfg, worker=node)
            domain.release()
            assert domain.released and not domain.freed

        worker.run(second)
        assert saved[0].freed and worker.live_domains == {}
        assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL
    finally:
        worker.close()
