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

import struct

import pytest
from simpler import WorkerSpec
from simpler.comm_domain import CommDomainRef
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from examples.workers.l3.multi_chip_dispatch.main import N_COLS, N_ROWS, build_chip_callable

_RUNTIME = "tensormap_and_ringbuffer"
_NUMEL = N_ROWS * N_COLS
_NBYTES = _NUMEL * 4


def _payload_request(members):
    return dict(
        name="tp",
        members=members,
        window_size=_NBYTES,
        buffers=[CommBufferSpec("payload", "float32", _NUMEL, _NBYTES)],
        retain_after_run=True,
    )


@pytest.mark.platforms(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.parametrize("cached", [pytest.param(False, marks=pytest.mark.manual(["a2a3", "a5"])), True])
def test_retained_domain_reaches_chip_in_second_run(st_platform, st_device_ids, cached):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    chip = worker.register(build_chip_callable(st_platform))
    request = _payload_request([0])
    saved, cached_args = [], []
    try:
        worker.init()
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
                assert not resources.requires_ordered_cleanup
                assert resources.retained_domain_uses[domain.allocation_id] is domain
                assert domain._run_uses[id(resources)] is resources
                domain.release()
                assert domain.released and not domain.freed

        run = worker.submit(second)
        if cached:
            assert run._resources.live_domains.get("tp") is domain
            assert not run._resources.requires_ordered_cleanup
            assert run._resources.retained_domain_uses[domain.allocation_id] is domain
            assert domain._run_uses[id(run._resources)] is run._resources
            domain.release()
            assert domain.released and not domain.freed
        run.wait()
        assert domain.freed
        assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL
    finally:
        worker.close()


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_retained_domain_submits_cached_l2_work_before_activation(st_platform, st_device_ids, require_mpi, transport):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport=transport,
    ) as worker:
        chip = worker.register(build_chip_callable(st_platform))
        worker.init()
        outputs = [worker.create_buffer(_NBYTES) for _ in range(2)]
        worker.run(lambda orch, *_: orch.allocate_domain(**_payload_request([0])))
        domain = worker.live_domains["tp"]
        with domain.request():
            data = struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL))
            worker.run(lambda orch, *_: orch.copy_to_domain(domain, 0, data, buffer="payload"))
            payload = domain.member(0).buffers["payload"].tensor([_NUMEL], DataType.FLOAT32)

            def dispatch(orch, args, cfg):
                orch.submit_next_level(chip, args, cfg, worker=0)

            def task(output):
                args = TaskArgs()
                args.add_tensor(payload, TensorArgType.INPUT)
                args.add_tensor(payload, TensorArgType.INPUT)
                args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                return args

            completions = []
            gate = worker.submit(lambda *_: None, completion_callback=completions.append)
            first = worker.submit(dispatch, task(outputs[0]), success_predecessor=gate)
            second = worker.submit(dispatch, task(outputs[1]))
            assert not completions
            gate.result()
        assert completions == [None]
        assert first.finalized and second.finalized
        domain.release()
        assert domain.freed
        for output in outputs:
            assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("target", [0, 1], ids=["member", "non-member"])
def test_global_release_waits_only_for_a_participating_l2(st_platform, st_device_ids, require_mpi, monkeypatch, target):
    require_mpi(native=True, default_mpich=True)
    chips = [
        WorkerSpec(2, worker_id=7, device_id=int(st_device_ids[0])),
        WorkerSpec(2, worker_id=25, device_id=int(st_device_ids[1])),
    ]
    with Worker(WorkerSpec(3, children=chips), platform=st_platform, runtime=_RUNTIME, transport="mpi") as worker:
        nodes = worker.topology.workers
        chip = worker.register(build_chip_callable(st_platform))
        worker.init()
        source = worker.create_buffer(_NBYTES)
        output = worker.create_buffer(_NBYTES)

        def dispatch(orch, args, cfg):
            orch.submit_next_level(chip, args, cfg, worker=nodes[target])

        args = TaskArgs()
        for _ in range(2):
            args.add_tensor(source.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
        args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)

        # Warm the Host mappings so the held task can prepare on this L2 before activation.
        source.shm.buf[:] = bytes(_NBYTES)
        worker.run(dispatch, args)
        source.shm.buf[:] = struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL))
        worker.run(lambda orch, *_: orch.allocate_domain(**_payload_request([nodes[0].worker_id])))
        domain = worker.live_domains["tp"]
        commands = []
        control = worker._global_domain_control

        def observe(node, command, payload):
            if command in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
                commands.append(command)
            return control(node, command, payload)

        monkeypatch.setattr(worker, "_global_domain_control", observe)
        with domain.request():
            completions = []
            first = worker.submit(lambda orch, *_: orch.get_domain("tp"), completion_callback=completions.append)
            second = worker.submit(dispatch, args, success_predecessor=first)
            assert not completions
            domain.release()
            first.result()
            assert completions == [None]
            teardown = [ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN]
            assert domain.released
            assert domain.freed is (target != 0)
            assert commands == ([] if target == 0 else teardown)
            second.result()
            assert domain.freed and commands == teardown
            assert not worker._retained_domain_backings
        assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL


def _forward_payload(orch, args, cfg):
    ref = CommDomainRef(args.scalar(0).to_bytes(8, "little"), args.scalar(1), args.scalar(2))
    member = orch.get_domain(ref).member(0)
    payload = member.buffers["payload"].tensor([_NUMEL], DataType.FLOAT32)
    chip_args = TaskArgs()
    chip_args.add_tensor(payload, TensorArgType.INPUT)
    chip_args.add_tensor(payload, TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(0), TensorArgType.OUTPUT_EXISTING)
    orch.submit_next_level(args.handle(0), chip_args, cfg, worker=member.local_worker_id)


@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
def test_l4_reuse_keeps_domain_until_child_kernel_completes(st_platform, st_device_ids):
    child = WorkerSpec(3, name="node", children=[WorkerSpec(2, device_id=int(st_device_ids[0]))])
    worker = Worker(WorkerSpec(4, children=[child]), platform=st_platform, runtime=_RUNTIME, comm_profile="sim")
    try:
        node = worker.topology["node"]
        chip = worker.register(build_chip_callable(st_platform), subtree=node)
        forward_handle = worker.register(_forward_payload, workers=[node])
        request = _payload_request([(node.worker_id, node.workers[0].worker_id)])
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
            args.add_scalar(int.from_bytes(domain.ref.owner_instance_id, "little"))
            args.add_scalar(domain.ref.domain_id)
            args.add_scalar(domain.ref.generation)
            args.add_handle(chip)
            orch.submit_next_level(forward_handle, args, cfg, worker=node)
            domain.release()
            assert domain.released and not domain.freed

        worker.run(second)
        assert saved[0].freed and worker.live_domains == {}
        assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL
    finally:
        worker.close()
