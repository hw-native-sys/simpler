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
import sys

import pytest
from simpler import Worker, WorkerSpec
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from examples.workers.l3.multi_chip_dispatch.main import N_COLS, N_ROWS, build_chip_callable
from simpler_setup.hardware import verify_l2_transport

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

        worker.run(worker.register(first, kind="orch"))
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

        run = worker.submit(worker.register(second, kind="orch"))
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
        worker.run(worker.register(lambda orch, *_: orch.allocate_domain(**_payload_request([0])), kind="orch"))
        domain = worker.live_domains["tp"]
        with domain.request():
            data = struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL))
            worker.run(
                worker.register(lambda orch, *_: orch.copy_to_domain(domain, 0, data, buffer="payload"), kind="orch")
            )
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
            gate = worker.submit(worker.register(lambda *_: None, kind="orch"), completion_callback=completions.append)
            dispatch_entry = worker.register(dispatch, kind="orch")
            first = worker.submit(dispatch_entry, task(outputs[0]), success_predecessor=gate)
            second = worker.submit(dispatch_entry, task(outputs[1]))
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
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(device)) for device in st_device_ids]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mpi",
    ) as worker:
        chip = worker.register(build_chip_callable(st_platform))
        worker.init()
        source = worker.create_buffer(_NBYTES)
        output = worker.create_buffer(_NBYTES)

        def dispatch(orch, args, cfg):
            orch.submit_next_level(chip, args, cfg, worker=target)

        args = TaskArgs()
        for _ in range(2):
            args.add_tensor(source.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
        args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)

        # Warm the Host mappings so the held task can prepare on this L2 before activation.
        source.shm.buf[:] = bytes(_NBYTES)
        dispatch_entry = worker.register(dispatch, kind="orch")
        worker.run(dispatch_entry, args)
        source.shm.buf[:] = struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL))
        worker.run(worker.register(lambda orch, *_: orch.allocate_domain(**_payload_request([0])), kind="orch"))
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
            first = worker.submit(
                worker.register(lambda orch, *_: orch.get_domain("tp"), kind="orch"),
                completion_callback=completions.append,
            )
            second = worker.submit(dispatch_entry, args, success_predecessor=first)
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


@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("a3_fabric")
@pytest.mark.parametrize("cached", [False, True])
def test_mpi_retained_domain_reaches_chip_in_second_run(st_platform, st_device_ids, cached, require_mpi):
    require_mpi(native=True, default_mpich=True)
    request = dict(
        name="tp",
        members=[0],
        window_size=_NBYTES,
        buffers=[CommBufferSpec("payload", "float32", _NUMEL, _NBYTES)],
        retain_after_run=True,
    )
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=d) for d in st_device_ids]),
        platform=st_platform,
        runtime=_RUNTIME,
    ) as worker:
        chip = worker.register(build_chip_callable(st_platform))
        worker.init()
        verify_l2_transport(worker, None, 1)
        output = worker.create_buffer(_NBYTES)
        domains = []
        saved = []

        def initialize(orch, _args, _cfg):
            domains.append(orch.get_or_allocate_domain(**request))

        def graph(orch, _args, cfg):
            current = orch.get_or_allocate_domain(**request)
            assert current is domains[0]
            if not saved or not cached:
                args = TaskArgs()
                payload = current.member(0).buffers["payload"]
                for _ in range(2):
                    args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                saved[:] = [args]
            orch.submit_next_level(chip, saved[0], cfg, worker=0)

        worker.run(worker.register(initialize, kind="orch"))
        domain = domains[0]
        identity = domain.member(0).buffers["payload"].identity
        with domain.request():
            graph_entry = worker.register(graph, kind="orch")

            def fill(orch, _args, _cfg):
                orch.copy_to_domain(domain, 0, struct.pack(f"<{_NUMEL}f", *([value] * _NUMEL)), buffer="payload")

            fill_entry = worker.register(fill, kind="orch")
            for value in (35.0, 17.0):
                worker.run(fill_entry)
                worker.submit(graph_entry).wait()
                assert domain.member(0).buffers["payload"].identity == identity
                with output.host_view() as view:
                    assert struct.unpack_from(f"<{_NUMEL}f", view) == (value * 2,) * _NUMEL
        domain.release()
        assert domain.freed and not worker.live_domains
        worker.release_buffer(output)


def _forward_retained_domain(orch, args, cfg):
    chip = args.handle(0)
    payload = orch.get_global_domain(int(args.scalar(0)))[0].buffers["payload"]
    chip_args = TaskArgs()
    chip_args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
    chip_args.add_tensor(payload.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(0), TensorArgType.OUTPUT_EXISTING)
    orch.submit_next_level(chip, chip_args, cfg, worker=0)


@pytest.mark.platforms(["a5sim"] + (["a2a3sim"] if sys.platform != "linux" else []))
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
def test_l4_reuse_keeps_domain_until_child_kernel_completes(st_platform, st_device_ids):
    _check_l4_retained_domain(st_platform, st_device_ids[0], "mailbox")


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
def test_l4_mpi_reuse_keeps_domain_until_child_kernel_completes(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _check_l4_retained_domain(st_platform, st_device_ids[0], "mpi")


def _check_l4_retained_domain(platform, device, transport):
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(2, device_id=int(device))])
    with Worker(WorkerSpec(4, children=[stage]), platform=platform, runtime=_RUNTIME, transport=transport) as worker:
        ref = worker.child("stage")
        chip = ref.register(build_chip_callable(platform))
        forward = ref.register(_forward_retained_domain, kind="orch")
        _exercise_l4_reuse(worker, chip, forward)


def _exercise_l4_reuse(worker, chip, forward_handle):
    request = _payload_request([(0, 0)])
    saved = []
    worker.init()
    output = worker.create_buffer(_NBYTES)

    def first(orch, _args, _cfg):
        domain = orch.get_or_allocate_domain(**request)
        orch.copy_to_domain(domain, 0, struct.pack(f"<{_NUMEL}f", *([35.0] * _NUMEL)), buffer="payload")
        saved.append(domain)

    worker.run(worker.register(first, kind="orch"))
    allocation_count = worker._next_alloc_id
    assert not saved[0].released and not saved[0].freed

    def second(orch, _args, cfg):
        domain = orch.get_or_allocate_domain(**request)
        assert domain is saved[0] and worker._next_alloc_id == allocation_count
        args = TaskArgs()
        args.add_tensor(output.tensor([_NUMEL], DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(domain.domain_id)
        args.add_handle(chip)
        orch.submit_next_level(forward_handle, args, cfg, worker=0)
        domain.release()
        assert domain.released and not domain.freed

    worker.run(worker.register(second, kind="orch"))
    assert saved[0].freed and worker.live_domains == {}
    assert struct.unpack_from(f"<{_NUMEL}f", output.shm.buf) == (70.0,) * _NUMEL
