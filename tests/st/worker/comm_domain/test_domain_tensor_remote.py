# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One Buffer view and explicit-context contract across local and Direct MPI L3s."""

import struct
import sys

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import (
    CommBufferSpec,
    CommDomainRef,
    DataType,
    SpmdTaskArgs,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RemoteCallable

from examples.workers.l3.multi_chip_dispatch.main import N_COLS, N_ROWS, build_chip_callable
from examples.workers.l4.global_tload_mixed_l3.main import COUNT, _build_tload_callable, _expected_values

_NUMEL = N_ROWS * N_COLS
_NBYTES = _NUMEL * 4
_RUNTIME = "tensormap_and_ringbuffer"
_ACCEPTED = {}


def forward_domain_task(orch, args, cfg, chips=None):
    if args.tensor_count() == 0:
        ref, old_args, target = _ACCEPTED.pop(int(args.scalar(0)))
        with pytest.raises(KeyError):
            orch.get_domain(ref)
        with pytest.raises(ValueError, match="stale|not live"):
            orch.submit_next_level(chips[0] if chips else args.handle(0), old_args, cfg, worker=target)
        return
    ref = CommDomainRef(int(args.scalar(0)).to_bytes(8, "little"), int(args.scalar(1)), int(args.scalar(2)))
    rank, context_mode = int(args.scalar(3)), bool(args.scalar(4))
    domain = orch.get_domain(ref)
    member = domain.member(rank)
    assert member.buffers["payload"].owner_worker_id == member.local_worker_id
    assert domain.borrowed and domain.ref == ref and orch.get_domain(ref) is domain
    for other in domain.members:
        assert bool(other.buffers) == (other.node_worker_id == member.node_worker_id)
        if other.node_worker_id != member.node_worker_id:
            with pytest.raises(KeyError):
                domain.local_context(other.domain_rank)
    for operation in (domain.release, domain.__enter__):
        with pytest.raises(RuntimeError, match="borrowed"):
            operation()
    chip = chips[context_mode] if chips else args.handle(0)
    chip_args = TaskArgs()
    tags = (
        (TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)
        if context_mode
        else (TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)
    )
    for index, tag in enumerate(tags):
        tensor = args.tensor(index)
        if context_mode or index < 2:
            name = "context_result" if context_mode and index == 1 else "payload"
            assert tensor.buffer.identity == member.buffers[name].identity
            assert tensor.byte_offset == (64 if context_mode or index == 0 else 128)
            assert tensor.shapes == ((COUNT,) if context_mode else (_NUMEL,))
            assert tensor.strides == (1,) and tensor.dtype == DataType.FLOAT32.value
        chip_args.add_tensor(tensor, tag)
    assert domain.buffers[0].count == _NUMEL + 32
    if context_mode:
        context = domain.local_context(rank)
        assert context.domain_rank == rank
        chip_args.add_scalar(context.domain_size)
        chip_args.add_domain_context(domain, rank)
    else:
        assert orch.copy_from_domain(domain, rank, 4, buffer="payload", offset=64) == struct.pack("<f", rank * 100 + 16)
        with pytest.raises(ValueError, match="wrong worker|stale|unknown"):
            orch.submit_next_level(chip, chip_args, cfg, worker=member.local_worker_id ^ 1)
        _ACCEPTED[rank] = ref, chip_args, member.local_worker_id
    orch.submit_next_level(chip, chip_args, cfg, worker=member.local_worker_id)


def exercise_domain_tensors(worker, members, platform, *, local=None, cached=True):
    saved, cached_args = [], []
    callables = (build_chip_callable(platform), _build_tload_callable(platform, _RUNTIME))
    chips = tuple(worker.register(callable_obj) for callable_obj in callables)
    nodes = tuple(dict.fromkeys(node for node, _chip in members))
    remote_nodes = tuple(node for node in nodes if local is None or node != local[0])
    routes = {}
    if local:

        def forward(orch, args, cfg):
            forward_domain_task(orch, args, cfg, local[1])

        routes[local[0]] = worker.register(forward)
    if remote_nodes:
        if worker.spec is not None:
            remote = worker.register(forward_domain_task, kind="orch", level=3)
        else:
            remote = worker.register(RemoteCallable(__name__ + ":forward_domain_task"), workers=remote_nodes)
        routes.update(dict.fromkeys(remote_nodes, remote))
    request = dict(
        name="tp",
        members=members,
        window_size=_NBYTES + 4096,
        buffers=[
            CommBufferSpec("payload", "float32", _NUMEL + 32, _NBYTES + 128),
            CommBufferSpec("context_result", "float32", COUNT + 16, (COUNT + 16) * 4),
        ],
        retain_after_run=True,
    )

    def route_args(domain, rank, tensors, context_mode=False):
        args = TaskArgs()
        for tensor, tag in tensors:
            args.add_tensor(tensor, tag)
        if local is None:
            args.add_handle(chips[context_mode])
        for value in (
            int.from_bytes(domain.ref.owner_instance_id, "little"),
            domain.ref.domain_id,
            domain.ref.generation,
            rank,
            int(context_mode),
        ):
            args.add_scalar(value)
        return args

    try:
        worker.init()
        outputs = [worker.create_buffer(_NBYTES) for _ in members]

        def first(orch, _args, _cfg):
            domain = orch.get_or_allocate_domain(**request)
            assert orch.get_or_allocate_domain(**request) is domain
            saved.append(domain)
            for rank, output in enumerate(outputs):
                values = tuple(float(rank * 100 + index) for index in range(_NUMEL + 32))
                orch.copy_to_domain(domain, rank, struct.pack(f"<{len(values)}f", *values), buffer="payload")
                payload = domain.member(rank).buffers["payload"]
                result = output.tensor([_NUMEL], DataType.FLOAT32)
                tensors = [
                    (payload.tensor([_NUMEL], DataType.FLOAT32, byte_offset=offset), TensorArgType.INPUT)
                    for offset in (64, 128)
                ] + [(result, TensorArgType.OUTPUT_EXISTING)]
                cached_args.append(route_args(domain, rank, tensors))

        worker.run(worker.register(first, kind="orch"))
        domain, allocation_count = saved[0], worker._next_alloc_id
        old_ref = domain.ref
        identities = [args.tensor(0).buffer.identity for args in cached_args]

        def second(orch, _args, cfg):
            if not cached:
                assert orch.get_or_allocate_domain(**request) is domain
            assert worker._next_alloc_id == allocation_count
            for (node, _chip), args in zip(members, cached_args):
                orch.submit_next_level(routes[node], args, cfg, worker=node)
            if not cached:
                domain.release()

        run = worker.submit(worker.register(second, kind="orch"))
        if cached:
            assert not run._resources.requires_ordered_cleanup
            assert run._resources.live_global_domains["tp"] is domain
            assert domain._run_uses[id(run._resources)] is run._resources
        else:
            assert run._resources.requires_ordered_cleanup
            assert domain in run._resources.pending_release_global_domains
        domain.release()
        assert domain.released and not domain.freed
        run.wait()
        assert domain.freed and worker.live_domains == {}
        for rank, output in enumerate(outputs):
            with output.host_view() as raw:
                values = struct.unpack_from(f"<{_NUMEL}f", raw)
            assert values == tuple(float(rank * 200 + 48 + index * 2) for index in range(_NUMEL))

        def rebuild(orch, _args, cfg):
            replacement = orch.get_or_allocate_domain(**request)
            assert replacement.ref != old_ref
            saved.append(replacement)
            for rank, (node, _chip) in enumerate(members):
                assert replacement.member(rank).buffers["payload"].identity != identities[rank]
                values = tuple(float(rank * 100 + index) for index in range(COUNT + 16))
                orch.copy_to_domain(replacement, rank, struct.pack(f"<{COUNT + 16}f", *values), buffer="payload")
                orch.copy_to_domain(
                    replacement, rank, struct.pack(f"<{COUNT + 16}f", *([-1.0] * (COUNT + 16))), buffer="context_result"
                )
            for rank, (node, _chip) in enumerate(members):
                stale = TaskArgs()
                stale.add_scalar(rank)
                if local is None:
                    stale.add_handle(chips[0])
                orch.submit_next_level(routes[node], stale, cfg, worker=node)
                tensors = [
                    (replacement.member(rank).buffers[name].tensor([COUNT], DataType.FLOAT32, byte_offset=64), tag)
                    for name, tag in (
                        ("payload", TensorArgType.INPUT),
                        ("context_result", TensorArgType.OUTPUT_EXISTING),
                    )
                ]
                orch.submit_next_level(routes[node], route_args(replacement, rank, tensors, True), cfg, worker=node)

        worker.run(worker.register(rebuild, kind="orch"))

        def finish(orch, _args, _cfg):
            replacement = orch.get_domain("tp")
            assert replacement is saved[1] and not replacement.released
            count = len(members)
            for rank in range(count):
                values = struct.unpack(
                    f"<{COUNT + 16}f",
                    orch.copy_from_domain(replacement, rank, (COUNT + 16) * 4, buffer="context_result"),
                )
                assert values[:16] == (-1.0,) * 16
                assert values[16:] == tuple(
                    float(count * (index + 16) + 100 * count * (count - 1) // 2) for index in range(COUNT)
                )
            replacement.release()

        worker.run(worker.register(finish, kind="orch"))
        assert saved[1].freed and worker.live_domains == {}
    finally:
        worker.close()


@pytest.mark.platforms(["a5sim"] + (["a2a3sim"] if sys.platform != "linux" else []))
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.parametrize("cached", [False, True])
def test_domain_tensor_reaches_local_l3(st_platform, st_device_ids, cached):
    worker = Worker(level=4, num_sub_workers=0)
    child = Worker(
        level=3, platform=st_platform, runtime=_RUNTIME, device_ids=st_device_ids, num_sub_workers=0, comm_profile="sim"
    )
    chips = tuple(
        child.register(obj) for obj in (build_chip_callable(st_platform), _build_tload_callable(st_platform, _RUNTIME))
    )
    node = worker.add_worker(child)
    exercise_domain_tensors(worker, [(node, 0)], st_platform, local=(node, chips), cached=cached)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("cached", [False, True])
def test_domain_tensor_reaches_same_host_mpi_l3(st_platform, st_device_ids, cached, require_mpi):
    require_mpi(native=True, default_mpich=True)
    chip = WorkerSpec(2, worker_id=7, device_id=st_device_ids[0])
    spec = WorkerSpec(4, children=[WorkerSpec(3, worker_id=25, children=[chip])])
    with Worker(spec, platform=st_platform, runtime=_RUNTIME, transport="mpi") as worker:
        exercise_domain_tensors(worker, [(25, 7)], st_platform, cached=cached)


def forward_spmd(orch, args, cfg):
    from simpler.spmd import window_members  # noqa: PLC0415

    ref = CommDomainRef(args.scalar(0).to_bytes(8, "little"), args.scalar(1), args.scalar(2))
    domain = orch.get_domain(ref)
    vector, tload = args.handle(0), args.handle(1)
    workers = [7, 25]
    assert domain.borrowed and [domain[w].domain_rank for w in workers] == [1, 0]

    def views(name, count):
        return window_members(domain, workers, name, (count,), DataType.FLOAT32)

    producer = SpmdTaskArgs()
    producer.add_tensor(views("input", _NUMEL))
    producer.add_tensor(views("input", _NUMEL))
    producer.add_tensor(views("partial", _NUMEL), TensorArgType.OUTPUT_EXISTING)
    ready = orch.submit_next_level_group(vector, producer, cfg, workers=workers)

    consumer = SpmdTaskArgs()
    # Only the explicit group dependency orders the peer reads after both writes.
    consumer.add_tensor(views("partial", COUNT), TensorArgType.NO_DEP)
    consumer.add_tensor(views("result", COUNT), TensorArgType.OUTPUT_EXISTING)
    consumer.add_scalar(len(workers))
    consumer.add_domain_context(domain)
    consumer.add_dep(ready)
    with pytest.raises(ValueError, match="targets another worker"):
        orch.submit_next_level_group(tload, consumer, cfg, workers=workers[::-1])
    orch.submit_next_level_group(tload, consumer, cfg, workers=workers)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
def test_nested_spmd_reads_peer_outputs_through_borrowed_domain(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    chips = [WorkerSpec(2, worker_id=key, device_id=device) for key, device in zip((25, 7), st_device_ids)]
    spec = WorkerSpec(4, children=[WorkerSpec(3, worker_id=25, children=chips)])
    with Worker(spec, transport="mpi", platform=st_platform, runtime=_RUNTIME) as worker:
        vector = worker.register(build_chip_callable(st_platform))
        tload = worker.register(_build_tload_callable(st_platform, _RUNTIME))
        dispatch = worker.register(forward_spmd, kind="orch", level=3)
        worker.init()
        domains = []

        def submit(orch, _args, cfg):
            domain = orch.allocate_domain(
                name="tp",
                members=[(25, 25), (25, 7)],
                window_size=3 * _NBYTES,
                buffers=[CommBufferSpec(name, "float32", _NUMEL, _NBYTES) for name in ("input", "partial", "result")],
                retain_after_run=True,
            )
            domains.append(domain)
            for rank in range(2):
                data = struct.pack(f"<{_NUMEL}f", *(rank * 100 + i + offset for i in range(_NUMEL)))
                orch.copy_to_domain(domain, rank, data, buffer="input")
            args = TaskArgs()
            args.add_scalar(int.from_bytes(domain.ref.owner_instance_id, "little"))
            args.add_scalar(domain.ref.domain_id)
            args.add_scalar(domain.ref.generation)
            args.add_handle(vector)
            args.add_handle(tload)
            orch.submit_next_level(dispatch, args, cfg, worker=25)

        def verify(orch, _args, _cfg):
            domain = orch.get_domain("tp")
            for rank in range(2):
                data = orch.copy_from_domain(domain, rank, COUNT * 4, buffer="result")
                expected = tuple(2 * (value + 2 * offset) for value in _expected_values(2))
                assert struct.unpack(f"<{COUNT}f", data) == expected
            domain.release()

        submit_entry = worker.register(submit, kind="orch")
        verify_entry = worker.register(verify, kind="orch")
        for offset in (0, 17):
            worker.run(submit_entry)
            worker.run(verify_entry)
            assert domains[-1].freed and not worker.live_domains
        assert domains[0].domain_id != domains[1].domain_id
