# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-host A5 Fabric transfers between two resident L3 allocations over Direct MPI."""

import json
import os
import struct
from dataclasses import asdict

import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer_export import BufferExport
from simpler.task_interface import DataType, TaskArgs, TaskCompletion, TensorArgType

from simpler_setup import SceneTestLevel, scene_level

_SIZES = (32768, 40960)
_MESSAGE = 4096
_SEGMENT = struct.Struct("<III")
_RESIDENT = {}


def _initial(rank):
    return bytearray((index * 17 + rank * 101) % 251 for index in range(_SIZES[rank]))


def _expected(rounds):
    data = [_initial(0), _initial(1)]
    for turn in range(rounds):
        rank = turn % 2
        for src, dst, size in _segments(turn):
            data[1 - rank][dst : dst + size] = data[rank][src : src + size]
    return data


def _segments(turn):
    # The second segment exercises the larger pool beyond the shared prefix in both directions.
    tail = 36864 + 64 * (turn // 2)
    return [(96 + 32 * turn, 224 + 64 * turn, 4096), (tail, 16384, 2048) if turn % 2 else (8192, tail, 2048)]


def _owner(orch, args, _config):
    """Each L3 keeps the originals. Its initialization task returns only metadata."""
    rank, operation = args.scalar(0), args.scalar(1)
    if operation == 4:
        assert rank in _RESIDENT
        return
    if operation == 0:
        # Test fixture for seeding and verifying the original allocation on its owning L3.
        scratch = orch._worker.create_buffer(_SIZES[rank])
        device = orch.alloc_child_tensor(0, (_SIZES[rank],), DataType.UINT8, exportable=True)
        with scratch.host_view() as view:
            view[:] = _initial(rank)
        orch.copy_to(device, scratch)
        exported = orch.export_child_buffer(device)
        _RESIDENT[rank] = device, exported, scratch
        message = json.dumps(asdict(exported), default=bytes.hex).encode()
        assert len(message) < _MESSAGE
        output = args.tensor(0)
        for index, value in enumerate(message + b"\0"):
            orch.set_tensor_data(output, (index,), value)
        print(f"L3 rank={rank} pid={os.getpid()} device={exported.device_id} pod={exported.superpod_id}", flush=True)
        return

    device, exported, scratch = _RESIDENT[rank]
    if operation == 3:
        orch.free(device)
        scratch.close()
        del _RESIDENT[rank]
        return
    if operation == 1:
        with pytest.raises(BufferError, match="consumers"):
            orch.release_child_export(exported)
    else:
        orch.release_child_export(exported)
    orch.copy_from(scratch, device)
    with scratch.host_view() as view:
        assert bytes(view) == _expected(args.scalar(2))[rank]
    print(f"L3 rank={rank} verified {_SIZES[rank]} bytes after round {args.scalar(2)}", flush=True)


def _probe(args):
    assert args.scalar_count() == 0


def _transfer(args):
    context = args.domain_context(0)
    dst = args.scalar(1)
    segments = list(_SEGMENT.iter_unpack(args[0].buffer)) if args.tensor_count() else _segments(0)
    # The first range would corrupt a guard if any write preceded validation.
    with pytest.raises(ValueError, match="logical window"):
        context.batch_put(dst_rank=dst, segments=[(64, 32, 32), (0, _SIZES[dst], 32)])
    with pytest.raises(ValueError, match="logical window"):
        context.batch_put(dst_rank=dst, segments=[(64, 32, 32), (_SIZES[1 - dst], 0, 32)])
    context.batch_put(dst_rank=dst, segments=segments)
    print(f"SUB pid={os.getpid()} dst={dst} segments={segments}", flush=True)


def _decode(buffer):
    with buffer.host_view() as view:
        fields = json.loads(bytes(view).split(b"\0", 1)[0])
    for name in ("descriptor", "fabric_handle"):
        fields[name] = bytes.fromhex(fields[name])
    return BufferExport(**fields)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(2)
@pytest.mark.runtime("host_build_graph")
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("a5_fabric")
def test_subworker_domain(st_device_ids, st_platform, require_mpi):
    require_mpi(native=True, default_mpich=True)
    children = [WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]) for device in st_device_ids[:2]]
    children.extend(WorkerSpec(kind="sub") for _ in range(2))
    with Worker(
        WorkerSpec(4, children=children), platform=st_platform, runtime="host_build_graph", transport="mpi"
    ) as worker:
        print(worker.topology, flush=True)
        members = worker.topology.subworkers
        owner = worker.register("tests.st.worker.test_subworker_domain:_owner", kind="orch", level=3)
        transfer = worker.register(_transfer, children=members)
        probe = worker.register(_probe, children=members)
        worker.init()
        messages = [worker.create_buffer(_MESSAGE) for _ in members]
        ranges = worker.create_buffer(_SEGMENT.size * len(_segments(0)))
        domains = []

        def owners(orch, args, config):
            for rank, message in enumerate(messages):
                task = TaskArgs()
                if args.scalar(0) == 0:
                    task.add_tensor(message.tensor((_MESSAGE,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
                task.add_scalar(rank)
                task.add_scalar(args.scalar(0))
                task.add_scalar(args.scalar(1))
                orch.submit_next_level(owner, task, config, worker=rank)

        def exchange(orch, args, _config):
            turn = args.scalar(0)
            rank = turn % 2
            # Both first creation and reuse follow a completed SUB and an independently submitted L3 task.
            ready = TaskCompletion()
            orch.submit_sub(probe, TaskArgs(), worker=members[rank], completion=ready)
            assert ready.wait(60.0)
            check = TaskArgs()
            check.add_scalar(rank)
            check.add_scalar(4)
            orch.submit_next_level(owner, check, worker=worker.topology.workers[rank])
            domain = orch.get_or_allocate_domain(
                name="kv", members=members, window_buffers=windows, retain_after_run=True
            )
            assert domain.requested_window_size == min(_SIZES)
            if domains:
                assert domain is domains[0]
            domains.append(domain)
            task = TaskArgs()
            # The first transfer uses only scalar arguments. Later transfers also carry Host data.
            if turn:
                task.add_tensor(ranges.tensor((ranges.nbytes,), DataType.UINT8), TensorArgType.INPUT)
            task.add_domain_context(domain, rank)
            task.add_scalar(1 - rank)
            done = TaskCompletion()
            orch.submit_sub(transfer, task, worker=members[rank], completion=done)
            if turn == 3:
                orch.release_domain(domain)
                assert domain.released and not domain.freed
            assert done.wait(60.0)

        owner_entry = worker.register(owners, kind="orch")
        exchange_entry = worker.register(exchange, kind="orch")

        def run(entry, *values):
            args = TaskArgs()
            for value in values:
                args.add_scalar(value)
            worker.run(entry, args=args)

        run(owner_entry, 0, 0)
        windows = dict(zip(members, map(_decode, messages)))
        assert all(item.handle_type == "fabric" for item in windows.values())
        for turn in range(4):
            with ranges.host_view() as view:
                view[:] = b"".join(_SEGMENT.pack(*segment) for segment in _segments(turn))
            run(exchange_entry, turn)
            if turn < 3:
                run(owner_entry, 1, turn + 1)
        assert domains[0].freed
        run(owner_entry, 2, 4)
        for owner_l3, member in zip(worker.topology.workers, members):
            worker.retire_remote_device_export(owner_l3, windows[member])
            with pytest.raises(RuntimeError, match="matching live token"):
                worker.retire_remote_device_export(owner_l3, windows[member])
        run(owner_entry, 3, 4)
        for buffer in [*messages, ranges]:
            worker.release_buffer(buffer)
