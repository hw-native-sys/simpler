# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded SRAM views, indirect reads and reuse."""

import json
import os
import selectors
import struct
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TaskCompletion, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.common.communication import tensor_transfer
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.shared_sync.test_dynamic_sources import push, read_args, register

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def allocate(worker, child, core, size):
    return worker.device_memory(worker_id=child).alloc_local([core], shape=(size,), dtype=DataType.UINT8)[0]


def view(binding, child, core, address, size):
    return binding.view(address.tensor((size,), DataType.UINT8), child=child, core=core, address=address)


@pytest.mark.parametrize("arena", [False, True], ids=["independent", "arena"])
@pytest.mark.usefixtures("shared_domain_profile")
def test_all_64_sources_on_80_cores(st_device_ids, st_platform, arena):
    devices = [st_device_ids[i] for i in (3, 0, 2, 1)]
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        sources, targets, frames = [], [], []
        total = sum(range(1, 65))
        for rank in range(80):
            child, core = rank % 4, (7 * (rank // 4) + 5) % 30
            offset = 8 * (rank + 1)
            if rank < 64:
                source = allocate(worker, child, core, offset + 128) + offset
                sources.append(tensor_transfer.Endpoint(source, rank + 1, child, core, devices[child]))
            prefix, suffix = (offset, 16) if arena else (0, 0)
            frame = allocate(worker, child, core, prefix + total + suffix)
            upload(worker, frame, np.full(prefix + total + suffix, 0xA5, dtype=np.uint8))
            targets.append(tensor_transfer.Endpoint(frame + prefix, total, child, core, devices[child]))
            frames.append((frame, prefix + total + suffix))

        edges = []
        for target in targets:
            cursor = 0
            for source in reversed(sources):
                edges.append(tensor_transfer.Edge(source, target.slice(cursor, source.nbytes)))
                cursor += source.nbytes
        plan = tensor_transfer.prepare(worker, edges, memories, global_offset=0, device_ids=devices)
        assert not plan.publications and plan.domain is None
        for child in range(4):
            actual = (row for group in plan.consumptions for row in group[child])
            expected = (edge for edge in edges if edge.source.child == child)
            for (src, dst, core), edge in zip(actual, expected, strict=True):
                assert core == edge.source.core
                for tensor, endpoint in ((src, edge.source), (dst, edge.target)):
                    assert tensor.buffer.identity == endpoint.address.identity
                    assert tensor.byte_offset == endpoint.tensor().byte_offset
                    assert tuple(tensor.shapes) == (endpoint.nbytes,)
        for frame, size in frames:
            assert read(worker, frame, size) == b"\xa5" * size


@pytest.fixture
def worker(st_device_ids, st_platform):
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as instance:
        instance.init()
        yield instance


@pytest.mark.usefixtures("shared_domain_profile")
def test_rank_lists_use_only_the_valid_prefix_of_each_slot(worker, st_device_ids):
    counts = (91, 120, 80, 80, 84, 44, 80, 80, 80, 40)
    stride = 120 * 64
    arena = allocate(worker, 1, 6, len(counts) * stride)
    upload(worker, arena, np.full(len(counts) * stride, 0xA5, dtype=np.uint8))
    addresses = [allocate(worker, 0, 3, 64) for _ in range(119)]
    with SramBinding(worker) as binding:
        for i, address in enumerate(addresses):
            source = binding.input(view(binding, 0, 3, address, 64), data=bytes([i]) * 64)
            binding.indirect_input(source)
    addresses.insert(7, addresses[-1])
    sources = [tensor_transfer.Endpoint(a, 64, 0, 3, st_device_ids[0]) for a in addresses]
    edges = []
    for slot, count in enumerate(counts):
        target = tensor_transfer.Endpoint(arena + slot * stride, count * 64, 1, 6, st_device_ids[1])
        for i, source in enumerate(sources[:count]):
            edges.append(tensor_transfer.Edge(source, target.slice(i * 64, 64)))
    memories = [worker.device_memory(worker_id=i) for i in range(4)]
    plan = tensor_transfer.prepare(worker, edges, memories, global_offset=0, device_ids=st_device_ids)
    assert not plan.publications and plan.domain is None
    # Each prefix has exactly the requested number of writes. Duplicate sources keep both positions.
    actual = (row for group in plan.consumptions for row in group[0])
    for (source, target, core), edge in zip(actual, edges, strict=True):
        assert source.buffer.identity == edge.source.address.identity
        assert target.buffer.identity == arena.identity and core == 3
        assert target.byte_offset == edge.target.tensor().byte_offset and tuple(target.shapes) == (64,)
    binding.launch(lambda *_: None).wait(timeout=30)
    assert read(worker, addresses[7], 64) == bytes([118]) * 64
    binding.close()
    assert read(worker, arena, len(counts) * stride) == b"\xa5" * (len(counts) * stride)


def test_preflight_and_failure_with_adjacent_inputs(worker, st_device_ids):
    frame = allocate(worker, 0, 2, 64)
    upload(worker, frame, np.full(64, 0xA5, dtype=np.uint8))

    def prepare(binding, overlap=False):
        with binding:
            source = view(binding, 0, 2, frame, 8)
            binding.input(source, data=b"abcdefgh")
            binding.input(view(binding, 0, 2, frame + 8, 40), data=bytes(range(40)))
            binding.input(view(binding, 0, 2, frame + (47 if overlap else 48), 16), data=0)

    copy_to = worker.copy_to

    def fail_upload(dst, src, **kwargs):
        if dst.base == frame.base + 8:
            raise OSError("input H2D failure")
        copy_to(dst, src, **kwargs)

    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with pytest.raises(ValueError, match="overlap"):
            prepare(SramBinding(worker), overlap=True)
        assert read(worker, frame, 64) == b"\xa5" * 64
        failed = SramBinding(worker)
        with patch.object(worker, "copy_to", fail_upload), pytest.raises(OSError, match="input H2D failure"):
            prepare(failed)
        with pytest.raises(RuntimeError):
            failed.launch(lambda *_: None)
        submits.assert_not_called()
    assert read(worker, frame, 64) == b"abcdefgh" + b"\xa5" * 56
    retry = SramBinding(worker)
    prepare(retry)
    expected = bytes(range(40))
    assert read(worker, frame, 64) == b"abcdefgh" + expected + bytes(16)
    retry.close()


@pytest.mark.device_count(8, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
def test_invisible_source_rejects_batch_before_upload(st_device_ids, st_platform):
    devices = [st_device_ids[i] for i in (3, 0, 4, 5)]
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        target = allocate(worker, 1, 6, 80)
        upload(worker, target, np.full(80, 0xA5, dtype=np.uint8))
        first = allocate(worker, 0, 2, 64)
        upload(worker, first, np.full(64, 0x5A, dtype=np.uint8))
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        with pytest.raises(ValueError, match="grant"), SramBinding(worker) as binding:
            second = allocate(worker, 2, 2, 64)
            binding.input(view(binding, 0, 2, first, 64), data=0)
            edges = [
                tensor_transfer.Edge(
                    tensor_transfer.Endpoint(address, 40, child, 2, devices[child]),
                    tensor_transfer.Endpoint(target + offset, 40, 1, 6, devices[1]),
                )
                for child, address, offset in ((0, first, 0), (2, second, 40))
            ]
            tensor_transfer.prepare(worker, edges, memories, global_offset=0, device_ids=devices)
        assert read(worker, first, 64) == b"\x5a" * 64
        assert read(worker, target, 80) == b"\xa5" * 80


def test_invalid_source_core_and_target_extent(worker, st_device_ids):
    address = allocate(worker, 0, 2, 64)
    target = allocate(worker, 1, 6, 64)
    with pytest.raises(ValueError, match="Core"), SramBinding(worker) as binding:
        view(binding, 0, 3, address, 64)
    source = tensor_transfer.Endpoint(address, 64, 0, 2, st_device_ids[0])
    destination = tensor_transfer.Endpoint(target, 64, 1, 6, st_device_ids[1])
    with pytest.raises(ValueError):
        destination.slice(1, 64)
    with pytest.raises(ValueError):
        tensor_transfer.Edge(source, destination.slice(0, 63))
    with pytest.raises(ValueError):
        tensor_transfer.reject_source_destination_overlaps([(source, 0, 40)], [(source, 39, 8)])


def test_source_from_another_worker(st_device_ids, st_platform):
    def instance(device):
        return Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]), platform=st_platform, runtime="host_build_graph"
        )

    with instance(st_device_ids[0]) as worker, instance(st_device_ids[1]) as other:
        worker.init()
        other.init()
        with SramBinding(other) as foreign, SramBinding(worker) as binding:
            source = view(foreign, 0, 2, allocate(other, 0, 2, 64), 64)
            with pytest.raises(ValueError, match="different binding"):
                binding.indirect_input(source)
        binding.close()
        foreign.close()


def stage_choice(orch, publish, members, choice, inbox):
    operands = [member.tensor for member in members]
    local = inbox.tensor((512,), DataType.UINT8)
    delivered = push(orch, publish, operands[choice], local, members[choice].child)
    operands[choice] = local
    return operands, delivered


def copy_args(source, target, report, gate):
    args = TaskArgs()
    args.add_tensor(source.tensor((128,), DataType.FLOAT32), TensorArgType.INPUT)
    args.add_tensor(target.tensor((128,), DataType.FLOAT32), TensorArgType.INOUT)
    for scalar in (report, gate, 0, 0):
        args.add_scalar(scalar)
    return args


def assert_intervals(path):
    spans = []
    for stage in range(5):
        (capture,) = (path / str(stage)).rglob("chip_swimlane_records.json")
        rows = json.loads(capture.read_text())["pe_records"]
        start, end = [row["monotonic_ns"] for row in rows if row["kind"] in {"KERNEL_BEGIN", "KERNEL_END"}]
        spans.append((start, end))
    for reader in (1, 2):
        assert spans[0][1] <= spans[reader][0] < spans[reader][1] <= spans[3][0]
    assert spans[4][1] < spans[0][1]


@pytest.mark.usefixtures("shared_domain_profile")
def test_indirect_readers_fence_reuse_and_replay(tmp_path, st_device_ids, st_platform):
    with ExitStack() as stack:

        def pipe():
            pair = os.pipe()
            for fd in pair:
                stack.callback(os.close, fd)
            return pair

        report, arrival = pipe(), pipe()
        gates = [pipe() for _ in range(5)]
        worker = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
            platform=st_platform,
            runtime="host_build_graph",
        )
        stack.callback(worker.close)
        publish, consume = register(worker, st_platform)
        signature = [D.IN, D.INOUT] + [D.SCALAR] * 4
        copy = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "kernels",
                "reuse_orchestration.cpp",
                signature,
                [("reuse_copy.cpp", signature)],
            )
        )
        worker.init()
        sources = [allocate(worker, child, 2, 512) for child in range(4)]
        selectors_by_child, outputs = {}, {}
        inboxes = {child: allocate(worker, child, 6, 512) for child in (1, 2)}
        values = [np.arange(128, dtype=np.float32) + i * 500 for i in (1, 2, 3)]
        inputs = [allocate(worker, 0, 2, 512) for _ in values]
        branch = [allocate(worker, 3, 2, 512) for _ in range(2)]
        with SramBinding(worker) as binding:
            members = [view(binding, child, 2, address, 512) for child, address in enumerate(sources)]
            binding.output(members[0])
            for address, data in zip(inputs, values, strict=True):
                binding.input(view(binding, 0, 2, address, 512), data=data.tobytes())
            binding.input(view(binding, 3, 2, branch[0], 512), data=values[0].tobytes())
            binding.output(view(binding, 3, 2, branch[1], 512))
            for child in (1, 2):
                sel = allocate(worker, child, 6, 12)
                binding.input(
                    view(binding, child, 6, sel, 12), data=struct.pack("<III", 0, arrival[1], gates[child][0])
                )
                selectors_by_child[child] = sel.tensor((3,), DataType.UINT32)
                outputs[child] = view(binding, child, 6, allocate(worker, child, 6, 512), 512)
                binding.output(outputs[child])
            for member in members:
                binding.indirect_input(member)

        for batch in range(2):
            done = [TaskCompletion() for _ in gates]
            path = tmp_path / str(batch)

            def root(orch, _args, _config):
                def submit(stage, entry, args, child):
                    config = CallConfig()
                    config.enable_chip_swimlane = 1
                    config.output_prefix = str(path / str(stage))
                    return orch.submit_next_level(entry, args, config, worker=child, completion=done[stage])

                produced = submit(0, copy, copy_args(inputs[batch], sources[0], report[1], gates[0][0]), 0)
                readers = []
                for child in (1, 2):
                    operands, delivered = stage_choice(orch, publish, members, 0, inboxes[child])
                    args = read_args(operands, selectors_by_child[child], outputs[child].tensor, False, gated=True)
                    args.add_dep(produced, delivered)
                    readers.append(submit(child, consume, args, child))
                reuse = copy_args(inputs[2], sources[0], report[1], gates[3][0])
                reuse.add_dep(*readers)
                submit(3, copy, reuse, 0)
                submit(4, copy, copy_args(*branch, report[1], gates[4][0]), 3)

            for stage in (3, 4):
                os.write(gates[stage][1], b"G")
            handle = binding.launch(root)
            try:
                assert done[4].wait(timeout=30) and not done[0].done
                os.write(gates[0][1], b"G")
                with selectors.DefaultSelector() as poller:
                    poller.register(arrival[0], selectors.EVENT_READ)
                    for _ in range(2):
                        assert poller.select(30) and os.read(arrival[0], 1) == b"\x01"
                assert done[0].wait(timeout=30)
                with pytest.raises(RuntimeError, match="busy"), SramBinding(worker):
                    pytest.fail("rebind accepted with readers in flight")
                # The unselected fourth source is still a live candidate.
                with pytest.raises(RuntimeError, match="in-flight"):
                    worker.device_memory(worker_id=3).free_local([sources[3]])
                first, last = (1, 2) if batch else (2, 1)
                os.write(gates[first][1], b"G")
                assert done[first].wait(timeout=30) and not done[last].done and not done[3].done
                os.write(gates[last][1], b"G")
                handle.wait(timeout=90)
            except BaseException:
                for _, fd in gates:
                    os.write(fd, b"G")
                raise
            assert_intervals(path)
            for output in outputs.values():
                assert read(worker, output.address, 512) == values[batch].tobytes()
            assert read(worker, sources[0], 512) == values[2].tobytes()
            assert read(worker, branch[1], 512) == values[0].tobytes()
        binding.close()


@pytest.mark.usefixtures("shared_domain_profile")
def test_binding_invalidated_on_source_or_target_reallocation(st_device_ids, st_platform):
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        publish, consume = register(worker, st_platform)
        worker.init()
        sources = [allocate(worker, child, 2, 512) for child in range(4)]
        inbox = allocate(worker, 0, 6, 512)
        selector = allocate(worker, 0, 6, 4)
        output = allocate(worker, 0, 6, 512)

        def replace(child, core, address, size):
            base, identity = address.base, address.identity
            worker.device_memory(worker_id=child).free_local([address])
            new = allocate(worker, child, core, size)
            assert new.base == base and new.identity != identity
            return new

        def run(order, choice, value):
            with SramBinding(worker) as binding:
                members = [view(binding, child, 2, sources[child], 512) for child in order]
                binding.input(members[choice], data=bytes([value]) * 512)
                binding.input(view(binding, 0, 6, selector, 4), data=struct.pack("<I", choice))
                result = view(binding, 0, 6, output, 512)
                binding.output(result)
                for member in members:
                    binding.indirect_input(member)

            def root(orch, _args, _config):
                operands, _ = stage_choice(orch, publish, members, choice, inbox)
                args = read_args(operands, selector.tensor((1,), DataType.UINT32), result.tensor, False)
                orch.submit_next_level(consume, args, worker=0)

            binding.launch(root).wait(timeout=90)
            assert read(worker, output, 512) == bytes([value]) * 512
            return binding

        original = run([0, 1, 2, 3], 1, 17)
        sources[1] = replace(1, 2, sources[1], 512)
        with pytest.raises(ValueError, match="live|released|closed|revoked"):
            original.launch(lambda *_: None)
        updated = run([0, 2, 1, 3], 2, 79)
        output = replace(0, 6, output, 512)
        with pytest.raises(ValueError, match="live|released|closed|revoked"):
            updated.launch(lambda *_: None)
        run([0, 2, 1, 3], 2, 113).close()
