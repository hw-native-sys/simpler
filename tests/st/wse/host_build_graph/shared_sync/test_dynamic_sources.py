# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dynamic sources retain explicit GM grants and native SRAM routes."""

import json
import os
import selectors
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common.communication import tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read
from tests.st.wse.host_build_graph.shared_sram.program import upload

pytestmark = [
    pytest.mark.usefixtures("shared_domain_profile"),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(8, aligned=True),
]


def register(worker, platform, regions=False):
    kernels = Path(__file__).parent / "kernels"
    include = [str(kernels.parents[1] / "dsv41")]
    publish = worker.register(
        build_callable(
            platform,
            kernels,
            "dynamic_publish_orchestration.cpp",
            [D.IN, D.INOUT],
            [("dynamic_publish.cpp", [D.IN, D.INOUT])],
            extra_include_dirs=include,
        )
    )
    signature = [D.IN, D.INOUT] + [D.IN] * (8 if regions else 4) + [D.SCALAR]
    consume = worker.register(
        build_callable(
            platform,
            kernels,
            "dynamic_read_orchestration.cpp",
            signature,
            [("dynamic_read.cpp", signature)],
            extra_include_dirs=include,
        )
    )
    return publish, consume


def landing_slots(entries, memory):
    return [
        memory.alloc_local([6], shape=(source.nbytes,), dtype=DataType.UINT8)[0]
        if tensor_transfer.sram_visible(memory, source)
        else None
        for source in entries
    ]


def push(orch, publish, source, target, owner):
    args = TaskArgs()
    args.add_tensor(source, TensorArgType.INPUT)
    args.add_tensor(target, TensorArgType.INOUT)
    return orch.submit_next_level(publish, args, worker=owner)


def push_candidates(orch, publish, entries, binding, slots, child):
    tensors = []
    for index, source in enumerate(entries):
        slot = slots[index]
        if slot is None:
            slot = binding.addresses[index][child]
        tensor = slot.tensor(shapes=(source.nbytes,), dtype=DataType.UINT8)
        if slots[index] is not None:
            push(orch, publish, source.tensor(), tensor, source.child)
        tensors.append(tensor)
    return tensors


def source_views(sources, regions):
    if not regions:
        return tuple(sources)
    return tuple(source.slice(start, length) for source in sources for start, length in ((0, 64), (128, 4)))


def read_args(inputs, selector, output, regions, *, gated=False):
    args = TaskArgs()
    args.add_tensor(selector, TensorArgType.INPUT)
    args.add_tensor(output, TensorArgType.INOUT)
    for tensor in inputs:
        args.add_tensor(tensor, TensorArgType.INPUT)
    args.add_scalar(int(regions) | (2 if gated else 0))
    return args


def opaque_lifetime(worker, binding, consume, sources, regions, result_bytes, gates, output, stage):
    arrival_read, arrival_write, gate_read, gate_write = gates
    memory = worker.device_memory(worker_id=0)
    selector = memory.alloc_local([6], shape=(3,), dtype=DataType.UINT32)[0]
    target = memory.alloc_local([6], shape=(result_bytes,), dtype=DataType.UINT8)[0]
    upload(worker, selector, np.array([2, arrival_write, gate_read], dtype=np.uint32))
    config = CallConfig()
    config.enable_chip_swimlane = 2
    config.output_prefix = str(output)

    def root(orch, _args, _config):
        orch.get_domain(binding.domain.ref)
        args = read_args(
            stage(orch),
            selector.tensor((3,), DataType.UINT32),
            target.tensor((result_bytes,), DataType.UINT8),
            regions,
            gated=True,
        )
        orch.submit_next_level(consume, args, config, worker=0)

    handle = worker.submit(worker.register(root, kind="orch"))
    with selectors.DefaultSelector() as poller:
        poller.register(arrival_read, selectors.EVENT_READ)
        assert poller.select(30), "opaque consumer never arrived at the gate"
    assert os.read(arrival_read, 1) == b"\x01"
    # Keep staged sources live for the run, including unselected candidates.
    with pytest.raises(RuntimeError, match="in-flight"):
        worker.device_memory(worker_id=1).free_local([sources[1].address])
    binding.domain.release()
    assert binding.domain.released and not binding.domain.freed
    os.write(gate_write, b"x")
    handle.wait(timeout=90)
    assert binding.domain.freed
    return read(worker, target, result_bytes)


@pytest.mark.parametrize("regions", [False, True], ids=["peer", "discontiguous-regions"])
def test_dynamic_mixed_sources_cached_tables_and_revocation(tmp_path, st_platform, st_device_ids, regions):
    arrival_read, arrival_write = os.pipe()
    gate_read, gate_write = os.pipe()
    gates = (arrival_read, arrival_write, gate_read, gate_write)
    devices = [st_device_ids[3], st_device_ids[0], st_device_ids[4], st_device_ids[5]]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    publish, consume = register(worker, st_platform, regions)
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=child) for child in range(4)]
        size = 256 if regions else 512
        result_bytes = 68 if regions else 512
        sources = [
            Endpoint(memory.alloc_local([2], shape=(size,), dtype=DataType.UINT8)[0], size, child, 2, devices[child])
            for child, memory in enumerate(memories)
        ]
        entries = source_views(sources, regions)
        slots = {child: landing_slots(entries, memories[child]) for child in (0, 2)}
        selectors = {
            child: [memories[child].alloc_local([6], shape=(1,), dtype=DataType.UINT32)[0] for _ in range(4)]
            for child in (0, 2)
        }
        outputs = {
            child: [memories[child].alloc_local([6], shape=(result_bytes,), dtype=DataType.UINT8)[0] for _ in range(4)]
            for child in (0, 2)
        }
        for child in (0, 2):
            for choice, address in enumerate(selectors[child]):
                upload(worker, address, np.array([choice], dtype=np.uint32))
        saved = []

        def root(orch, _args, _config):
            if not saved:
                saved.append(
                    tensor_transfer.prepare_publications(
                        entries,
                        memories,
                        [{devices[0], devices[2]}] * len(entries),
                        devices,
                        8192,
                        grant_allocator=partial(orch.get_or_allocate_domain, name="dynamic", retain_after_run=True),
                    )
                )
            binding = saved[0]
            orch.get_domain(binding.domain.ref)
            operands = {
                child: push_candidates(orch, publish, entries, binding, slots[child], child) for child in (0, 2)
            }
            for index, source in enumerate(entries):
                args = TaskArgs()
                args.add_tensor(source.tensor(), TensorArgType.INPUT)
                args.add_tensor(
                    binding.addresses[index][source.child].tensor(shapes=(source.nbytes,), dtype=DataType.UINT8),
                    TensorArgType.INOUT,
                )
                config = CallConfig()
                config.enable_chip_swimlane = 2
                config.output_prefix = str(tmp_path / str(batch) / f"publish-{index}")
                orch.submit_next_level(publish, args, config, worker=source.child)
            for child in (0, 2):
                for choice in range(4):
                    args = read_args(
                        operands[child],
                        selectors[child][choice].tensor((1,), DataType.UINT32),
                        outputs[child][choice].tensor((result_bytes,), DataType.UINT8),
                        regions,
                    )
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    config.output_prefix = str(tmp_path / str(batch) / f"read-{child}-{choice}")
                    orch.submit_next_level(consume, args, config, worker=child)

        root_entry = worker.register(root, kind="orch")
        for batch in range(2):
            values = [
                bytes((13 * i + 7 * (i // 64) + 29 * rank + 17 * batch) % 256 for i in range(size)) for rank in range(4)
            ]
            for source, value in zip(sources, values, strict=True):
                upload(worker, source.address, np.frombuffer(value, dtype=np.uint8))
            worker.submit(root_entry).wait(timeout=90)
            for child in (0, 2):
                for choice in range(4):
                    expected = values[choice][:64] + values[choice][128:132] if regions else values[choice]
                    assert read(worker, outputs[child][choice], result_bytes) == expected
        binding = saved[0]
        assert binding.domain.mapping_size == (8 if regions else 4) * 4096
        expected = values[2][:64] + values[2][128:132] if regions else values[2]
        assert (
            opaque_lifetime(
                worker,
                binding,
                consume,
                sources,
                regions,
                result_bytes,
                gates,
                tmp_path / "opaque",
                lambda orch: push_candidates(orch, publish, entries, binding, slots[0], 0),
            )
            == expected
        )

        def starts():
            return sum(
                sum(row["kind"] == "KERNEL_BEGIN" for row in json.loads(path.read_text())["pe_records"])
                for path in tmp_path.rglob("chip_swimlane_records.json")
            )

        before = starts()

        def stale(orch, _args, _config):
            orch.get_domain(binding.domain.ref)

        with pytest.raises((ValueError, RuntimeError), match="released|live|ready|unknown"):
            worker.submit(worker.register(stale, kind="orch")).wait(timeout=90)
        assert starts() == before
        for child in (0, 2):
            for choice in range(4):
                expected = values[choice][:64] + values[choice][128:132] if regions else values[choice]
                assert read(worker, outputs[child][choice], result_bytes) == expected
    finally:
        os.write(gate_write, b"x")
        try:
            worker.close()
        finally:
            for fd in gates:
                os.close(fd)


def test_full_record_transfer_fanout_routes_pages_and_cached_release(tmp_path, st_platform, st_device_ids):
    devices = [st_device_ids[3], st_device_ids[0], st_device_ids[4], st_device_ids[5]]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    native = tensor_transfer.build(st_platform)
    handles = native.register(worker, [1, 4])
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=child) for child in range(4)]
        backing = [memory.alloc_local([2], shape=(76,), dtype=DataType.UINT8)[0] for memory in memories]
        sources = [Endpoint(address + 4, 68, child, 2, devices[child]) for child, address in enumerate(backing)]
        edges, targets = [], []
        for source in sources:
            for child, memory in enumerate(memories):
                address = memory.alloc_local([6], shape=(76,), dtype=DataType.UINT8)[0]
                targets.append(address)
                edges.append(tensor_transfer.Edge(source, Endpoint(address + 4, 68, child, 6, devices[child])))
        for address in backing + targets:
            upload(worker, address, np.full(76, 0xA5, dtype=np.uint8))
        saved = []

        def root(orch, _args, _config):
            if not saved:
                saved.append(
                    tensor_transfer.prepare(
                        worker,
                        edges,
                        memories,
                        global_offset=8192,
                        device_ids=devices,
                        grant_allocator=partial(
                            orch.get_or_allocate_domain, name="record-fanout", retain_after_run=True
                        ),
                    )
                )
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.output_prefix = str(tmp_path / str(batch))
            saved[0].launch(orch, handles, config)

        root_entry = worker.register(root, kind="orch")
        for batch in range(2):
            values = [
                bytes((13 * i + 7 * (i // 17) + 29 * rank + 17 * batch) % 256 for i in range(68)) for rank in range(4)
            ]
            for source, value in zip(sources, values, strict=True):
                upload(worker, source.address, np.frombuffer(value, dtype=np.uint8))
            worker.submit(root_entry).wait(timeout=90)
            for edge, address in zip(edges, targets, strict=True):
                actual = read(worker, address, 76)
                assert actual == b"\xa5" * 4 + values[edge.source.child] + b"\xa5" * 4
            for child, address in enumerate(backing):
                assert read(worker, address, 76) == b"\xa5" * 4 + values[child] + b"\xa5" * 4
            plan = saved[0]
            assert plan.next_global_offset == 8192 + 4 * os.sysconf("SC_PAGE_SIZE")
            publications = [entry for group in plan.publications for batch in group.values() for entry in batch]
            assert len(publications) == 4
            routes = {
                target.buffer.identity: (child, operand, core)
                for group in plan.consumptions
                for child, batch in group.items()
                for operand, target, core in batch
            }
            assert len(routes) == len(edges) == 16
            for edge in edges:
                source, target = edge.source, edge.target
                child, operand, core = routes[target.address.identity]
                if tensor_transfer.sram_visible(memories[target.child], source):
                    assert (child, core) == (source.child, source.core)
                    assert operand.buffer.identity == source.address.identity
                    assert operand.byte_offset == source.tensor().byte_offset
                else:
                    assert (child, core) == (target.child, target.core)
                    alias = plan.domain.member(child).buffers[f"source{source.child}"]
                    assert operand.buffer.identity == alias.identity
                    assert operand.byte_offset == 4
            assert sum(
                buffer.nbytes for member in plan.domain.members for buffer in member.buffers.values()
            ) == 8 * os.sysconf("SC_PAGE_SIZE")
        plan = saved[0]
        plan.domain.release()
        sentinels = []
        for group in plan.publications:
            for child, batch in group.items():
                home = memories[child].get_base_addr(memory="global")
                for _source, target, _core in batch:
                    assert target.buffer.identity == home.identity
                    address = home + target.byte_offset
                    upload(worker, address, np.full(68, 0xA5, dtype=np.uint8))
                    sentinels.append(address)
        before = sum(
            sum(row["kind"] == "KERNEL_BEGIN" for row in json.loads(path.read_text())["pe_records"])
            for path in tmp_path.rglob("chip_swimlane_records.json")
        )

        def stale(orch, _args, _config):
            plan.launch(orch, handles, CallConfig())

        with pytest.raises((ValueError, RuntimeError), match="released|live|ready|unknown"):
            worker.submit(worker.register(stale, kind="orch")).wait(timeout=90)
        assert all(read(worker, address, 68) == b"\xa5" * 68 for address in sentinels)
    finally:
        worker.close()
    after = sum(
        sum(row["kind"] == "KERNEL_BEGIN" for row in json.loads(path.read_text())["pe_records"])
        for path in tmp_path.rglob("chip_swimlane_records.json")
    )
    assert after == before


@pytest.mark.parametrize("overlap", ["swap", "partial", "disjoint"])
def test_same_domain_transfer_preserves_sources(st_platform, st_device_ids, overlap):
    devices = [st_device_ids[i] for i in (3, 0, 1, 2)]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    if overlap == "disjoint":
        handles = tensor_transfer.build(st_platform).register(worker, [1])
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        addresses = [memory.alloc_local([2], shape=(1024,), dtype=DataType.UINT8)[0] for memory in memories[:2]]
        sources = [Endpoint(address, 512, i, 2, devices[i]) for i, address in enumerate(addresses)]
        for i, address in enumerate(addresses):
            upload(worker, address, np.full(1024, 10 + i, dtype=np.uint8))
        shift = {"swap": 0, "partial": 256, "disjoint": 512}[overlap]
        targets = [Endpoint(addresses[i] + shift, 512, i, 2, devices[i]) for i in (1, 0)]
        edges = [tensor_transfer.Edge(source, target) for source, target in zip(sources, targets)]
        if overlap == "disjoint":
            plan = tensor_transfer.prepare(worker, edges, memories, global_offset=8192, device_ids=devices)
            assert not plan.publications and plan.domain is None and plan.next_global_offset == 8192

            def root(orch, _args, config):
                plan.launch(orch, handles, config)

            worker.submit(worker.register(root, kind="orch")).wait(timeout=90)
        else:
            with pytest.raises(ValueError, match="overlap"):
                tensor_transfer.prepare(worker, edges, memories, global_offset=8192, device_ids=devices)
        for i, address in enumerate(addresses):
            second = 11 - i if overlap == "disjoint" else 10 + i
            assert read(worker, address, 1024) == bytes([10 + i]) * 512 + bytes([second]) * 512
    finally:
        worker.close()


@pytest.mark.parametrize("regions", [False, True], ids=["peer", "regions"])
def test_cached_direct_tables_reject_reallocated_source_identity(tmp_path, st_platform, st_device_ids, regions):
    devices = [st_device_ids[i] for i in (3, 0, 1, 2)]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    publish, consume = register(worker, st_platform, regions)
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        allocations = [memory.alloc_local([2], shape=(512,), dtype=DataType.UINT8) for memory in memories]
        sources = [Endpoint(address[0], 512, child, 2, devices[child]) for child, address in enumerate(allocations)]
        for source in sources:
            upload(worker, source.address, np.full(512, 37, dtype=np.uint8))
        entries = source_views(sources, regions)
        assert all(tensor_transfer.sram_visible(memories[0], e) for e in entries)
        slots = landing_slots(entries, memories[0])
        size = 68 if regions else 512
        selector = memories[0].alloc_local([6], shape=(1,), dtype=DataType.UINT32)[0]
        target = memories[0].alloc_local([6], shape=(size,), dtype=DataType.UINT8)[0]
        upload(worker, selector, np.array([1], dtype=np.uint32))

        def root(orch, _args, _config):
            operands = push_candidates(orch, publish, entries, None, slots, 0)
            arguments = read_args(
                operands, selector.tensor((1,), DataType.UINT32), target.tensor((size,), DataType.UINT8), regions
            )
            orch.submit_next_level(consume, arguments, worker=0)

        root_entry = worker.register(root, kind="orch")
        worker.submit(root_entry).wait(timeout=90)
        assert read(worker, target, size) == bytes([37]) * size
        previous = sources[1].address.base
        memories[1].free_local(allocations[1])
        replacement = memories[1].alloc_local([2], shape=(512,), dtype=DataType.UINT8)[0]
        assert replacement.base == previous
        assert replacement.identity != sources[1].address.identity
        upload(worker, replacement, np.full(512, 99, dtype=np.uint8))
        with pytest.raises((ValueError, RuntimeError), match="live|released|closed|revoked"):
            worker.submit(root_entry).wait(timeout=90)
        assert read(worker, target, size) == bytes([37]) * size
    finally:
        worker.close()
